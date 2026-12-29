// include/basalt/kernels/lora_delta.hpp - the runtime per-request LoRA decode epilogue:
// `y += scale * B @ (A @ x)` in FP32, reading the engine's device slot table.
//
// The slot table is the engine's ABI between the host (which plans and uploads adapters) and these kernels
// (which apply them): one 40-byte slot per hook site at a fixed index (dense sites `rule * n_layers +
// layer`, then the expert site per layer). Captured graphs bake the ACTIVE table's address; switching
// adapters copies a table into it and the kernels read whatever table is there at replay time. A slot with
// `kLoraSlotValid` clear makes the epilogue one broadcast load and an early exit - the cost when no adapter
// targets this site, and the reason the no-adapter path stays bit-identical.
//
// A and B are the adapter's FP32 matrices in the pack's STORED order: the loader permutes them once (the
// GDN map in `lora_runtime_plan.hpp`), so the epilogue consumes the same activation coordinates the base
// matmul does and needs no permutation of its own. Dense A is [rank, in] row-major, B is [out, rank]
// row-major.
//
// Expert slots hold the FUSED tensors exactly as PEFT saved them (`lora/layer.py`): A_f is
// [n_expert * rank, in] with expert-major rows (expert e's block is rows [e*rank, (e+1)*rank), contiguous),
// and B_f is [out, n_expert * rank] with rank-major strided columns - element (o, k, e) lives at
// o * (rank * n_expert) + k * n_expert + e. Reading B_f as contiguous per-expert blocks corrupts every
// expert but the last; the strided read below is the only correct one, and the differential test pins it.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// One hook site's device-visible record. 40 bytes; the stride is part of the ABI and is asserted in the
/// host code that fills the table.
struct LoraSlot {
    uint64_t a_ptr = 0;  ///< FP32 A: dense [rank, in]; expert: fused [n_expert * rank, in]
    uint64_t b_ptr = 0;  ///< FP32 B: dense [out, rank]; expert: fused [out, n_expert * rank]
    float scale = 0.0f;  ///< alpha / rank, the PEFT scaling
    uint32_t rank = 0;
    uint32_t in = 0;
    uint32_t out = 0;
    uint32_t flags = 0;  ///< kLoraSlotValid / kLoraSlotExpert
};
static_assert(sizeof(LoraSlot) == 40, "the slot table's stride is part of the device ABI");

inline constexpr uint32_t kLoraSlotValid = 1u << 0;
inline constexpr uint32_t kLoraSlotExpert = 1u << 1;

/// The largest rank the epilogue's fixed shared-memory tile holds. The loader refuses anything larger, and
/// the kernels clamp defensively; every adapter in the wild is r <= 64.
inline constexpr int kLoraDeltaMaxRank = 256;

/// The dense epilogue for one site, ONE window row (token). No-op when the slot is invalid; otherwise
/// `t = A @ h`, then `y[o] += scale * gs * sum_k B[o, k] * t[k]`. One block of 256 threads: the work is a
/// rank-long dot per output row, so the launch is latency-bound and the machine is not the constraint.
///
/// `h` is the activation the site's matmul consumed, in FP32: `x` when `x2` is null, else the SwiGLU
/// product `silu(x) * x2`. What the caller passes depends on what its matmul left behind: the attention
/// out-projections hand over the pre-quant activation with `x2` null; the shared expert's FUSED down leaves
/// the raw gate/up planes intact, so the caller hands both planes and the epilogue recomputes the product
/// with the same fast silu their own kernels use - but its NON-fused down runs an in-place swiglu that
/// leaves the product in the gate plane, so the caller hands that plane with `x2` null (recomputing from it
/// would double-silu). `x` and `y` are the site's own buffers at
/// fixed addresses - the graphs captured those pointers, and the base matmul's launch precedes this one in
/// the captured stream.
///
/// `gscale` (optional, one float for the single row) is the shared expert's per-token scalar gate input,
/// BEFORE its sigmoid: the gate multiplies the expert's whole output, so an adapter delta on the down
/// projection must be gated the same way - the kernel scales the delta by the SAME fast sigmoid the gate
/// kernel uses (`__fdividef(1, 1 + __expf(-g))`, shared_expert.cu), making the factor exact against the
/// base the gate already applied. Null everywhere else (the GDN and attention sites have no gate).
void lora_delta_epilogue(const LoraSlot* d_slots, int64_t slot, const float* x, const float* x2,
                         const float* gscale, float* y, void* stream);

/// The dense epilogue over a BATCHED window (the verify path's T=1..8 rows): one block per row, so ONE
/// launch where the per-token form would need T - the verify graphs capture every launch, and a captured
/// window would otherwise carry T nodes per site. Row t's activation is `x + t * xs` (and `x2 + t * x2s`),
/// its output row `y + t * ys`; the strides are the site's own row widths (the GDN site: ZV and N; the
/// attention site: NH*HD and N; the shared expert: ffn_width and N). `gscale` is then `[T]` - one gate
/// input per row - or null. Otherwise identical to `lora_delta_epilogue`, which this file implements as
/// the T=1 case.
void lora_delta_epilogue_rows(const LoraSlot* d_slots, int64_t slot, const float* x, int64_t xs,
                              const float* x2, int64_t x2s, float* y, int64_t ys, int64_t T,
                              const float* gscale, void* stream);

/// The routed experts' down delta for one token's hit list, ONE launch over all hits. No-op when the slot
/// is invalid. Block `h` handles hit `h`: its expert is `e_ids[h]` when staged, else `ids[dst[h]]`
/// (gathered from the layer's on-device routed ids); its activation is the hit's SwiGLU product - with
/// `x2_base` null, which the grouped expert kernel leaves GATE-MAJOR in the scratch - hit h's product at
/// `x_base + h * ff` (the in-place swiglu wrote silu(gate)*up over the gate region) - read directly, with
/// no re-silu; with `x2_base` non-null (the verify path's grouped/glue/vram experts, whose in-place swiglu
/// runs only to the q8_1 image and leaves the FP32 planes intact), `x_base + h * ff` is the hit's GATE row
/// and `x2_base + h * ff` its UP row, and the kernel recomputes the product with the same fast silu the
/// dense epilogue uses. Its output row is
/// `out_base + dst[h] * H` - the hit list's own rows, so the delta lands before the combine sums it
/// in.
///
/// `n_hits_dev` selects the count source: null reads the host's `n_hits` (the uncaptured host decode path,
/// grid = n_hits); non-null reads the device count (the captured token graph launches `grid` blocks - the
/// maximum - and blocks past the count exit), which is what lets one captured graph serve any hit count.
void lora_delta_experts_epilogue(const LoraSlot* d_slots, int64_t slot, const int32_t* e_ids,
                                 const int32_t* ids, const int32_t* dst, int64_t grid, int64_t n_hits_host,
                                 const int32_t* n_hits_dev, const float* x_base, const float* x2_base,
                                 int64_t ff, float* out_base, int64_t H, int64_t n_expert, void* stream);

}  // namespace basalt::kernels