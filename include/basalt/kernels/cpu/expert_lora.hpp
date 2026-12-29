// include/basalt/kernels/cpu/expert_lora.hpp - the runtime LoRA delta on the CPU expert path: the
// routed experts' down delta for the experts the pool computes on the CPU, added to their output rows
// inside the batch (the task that completes an expert's last down part).  Self-contained - no device
// headers - so the pool's jobs can carry one and a standalone test can compile it alone.
//
// The arithmetic is the GPU epilogue's (basalt/kernels/lora_delta.hpp), in the pack's STORED order:
// A_f is [n_expert * rank, in] with expert-major rows (expert e's block is rows [e*rank, (e+1)*rank),
// contiguous), and B_f is [out, n_expert * rank] with rank-major strided columns - element (o, k, e)
// lives at o * (rank * n_expert) + k * n_expert + e.  Reading B_f as contiguous per-expert blocks
// corrupts every expert but the last; the strided read below is the only correct one.
#pragma once

#include <cstdint>

namespace basalt::kernels::cpu {

/// One routed expert's down-proj delta: `y += scale * B_e @ (A_e @ act)`, the runtime adapter's fused
/// expert pair restricted to expert `e`.
struct ExpertLoraDelta {
    const float* a = nullptr;   ///< [rank, in] row-major: this expert's contiguous A block
    const float* b = nullptr;   ///< fused B base; expert `e` selects the columns (strided read)
    int32_t e = 0;              ///< the expert id (B's column-stride index)
    uint32_t rank = 0;
    uint32_t in = 0;            ///< the activation width (the expert's n_ff)
    uint32_t out = 0;           ///< the output width (the expert's n_embd)
    uint32_t n_expert = 0;      ///< the layer's expert count (B's column stride)
    float scale = 0.0f;         ///< alpha / rank, the PEFT scaling
};

/// Adds the delta to one output row, which already holds the expert's base output:
/// `out[r] += scale * sum_k B(o,k,e) * sum_i A[k,i] * act[i]`, r in [0, out).  `act` is the expert's
/// fp32 SwiGLU product (the pool's split-buffer row), `in` wide.  Plain fp32; ranks above the GPU
/// epilogue's tile (256, which the loader refuses) clamp defensively, as the GPU kernels do.
void expert_lora_delta_apply(const ExpertLoraDelta& d, const float* act, float* out_row);

}  // namespace basalt::kernels::cpu
