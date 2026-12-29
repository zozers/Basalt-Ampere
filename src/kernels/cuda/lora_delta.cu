// src/kernels/cuda/lora_delta.cu - the runtime per-request LoRA decode epilogue. See the header for the
// slot ABI, the stored-order permutation contract, and PEFT's fused expert layout.
#include "basalt/kernels/lora_delta.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <cstdlib>
#include "basalt/log.hpp"

namespace basalt::kernels {
namespace {

constexpr int THREADS = 256;

inline void finish(void* stream, const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "%s launch: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
    if (stream != nullptr) return;
    const cudaError_t s = cudaDeviceSynchronize();
    if (s != cudaSuccess) {
        basalt::log::error("basalt", "%s: %s", what, cudaGetErrorString(s));
        std::exit(1);
    }
}

/// The SwiGLU product, with the same fast silu the shared expert's own kernel uses
/// (shared_expert.cu's pinned `__fdividef(g, 1 + __expf(-g))`): the fused down projections never
/// materialise silu(gate) * up, but the float planes persist in the caller's scratch, so the epilogue
/// recomputes the product from them rather than reaching into the fused kernel.
__device__ __forceinline__ float silu_f32(float v) { return __fdividef(v, 1.0f + __expf(-v)); }

/// `t[k] = sum_i A[k * in + i] * h(i)`, block-reduced into the shared tile, then
/// `y[o] += scale * gs * sum_k B[o, k] * t[k]`, one thread per output row (strided). `h` is `x[i]`, or the
/// SwiGLU product when `x2` is present. Shared memory is the fixed tile - kLoraDeltaMaxRank floats plus
/// the reduction slots - which is why the loader refuses a larger rank than the tile holds.
///
/// The grid is the window's row count: block `row` handles that token's activation `x + row * xs` (and
/// `x2 + row * x2s`) and adds into its output row `y + row * ys`. `gscale` (optional, `[T]`) is the shared
/// expert's per-token scalar gate input BEFORE its sigmoid; the delta is scaled by the same fast sigmoid
/// the gate kernel applies to the base (sigmoid_scale_rows_kernel), so the adapter's contribution is gated
/// exactly like the expert's own output. The T=1 single-token form is the row-0 case with zero strides.
__global__ void lora_delta_dense_kernel(const LoraSlot* __restrict__ slots, int64_t slot_idx,
                                        const float* __restrict__ x, int64_t xs,
                                        const float* __restrict__ x2, int64_t x2s,
                                        float* __restrict__ y, int64_t ys,
                                        const float* __restrict__ gscale) {
    __shared__ float t[kLoraDeltaMaxRank];
    __shared__ float red[THREADS / 32];
    const LoraSlot s = slots[slot_idx];
    if ((s.flags & kLoraSlotValid) == 0u) return;
    const int rank = (int) s.rank;
    if (rank > kLoraDeltaMaxRank) return;  // the loader refuses these; never trust a table outliving its check
    const int in = (int) s.in;
    const int out = (int) s.out;
    const float scale = s.scale;
    const float* A = reinterpret_cast<const float*>(static_cast<uintptr_t>(s.a_ptr));
    const float* B = reinterpret_cast<const float*>(static_cast<uintptr_t>(s.b_ptr));
    const int64_t row = blockIdx.x;
    const float* xt = x + row * xs;
    const float* x2t = x2 != nullptr ? x2 + row * x2s : nullptr;
    float* yt = y + row * ys;
    for (int k = 0; k < rank; ++k) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < in; i += blockDim.x) {
            const float xv = xt[i];
            const float hv = x2t != nullptr ? silu_f32(xv) * x2t[i] : xv;
            acc += A[(size_t) k * (size_t) in + (size_t) i] * hv;
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = 0.0f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) sum += red[w];
            t[k] = sum;
        }
        __syncthreads();
    }
    // the gate factor, if this site has one - the SAME expression the gate kernel multiplies the base by
    const float gs = gscale != nullptr ? __fdividef(1.0f, 1.0f + __expf(-gscale[row])) : 1.0f;
    for (int o = threadIdx.x; o < out; o += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < rank; ++k) acc += B[(size_t) o * (size_t) rank + (size_t) k] * t[k];
        yt[o] += scale * gs * acc;
    }
}

/// Block `h` = hit `h`: the expert's delta from the fused tensors, added into the hit list's own output
/// row so the combine sums it in like any other expert output. The activation is the hit's SwiGLU
/// product, which the grouped expert kernel leaves GATE-MAJOR in the scratch: gu_kernel writes every
/// hit's gate rows contiguous from 0 and its up rows from n_hits*ff, then the in-place swiglu writes
/// silu(gate)*up back over the gate region - so hit h's product sits at `x_base + h*ff` and is read
/// directly, with no re-silu (re-silu'ing it, or reading a per-hit [gate|up] pair, feeds the adapter a
/// wrong activation). The B read is PEFT's strided column gather - element (o, k, e) of B_f lives at
/// o * rank * n_expert + k * n_expert + e.
__global__ void lora_delta_experts_kernel(const LoraSlot* __restrict__ slots, int64_t slot_idx,
                                          const int32_t* __restrict__ e_ids, const int32_t* __restrict__ ids,
                                          const int32_t* __restrict__ dst, int64_t n_hits_host,
                                          const int32_t* __restrict__ n_hits_dev, const float* __restrict__ x_base,
                                          const float* __restrict__ x2_base, int64_t ff, float* __restrict__ out_base,
                                          int64_t H, int64_t n_expert) {
    __shared__ float t[kLoraDeltaMaxRank];
    __shared__ float red[THREADS / 32];
    const int h = (int) blockIdx.x;
    if (n_hits_dev != nullptr) {
        if (h >= *n_hits_dev) return;  // the captured graph launched the maximum grid; the count is data
    } else if (h >= n_hits_host) {
        return;
    }
    const LoraSlot s = slots[slot_idx];
    if ((s.flags & kLoraSlotValid) == 0u) return;
    const int rank = (int) s.rank;
    if (rank > kLoraDeltaMaxRank) return;
    const int64_t d = (int64_t) dst[h];   // the hit's routed index; its output row in the hit list
    if (d < 0) return;
    const int64_t e = e_ids != nullptr ? (int64_t) e_ids[h] : (int64_t) ids[d];
    if (e < 0 || e >= n_expert) return;
    const int in = (int) s.in;    // the adapter's down width - the builder checked it against the pack's
    const int out = (int) s.out;  // the hidden width
    const float scale = s.scale;
    const float* A = reinterpret_cast<const float*>(static_cast<uintptr_t>(s.a_ptr)) +
                    (size_t) e * (size_t) rank * (size_t) in;   // the expert's contiguous rows
    const float* B = reinterpret_cast<const float*>(static_cast<uintptr_t>(s.b_ptr));
    const float* x = x_base + (size_t) h * (size_t) ff;   // the hit's product (gate-major, post-swiglu), or its GATE row
    const float* xu = x2_base != nullptr ? x2_base + (size_t) h * (size_t) ff : nullptr;   // its UP row, when the planes persisted
    for (int k = 0; k < rank; ++k) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < in; i += blockDim.x) {
            const float xv = x[i];
            const float hv = xu != nullptr ? silu_f32(xv) * xu[i] : xv;
            acc += A[(size_t) k * (size_t) in + (size_t) i] * hv;
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
        if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = acc;
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = 0.0f;
            for (int w = 0; w < (int) (blockDim.x >> 5); ++w) sum += red[w];
            t[k] = sum;
        }
        __syncthreads();
    }
    float* y = out_base + (size_t) d * (size_t) H;
    for (int o = threadIdx.x; o < out; o += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < rank; ++k)
            acc += B[(size_t) o * (size_t) rank * (size_t) n_expert + (size_t) k * (size_t) n_expert +
                     (size_t) e] *
                   t[k];
        y[o] += scale * acc;
    }
}

}  // namespace

void lora_delta_epilogue(const LoraSlot* d_slots, int64_t slot, const float* x, const float* x2,
                         const float* gscale, float* y, void* stream) {
    // The launch needs nothing from the slot: rank/in/out/A/B all come from the table at replay time,
    // which is what lets an adapter switch without a re-capture. One row: zero strides are never used.
    lora_delta_dense_kernel<<<1, THREADS, 0, (cudaStream_t) stream>>>(d_slots, slot, x, 0, x2, 0, y, 0, gscale);
    finish(stream, "lora_delta_epilogue");
}

void lora_delta_epilogue_rows(const LoraSlot* d_slots, int64_t slot, const float* x, int64_t xs,
                              const float* x2, int64_t x2s, float* y, int64_t ys, int64_t T,
                              const float* gscale, void* stream) {
    if (T <= 0) return;
    lora_delta_dense_kernel<<<(unsigned) T, THREADS, 0, (cudaStream_t) stream>>>(
        d_slots, slot, x, xs, x2, x2s, y, ys, gscale);
    finish(stream, "lora_delta_epilogue_rows");
}

void lora_delta_experts_epilogue(const LoraSlot* d_slots, int64_t slot, const int32_t* e_ids,
                                 const int32_t* ids, const int32_t* dst, int64_t grid, int64_t n_hits_host,
                                 const int32_t* n_hits_dev, const float* x_base, const float* x2_base,
                                 int64_t ff, float* out_base, int64_t H, int64_t n_expert, void* stream) {
    if (grid <= 0) return;
    lora_delta_experts_kernel<<<(unsigned) grid, THREADS, 0, (cudaStream_t) stream>>>(
        d_slots, slot, e_ids, ids, dst, n_hits_host, n_hits_dev, x_base, x2_base, ff, out_base, H, n_expert);
    finish(stream, "lora_delta_experts_epilogue");
}

}  // namespace basalt::kernels