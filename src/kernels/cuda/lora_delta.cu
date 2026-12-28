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

/// `t[k] = sum_i A[k * in + i] * x[i * x_stride]` for every k, block-reduced into the shared tile, then
/// `y[o * y_stride] += scale * sum_k B_row(o, k) * t[k]`, one thread per output row (strided). The B read
/// is the only thing the two modes differ in - dense rows are contiguous `rank` runs, expert rows gather
/// PEFT's strided columns - and the branch is uniform per block, so one kernel serves both.
__global__ void lora_delta_kernel(const LoraSlot* __restrict__ slots, int64_t slot_idx, const float* __restrict__ x,
                                  float* __restrict__ y, int64_t x_stride, int64_t y_stride, bool expert_mode,
                                  int64_t n_expert, int64_t expert) {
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
    for (int k = 0; k < rank; ++k) {
        float acc = 0.0f;
        for (int i = threadIdx.x; i < in; i += blockDim.x)
            acc += A[(size_t) k * (size_t) in + (size_t) i] * x[(size_t) i * (size_t) x_stride];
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
    for (int o = threadIdx.x; o < out; o += blockDim.x) {
        float acc = 0.0f;
        for (int k = 0; k < rank; ++k) {
            const float bvk = expert_mode
                                  ? B[(size_t) o * (size_t) rank * (size_t) n_expert +
                                     (size_t) k * (size_t) n_expert + (size_t) expert]
                                  : B[(size_t) o * (size_t) rank + (size_t) k];
            acc += bvk * t[k];
        }
        y[(size_t) o * (size_t) y_stride] += scale * acc;
    }
}

}  // namespace

void lora_delta_epilogue(const LoraSlot* d_slots, int64_t slot, const float* x, float* y, void* stream) {
    // The launch needs nothing from the slot: rank/in/out/B all come from the table at replay time, which
    // is what lets an adapter switch without a re-capture.
    lora_delta_kernel<<<1, THREADS, 0, (cudaStream_t) stream>>>(d_slots, slot, x, y, 0, 0, false, 0, 0);
    finish(stream, "lora_delta_epilogue");
}

void lora_delta_expert_epilogue(const LoraSlot* d_slots, int64_t slot, int64_t expert, const float* x, float* y,
                                int64_t x_stride, int64_t y_stride, int64_t n_expert, void* stream) {
    lora_delta_kernel<<<1, THREADS, 0, (cudaStream_t) stream>>>(d_slots, slot, x, y, x_stride, y_stride, true,
                                                                n_expert, expert);
    finish(stream, "lora_delta_expert_epilogue");
}

}  // namespace basalt::kernels