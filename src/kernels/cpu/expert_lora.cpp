// src/kernels/cpu/expert_lora.cpp - the CPU expert path's LoRA delta.  See expert_lora.hpp: the same
// arithmetic and the same fused-B strided read as the GPU epilogue (lora_delta.cu), in plain portable
// fp32 - the delta is a rank-wide dot per output row, a rounding error against the expert's own
// DRAM-bound matmul, so there is nothing to optimize here.
#include "basalt/kernels/cpu/expert_lora.hpp"

#include <cstddef>

namespace basalt::kernels::cpu {

namespace {
// The GPU epilogue's fixed shared-memory tile (kLoraDeltaMaxRank in kernels/lora_delta.hpp); the
// loader refuses anything larger, and the clamp below mirrors the GPU kernels' defensive one.  This
// file stays independent of the device tree's headers, so the number is restated, not included.
constexpr uint32_t kMaxRank = 256;
}  // namespace

void expert_lora_delta_apply(const ExpertLoraDelta& d, const float* act, float* out_row) {
    const size_t rank = d.rank, in = d.in, out = d.out, ne = d.n_expert;
    if (rank == 0 || in == 0 || out == 0 || ne == 0 || d.a == nullptr || d.b == nullptr) return;
    const size_t r = rank > kMaxRank ? kMaxRank : rank;
    // t[k] = A[k, :] . act - the expert's A block is contiguous: a + k * in
    float t[kMaxRank];
    for (size_t k = 0; k < r; ++k) {
        const float* arow = d.a + k * in;
        float s = 0.f;
        for (size_t i = 0; i < in; ++i) s += arow[i] * act[i];
        t[k] = s;
    }
    // out_row[o] += scale * sum_k B(o, k, e) * t[k], B rank-major strided: b[o * (rank * ne) + k * ne + e]
    const size_t bstride = rank * ne;
    const size_t e = (size_t) d.e;
    for (size_t o = 0; o < out; ++o) {
        const float* brow = d.b + o * bstride + e;
        float s = 0.f;
        for (size_t k = 0; k < r; ++k) s += brow[k * ne] * t[k];
        out_row[o] += d.scale * s;
    }
}

}  // namespace basalt::kernels::cpu
