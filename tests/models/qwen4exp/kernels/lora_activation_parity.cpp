// tests/models/qwen4exp/kernels/lora_activation_parity.cpp - the runtime LoRA epilogues' ACTIVATION WIRING,
// against the real kernels that leave the activations behind (GPU, synthetic, no model).
//
//     build/lora_activation_parity            the checks below; exit 1 on any failure
//     build/lora_activation_parity --selftest same, printing the OK line ctest expects
//
// WHY THIS TEST EXISTS.  The host suites (lora_runtime_positive/differential) check the epilogue's delta
// MATH - B@(A@x) against independent references - but always with synthetic activations: nothing there can
// see WHICH PLANE the epilogue is handed, because the math is right for any input.  Worklog 5e found exactly
// that bug class live on the card: the shared expert's non-fused path had the epilogue re-silu the SwiGLU
// product (double silu on the wrong operand), and the routed experts read a per-hit [gate|up] stride over a
// GATE-MAJOR scratch (wrong rows for n_hits > 1, plus the double silu at every n_hits).  Fix 97cf6d6; this
// is the regression guard.  The contract it pins, site by site:
//
//   1. SHARED EXPERT, NON-FUSED (the path a Q4_K pack runs - `ffn_down_shexp` is LEGACY in every layer).
//      `shared_expert`'s swiglu writes silu(gate)*up IN PLACE over the gate plane, so after it returns the
//      gate plane IS the product and the up plane is the raw up.  The epilogue must consume the gate plane
//      with x2 = null - directly, no re-silu.  Checks: the premise (gate plane == silu(gate)*up against an
//      independent double reference of the two projections; up plane == the raw up), the delta against that
//      reference AND against the read-back planes, and both rival wirings (re-silu the product with the up
//      plane beside it; consume the up plane) REQUIRED to be observably different before the kernel is
//      judged - a test that only compared against the correct reading would pass against either.
//
//   2. SHARED EXPERT, FUSED (native down: `swiglu_down` quantizes the product into q8_1 and never touches
//      the planes, so the raw gate/up planes persist and the epilogue recomputes silu(gate)*up from them).
//      The fix branches on `native_down` exactly as shared_expert.cu decides it, so the fused branch is
//      pinned too: the planes stay raw (the gate plane is REQUIRED to differ from silu(gate)*up - if a
//      future change made the fused path clobber the plane, the x2 wiring here would double-silu and this
//      check fails), the delta matches the recomputed product, and the non-fused wiring (x2 = null) on
//      fused data is observably different.  The projections' own correctness is shared_expert_parity's
//      native section's job; this checks only what the planes the epilogue reads hold.
//
//   3. ROUTED EXPERTS, n_hits = 3 (> 1, so a per-hit [gate|up] mispairing - one hit's gate read against
//      another hit's rows - cannot hide).  `moe_hit_grouped_s2` leaves the scratch GATE-MAJOR: every hit's
//      product contiguous from 0 (hit h at `h*ff`), every hit's raw up from `n_hits*ff`, the in-place
//      swiglu having overwritten the gate region.  Checks: the premise (each hit's gate row == silu(gate)*up
//      and up row == raw up, against an independent double reference dequantizing the Q2_0 blob), the delta
//      per hit against that reference - through BOTH expert-id sources the two hook sites use (staged
//      e_ids, the expert_dispatch host path; ids[dst[h]] gathered, the session_loop token-graph path, with
//      the device count below a max grid) - the two runs REQUIRED bitwise-identical, the delta landing on
//      the hit list's own dst rows on top of the expert outputs (non-dst rows untouched), and the two rival
//      wirings (the old per-hit 2*ff stride; re-silu of the correct rows) observably different.
//
//   4. An invalid slot makes each epilogue a no-op, bit-identically - the per-request toggle's off state.
//
//   5. ATTENTION (linear_attn.out_proj / self_attn.o_proj, `layer_ops.cpp` step 8).  The epilogue is called
//      as lora_delta_epilogue(table, slot, x = b.y, x2 = nullptr, y = out): b.y is the FP32,
//      PRE-QUANTIZATION activation - the float the base's q8_0/q8_K images were derived from, because the
//      delta is the adapter's contribution - x2 is null (there is no gate/up pair on this site, unlike the
//      shared expert), and the delta is ADDED ON TOP of the base matmul's output.  Checks: the premise (the
//      fp32 activation IS the unrounded source of the q8_0 image the base reads - dequantizing that image
//      differs from the fp32 at q8_0's lossy noise floor, not at 1e-4), the delta against an independent
//      double reference of the fp32 activation, and the two rival wirings REQUIRED observable before the
//      verdict is trusted: reading the QUANTIZED image instead of the fp32 (differs only at the q8_0 noise
//      floor - a few percent, not a factor, because the activation is consumed directly here, not through a
//      silu that amplifies operand errors - hence a lower floor than the shared expert's) and passing
//      x2 = the same fp32 buffer on this null-x2 site (the kernel treats x as a gate and recomputes a
//      product).  Plus the composition (the delta lands on top of a known nonzero base) and the off state.
//
//   6. ROWS + GATE (the verify path's batched form, record_gdn/record_qsa/record_layer).  The verify dense
//      epilogues launch ONE kernel per window (T rows, one block per row) where the session path's
//      single-token form would need T launches - and the verify graphs capture every launch.  The rows
//      kernel IS the single-token kernel with the window's strides (lora_delta.cu implements the single
//      form as its T=1 case), so this section pins: the COMPOSITION (row t of a T-row launch is
//      BIT-IDENTICAL to the single-token form on the same row, with and without a gate input - the session
//      and the verify path cannot drift apart); the STRIDES ARE OBSERVABLE (a wrong x stride differs by a
//      factor; a wrong y stride - or the old per-token wiring's T=1 over the whole buffer - leaves rows
//      1..T-1 untouched, a structural 1.0 apart); and the GATE (gscale is [T], one gate input per row,
//      scaled by the SAME fast sigmoid the gate kernel applies; a null gscale - the session shared-expert
//      bug this fixes - is off by sigma(g), a factor).
//
//   7. EXPERTS, TWO-PLANE (the verify path's grouped/glue/vram experts, record_moe).  Those paths' in-place
//      swiglu runs only to the q8_1 image and leaves the FP32 gate/up planes INTACT, so the epilogue
//      recomputes silu(gate)*up from the two planes - where the session path's grouped kernel leaves the
//      product in the gate region (in-place swiglu) and the epilogue reads it directly (x2 null).  Checks:
//      the premise (hit h's delta is computed from silu(gate[h])*up[h], against an independent double
//      reference, landing on the dst rows only), the two forms AGREE (the two-plane result matches the
//      one-plane result fed the host-computed product - the session contract - within fast-silu noise),
//      both expert-id sources (staged e_ids and ids[dst[h]] gathered) bitwise-identical, and both rival
//      wirings (x2 null over the GATE plane - raw gate, no silu, no up; and the swapped planes -
//      silu(up)*gate) observably different.
//
// Tolerances: every delta/plane check is a rel-L1 against an independent double reference, bounded at 1e-4
// (the kernels accumulate in fp32 and the grouped swiglu uses the fast __expf silu; the rivals differ by
// factors, not percents - the observability thresholds are 0.5 and printed next to every verdict).  The
// double references re-derive the quantized arithmetic from the fixture's own bytes (q8_0 blocks for the
// shared expert, the Q2_0 blob layout for the routed experts), written out here so they CAN disagree with
// the kernels - the same discipline as shared_expert_parity and s2_expert_grouped_parity.
#include "basalt/kernels/bf16_bits.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include "basalt/kernels/lora_delta.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/kernels/quantize_act.hpp"
#include "basalt/models/qwen4exp/kernels/s2_expert_grouped.hpp"
#include "basalt/models/qwen4exp/kernels/s_gemv.hpp"
#include "basalt/models/qwen4exp/kernels/shared_expert.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace k = basalt::kernels;

namespace {

int g_fail = 0;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(2); }
}

template <typename T> T* dalloc(size_t n) {
    T* p = nullptr;
    ck(cudaMalloc(&p, n * sizeof(T)), "malloc");
    ck(cudaMemset(p, 0, n * sizeof(T)), "memset");
    return p;
}
template <typename T> void up(T* d, const std::vector<T>& h) {
    ck(cudaMemcpy(d, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "h2d");
}
template <typename T> std::vector<T> down(const T* d, size_t n) {
    std::vector<T> h(n);
    ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "d2h");
    return h;
}

float f16f(const uint8_t* p) { return k::f32_from_f16((uint16_t) (p[0] | (p[1] << 8))); }
void put16(uint8_t* p, float f) {
    const uint16_t h = k::f16_from_f32(f);
    p[0] = (uint8_t) h;
    p[1] = (uint8_t) (h >> 8);
}

/// The SwiGLU the references mean, in double: the kernels' own silu differs by last bits (the grouped
/// swiglu's __expf, the shared expert's double-precision exp) - the tolerances below cover that, and the
/// rivals this test exists to catch differ by FACTORS.
double silu_d(double v) { return v / (1.0 + std::exp(-v)); }

/// Normalised L1 difference - the metric every verdict below reports.
double rel_l1(const std::vector<float>& a, const std::vector<float>& b) {
    double d = 0, m = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::fabs((double) a[i] - (double) b[i]);
        m += std::fabs((double) a[i]);
    }
    return m > 1e-30 ? d / m : (d > 1e-30 ? 1e30 : 0.0);
}

/// The q8_0 image's element, from the LAYOUT (34 bytes per 32: fp16 d then 32 int8) - written out, so it
/// can disagree with the quantizer (shared_expert_parity's helper, same discipline).
double q8_0_host(const std::vector<uint8_t>& x, long long i) {
    const uint8_t* blk = x.data() + (size_t) (i / 32) * 34;
    const int8_t q = ((const int8_t*) (blk + 2))[i % 32];
    return (double) f16f(blk) * (double) q;
}

/// One S-form weight row's element: 2-bit codes, (code - 1) times the fp32 group scale.
float s2_weight(const std::vector<uint8_t>& codes, const std::vector<float>& scales, long long row,
                long long n_in, long long i) {
    const uint8_t byte = codes[(size_t) (row * (n_in / 4) + i / 4)];
    const int code = (byte >> ((i % 4) * 2)) & 3;
    return (float) (code - 1) * scales[(size_t) (row * (n_in / 64) + i / 64)];
}

// ---- the routed blob's geometry, `cpu/expert.hpp`'s, restated as in s2_expert_grouped_parity.
constexpr int H = 2560, FF = 640, NCH_GU = H / 32, NCH_D = FF / 32;
constexpr size_t ROW_GU = H / 4, ROW_D = FF / 4, SC_GU = H / 64, SC_D = FF / 64;
constexpr size_t O_D_CODES = 2ull * FF * ROW_GU;
constexpr size_t O_GU_SCALES = O_D_CODES + (size_t) H * ROW_D;
constexpr size_t O_D_SCALES = O_GU_SCALES + 2ull * FF * SC_GU * 2;
constexpr size_t BLOB = O_D_SCALES + (size_t) H * SC_D * 2;
static_assert(BLOB == 1382400, "the Q2_0 expert blob is 1,382,400 bytes");
constexpr size_t XROW = (size_t) NCH_GU * 34;   // one token's activation row of block_q8_0

/// The blob reference's row dot, in double: sum_c dw * dx * sum_e (code_e - 1) * x_e - the same independent
/// derivation s2_expert_grouped_parity uses (restated here, not shared, so the two can disagree).
double row_ref(const uint8_t* codes, const uint8_t* scales, const uint8_t* xrow, int n_chunks, double* mag) {
    double acc = 0.0, a = 0.0;
    for (int c = 0; c < n_chunks; ++c) {
        const uint8_t* xb = xrow + (size_t) c * 34;
        const double dx = (double) f16f(xb);
        const double dw = (double) f16f(scales + (size_t) (c >> 1) * 2);
        int s = 0;
        for (int e = 0; e < 32; ++e) {
            const int code = (codes[(size_t) c * 8 + e / 4] >> (2 * (e % 4))) & 3;
            s += (code - 1) * (int) (int8_t) xb[2 + e];
        }
        const double t = dw * dx * (double) s;
        acc += t;
        a += std::fabs(t);
    }
    *mag = a;
    return acc;
}

/// Random Q2_0 blob: random codes, fp16 scales of either sign in a real pack's range.
void fill_blob(uint8_t* b, std::mt19937& rng) {
    for (size_t i = 0; i < O_GU_SCALES; ++i) b[i] = (uint8_t) rng();
    std::uniform_real_distribution<float> mag(1e-3f, 3e-2f);
    for (size_t i = O_GU_SCALES; i < BLOB; i += 2) put16(b + i, (rng() & 1 ? -1.0f : 1.0f) * mag(rng));
}

/// One token's activation row: per 32-chunk an fp16 d then 32 int8, some chunks saturated (the kernel reads
/// the block's fp16 d - no fp32 scales - and the references above read the same bytes).
void fill_x(std::vector<uint8_t>& x, std::mt19937& rng) {
    x.assign(XROW, 0);
    std::uniform_real_distribution<float> sc(2e-3f, 5e-2f);
    for (size_t c = 0; c < (size_t) NCH_GU; ++c) {
        uint8_t* b = x.data() + c * 34;
        put16(b, sc(rng));
        const int mode = (int) (rng() % 16);
        for (int j = 0; j < 32; ++j) {
            const int v = mode == 0 ? 127 : mode == 1 ? -127 : (int) (rng() % 255) - 127;
            b[2 + j] = (uint8_t) (int8_t) v;
        }
    }
}

/// The Q6_K blob the fused section's native projections read: 210 bytes per 256-element block - 208 code
/// bytes, the last 16 of them the int8 low bits, then the fp16 d (shared_expert_parity's generator).
std::vector<uint8_t> q6k_blob(int n_in, int n_out, std::mt19937& rng) {
    std::vector<uint8_t> w((size_t) n_out * (n_in / 256) * 210);
    for (size_t b = 0; b < w.size(); b += 210) {
        for (int i = 0; i < 208; ++i) w[b + i] = (uint8_t) (rng() & 0xFF);
        for (int i = 192; i < 208; ++i) w[b + i] = (uint8_t) ((int8_t) ((int) (rng() % 64) - 32));
        const uint16_t d = k::f16_from_f32(0.002f * (1.0f + (float) (rng() % 100) / 100.0f));
        std::memcpy(&w[b + 208], &d, 2);
    }
    return w;
}

/// The epilogue's own reference: `y[o] += scale * sum_k B[o,k] * t[k]`, `t[k] = sum_i A[k,i] * h[i]`, in
/// double over the fp32 activation the epilogue is fed.  Dense `A` is [rank, in], B [out, rank]; the expert
/// variant reads A's expert-major rows and B's strided rank-major columns exactly as the kernel does - the
/// layout is part of what this test pins, so the reference re-derives it from the same formulas.
struct DenseAb {
    std::vector<float> a, b;
    int rank = 2, in = 0, out = 0;
    float scale = 1.5f;
};
std::vector<float> dense_delta_ref(const DenseAb& ab, const std::vector<float>& h) {
    std::vector<float> y((size_t) ab.out, 0.0f);
    for (int o = 0; o < ab.out; ++o) {
        double acc = 0.0;
        for (int kk = 0; kk < ab.rank; ++kk) {
            double t = 0.0;
            for (int i = 0; i < ab.in; ++i) t += (double) ab.a[(size_t) kk * ab.in + i] * (double) h[i];
            acc += (double) ab.b[(size_t) o * ab.rank + kk] * t;
        }
        y[(size_t) o] = (float) (ab.scale * acc);
    }
    return y;
}

struct ExpertAb {
    std::vector<float> a, b;   // fused: A [n_expert*rank, in] expert-major rows; B [out, rank*n_expert] strided
    int rank = 2, in = 0, out = 0, n_expert = 0;
    float scale = 1.5f;
};
std::vector<float> expert_hit_delta_ref(const ExpertAb& ab, int e, const std::vector<float>& h) {
    std::vector<float> y((size_t) ab.out, 0.0f);
    const float* a = ab.a.data() + (size_t) e * ab.rank * ab.in;
    for (int o = 0; o < ab.out; ++o) {
        double acc = 0.0;
        for (int kk = 0; kk < ab.rank; ++kk) {
            double t = 0.0;
            for (int i = 0; i < ab.in; ++i) t += (double) a[(size_t) kk * ab.in + i] * (double) h[i];
            acc += (double) ab.b[(size_t) o * ab.rank * ab.n_expert + (size_t) kk * ab.n_expert + e] * t;
        }
        y[(size_t) o] = (float) (ab.scale * acc);
    }
    return y;
}

void make_slot(k::LoraSlot& s, void* a, void* b, int rank, int in, int out, float scale, uint32_t flags) {
    s = k::LoraSlot{};
    s.a_ptr = (uint64_t) (uintptr_t) a;
    s.b_ptr = (uint64_t) (uintptr_t) b;
    s.scale = scale;
    s.rank = (uint32_t) rank;
    s.in = (uint32_t) in;
    s.out = (uint32_t) out;
    s.flags = flags;
}

k::LoraSlot* d_table(const k::LoraSlot& host_slot) {
    k::LoraSlot* d = nullptr;
    ck(cudaMalloc(&d, sizeof(k::LoraSlot)), "malloc slot table");
    ck(cudaMemcpy(d, &host_slot, sizeof(k::LoraSlot), cudaMemcpyHostToDevice), "h2d slot");
    return d;
}

// ================================ 1. the shared expert, NON-FUSED ================================
// The path a Q4_K pack runs.  Fixture copied in SPIRIT from shared_expert_parity: positive activations,
// gate codes all +2d and up codes all -d, so the product is strongly NEGATIVE at every element - the
// configuration where a re-silu'd product collapses to ~0 and the rivals are orders of magnitude apart,
// not percents.
void section_shared_nonfused() {
    std::printf("\nshared expert, non-fused: the gate plane IS silu(gate)*up; the epilogue consumes it directly\n");
    const long long n_embd = 256, n_ff = 64;
    const int tpr = 32;
    std::mt19937 rng(4311);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> fx((size_t) n_embd);
    for (auto& v : fx) v = std::fabs(gauss(rng)) + 0.5f;
    float* d_xf = dalloc<float>((size_t) n_embd);
    up(d_xf, fx);
    // The Q8_0 image the projections consume, from the engine's own quantizer, read back so the references
    // below dot the SAME bytes the kernel does.
    std::vector<uint8_t> hx0((size_t) (n_embd / 32) * 34, 0);
    uint8_t* d_x0 = dalloc<uint8_t>(hx0.size());
    k::quantize_q8_0(d_xf, d_x0, n_embd, nullptr);
    ck(cudaMemcpy(hx0.data(), d_x0, hx0.size(), cudaMemcpyDeviceToHost), "read q8_0 image");

    std::vector<uint8_t> gc((size_t) n_ff * n_embd / 4, 0xFF), uc((size_t) n_ff * n_embd / 4, 0x00),
        dc((size_t) n_embd * n_ff / 4);
    for (auto& v : dc) v = (uint8_t) (rng() & 0xFF);
    std::vector<float> gs((size_t) n_ff * (n_embd / 64)), us((size_t) n_ff * (n_embd / 64)),
        ds((size_t) n_embd * (n_ff / 64));
    for (auto& v : gs) v = 0.02f + 0.001f * (float) (rng() % 50);
    for (auto& v : us) v = 0.02f + 0.001f * (float) (rng() % 50);
    for (auto& v : ds) v = 0.2f + 0.01f * (float) (rng() % 50);
    std::vector<uint16_t> ginp((size_t) n_embd, 0);   // the scalar gate is irrelevant to the planes

    uint8_t *d_gc = dalloc<uint8_t>(gc.size()), *d_uc = dalloc<uint8_t>(uc.size()), *d_dc = dalloc<uint8_t>(dc.size());
    float *d_gs = dalloc<float>(gs.size()), *d_us = dalloc<float>(us.size()), *d_ds = dalloc<float>(ds.size());
    uint16_t* d_ginp = dalloc<uint16_t>(ginp.size());
    up(d_gc, gc); up(d_uc, uc); up(d_dc, dc); up(d_gs, gs); up(d_us, us); up(d_ds, ds); up(d_ginp, ginp);

    // THE SCRATCH IS THE CALLER'S, exactly as the layer owns it: gate @ 0, up @ shared_expert_up_offset.
    float* d_scratch = dalloc<float>(k::shared_expert_scratch_bytes(n_ff) / 4);
    float* d_out = dalloc<float>((size_t) n_embd);
    const k::SForm f{2, -1, 64, k::Codebook::Affine, false, /*act_kind=*/0};
    // No native weights: the non-fused path - s_gemv projections, then the in-place swiglu over the gate plane.
    k::shared_expert(d_x0, nullptr, f, d_gc, d_gs, nullptr, f, d_uc, d_us, nullptr, f, d_dc, d_ds, nullptr,
                     d_ginp, d_scratch, d_out, n_embd, n_ff, tpr, nullptr, d_xf, nullptr);

    const uint64_t up_off = k::shared_expert_up_offset(n_ff);
    std::vector<float> got_gate((size_t) n_ff), got_up((size_t) n_ff);
    {
        std::vector<float> planes((size_t) (up_off / 4) + (size_t) n_ff);
        ck(cudaMemcpy(planes.data(), d_scratch, planes.size() * sizeof(float), cudaMemcpyDeviceToHost), "read planes");
        for (long long i = 0; i < n_ff; ++i) {
            got_gate[(size_t) i] = planes[(size_t) i];
            got_up[(size_t) i] = planes[(size_t) (up_off / 4 + i)];
        }
    }

    // ---- the independent reference: both projections from the q8_0 image, then silu(gate)*up in double.
    std::vector<float> prod_ref((size_t) n_ff), up_ref((size_t) n_ff);
    {
        std::vector<double> gp((size_t) n_ff), upp((size_t) n_ff);
        for (long long r = 0; r < n_ff; ++r) {
            double a = 0, b = 0;
            for (long long i = 0; i < n_embd; ++i) {
                const double xv = q8_0_host(hx0, i);
                a += xv * (double) s2_weight(gc, gs, r, n_embd, i);
                b += xv * (double) s2_weight(uc, us, r, n_embd, i);
            }
            gp[(size_t) r] = a;
            upp[(size_t) r] = b;
        }
        for (long long r = 0; r < n_ff; ++r) {
            prod_ref[(size_t) r] = (float) (silu_d(gp[(size_t) r]) * upp[(size_t) r]);
            up_ref[(size_t) r] = (float) upp[(size_t) r];
        }
    }

    // ---- THE PREMISE: the non-fused swiglu wrote the product over the gate plane, and left the up plane raw.
    const double r_gate = rel_l1(got_gate, prod_ref);
    const double r_up = rel_l1(got_up, up_ref);
    std::printf("  %-40s %-12s gate plane == silu(gate)*up (rel %.2e), up plane raw (rel %.2e)\n",
                "premise: the planes hold what the contract says",
                r_gate <= 1e-4 && r_up <= 1e-4 ? "yes" : "*** NO ***", r_gate, r_up);
    if (!(r_gate <= 1e-4 && r_up <= 1e-4)) ++g_fail;

    // ---- the delta: the epilogue over the gate plane with x2 null, against the reference product AND
    // against the read-back planes (the wiring pin: whatever the product's own rounding, the epilogue's
    // input is the plane it was handed).
    DenseAb ab;
    ab.rank = 2; ab.in = (int) n_ff; ab.out = (int) n_embd; ab.scale = 1.5f;
    ab.a.assign((size_t) ab.rank * ab.in, 0.0f);
    ab.b.assign((size_t) ab.out * ab.rank, 0.0f);
    for (auto& v : ab.a) v = 0.1f * gauss(rng);
    for (auto& v : ab.b) v = 0.1f * gauss(rng);
    float *d_a = dalloc<float>(ab.a.size()), *d_b = dalloc<float>(ab.b.size());
    up(d_a, ab.a); up(d_b, ab.b);
    k::LoraSlot slot;
    make_slot(slot, d_a, d_b, ab.rank, ab.in, ab.out, ab.scale, k::kLoraSlotValid);
    k::LoraSlot* d_tab = d_table(slot);

    float* d_y = dalloc<float>((size_t) n_embd);
    k::lora_delta_epilogue(d_tab, 0, d_scratch, nullptr, nullptr, d_y, nullptr);   // x = the gate plane, x2 = null
    const std::vector<float> got = down(d_y, (size_t) n_embd);
    const std::vector<float> want = dense_delta_ref(ab, prod_ref);
    const std::vector<float> want_planes = dense_delta_ref(ab, got_gate);
    const double r_ref = rel_l1(got, want), r_planes = rel_l1(got, want_planes);
    std::printf("  %-40s %-12s delta == s*B*(A*product): vs independent ref rel %.2e, vs read-back planes rel %.2e\n",
                "the epilogue's delta", r_ref <= 1e-4 && r_planes <= 1e-4 ? "yes" : "*** NO ***", r_ref, r_planes);
    if (!(r_ref <= 1e-4 && r_planes <= 1e-4)) ++g_fail;

    // ---- THE TRAPS, asserted observable BEFORE the verdict above is trusted: the pre-fix wiring (x2 = the
    // up plane, so the kernel computes silu(product)*up - the product is strongly negative, so this collapses
    // to ~0) and the wrong-plane wiring (x = the up plane).  With the sign fixture both differ by factors.
    std::vector<float> trap_resilu((size_t) n_ff);
    for (long long i = 0; i < n_ff; ++i) trap_resilu[(size_t) i] = (float) (silu_d(got_gate[(size_t) i]) * got_up[(size_t) i]);
    const double t1 = rel_l1(want, dense_delta_ref(ab, trap_resilu));
    const double t2 = rel_l1(want, dense_delta_ref(ab, got_up));
    std::printf("  %-40s %-12s double-silu rival %.1f%% apart, up-plane rival %.1f%% apart\n",
                "the traps are observable", t1 > 0.5 && t2 > 0.5 ? "yes" : "*** NO ***", t1 * 100, t2 * 100);
    if (!(t1 > 0.5 && t2 > 0.5)) ++g_fail;

    // ---- the off state: an invalid slot changes nothing, bit-identically.
    k::LoraSlot off_slot = slot;
    off_slot.flags = 0;
    k::LoraSlot* d_tab_off = d_table(off_slot);
    const std::vector<float> before = down(d_y, (size_t) n_embd);
    k::lora_delta_epilogue(d_tab_off, 0, d_scratch, nullptr, nullptr, d_y, nullptr);
    const std::vector<float> after = down(d_y, (size_t) n_embd);
    const bool noop = std::memcmp(before.data(), after.data(), before.size() * sizeof(float)) == 0;
    std::printf("  %-40s %-12s invalid slot changes nothing\n", "the toggle's off state",
                noop ? "bit-identical" : "*** FAIL ***");
    if (!noop) ++g_fail;

    cudaFree(d_tab); cudaFree(d_tab_off);
}

// ================================ 2. the shared expert, FUSED (native down) ================================
// The native Q6_K path: swiglu_down quantizes the product into q8_1 and never touches the planes, so the
// raw gate/up planes persist and the epilogue recomputes silu(gate)*up from them (x2 = the up plane).  The
// projections' own correctness is shared_expert_parity's native section's job; what is pinned here is what
// the planes hold and which wiring the fix's fused branch must use.
void section_shared_fused() {
    std::printf("\nshared expert, fused (native Q6_K): the planes stay RAW; the epilogue recomputes the product\n");
    const long long n_embd = 2048, n_ff = 512;   // shared_expert_parity's proven native shape class
    std::mt19937 rng(9124);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    std::vector<float> x((size_t) n_embd);
    for (auto& v : x) v = gauss(rng);
    float* d_xf = dalloc<float>((size_t) n_embd);
    up(d_xf, x);
    std::vector<uint16_t> gi((size_t) n_embd);
    for (auto& v : gi) v = k::bf16_from_f32(0.05f * gauss(rng));
    uint16_t* d_gi = dalloc<uint16_t>(gi.size());
    up(d_gi, gi);

    const std::vector<uint8_t> wg = q6k_blob((int) n_embd, (int) n_ff, rng);
    const std::vector<uint8_t> wu = q6k_blob((int) n_embd, (int) n_ff, rng);
    const std::vector<uint8_t> wd = q6k_blob((int) n_ff, (int) n_embd, rng);
    void *d_wg = nullptr, *d_wu = nullptr, *d_wd = nullptr;
    ck(cudaMalloc(&d_wg, wg.size()), "m wg"); ck(cudaMalloc(&d_wu, wu.size()), "m wu");
    ck(cudaMalloc(&d_wd, wd.size()), "m wd");
    ck(cudaMemcpy(d_wg, wg.data(), wg.size(), cudaMemcpyHostToDevice), "c wg");
    ck(cudaMemcpy(d_wu, wu.data(), wu.size(), cudaMemcpyHostToDevice), "c wu");
    ck(cudaMemcpy(d_wd, wd.data(), wd.size(), cudaMemcpyHostToDevice), "c wd");
    const size_t q81 = k::native_q8_1_bytes((int) n_embd, 1);
    void* d_q81 = nullptr;
    ck(cudaMalloc(&d_q81, q81), "m q8_1");

    k::NativeSharedWeights nw;
    nw.gate_type = nw.up_type = nw.down_type = 14;   // Q6_K, the type shared_expert_parity's native section pins
    nw.gate_data = d_wg; nw.up_data = d_wu; nw.down_data = d_wd; nw.q8_1 = d_q81;

    float* d_scratch = dalloc<float>(k::shared_expert_scratch_bytes(n_ff) / 4);
    float* d_out = dalloc<float>((size_t) n_embd);
    const k::SForm f{2, -1, 64, k::Codebook::Affine, false, /*act_kind=*/0};
    cudaStream_t st;
    ck(cudaStreamCreate(&st), "stream");
    k::shared_expert(nullptr, nullptr, f, nullptr, nullptr, nullptr, f, nullptr, nullptr, nullptr, f, nullptr,
                     nullptr, nullptr, d_gi, d_scratch, d_out, n_embd, n_ff, 32, (void*) st, d_xf, &nw);
    ck(cudaStreamSynchronize(st), "fused sync");

    const uint64_t up_off = k::shared_expert_up_offset(n_ff);
    std::vector<float> gate((size_t) n_ff), upp((size_t) n_ff);
    {
        std::vector<float> planes((size_t) (up_off / 4) + (size_t) n_ff);
        ck(cudaMemcpy(planes.data(), d_scratch, planes.size() * sizeof(float), cudaMemcpyDeviceToHost), "read planes");
        for (long long i = 0; i < n_ff; ++i) {
            gate[(size_t) i] = planes[(size_t) i];
            upp[(size_t) i] = planes[(size_t) (up_off / 4 + i)];
        }
    }

    // ---- THE PREMISE: the fused path left the planes RAW - the gate plane is required to DIFFER from the
    // product (a future change that made it clobber the plane would turn the x2 wiring below into a double
    // silu, and this check is what fails first).
    std::vector<float> prod((size_t) n_ff);
    for (long long i = 0; i < n_ff; ++i) prod[(size_t) i] = (float) (silu_d(gate[(size_t) i]) * upp[(size_t) i]);
    const double raw = rel_l1(gate, prod);
    std::printf("  %-40s %-12s gate plane != silu(gate)*up (%.1f%% apart - the planes are raw)\n",
                "premise: the fused path never touched the planes", raw > 0.05 ? "yes" : "*** NO ***", raw * 100);
    if (!(raw > 0.05)) ++g_fail;

    // ---- the delta: x = the gate plane, x2 = the up plane - the epilogue recomputes silu(gate)*up with its
    // own fast silu (the reference's double silu differs by last bits; 1e-4 covers it with room).
    DenseAb ab;
    ab.rank = 2; ab.in = (int) n_ff; ab.out = (int) n_embd; ab.scale = 1.5f;
    ab.a.assign((size_t) ab.rank * ab.in, 0.0f);
    ab.b.assign((size_t) ab.out * ab.rank, 0.0f);
    for (auto& v : ab.a) v = 0.1f * gauss(rng);
    for (auto& v : ab.b) v = 0.1f * gauss(rng);
    float *d_a = dalloc<float>(ab.a.size()), *d_b = dalloc<float>(ab.b.size());
    up(d_a, ab.a); up(d_b, ab.b);
    k::LoraSlot slot;
    make_slot(slot, d_a, d_b, ab.rank, ab.in, ab.out, ab.scale, k::kLoraSlotValid);
    k::LoraSlot* d_tab = d_table(slot);

    float* d_y = dalloc<float>((size_t) n_embd);
    k::lora_delta_epilogue(d_tab, 0, d_scratch, (float*) d_scratch + (up_off / 4), nullptr, d_y, nullptr);
    const std::vector<float> got = down(d_y, (size_t) n_embd);
    const std::vector<float> want = dense_delta_ref(ab, prod);
    const double r = rel_l1(got, want);
    std::printf("  %-40s %-12s delta == s*B*(A*silu(gate)*up) (rel %.2e)\n", "the epilogue's delta",
                r <= 1e-4 ? "yes" : "*** NO ***", r);
    if (!(r <= 1e-4)) ++g_fail;

    // ---- THE TRAP: the non-fused wiring (x2 = null) on fused data feeds the adapter the raw gate - a
    // plausible number, wrong activation.  Required observable before the verdict above is trusted.
    const double t = rel_l1(want, dense_delta_ref(ab, gate));
    std::printf("  %-40s %-12s x2=null wiring on fused data (%.1f%% apart)\n", "the trap is observable",
                t > 0.05 ? "yes" : "*** NO ***", t * 100);
    if (!(t > 0.05)) ++g_fail;

    // ---- the off state.
    k::LoraSlot off_slot = slot;
    off_slot.flags = 0;
    k::LoraSlot* d_tab_off = d_table(off_slot);
    const std::vector<float> before = down(d_y, (size_t) n_embd);
    k::lora_delta_epilogue(d_tab_off, 0, d_scratch, (float*) d_scratch + (up_off / 4), nullptr, d_y, nullptr);
    const std::vector<float> after = down(d_y, (size_t) n_embd);
    const bool noop = std::memcmp(before.data(), after.data(), before.size() * sizeof(float)) == 0;
    std::printf("  %-40s %-12s invalid slot changes nothing\n", "the toggle's off state",
                noop ? "bit-identical" : "*** FAIL ***");
    if (!noop) ++g_fail;

    cudaFree(d_tab); cudaFree(d_tab_off);
    cudaStreamDestroy(st);
}

// ================================ 3. the routed experts, n_hits = 3 ================================
// The gate-major scratch against the epilogue that reads it.  Three hits, three distinct blob slots, a
// dst permutation and non-identity expert ids, so a wrong row, a wrong slot or a wrong expert each lands
// on a different answer.  Both hook sites' expert-id sources are exercised: the staged e_ids (the
// expert_dispatch host path) and ids[dst[h]] gathered from the device (the session_loop token-graph path,
// with the device count below a max grid).
void section_experts() {
    std::printf("\nrouted experts (n_hits=3, gate-major scratch): per-hit product, per-hit expert, dst rows\n");
    constexpr int E = 4;          // blob slots / adapter expert count
    constexpr int K = 10;         // the layer's routed rows (the hit list's output buffer)
    const int n_hits = 3;         // > 1: a per-hit [gate|up] mispairing cannot hide
    const int cap = 4;            // the dev run's max grid (one block past the count exits)
    std::mt19937 rng(7717);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // ---- the fixture: E random blobs, one activation row, slots/dst/ids all non-identity.
    std::vector<uint8_t> blobs((size_t) E * BLOB);
    for (int i = 0; i < E; ++i) fill_blob(blobs.data() + (size_t) i * BLOB, rng);
    uint8_t* d_blobs = dalloc<uint8_t>(blobs.size());
    up(d_blobs, blobs);
    std::vector<uint8_t> x;
    fill_x(x, rng);
    uint8_t* d_x = dalloc<uint8_t>(x.size());
    up(d_x, x);

    const std::vector<int32_t> slot_i = {2, 0, 3};            // hit h's blob slot
    const std::vector<int32_t> dst_i = {1, 2, 0};             // hit h's routed row
    const std::vector<int32_t> ids_i = {3, 1, 0, 2, 3, 1, 0, 2, 1, 3};   // the router's list (K rows)
    std::vector<int32_t> e_ids(n_hits);
    for (int h = 0; h < n_hits; ++h) e_ids[(size_t) h] = ids_i[(size_t) dst_i[(size_t) h]];   // {1, 0, 3}
    const int32_t count_i = n_hits;
    int32_t *d_slot = dalloc<int32_t>(slot_i.size()), *d_dst = dalloc<int32_t>(dst_i.size()),
            *d_ids = dalloc<int32_t>(ids_i.size()), *d_e_ids = dalloc<int32_t>(e_ids.size()),
            *d_count = dalloc<int32_t>(1);
    up(d_slot, slot_i); up(d_dst, dst_i); up(d_ids, ids_i); up(d_e_ids, e_ids); up(d_count, std::vector<int32_t>{count_i});

    // ---- the adapter's fused tensors: expert-major A rows, rank-major strided B columns (the PEFT layout
    // the kernel's strided read is the only correct one for - the reference re-derives both).
    ExpertAb ab;
    ab.rank = 2; ab.in = FF; ab.out = H; ab.n_expert = E; ab.scale = 1.5f;
    ab.a.assign((size_t) E * ab.rank * ab.in, 0.0f);
    ab.b.assign((size_t) ab.out * ab.rank * ab.n_expert, 0.0f);
    for (auto& v : ab.a) v = 0.1f * gauss(rng);
    for (auto& v : ab.b) v = 0.1f * gauss(rng);
    float *d_a = dalloc<float>(ab.a.size()), *d_b = dalloc<float>(ab.b.size());
    up(d_a, ab.a); up(d_b, ab.b);
    k::LoraSlot slot;
    make_slot(slot, d_a, d_b, ab.rank, ab.in, ab.out, ab.scale, k::kLoraSlotValid | k::kLoraSlotExpert);
    k::LoraSlot* d_tab = d_table(slot);

    // ---- run the real grouped kernel (host count), then the epilogue over its scratch.
    const uint64_t scr_bytes = k::moe_hit_grouped_scratch_bytes(n_hits, H, FF);
    void* d_scratch = dalloc<uint8_t>(scr_bytes);
    float* d_out = dalloc<float>((size_t) K * H);
    k::moe_hit_grouped_s2(d_blobs, d_slot, d_dst, n_hits, (int64_t) BLOB, d_x, d_scratch, d_out, nullptr, nullptr);

    // ---- THE PREMISE, from the scratch itself against an independent double reference: every hit's gate
    // row is silu(gate)*up (the in-place swiglu's output, gate-major at h*ff) and every hit's up row is the
    // raw up (at n_hits*ff + h*ff - the region the swiglu leaves alone).
    const std::vector<float> scr = down((const float*) d_scratch, scr_bytes / 4);
    std::vector<std::vector<float>> prod_ref((size_t) n_hits, std::vector<float>((size_t) FF));
    std::vector<std::vector<float>> up_ref((size_t) n_hits, std::vector<float>((size_t) FF));
    double worst_g = 0, worst_u = 0;
    for (int h = 0; h < n_hits; ++h) {
        const uint8_t* b = blobs.data() + (size_t) slot_i[(size_t) h] * BLOB;
        for (int r = 0; r < FF; ++r) {
            double mg = 0, mu = 0;
            // gate row r is blob row 2r, up row r is blob row 2r+1 (the codes interleave by row).
            const double g = row_ref(b + (size_t) (2 * r) * ROW_GU, b + O_GU_SCALES + (size_t) (2 * r) * SC_GU * 2,
                                     x.data(), NCH_GU, &mg);
            const double u = row_ref(b + (size_t) (2 * r + 1) * ROW_GU,
                                     b + O_GU_SCALES + (size_t) (2 * r + 1) * SC_GU * 2, x.data(), NCH_GU, &mu);
            prod_ref[(size_t) h][(size_t) r] = (float) (silu_d(g) * u);
            up_ref[(size_t) h][(size_t) r] = (float) u;
            const float got_g = scr[(size_t) h * FF + r];                       // gate-major: hit h at h*ff
            const float got_u = scr[(size_t) n_hits * FF + (size_t) h * FF + r];   // the ups follow the gates
            if (mg > 0) worst_g = std::fmax(worst_g, std::fabs((double) got_g - silu_d(g) * u) / mg);
            if (mu > 0) worst_u = std::fmax(worst_u, std::fabs((double) got_u - u) / mu);
        }
    }
    std::printf("  %-40s %-12s gate rows == silu(gate)*up (worst %.2e of sum|term|), up rows raw (worst %.2e)\n",
                "premise: the scratch is gate-major, product in place",
                worst_g <= 1e-4 && worst_u <= 1e-4 ? "yes" : "*** NO ***", worst_g, worst_u);
    if (!(worst_g <= 1e-4 && worst_u <= 1e-4)) ++g_fail;

    // ---- the per-hit reference deltas, from the INDEPENDENT products (the premise above is what ties them
    // to the scratch the epilogue reads).
    std::vector<std::vector<float>> want((size_t) n_hits);
    for (int h = 0; h < n_hits; ++h) want[(size_t) h] = expert_hit_delta_ref(ab, e_ids[(size_t) h], prod_ref[(size_t) h]);

    // ---- run A: the expert_dispatch wiring - staged e_ids, host count, into a ZEROED buffer so the delta
    // is read directly (no subtraction off the expert outputs).
    float* d_outA = dalloc<float>((size_t) K * H);
    k::lora_delta_experts_epilogue(d_tab, 0, d_e_ids, nullptr, d_dst, n_hits, n_hits, nullptr,
                                   (const float*) d_scratch, nullptr, FF, d_outA, H, E, nullptr);
    const std::vector<float> gotA = down(d_outA, (size_t) K * H);
    // Aggregate (rel-L1 per hit row), not per-element: the two summation orders differ by last bits, and a
    // per-element relative bound would fire on any element whose delta happens to cancel near zero.
    double worstA = 0;
    for (int h = 0; h < n_hits; ++h) {
        const size_t row = (size_t) dst_i[(size_t) h] * H;
        worstA = std::fmax(worstA, rel_l1(std::vector<float>(gotA.begin() + row, gotA.begin() + row + H),
                                          want[(size_t) h]));
    }
    std::printf("  %-40s %-12s staged e_ids, host count: worst rel-L1 %.2e per hit row\n", "the delta, per hit",
                worstA <= 1e-4 ? "yes" : "*** NO ***", worstA);
    if (!(worstA <= 1e-4)) ++g_fail;

    // ---- run B: the session_loop wiring - ids[dst[h]] gathered on the device, the dev kernel's max grid
    // with the device count below it, into another zeroed buffer.  Same hits, same experts, same product
    // rows: REQUIRED bitwise-identical to run A (the per-hit kernels are bitwise identical, which
    // s2_expert_grouped_parity pins - so any difference here is a wiring difference).
    const uint64_t scr2_bytes = k::moe_hit_grouped_scratch_bytes(cap, H, FF);
    void* d_scratch2 = dalloc<uint8_t>(scr2_bytes);
    float* d_out2 = dalloc<float>((size_t) K * H);
    k::moe_hit_grouped_s2_dev(d_blobs, d_slot, d_dst, d_count, cap, (int64_t) BLOB, d_x, d_scratch2, d_out2,
                              nullptr, nullptr);
    float* d_outB = dalloc<float>((size_t) K * H);
    k::lora_delta_experts_epilogue(d_tab, 0, nullptr, d_ids, d_dst, cap, cap, d_count,
                                   (const float*) d_scratch2, nullptr, FF, d_outB, H, E, nullptr);
    const std::vector<float> gotB = down(d_outB, (size_t) K * H);
    size_t diff = 0;
    for (int h = 0; h < n_hits; ++h) {
        const size_t row = (size_t) dst_i[(size_t) h] * H;
        for (int o = 0; o < H; ++o) diff += std::memcmp(&gotA[row + o], &gotB[row + o], 4) != 0;
    }
    std::printf("  %-40s %-12s ids gather + device count vs run A (%zu of %d floats differ)\n",
                "the second hook site's wiring", diff == 0 ? "bitwise identical" : "*** DIFFERS ***", diff,
                n_hits * H);
    if (diff != 0) ++g_fail;

    // ---- the composition: the delta lands ON TOP of the expert outputs, on the dst rows only.  The
    // grouped kernel's out rows are the base; the epilogue adds into them; rows no hit routes to are
    // REQUIRED bit-identical (a mispairing that wrote another row fails here, not just in the numbers).
    const std::vector<float> before = down(d_out, (size_t) K * H);
    k::lora_delta_experts_epilogue(d_tab, 0, d_e_ids, nullptr, d_dst, n_hits, n_hits, nullptr,
                                   (const float*) d_scratch, nullptr, FF, d_out, H, E, nullptr);
    const std::vector<float> after = down(d_out, (size_t) K * H);
    long badC = 0;
    for (int h = 0; h < n_hits; ++h) {
        const size_t row = (size_t) dst_i[(size_t) h] * H;
        for (int o = 0; o < H; ++o) {
            const double meas = (double) after[row + o] - (double) before[row + o];
            // The subtraction recovers the delta only to the addition's rounding (~2 eps of the output),
            // so the bound carries the delta's own order noise (1e-3) PLUS the base rows' magnitude;
            // this check pins the COMPOSITION, the zeroed-buffer runs above pin the arithmetic.
            const double tol = 1e-3 * std::fabs((double) want[(size_t) h][(size_t) o]) +
                               1e-5 * (1.0 + std::fabs((double) before[row + o]));
            if (!(std::fabs(meas - want[(size_t) h][(size_t) o]) <= tol)) ++badC;
        }
    }
    bool rows_ok = true;
    for (int r = 0; r < K; ++r) {
        bool hit = false;
        for (int h = 0; h < n_hits; ++h) hit = hit || dst_i[(size_t) h] == r;
        if (hit) continue;
        for (int o = 0; o < H; ++o)
            rows_ok = rows_ok && std::memcmp(&after[(size_t) r * H + o], &before[(size_t) r * H + o], 4) == 0;
    }
    std::printf("  %-40s %-12s delta on the expert outputs (%ld of %d outside tol), non-dst rows %s\n",
                "the hit list's own rows", rows_ok && badC == 0 ? "yes" : "*** NO ***", badC, n_hits * H,
                rows_ok ? "untouched" : "*** TOUCHED ***");
    if (!(rows_ok && badC == 0)) ++g_fail;

    // ---- THE TRAPS, from the scratch's own contents, asserted observable before the verdicts above are
    // trusted.  Trap 1 is the pre-fix wiring: the per-hit [gate|up] stride (hit h reads 2h*ff and 2h*ff+ff)
    // over a gate-major buffer - for n_hits=3 that pairs hit 0's product with hit 1's, hit 1's product with
    // hit 2's up rows, and so on, AND re-silus what it reads.  Trap 2 is the re-silu alone, on the correct
    // rows (the bug even n_hits=1 had).
    std::vector<float> trapA((size_t) n_hits * FF, 0.0f), trapB((size_t) n_hits * FF, 0.0f);
    for (int h = 0; h < n_hits; ++h) {
        for (int i = 0; i < FF; ++i) {
            trapA[(size_t) h * FF + i] =
                (float) (silu_d(scr[(size_t) (2 * h) * FF + i]) * scr[(size_t) ((2 * h + 1) * FF + i)]);
            trapB[(size_t) h * FF + i] =
                (float) (silu_d(scr[(size_t) h * FF + i]) * scr[(size_t) (n_hits * FF + (size_t) h * FF + i)]);
        }
    }
    double tA = 0, tB = 0;
    for (int h = 0; h < n_hits; ++h) {
        const std::vector<float> dA = expert_hit_delta_ref(ab, e_ids[(size_t) h],
                                                           std::vector<float>(trapA.begin() + h * FF, trapA.begin() + (h + 1) * FF));
        const std::vector<float> dB = expert_hit_delta_ref(ab, e_ids[(size_t) h],
                                                           std::vector<float>(trapB.begin() + h * FF, trapB.begin() + (h + 1) * FF));
        tA += rel_l1(want[(size_t) h], dA);
        tB += rel_l1(want[(size_t) h], dB);
    }
    tA /= n_hits; tB /= n_hits;
    std::printf("  %-40s %-12s old [gate|up] stride %.1f%% apart, re-silu %.1f%% apart\n",
                "the traps are observable", tA > 0.5 && tB > 0.5 ? "yes" : "*** NO ***", tA * 100, tB * 100);
    if (!(tA > 0.5 && tB > 0.5)) ++g_fail;

    // ---- the off state.
    k::LoraSlot off_slot = slot;
    off_slot.flags = 0;
    k::LoraSlot* d_tab_off = d_table(off_slot);
    float* d_outC = dalloc<float>((size_t) K * H);
    k::lora_delta_experts_epilogue(d_tab_off, 0, d_e_ids, nullptr, d_dst, n_hits, n_hits, nullptr,
                                   (const float*) d_scratch, nullptr, FF, d_outC, H, E, nullptr);
    const std::vector<float> gotC = down(d_outC, (size_t) K * H);
    bool zero = true;
    for (size_t i = 0; i < gotC.size(); ++i) zero = zero && gotC[i] == 0.0f;
    std::printf("  %-40s %-12s invalid slot changes nothing\n", "the toggle's off state",
                zero ? "bit-identical" : "*** FAIL ***");
    if (!zero) ++g_fail;

    cudaFree(d_tab); cudaFree(d_tab_off);
}

// ================================ 4. attention (linear_attn.out_proj / self_attn.o_proj) ================================
// The dense fp32 site: the epilogue reads the FP32, PRE-QUANTIZATION activation directly (b.y - the float
// the base's q8_0 image was derived from), x2 = null (no gate/up pair on this site), and the delta lands ON
// TOP of the base matmul's output.  The base consumes a LOSSY q8_0 image of the same float, so the trap
// here is not the wrong plane but the wrong PRECISION: the rival reads the dequantized q8_0 image instead
// of the fp32.  That rival differs only at q8_0's noise floor (a few percent, not a factor) - the shared
// expert's rival floor is higher because its activation passes through a silu that amplifies operand
// errors; this site's activation is consumed directly.
void section_attention() {
    std::printf("\nattention (linear_attn.out_proj / self_attn.o_proj): fp32 pre-quant activation, x2=null, delta on top of the base\n");
    const long long n_in = 256, n_out = 256;   // the activation width, standing in for ssm_value_dim / n_embd
    std::mt19937 rng(5150);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    // ---- the fixture: the fp32 activation, biased positive (y >= 2).  The x2 trap below contrasts y with
    // silu(y)*y; their difference silu(y)*y - y changes sign at y ~ 1.28, and a MIXED-SIGN difference cancels
    // in the rank-2 projection, so the trap's separation becomes draw-dependent (measured 0.06-0.65 across
    // seeds at a 0.5 bias - it would fail the 0.5 floor on some toolchains).  Biasing above the sign-change
    // keeps the difference single-signed, so the separation is structural (0.60+ at every seed tested here)
    // and the 0.5 floor below holds regardless of which standard library's normal_distribution runs it.
    std::vector<float> y((size_t) n_in);
    for (auto& v : y) v = std::fabs(gauss(rng)) + 2.0f;
    float* d_y = dalloc<float>((size_t) n_in);
    up(d_y, y);

    // ---- THE PREMISE / the quantization that defines the site: the engine's own quantizer produces the
    // q8_0 image the BASE matmul consumes, from this very buffer.  The premise is that the fp32 activation
    // is the unrounded source of that image: an independent double dequantization of the image's own bytes
    // must sit at q8_0's noise floor from the fp32 - q8_0 is LOSSY, so the bound is 5e-2, not 1e-4.  This
    // is what makes the quantized-image trap below meaningful.
    std::vector<uint8_t> hx0((size_t) (n_in / 32) * 34, 0);
    uint8_t* d_yq0 = dalloc<uint8_t>(hx0.size());
    k::quantize_q8_0(d_y, d_yq0, n_in, nullptr);
    ck(cudaMemcpy(hx0.data(), d_yq0, hx0.size(), cudaMemcpyDeviceToHost), "read q8_0 image");
    std::vector<float> dequant((size_t) n_in);
    for (long long i = 0; i < n_in; ++i) dequant[(size_t) i] = (float) q8_0_host(hx0, i);
    const double r_q = rel_l1(dequant, y);
    std::printf("  %-40s %-12s the fp32 activation is the unrounded source of the q8_0 image the base reads (%.1f%% apart)\n",
                "premise: the quantization that defines the site", r_q <= 5e-2 ? "yes" : "*** NO ***", r_q * 100);
    if (!(r_q <= 5e-2)) ++g_fail;

    // ---- the adapter: dense rank 2.  The call below is `layer_ops.cpp` step 8's, verbatim in shape:
    // x = the fp32 b.y, x2 = null, landing on top of the base output.
    DenseAb ab;
    ab.rank = 2; ab.in = (int) n_in; ab.out = (int) n_out; ab.scale = 1.5f;
    ab.a.assign((size_t) ab.rank * ab.in, 0.0f);
    ab.b.assign((size_t) ab.out * ab.rank, 0.0f);
    for (auto& v : ab.a) v = 0.1f * gauss(rng);
    for (auto& v : ab.b) v = 0.1f * gauss(rng);
    float *d_a = dalloc<float>(ab.a.size()), *d_b = dalloc<float>(ab.b.size());
    up(d_a, ab.a); up(d_b, ab.b);
    k::LoraSlot slot;
    make_slot(slot, d_a, d_b, ab.rank, ab.in, ab.out, ab.scale, k::kLoraSlotValid);
    k::LoraSlot* d_tab = d_table(slot);

    const std::vector<float> want = dense_delta_ref(ab, y);        // the contract's operand: the fp32 activation
    const std::vector<float> want_q = dense_delta_ref(ab, dequant);   // the rival's operand: the dequantized image

    // ---- run A: a zeroed buffer, so the read-back IS the delta.
    float* d_out = dalloc<float>((size_t) n_out);
    k::lora_delta_epilogue(d_tab, 0, d_y, nullptr, nullptr, d_out, nullptr);   // x = fp32 b.y, x2 = null, lands on out
    const std::vector<float> got = down(d_out, (size_t) n_out);
    const double r = rel_l1(got, want);
    std::printf("  %-40s %-12s delta == s*B*(A*y) on the fp32 activation (rel %.2e)\n", "the epilogue's delta",
                r <= 1e-4 ? "yes" : "*** NO ***", r);
    if (!(r <= 1e-4)) ++g_fail;

    // ---- THE TRAPS, asserted observable BEFORE the verdict above is trusted.  Trap 1 is the wrong
    // precision: the epilogue reading the QUANTIZED image instead of the fp32 activation.  Because q8_0 is
    // lossy this differs at the quantization-noise level - a few percent, NOT a factor - so the observable
    // floor here is 1e-3, not the shared expert's 0.5: that site's activation passes through a silu that
    // amplifies operand errors, this site's is consumed directly, so its noise floor is lower.  Trap 2 is
    // the wrong x2: passing the SAME fp32 buffer as x2 on this null-x2 site makes the kernel treat x as a
    // gate and recompute a product (silu(y)*y instead of y).  Compared directly against the x2=null run's
    // own output - no second reference needed, so it cannot pass against either interpretation.
    float* d_out2 = dalloc<float>((size_t) n_out);
    k::lora_delta_epilogue(d_tab, 0, d_y, d_y, nullptr, d_out2, nullptr);   // x2 = the same buffer: observably wrong here
    const std::vector<float> got2 = down(d_out2, (size_t) n_out);
    const double t1 = rel_l1(want, want_q);
    const double t2 = rel_l1(got2, got);
    std::printf("  %-40s %-12s fp32-vs-quantized-image rival differs by %.1f%% (q8_0 noise floor), x2=d_y rival %.1f%% apart\n",
                "the traps are observable", t1 >= 1e-3 && t2 >= 0.5 ? "yes" : "*** NO ***", t1 * 100, t2 * 100);
    if (!(t1 >= 1e-3 && t2 >= 0.5)) ++g_fail;

    // ---- the composition: the delta lands ON TOP of the base matmul's output, like section_experts' -
    // a known nonzero base goes in first, the epilogue adds into it, and every element's (after - before)
    // must recover the reference delta within the addition's own rounding.
    std::vector<float> base((size_t) n_out);
    for (auto& v : base) v = 0.3f * gauss(rng);
    up(d_out, base);
    k::lora_delta_epilogue(d_tab, 0, d_y, nullptr, nullptr, d_out, nullptr);
    const std::vector<float> before = down(d_out, (size_t) n_out);
    long badC = 0;
    for (long long o = 0; o < n_out; ++o) {
        const double meas = (double) before[(size_t) o] - (double) base[(size_t) o];
        // The subtraction recovers the delta only to the addition's rounding, so the bound carries the
        // delta's order noise (1e-3) PLUS the base's magnitude; this check pins the COMPOSITION, run A
        // above pins the arithmetic.
        const double tol = 1e-3 * std::fabs((double) want[(size_t) o]) +
                           1e-5 * (1.0 + std::fabs((double) base[(size_t) o]));
        if (!(std::fabs(meas - want[(size_t) o]) <= tol)) ++badC;
    }
    std::printf("  %-40s %-12s delta on top of the base output (%ld of %lld outside tol)\n",
                "the delta lands on `out`", badC == 0 ? "yes" : "*** NO ***", badC, n_out);
    if (!(badC == 0)) ++g_fail;

    // ---- the off state: an invalid slot leaves a fresh buffer bit-identically zero.
    k::LoraSlot off_slot = slot;
    off_slot.flags = 0;
    k::LoraSlot* d_tab_off = d_table(off_slot);
    float* d_off = dalloc<float>((size_t) n_out);
    k::lora_delta_epilogue(d_tab_off, 0, d_y, nullptr, nullptr, d_off, nullptr);
    const std::vector<float> zero_ref((size_t) n_out, 0.0f);
    const std::vector<float> got_off = down(d_off, (size_t) n_out);
    const bool noop = std::memcmp(got_off.data(), zero_ref.data(), zero_ref.size() * sizeof(float)) == 0;
    std::printf("  %-40s %-12s invalid slot changes nothing\n", "the toggle's off state",
                noop ? "bit-identical" : "*** FAIL ***");
    if (!noop) ++g_fail;

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_y); cudaFree(d_yq0);
    cudaFree(d_out); cudaFree(d_out2); cudaFree(d_off);
    cudaFree(d_tab); cudaFree(d_tab_off);
}

// ================================ 6. ROWS + GATE (the verify path's batched form) ================================
// See the header's section 6.  The rows kernel is the single-token kernel with the window's strides, so the
// composition check is exact (bit-identical), not tolerance-bound; the rivals are the mis-wirings the new
// API invites (wrong strides, T=1 over a multi-row buffer, a dropped gate) and must be observably different.
void section_rows() {
    std::printf("\nrows + gate (the verify path's batched form): one block per window row, per-row gate scale\n");
    const long long T = 3, n_in = 64, n_out = 32;
    const int rank = 2;
    std::mt19937 rng(777);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    DenseAb ab;
    ab.rank = rank;
    ab.in = n_in;
    ab.out = n_out;
    ab.scale = 1.5f;
    ab.a.assign((size_t) rank * (size_t) n_in, 0.0f);
    ab.b.assign((size_t) n_out * (size_t) rank, 0.0f);
    for (auto& v : ab.a) v = 0.1f * gauss(rng);
    for (auto& v : ab.b) v = 0.1f * gauss(rng);

    std::vector<float> x((size_t) T * (size_t) n_in);
    for (auto& v : x) v = gauss(rng);
    // Gate inputs far from 1: sigma(-2)=0.119, sigma(0.5)=0.622, sigma(-0.3)=0.426 - none near 1, so a
    // dropped or doubled gate is a factor apart, not a percent.
    const std::vector<float> g = {-2.0f, 0.5f, -0.3f};

    float* d_a = dalloc<float>(ab.a.size());
    float* d_b = dalloc<float>(ab.b.size());
    up(d_a, ab.a);
    up(d_b, ab.b);
    k::LoraSlot slot;
    make_slot(slot, d_a, d_b, rank, (int) n_in, (int) n_out, ab.scale, k::kLoraSlotValid);
    k::LoraSlot* d_tab = d_table(slot);
    float* d_x = dalloc<float>(x.size());
    up(d_x, x);
    float* d_g = dalloc<float>(g.size());
    up(d_g, g);

    // ---- the delta against the independent reference, and the composition: row t of the T-row launch is
    // BIT-IDENTICAL to the single-token form on the same row (the single form IS the rows kernel's T=1).
    float* d_y_rows = dalloc<float>((size_t) T * (size_t) n_out);
    k::lora_delta_epilogue_rows(d_tab, 0, d_x, n_in, nullptr, 0, d_y_rows, n_out, T, nullptr, nullptr);
    const std::vector<float> y_rows = down(d_y_rows, (size_t) T * (size_t) n_out);
    bool composed = true;
    double worst_ref = 0.0;
    for (long long t = 0; t < T; ++t) {
        float* d_one = dalloc<float>((size_t) n_out);
        k::lora_delta_epilogue(d_tab, 0, d_x + t * (size_t) n_in, nullptr, nullptr, d_one, nullptr);
        const std::vector<float> y_one = down(d_one, (size_t) n_out);
        const std::vector<float> row((size_t) n_out);
        if (!(rel_l1(std::vector<float>(y_rows.begin() + t * (size_t) n_out, y_rows.end()), y_one) == 0.0))
            composed = false;
        const std::vector<float> want = dense_delta_ref(ab, std::vector<float>(x.begin() + t * (size_t) n_in,
                                                                            x.begin() + (t + 1) * (size_t) n_in));
        worst_ref = std::max(worst_ref, rel_l1(std::vector<float>(y_rows.begin() + t * (size_t) n_out,
                                                                   y_rows.begin() + (t + 1) * (size_t) n_out),
                                               want));
        cudaFree(d_one);
    }
    std::printf("  %-40s %-12s row t == the single-token form on row t (bit-identical)\n",
                "the batch composes", composed ? "bit-identical" : "*** NO ***");
    if (!composed) ++g_fail;
    std::printf("  %-40s %-12s delta == B@(A@x) per row, independent double reference (%.1e worst)\n",
                "the rows kernel's arithmetic", worst_ref <= 1e-4 ? "yes" : "*** NO ***", worst_ref);
    if (!(worst_ref <= 1e-4)) ++g_fail;

    // ---- the gate: gscale is [T], one input per row, scaled by the same fast sigmoid the gate kernel uses.
    // The reference is the ungated delta times sigma(g) in double; the kernel's __expf differs by last bits.
    float* d_y_g = dalloc<float>((size_t) T * (size_t) n_out);
    k::lora_delta_epilogue_rows(d_tab, 0, d_x, n_in, nullptr, 0, d_y_g, n_out, T, d_g, nullptr);
    const std::vector<float> y_g = down(d_y_g, (size_t) T * (size_t) n_out);
    double worst_gate = 0.0;
    for (long long t = 0; t < T; ++t) {
        const std::vector<float> want = dense_delta_ref(ab, std::vector<float>(x.begin() + t * (size_t) n_in,
                                                                            x.begin() + (t + 1) * (size_t) n_in));
        const double sg = 1.0 / (1.0 + std::exp(-(double) g[(size_t) t]));
        std::vector<float> want_g((size_t) n_out);
        for (long long o = 0; o < n_out; ++o) want_g[(size_t) o] = (float) (want[(size_t) o] * sg);
        worst_gate = std::max(worst_gate, rel_l1(std::vector<float>(y_g.begin() + t * (size_t) n_out,
                                                                     y_g.begin() + (t + 1) * (size_t) n_out),
                                                 want_g));
        // the single-token form with the same one-float gate is bit-identical to this row - the session and
        // the verify path's gate wiring cannot drift apart
        float* d_one_g = dalloc<float>((size_t) n_out);
        k::lora_delta_epilogue(d_tab, 0, d_x + t * (size_t) n_in, nullptr, &g[(size_t) t], d_one_g, nullptr);
        const std::vector<float> y_one_g = down(d_one_g, (size_t) n_out);
        if (!(rel_l1(std::vector<float>(y_g.begin() + t * (size_t) n_out, y_g.begin() + (t + 1) * (size_t) n_out),
                     y_one_g) == 0.0))
            composed = false;
        cudaFree(d_one_g);
    }
    std::printf("  %-40s %-12s each row scaled by sigma(g_t), independent reference (%.1e worst)\n",
                "the gate scales the delta", worst_gate <= 1e-4 ? "yes" : "*** NO ***", worst_gate);
    if (!(worst_gate <= 1e-4)) ++g_fail;
    std::printf("  %-40s %-12s single-token form + one-float gate == the row form + [T] gate (bit-identical)\n",
                "the gate composes", composed ? "bit-identical" : "*** NO ***");
    if (!composed) ++g_fail;

    // ---- the rivals: every mis-wiring of the new API must be observably different.
    // (a) wrong x stride (the window's OUTPUT width instead of its input width): rows 1..T-1 read the wrong
    // activation.
    float* d_y_rx = dalloc<float>((size_t) T * (size_t) n_out);
    k::lora_delta_epilogue_rows(d_tab, 0, d_x, n_out, nullptr, 0, d_y_rx, n_out, T, nullptr, nullptr);
    const double rival_x = rel_l1(y_rows, down(d_y_rx, (size_t) T * (size_t) n_out));
    std::printf("  %-40s %-12s wrong x stride differs by a factor (%.2f apart)\n", "rival: xs = output width",
                rival_x >= 0.25 ? "observable" : "*** NO ***", rival_x);
    if (!(rival_x >= 0.25)) ++g_fail;

    // (b) wrong y stride (all rows into row 0): rows 1..T-1 untouched - a structural 1.0 over that slice.
    float* d_y_ry = dalloc<float>((size_t) T * (size_t) n_out);
    k::lora_delta_epilogue_rows(d_tab, 0, d_x, n_in, nullptr, 0, d_y_ry, 0, T, nullptr, nullptr);
    const std::vector<float> y_ry = down(d_y_ry, (size_t) T * (size_t) n_out);
    const double rival_ys = rel_l1(std::vector<float>(y_ry.begin() + (size_t) n_out, y_ry.end()),
                                   std::vector<float>(y_rows.begin() + (size_t) n_out, y_rows.end()));
    std::printf("  %-40s %-12s rows 1..T-1 untouched - structural over that slice (%.2f apart)\n",
                "rival: ys = 0", rival_ys >= 0.9 ? "observable" : "*** NO ***", rival_ys);
    if (!(rival_ys >= 0.9)) ++g_fail;

    // (c) the old per-token wiring's mistake on a window: T=1 over the whole buffer - only row 0 carries a
    // delta, rows 1..T-1 stay at the base (here, zero).
    float* d_y_r1 = dalloc<float>((size_t) T * (size_t) n_out);
    k::lora_delta_epilogue_rows(d_tab, 0, d_x, n_in, nullptr, 0, d_y_r1, n_out, 1, nullptr, nullptr);
    const std::vector<float> y_r1 = down(d_y_r1, (size_t) T * (size_t) n_out);
    const double rival_t = rel_l1(std::vector<float>(y_r1.begin() + (size_t) n_out, y_r1.end()),
                                  std::vector<float>(y_rows.begin() + (size_t) n_out, y_rows.end()));
    std::printf("  %-40s %-12s T=1 over the window leaves rows 1..T-1 at the base (%.2f apart)\n",
                "rival: T=1 over a T-row window", rival_t >= 0.9 ? "observable" : "*** NO ***", rival_t);
    if (!(rival_t >= 0.9)) ++g_fail;

    // (d) the dropped gate - the session shared-expert bug this fixes: the raw delta is off by sigma(g), a
    // factor (>= 0.38 per row at these gate inputs).
    const double rival_g = rel_l1(y_g, y_rows);
    std::printf("  %-40s %-12s the ungated delta is off by sigma(g), a factor (%.2f apart)\n",
                "rival: gscale = null (the session bug)", rival_g >= 0.3 ? "observable" : "*** NO ***", rival_g);
    if (!(rival_g >= 0.3)) ++g_fail;

    // ---- the off state: an invalid slot leaves a fresh buffer bit-identically zero, gated or not.
    k::LoraSlot off_slot = slot;
    off_slot.flags = 0;
    k::LoraSlot* d_tab_off = d_table(off_slot);
    float* d_off = dalloc<float>((size_t) T * (size_t) n_out);
    k::lora_delta_epilogue_rows(d_tab_off, 0, d_x, n_in, nullptr, 0, d_off, n_out, T, d_g, nullptr);
    const std::vector<float> zero_ref((size_t) T * (size_t) n_out, 0.0f);
    const std::vector<float> got_off = down(d_off, (size_t) T * (size_t) n_out);
    const bool noop = std::memcmp(got_off.data(), zero_ref.data(), zero_ref.size() * sizeof(float)) == 0;
    std::printf("  %-40s %-12s invalid slot changes nothing\n", "the toggle's off state",
                noop ? "bit-identical" : "*** FAIL ***");
    if (!noop) ++g_fail;

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_x); cudaFree(d_g);
    cudaFree(d_y_rows); cudaFree(d_y_g); cudaFree(d_y_rx); cudaFree(d_y_ry); cudaFree(d_y_r1); cudaFree(d_off);
    cudaFree(d_tab); cudaFree(d_tab_off);
}

// ================================ 7. EXPERTS, TWO-PLANE (the verify path's intact planes) ================================
// See the header's section 7.  The verify path's grouped/glue/vram experts leave the FP32 gate/up planes
// intact (their in-place swiglu runs only to the q8_1 image), so the epilogue recomputes silu(gate)*up from
// the two planes; the session path's grouped kernel leaves the product in the gate region and the epilogue
// reads it directly.  Both forms must agree, and both rivals (raw gate; swapped planes) must be observably
// different.  The planes are biased positive so every rival's separation is structural, not draw-dependent.
void section_experts_x2() {
    std::printf("\nexperts two-plane (the verify path's grouped/glue/vram): silu(gate)*up recomputed from the intact planes\n");
    const long long n_hits = 4, n_expert = 3, H = 32, n_out_rows = 8;
    const int rank = 2;
    std::mt19937 rng(913);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    ExpertAb ab;
    ab.rank = rank;
    ab.in = (int) H;   // the hit's activation width stands in for ff
    ab.out = (int) H;
    ab.n_expert = (int) n_expert;
    ab.scale = 1.5f;
    ab.a.assign((size_t) n_expert * rank * (size_t) H, 0.0f);
    ab.b.assign((size_t) H * (size_t) rank * (size_t) n_expert, 0.0f);
    for (auto& v : ab.a) v = 0.1f * gauss(rng);
    for (auto& v : ab.b) v = 0.1f * gauss(rng);

    // gate/up planes, biased positive: silu(gate)*up is then positive-dominant and every rival below is a
    // factor apart regardless of the draw
    std::vector<float> gate_plane((size_t) n_hits * (size_t) H), up_plane((size_t) n_hits * (size_t) H);
    for (auto& v : gate_plane) v = std::fabs(gauss(rng)) + 0.5f;
    for (auto& v : up_plane) v = std::fabs(gauss(rng)) + 0.5f;
    std::vector<float> prod((size_t) n_hits * (size_t) H);   // the host-computed product (the one-plane input)
    for (long long h = 0; h < n_hits; ++h)
        for (long long i = 0; i < H; ++i)
            prod[(size_t) h * (size_t) H + (size_t) i] =
                (float) (silu_d((double) gate_plane[(size_t) h * (size_t) H + (size_t) i]) *
                         (double) up_plane[(size_t) h * (size_t) H + (size_t) i]);
    const std::vector<int32_t> e_ids = {0, 1, 2, 1};
    const std::vector<int32_t> dst = {5, 2, 7, 0};
    std::vector<int32_t> ids((size_t) n_out_rows, 0);
    for (long long h = 0; h < n_hits; ++h) ids[(size_t) dst[(size_t) h]] = e_ids[(size_t) h];

    float* d_a = dalloc<float>(ab.a.size());
    float* d_b = dalloc<float>(ab.b.size());
    up(d_a, ab.a);
    up(d_b, ab.b);
    k::LoraSlot slot;
    make_slot(slot, d_a, d_b, rank, (int) H, (int) H, ab.scale, k::kLoraSlotValid | k::kLoraSlotExpert);
    k::LoraSlot* d_tab = d_table(slot);
    float* d_gate = dalloc<float>(gate_plane.size());
    up(d_gate, gate_plane);
    float* d_up = dalloc<float>(up_plane.size());
    up(d_up, up_plane);
    float* d_prod = dalloc<float>(prod.size());
    up(d_prod, prod);
    int32_t *d_e = nullptr, *d_ids = nullptr, *d_dst = nullptr;
    ck(cudaMalloc(&d_e, e_ids.size() * sizeof(int32_t)), "malloc e_ids");
    ck(cudaMemcpy(d_e, e_ids.data(), e_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d e_ids");
    ck(cudaMalloc(&d_ids, ids.size() * sizeof(int32_t)), "malloc ids");
    ck(cudaMemcpy(d_ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d ids");
    ck(cudaMalloc(&d_dst, dst.size() * sizeof(int32_t)), "malloc dst");
    ck(cudaMemcpy(d_dst, dst.data(), dst.size() * sizeof(int32_t), cudaMemcpyHostToDevice), "h2d dst");

    // ---- the premise and the delta: hit h's delta == expert_hit_delta_ref against the INDEPENDENT double
    // product silu_d(gate)*up, landing on dst[h]'s row over a known nonzero base; non-dst rows untouched.
    std::vector<float> base((size_t) n_out_rows * (size_t) H);
    for (auto& v : base) v = 0.3f * gauss(rng);
    float* d_out = dalloc<float>(base.size());
    up(d_out, base);
    k::lora_delta_experts_epilogue(d_tab, 0, d_e, nullptr, d_dst, n_hits, n_hits, nullptr, d_gate, d_up, H,
                                   d_out, H, n_expert, nullptr);
    const std::vector<float> after = down(d_out, base.size());
    long bad = 0, bad_untouched = 0;
    for (long long h = 0; h < n_hits; ++h) {
        std::vector<float> h_prod(prod.begin() + (size_t) h * (size_t) H, prod.begin() + (size_t) (h + 1) * (size_t) H);
        const std::vector<float> want = expert_hit_delta_ref(ab, e_ids[(size_t) h], h_prod);
        for (long long o = 0; o < H; ++o) {
            const double meas = (double) after[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o] -
                                (double) base[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o];
            const double tol = 1e-3 * std::fabs((double) want[(size_t) o]) +
                               1e-5 * (1.0 + std::fabs((double) base[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o]));
            if (!(std::fabs(meas - want[(size_t) o]) <= tol)) ++bad;
        }
    }
    for (long long r = 0; r < n_out_rows; ++r) {
        bool is_dst = false;
        for (long long h = 0; h < n_hits; ++h)
            if (dst[(size_t) h] == r) is_dst = true;
        if (is_dst) continue;
        for (long long o = 0; o < H; ++o)
            if (after[(size_t) r * (size_t) H + (size_t) o] != base[(size_t) r * (size_t) H + (size_t) o])
                ++bad_untouched;
    }
    std::printf("  %-40s %-12s delta == silu_d(gate)*up against the double reference (%ld of %lld outside tol)\n",
                "the two-plane delta", bad == 0 ? "yes" : "*** NO ***", bad, n_hits * H);
    if (!(bad == 0)) ++g_fail;
    std::printf("  %-40s %-12s non-dst rows bit-identically untouched\n", "the delta lands on dst rows only",
                bad_untouched == 0 ? "yes" : "*** NO ***");
    if (!(bad_untouched == 0)) ++g_fail;

    // ---- the gathered form (ids[dst[h]], the session_loop token-graph path) is bitwise the staged form.
    float* d_out2 = dalloc<float>(base.size());
    up(d_out2, base);
    k::lora_delta_experts_epilogue(d_tab, 0, nullptr, d_ids, d_dst, n_hits, n_hits, nullptr, d_gate, d_up, H,
                                   d_out2, H, n_expert, nullptr);
    const std::vector<float> after2 = down(d_out2, base.size());
    const bool gathered = std::memcmp(after.data(), after2.data(), after.size() * sizeof(float)) == 0;
    std::printf("  %-40s %-12s staged e_ids == ids[dst[h]] gathered (bit-identical)\n", "both expert-id sources",
                gathered ? "bit-identical" : "*** NO ***");
    if (!gathered) ++g_fail;

    // ---- the two forms AGREE: the two-plane result matches the one-plane form fed the host-computed
    // product (the session path's in-place-swiglu contract) within the fast silu's noise.
    float* d_out3 = dalloc<float>(base.size());
    up(d_out3, base);
    k::lora_delta_experts_epilogue(d_tab, 0, d_e, nullptr, d_dst, n_hits, n_hits, nullptr, d_prod, nullptr, H,
                                   d_out3, H, n_expert, nullptr);
    const std::vector<float> after3 = down(d_out3, base.size());
    std::vector<float> d2((size_t) n_hits * (size_t) H), d3((size_t) n_hits * (size_t) H);
    for (long long h = 0; h < n_hits; ++h)
        for (long long o = 0; o < H; ++o) {
            d2[(size_t) o] = after[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o] -
                             base[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o];
            d3[(size_t) o] = after3[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o] -
                             base[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o];
        }
    const double agree = rel_l1(d2, d3);
    std::printf("  %-40s %-12s two-plane == one-plane fed the product (%.1e apart)\n",
                "the session and verify forms agree", agree <= 1e-4 ? "yes" : "*** NO ***", agree);
    if (!(agree <= 1e-4)) ++g_fail;

    // ---- the rivals: (a) x2 null over the GATE plane - the raw gate, no silu, no up; (b) the swapped
    // planes - silu(up)*gate.  Both differ by factors on positive-biased planes.
    float* d_ra = dalloc<float>(base.size());
    up(d_ra, base);
    k::lora_delta_experts_epilogue(d_tab, 0, d_e, nullptr, d_dst, n_hits, n_hits, nullptr, d_gate, nullptr, H,
                                   d_ra, H, n_expert, nullptr);
    const std::vector<float> after_ra = down(d_ra, base.size());
    std::vector<float> dra((size_t) n_hits * (size_t) H);
    for (long long h = 0; h < n_hits; ++h)
        for (long long o = 0; o < H; ++o)
            dra[(size_t) o] = after_ra[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o] -
                              base[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o];
    const double rival_a = rel_l1(d2, dra);
    std::printf("  %-40s %-12s the raw gate is not silu(gate)*up (%.2f apart)\n", "rival: x2 null over the gate",
                rival_a >= 0.25 ? "observable" : "*** NO ***", rival_a);
    if (!(rival_a >= 0.25)) ++g_fail;

    float* d_rb = dalloc<float>(base.size());
    up(d_rb, base);
    k::lora_delta_experts_epilogue(d_tab, 0, d_e, nullptr, d_dst, n_hits, n_hits, nullptr, d_up, d_gate, H,
                                   d_rb, H, n_expert, nullptr);
    const std::vector<float> after_rb = down(d_rb, base.size());
    std::vector<float> drb((size_t) n_hits * (size_t) H);
    for (long long h = 0; h < n_hits; ++h)
        for (long long o = 0; o < H; ++o)
            drb[(size_t) o] = after_rb[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o] -
                              base[(size_t) dst[(size_t) h] * (size_t) H + (size_t) o];
    const double rival_b = rel_l1(d2, drb);
    std::printf("  %-40s %-12s silu(up)*gate is not silu(gate)*up (%.2f apart)\n", "rival: the planes swapped",
                rival_b >= 0.25 ? "observable" : "*** NO ***", rival_b);
    if (!(rival_b >= 0.25)) ++g_fail;

    // ---- the off state.
    k::LoraSlot off_slot = slot;
    off_slot.flags = 0;
    k::LoraSlot* d_tab_off = d_table(off_slot);
    float* d_off = dalloc<float>(base.size());
    k::lora_delta_experts_epilogue(d_tab_off, 0, d_e, nullptr, d_dst, n_hits, n_hits, nullptr, d_gate, d_up, H,
                                   d_off, H, n_expert, nullptr);
    const std::vector<float> got_off = down(d_off, base.size());
    const bool noop = std::memcmp(got_off.data(), base.data(), base.size() * sizeof(float)) == 0;
    std::printf("  %-40s %-12s invalid slot changes nothing\n", "the toggle's off state",
                noop ? "bit-identical" : "*** FAIL ***");
    if (!noop) ++g_fail;

    cudaFree(d_a); cudaFree(d_b); cudaFree(d_gate); cudaFree(d_up); cudaFree(d_prod);
    cudaFree(d_e); cudaFree(d_ids); cudaFree(d_dst);
    cudaFree(d_out); cudaFree(d_out2); cudaFree(d_out3); cudaFree(d_ra); cudaFree(d_rb); cudaFree(d_off);
    cudaFree(d_tab); cudaFree(d_tab_off);
}

}  // namespace

int main(int argc, char** argv) {
    bool selftest = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--selftest") selftest = true;
        else { std::fprintf(stderr, "usage: lora_activation_parity [--selftest]\n"); return 2; }
    }

    section_shared_nonfused();
    section_shared_fused();
    section_experts();
    section_attention();
    section_rows();
    section_experts_x2();

    std::printf("\nlora_activation_parity: %d failures\n", g_fail);
    if (g_fail) return 1;
    if (selftest) std::printf("lora_activation_parity OK\n");
    return 0;
}
