// tests/models/qwen4exp/lora_runtime_differential_test.cpp - the runtime path's numeric contract, host only:
// the strided fused-B gather is checked against an independently written einsum over the fused arrays (PEFT's
// own formula, no gather involved), the dense delta against a double-precision implementation written in the
// other order, per-expert matrices round trip through the fused layout bit-exactly at realistic scale, and
// the same adapter values widened from F32, BF16 and F16 produce identical deltas.
#include "lora_runtime_fixture.hpp"

#include "models/qwen4exp/load/lora_runtime_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace lri = basalt::models::qwen4exp::lora_runtime_internal;
namespace fx = basalt::tests::lora_fixture;
namespace rf = basalt::tests::lora_runtime_fixture;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// ---- PEFT's fused delta, written directly against the fused arrays: delta[e][o][i] = scale * sum_k
// B_f[o, k, e] * A_f[e, k, i], with B_f read at its strided column k*E + e. Loops in the other order
// (e, i, o, k) than the implementation's (e, o, k, i) so an indexing slip cannot hide in both.
static std::vector<double> fused_einsum(const std::vector<float>& a_f, const std::vector<float>& b_f, int64_t E,
                                        int64_t r, int64_t in, int64_t out, double scale) {
    std::vector<double> delta((size_t)E * (size_t)out * (size_t)in, 0.0);
    for (int64_t e = 0; e < E; ++e)
        for (int64_t i = 0; i < in; ++i)
            for (int64_t o = 0; o < out; ++o) {
                double s = 0.0;
                for (int64_t k = 0; k < r; ++k)
                    s += (double)b_f[(size_t)o * r * E + (size_t)k * E + (size_t)e] *
                         (double)a_f[(size_t)e * r * in + (size_t)k * in + (size_t)i];
                delta[((size_t)e * (size_t)out + (size_t)o) * (size_t)in + (size_t)i] = scale * s;
            }
    return delta;
}

// the implementation's path: gather each expert's matrices out of the fused layout, then delta them
static void gathered_delta(const std::vector<float>& a_f, const std::vector<float>& b_f, int64_t E, int64_t r,
                           int64_t in, int64_t out, double scale, std::vector<double>& delta) {
    delta.assign((size_t)E * (size_t)out * (size_t)in, 0.0);
    std::vector<float> a_e((size_t)r * (size_t)in), b_e((size_t)out * (size_t)r);
    for (int64_t e = 0; e < E; ++e) {
        const float* a_blk = lri::expert_a_block(a_f.data(), r, in, e);
        std::copy(a_blk, a_blk + (size_t)r * (size_t)in, a_e.begin());
        lri::gather_expert_b(b_f.data(), out, r, e, E, b_e.data());
        std::vector<float> d;
        lri::expert_delta_reference(a_e.data(), b_e.data(), r, in, out, scale, d);
        for (size_t j = 0; j < d.size(); ++j) delta[(size_t)e * d.size() + j] = (double)d[j];
    }
}

// ---- 1. the gather matches PEFT's fused formula, expert by expert, at several geometries
static void gather_matches_einsum() {
    const struct {
        int64_t E, r, in, out;
        double scale;
    } cases[] = {
        {4, 2, 8, 16, 1.0}, {8, 2, 16, 32, 0.5}, {3, 4, 5, 7, 1.5}, {512, 2, 16, 32, 1.0},
    };
    for (size_t c = 0; c < sizeof(cases) / sizeof(cases[0]); ++c) {
        const int64_t E = cases[c].E, r = cases[c].r, in = cases[c].in, out = cases[c].out;
        const double scale = cases[c].scale;
        // per-expert ground truth, then placed into the fused layout by definition
        std::vector<float> a_truth((size_t)E * r * in), b_truth((size_t)E * out * r);
        for (int64_t e = 0; e < E; ++e) {
            std::vector<float> ae = fx::small_matrix(r, in, (uint32_t)(100 * c + e));
            std::vector<float> be = fx::small_matrix(out, r, (uint32_t)(1000 * c + e));
            std::copy(ae.begin(), ae.end(), a_truth.begin() + (size_t)e * r * in);
            std::copy(be.begin(), be.end(), b_truth.begin() + (size_t)e * out * r);
        }
        std::vector<float> a_f = a_truth;   // A_f is expert-major rows: the truth IS the layout
        std::vector<float> b_f((size_t)out * r * E, 0.0f);
        for (int64_t e = 0; e < E; ++e)
            for (int64_t o = 0; o < out; ++o)
                for (int64_t k = 0; k < r; ++k)
                    b_f[(size_t)o * r * E + (size_t)k * E + (size_t)e] = b_truth[(size_t)e * out * r + (size_t)o * r + (size_t)k];
        std::vector<double> want = fused_einsum(a_f, b_f, E, r, in, out, scale);
        std::vector<double> got;
        gathered_delta(a_f, b_f, E, r, in, out, scale, got);
        check(got.size() == want.size(), "delta sizes agree (case " + std::to_string(c) + ")");
        bool same = got == want;
        for (size_t i = 0; same && i < got.size(); ++i) same = std::abs(got[i] - want[i]) < 1e-9;
        check(same, "gathered delta matches the fused einsum (E=" + std::to_string(E) + ", r=" + std::to_string(r) +
                        ", in=" + std::to_string(in) + ", out=" + std::to_string(out) + ", scale=" +
                        std::to_string(scale) + ")");
    }
}

// ---- 2. per-expert matrices round trip through the fused layout bit-exactly
static void round_trip_at_scale() {
    const int64_t E = 512, r = 2, in = 16, out = 32;
    std::vector<float> a_f((size_t)E * r * in), b_f((size_t)out * r * E, 0.0f);
    for (int64_t e = 0; e < E; ++e) {
        std::vector<float> ae = fx::small_matrix(r, in, (uint32_t)e);
        std::vector<float> be = fx::small_matrix(out, r, (uint32_t)(e + 5000));
        std::copy(ae.begin(), ae.end(), a_f.begin() + (size_t)e * r * in);
        for (int64_t o = 0; o < out; ++o)
            for (int64_t k = 0; k < r; ++k)
                b_f[(size_t)o * r * E + (size_t)k * E + (size_t)e] = be[(size_t)o * r + (size_t)k];
    }
    std::vector<float> a_e((size_t)r * in), b_e((size_t)out * r);
    bool ok_a = true, ok_b = true;
    for (int64_t e = 0; e < E && (ok_a || ok_b); ++e) {
        std::vector<float> ae = fx::small_matrix(r, in, (uint32_t)e);
        std::vector<float> be = fx::small_matrix(out, r, (uint32_t)(e + 5000));
        const float* blk = lri::expert_a_block(a_f.data(), r, in, e);
        std::copy(blk, blk + (size_t)r * in, a_e.begin());
        lri::gather_expert_b(b_f.data(), out, r, e, E, b_e.data());
        if (a_e != ae) ok_a = false;
        if (b_e != be) ok_b = false;
    }
    check(ok_a, "all 512 A blocks round trip");
    check(ok_b, "all 512 strided B gathers round trip");
}

// ---- 3. the dense delta against a double implementation written in the other order
static std::vector<float> other_order_apply(const std::vector<float>& a, const std::vector<float>& b, int64_t r,
                                            int64_t in, int64_t out, double scale, const std::vector<float>& x,
                                            const std::vector<float>& y0) {
    // full delta matrix first, then its action on x
    std::vector<double> delta((size_t)out * (size_t)in, 0.0);
    for (int64_t o = 0; o < out; ++o)
        for (int64_t k = 0; k < r; ++k)
            for (int64_t i = 0; i < in; ++i)
                delta[(size_t)o * in + (size_t)i] += scale * (double)b[(size_t)o * r + (size_t)k] *
                                                      (double)a[(size_t)k * in + (size_t)i];
    std::vector<float> y = y0;
    for (int64_t o = 0; o < out; ++o) {
        double s = 0.0;
        for (int64_t i = 0; i < in; ++i) s += delta[(size_t)o * in + (size_t)i] * (double)x[i];
        y[(size_t)o] = (float)((double)y[(size_t)o] + s);
    }
    return y;
}

static void dense_delta_matches() {
    for (uint32_t seed = 200; seed < 212; ++seed) {
        const int64_t r = 1 + (seed % 4), in = 2 + (seed % 7), out = 3 + (seed % 6);
        const double scale = (seed % 3 == 0) ? 0.25 : ((seed % 3 == 1) ? 1.5 : 1.0);
        std::vector<float> ar = fx::small_matrix(r, in, seed);
        std::vector<float> br = fx::small_matrix(out, r, seed + 700);
        std::vector<float> xr = fx::small_matrix(1, in, seed + 1400);
        std::vector<float> y0 = fx::small_matrix(1, out, seed + 2100);
        std::vector<float> y = y0;
        lri::apply_delta_reference(ar.data(), br.data(), r, in, out, scale, xr.data(), y.data());
        check(y == other_order_apply(ar, br, r, in, out, scale, xr, y0),
              "dense delta matches the other-order reference (seed " + std::to_string(seed) + ")");
    }
}

// ---- 4. the same values widened from each dtype give identical deltas
static void widening_is_exact() {
    const std::vector<float> vals = {1.5f, -2.0f, 3.25f, 0.5f, -0.75f, 2.0f, 1.0f, -1.5f};
    const std::vector<float> x = {1.0f, -2.0f};
    // A = [[1.5, -2.0], [3.25, 0.5]], B = [[1.0, -1.5], [2.0, ...]] - any consistent pair works; the point
    // is that widening each dtype back to F32 is exact for these values, so the deltas must come out equal.
    std::vector<float> y_ref = {0, 0};
    lri::apply_delta_reference(vals.data(), vals.data(), 2, 2, 2, 1.0, x.data(), y_ref.data());
    for (const char* dt : {"F32", "BF16", "F16"}) {
        std::string err;
        basalt::models::qwen4exp::lora_internal::Entry e;
        e.dtype = dt;
        e.shape = {(int64_t)vals.size()};
        e.begin = 0;
        e.end = (int64_t)(vals.size() * lri::dtype_elem_size(dt));
        std::vector<uint8_t> buf = rf::payload_of(dt, vals);
        std::vector<float> wide;
        check(lri::to_fp32(buf, 0, e, wide, err) && wide == vals, std::string("widening exact in ") + dt);
        std::vector<float> y = {0, 0};
        lri::apply_delta_reference(wide.data(), wide.data(), 2, 2, 2, 1.0, x.data(), y.data());
        check(y == y_ref, std::string("delta identical from ") + dt);
    }
}

int main() {
    gather_matches_einsum();
    round_trip_at_scale();
    dense_delta_matches();
    widening_is_exact();
    std::printf("%s\n", failures ? "FAILURES" : "all ok");
    return failures ? 1 : 0;
}