// tests/kernels/cpu/expert_lora_cpu_test.cpp - the CPU expert path's LoRA delta (expert_lora.cpp), host
// only, no framework.
//
// WHAT THIS TEST PINS.  The delta the pool adds to a routed expert's output row must be the GPU
// epilogue's arithmetic (basalt/kernels/lora_delta.hpp) reproduced on the CPU: the fused-A expert-major
// block, the fused-B RANK-MAJOR STRIDED read - element (o, k, e) at o*(rank*n_expert) + k*n_expert + e,
// the one layout that is correct - the PEFT scale, and the no-op on degenerate descriptors.  Every
// numerical check compares against an independent fp64 reference, and each rival the kernel could
// confuse the layouts with (the contiguous B read, the wrong expert id, the wrong scale) must be
// observably WRONG on this data, so a layout regression fails here loudly instead of hiding in
// rounding.  The last section runs the real geometry (ne=256, rank=2, in=512, out=2048) to pin the
// size_t index arithmetic against int32 overflow at production sizes.
#include "basalt/kernels/cpu/expert_lora.hpp"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

// ---- the deterministic data: a simple LCG, mapped to floats in (-1, 1) through the full signed
// 64-bit state over 2^63 (the same mapping the 2^63 denominator below implies).
struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    float next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (float)((double)(int64_t)s / 9223372036854775808.0);
    }
};
static void fill(std::vector<float>& v, Rng& rng) {
    for (float& x : v) x = rng.next();
}

// ---- the fp64 reference: the kernel's arithmetic in double, the fused-B stride spelled out.
static void ref_delta(const cpu::ExpertLoraDelta& d, const float* act, double* expected) {
    std::vector<double> t(d.rank);
    for (uint32_t k = 0; k < d.rank; ++k) {
        double s = 0.0;
        for (uint32_t i = 0; i < d.in; ++i) s += (double)d.a[(size_t)k * d.in + i] * (double)act[i];
        t[k] = s;
    }
    for (uint32_t o = 0; o < d.out; ++o) {
        double s = 0.0;
        for (uint32_t k = 0; k < d.rank; ++k)
            s += (double)d.b[(size_t)o * d.rank * d.n_expert + (size_t)k * d.n_expert + (size_t)d.e] * t[k];
        expected[o] = (double)d.scale * s;
    }
}

// The parity tolerance the spec pins: 1e-5 * (1 + |expected|), against the base-inclusive expectation.
static bool within_tol(double got, double want) {
    return fabs(got - want) <= 1e-5 * (1.0 + fabs(want));
}
static bool row_matches(const std::vector<float>& row, const std::vector<double>& expected) {
    for (size_t o = 0; o < row.size(); ++o)
        if (!within_tol((double)row[o], expected[o])) return false;
    return true;
}
static bool row_exact(const std::vector<float>& row, const std::vector<float>& want) {
    for (size_t o = 0; o < row.size(); ++o)
        if (!(row[o] == want[o])) return false;   // bit-for-bit
    return true;
}

// ---- the small fixture geometry every section below shares: ne=4, rank=3, in=7, out=5, scale=0.5.
// make_small() draws the fused A [ne*rank*in] and fused B [out*ne*rank] and each expert's act/base
// from a default-seeded Rng, so every call rebuilds the SAME data (the same Rng seed sequence).
constexpr uint32_t kNe = 4, kRank = 3, kIn = 7, kOut = 5;
constexpr float kScale = 0.5f;
struct Small {
    std::vector<float> A, B;                    // fused A, fused B
    std::vector<std::vector<float>> act, base;  // per expert: act [in], base [out]
};
static Small make_small() {
    Rng rng;
    Small s;
    s.A.resize((size_t)kNe * kRank * kIn);
    s.B.resize((size_t)kOut * kNe * kRank);
    fill(s.A, rng);
    fill(s.B, rng);
    s.act.resize(kNe);
    s.base.resize(kNe);
    for (uint32_t e = 0; e < kNe; ++e) {
        s.act[e].resize(kIn);
        s.base[e].resize(kOut);
        fill(s.act[e], rng);
        fill(s.base[e], rng);
    }
    return s;
}
static cpu::ExpertLoraDelta desc_for(const Small& s, uint32_t e, float scale = kScale) {
    return cpu::ExpertLoraDelta{s.A.data() + (size_t)e * kRank * kIn, s.B.data(), (int32_t)e,
                                kRank, kIn, kOut, kNe, scale};
}

int main() {
    // ---- shapes and fp64 parity: the small geometry, every expert, against the fp64 reference.
    {
        const Small s = make_small();
        for (uint32_t e = 0; e < kNe; ++e) {
            const cpu::ExpertLoraDelta d = desc_for(s, e);
            std::vector<double> ref(kOut), expected(kOut);
            ref_delta(d, s.act[e].data(), ref.data());
            for (uint32_t o = 0; o < kOut; ++o) expected[o] = (double)s.base[e][o] + ref[o];
            std::vector<float> row = s.base[e];
            cpu::expert_lora_delta_apply(d, s.act[e].data(), row.data());
            check(row_matches(row, expected),
                  "shapes and fp64 parity: expert e=" + std::to_string(e) +
                      " matches the fp64 reference within 1e-5*(1+|expected|)");
        }
    }

    // ---- the contiguous B read is a rival it must not match: rebuild the SAME data (same Rng seed
    // sequence), apply e=2, and show that reading B as contiguous per-expert blocks - b[o*rank + k],
    // the read that corrupts every expert but the last - is observably wrong on this data.
    {
        const Small s = make_small();
        const uint32_t e = 2;
        const cpu::ExpertLoraDelta d = desc_for(s, e);
        std::vector<double> ref(kOut), expected(kOut);
        ref_delta(d, s.act[e].data(), ref.data());
        for (uint32_t o = 0; o < kOut; ++o) expected[o] = (double)s.base[e][o] + ref[o];
        std::vector<float> row = s.base[e];
        cpu::expert_lora_delta_apply(d, s.act[e].data(), row.data());
        check(row_matches(row, expected),
              "contiguous-B rival: the applied row still matches the strided fp64 reference (e=2)");

        // The wrong read, in double: t from the same A block, B taken contiguously per row.
        std::vector<double> t(kRank);
        for (uint32_t k = 0; k < kRank; ++k) {
            double acc = 0.0;
            for (uint32_t i = 0; i < kIn; ++i)
                acc += (double)s.A[(size_t)e * kRank * kIn + (size_t)k * kIn + i] * (double)s.act[e][i];
            t[k] = acc;
        }
        double max_diff = 0.0;
        for (uint32_t o = 0; o < kOut; ++o) {
            double wrong = (double)s.base[e][o];
            for (uint32_t k = 0; k < kRank; ++k)
                wrong += (double)kScale * (double)s.B[(size_t)o * kRank + k] * t[k];
            double diff = fabs((double)row[o] - wrong);
            if (diff > max_diff) max_diff = diff;
        }
        // If this fails the data is degenerate, not the kernel: the two layouts must differ loudly.
        check(max_diff > 1e-3,
              "contiguous-B rival: the contiguous read differs observably (max |row - wrong| > 1e-3)");
    }

    // ---- the wrong expert id is a rival: same data; e=1 and e=2 into two rows; the e=2 row matches
    // its own reference and the two rows are observably different.
    {
        const Small s = make_small();
        const cpu::ExpertLoraDelta d1 = desc_for(s, 1), d2 = desc_for(s, 2);
        std::vector<double> ref2(kOut), expected2(kOut);
        ref_delta(d2, s.act[2].data(), ref2.data());
        for (uint32_t o = 0; o < kOut; ++o) expected2[o] = (double)s.base[2][o] + ref2[o];
        std::vector<float> row1 = s.base[2], row2 = s.base[2];
        cpu::expert_lora_delta_apply(d1, s.act[2].data(), row1.data());
        cpu::expert_lora_delta_apply(d2, s.act[2].data(), row2.data());
        check(row_matches(row2, expected2),
              "wrong-expert rival: the e=2 row matches the e=2 fp64 reference");
        double max_diff = 0.0;
        for (uint32_t o = 0; o < kOut; ++o) {
            double diff = fabs((double)row1[o] - (double)row2[o]);
            if (diff > max_diff) max_diff = diff;
        }
        check(max_diff > 1e-3,
              "wrong-expert rival: the e=1 and e=2 rows differ observably (max abs > 1e-3)");
    }

    // ---- the scale is honored: scale=0 leaves the row bit-for-bit unchanged; scale=1.0 (double of
    // 0.5) differs observably from the 0.5-scale row.
    {
        const Small s = make_small();
        const uint32_t e = 2;
        std::vector<float> row = s.base[e];
        cpu::expert_lora_delta_apply(desc_for(s, e, 0.0f), s.act[e].data(), row.data());
        check(row_exact(row, s.base[e]), "scale: scale=0 leaves the row bit-for-bit unchanged");

        std::vector<float> row_half = s.base[e], row_full = s.base[e];
        cpu::expert_lora_delta_apply(desc_for(s, e, kScale), s.act[e].data(), row_half.data());
        cpu::expert_lora_delta_apply(desc_for(s, e, 1.0f), s.act[e].data(), row_full.data());
        double max_diff = 0.0;
        for (uint32_t o = 0; o < kOut; ++o) {
            double diff = fabs((double)row_full[o] - (double)row_half[o]);
            if (diff > max_diff) max_diff = diff;
        }
        check(max_diff > 1e-3,
              "scale: scale=1.0 differs observably from the 0.5 row (max abs > 1e-3)");
    }

    // ---- rows are independent: one descriptor (e=2) applied with two different activations into
    // two rows; each row matches its own reference, and the second apply leaves the first row alone.
    {
        const Small s = make_small();
        const cpu::ExpertLoraDelta d = desc_for(s, 2);
        const std::vector<float>& act1 = s.act[2];
        const std::vector<float>& act2 = s.act[0];   // a different activation row
        std::vector<double> ref1(kOut), ref2(kOut), exp1(kOut), exp2(kOut);
        ref_delta(d, act1.data(), ref1.data());
        ref_delta(d, act2.data(), ref2.data());
        for (uint32_t o = 0; o < kOut; ++o) {
            exp1[o] = (double)s.base[2][o] + ref1[o];
            exp2[o] = (double)s.base[2][o] + ref2[o];
        }
        std::vector<float> row1 = s.base[2], row2 = s.base[2];
        cpu::expert_lora_delta_apply(d, act1.data(), row1.data());
        check(row_matches(row1, exp1), "rows independent: row1 matches its own reference after the first apply");
        cpu::expert_lora_delta_apply(d, act2.data(), row2.data());
        check(row_matches(row2, exp2), "rows independent: row2 matches its own reference after the second apply");
        check(row_matches(row1, exp1),
              "rows independent: the second apply left row1 untouched (still base1+ref1)");
    }

    // ---- zero-size descriptors are a no-op: rank=0, in=0, out=0, n_expert=0 each leave the row
    // bit-for-bit unchanged.
    {
        const Small s = make_small();
        const uint32_t e = 2;
        struct Case { const char* what; cpu::ExpertLoraDelta d; };
        const std::vector<Case> cases = {
            {"rank=0", {s.A.data() + (size_t)e * kRank * kIn, s.B.data(), (int32_t)e, 0, kIn, kOut, kNe, kScale}},
            {"in=0", {s.A.data() + (size_t)e * kRank * kIn, s.B.data(), (int32_t)e, kRank, 0, kOut, kNe, kScale}},
            {"out=0", {s.A.data() + (size_t)e * kRank * kIn, s.B.data(), (int32_t)e, kRank, kIn, 0, kNe, kScale}},
            {"n_expert=0", {s.A.data() + (size_t)e * kRank * kIn, s.B.data(), (int32_t)e, kRank, kIn, kOut, 0, kScale}},
        };
        for (const Case& c : cases) {
            std::vector<float> row = s.base[e];
            cpu::expert_lora_delta_apply(c.d, s.act[e].data(), row.data());
            check(row_exact(row, s.base[e]),
                  std::string("zero-size no-op: ") + c.what + " leaves the row bit-for-bit unchanged");
        }
    }

    // ---- the real geometry (ne=256, rank=2, in=512, out=2048, scale=1.0), e=123: pins the size_t
    // index arithmetic against int32 overflow and the stride math at production sizes.
    {
        constexpr uint32_t ne = 256, rank = 2, in = 512, out = 2048;
        constexpr float scale = 1.0f;
        constexpr int32_t e = 123;
        Rng rng;
        std::vector<float> A((size_t)ne * rank * in), B((size_t)out * ne * rank);
        fill(A, rng);
        fill(B, rng);
        std::vector<float> act(in), base(out);
        fill(act, rng);
        fill(base, rng);
        const cpu::ExpertLoraDelta d{A.data() + (size_t)e * rank * in, B.data(), e, rank, in, out, ne, scale};
        std::vector<double> ref(out), expected(out);
        ref_delta(d, act.data(), ref.data());
        for (uint32_t o = 0; o < out; ++o) expected[o] = (double)base[o] + ref[o];
        std::vector<float> row = base;
        cpu::expert_lora_delta_apply(d, act.data(), row.data());
        check(row_matches(row, expected),
              "real geometry: all 2048 elements within 1e-5*(1+|expected|) of the fp64 reference "
              "(ne=256, rank=2, in=512, out=2048, scale=1.0, e=123)");
    }

    std::printf("%s\n", failures ? "FAILURES" : "all ok");
    return failures != 0;
}
