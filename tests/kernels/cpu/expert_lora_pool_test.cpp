// tests/kernels/cpu/expert_lora_pool_test.cpp - the pool's CPU expert path applies the runtime LoRA delta
// exactly once per expert-token, host only, no framework.
//
// WHAT THIS TEST PINS.  A job that carries an ExpertLoraDelta gets the delta added to each of its
// tokens' output rows by the task that completes the expert's LAST down part (lora_delta_done in
// pool.cpp): once per expert-token, not once per down part, not once per batch, and not at all for a
// job without a descriptor.  Every parity check diffs a null-descriptor run against a descriptor run
// of the SAME jobs and compares the difference with an fp64 reference that goes through the pool's
// OWN SwiGLU product - the blob's gate/up rows and the activation dequantized with the fmt's own
// gu_act/d_act, the products and the plain SwiGLU (swiglu.hpp with every option off) in double - so
// the check pins the whole chain (the pool's gate/up, its intermediate, its down rows, and the delta
// on top), not the delta kernel alone (that is expert_lora_cpu_test's job).
//
// Sections: single-expert parity (the delta lands once, through the pool's own product), determinism
// (two identical runs agree bitwise), multi-token jobs (each token's row gets its own delta), the
// start/finish split protocol (workers claim the batch, not the host), and a batch wider than the
// pool's chunk boundary (kMaxSplitMulti = 96 experts), which the pool runs in chunks of 96.
//
// The grouped (mode 9) path - start_split_multi_native with split_by_groups pinning workers to L3
// groups - is Windows-gated and not exercised here.
#include "basalt/ggml/ggml.h"
#include "basalt/kernels/cpu/expert.hpp"
#include "basalt/kernels/cpu/expert_lora.hpp"
#include "basalt/kernels/cpu/native_expert.hpp"
#include "basalt/kernels/cpu/pool.hpp"

#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace cpu = basalt::kernels::cpu;

namespace {

constexpr int E = 256, F = 128;   // n_embd, n_ff
constexpr int RANK = 3;
constexpr double kTol = 2e-3;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

struct Rng {
    std::mt19937_64 g;
    explicit Rng(uint64_t s) : g(s) {}
    float f() { return (float) (std::uniform_real_distribution<double>(-1.0, 1.0)(g)); }
};

// Random blocks with a small finite fp16 scale (0x2800, 2^-5, jittered by the block's first byte) in
// every block - the inkling2 parity test's fill: the dequantized values stay in a range the fp64
// reference and the fp32 kernels both handle.  blk[0] is read BEFORE the scale overwrites it.
void fill_blob(uint8_t* p, size_t len, std::mt19937_64& rng) {
    for (size_t i = 0; i < len; ++i) p[i] = (uint8_t) rng();
    const size_t bs = ggml_type_size(GGML_TYPE_Q8_0);
    for (size_t b = 0; b + bs <= len; b += bs) {
        uint8_t* blk = p + b;
        const uint16_t d = (uint16_t) (0x2800 + (blk[0] & 0xff));
        std::memcpy(blk, &d, 2);
    }
}

// The format's OWN dequantizer over n values (to_float writes floats; widened here).
std::vector<double> dequant(int type, const uint8_t* p, int64_t n) {
    std::vector<float> tmp((size_t) n);
    ggml_get_type_traits((ggml_type) type)->to_float(p, tmp.data(), n);
    std::vector<double> out((size_t) n);
    for (size_t i = 0; i < tmp.size(); ++i) out[i] = tmp[i];
    return out;
}

// The fp64 reference for one expert-token's delta: the gate/up rows and the activation dequantized
// with the fmt's own types, the products and the plain SwiGLU in double, then the descriptor's
// A_e @ ff and the rank-major strided B read in the pack's stored order.  The geometry is small; each
// call dequantizes the blob's gate and up rows once (clarity over speed).
void ref_row(const cpu::NativeFmt& f, const uint8_t* blob, const double* act_dq,
             const cpu::ExpertLoraDelta& dl, double* delta_out) {
    const std::vector<double> wg = dequant(f.gu_type, blob, (int64_t) f.n_ff * f.n_embd);
    const std::vector<double> wu = dequant(f.gu_type, blob + f.up_off, (int64_t) f.n_ff * f.n_embd);
    std::vector<double> ff((size_t) f.n_ff);
    for (int64_t r = 0; r < f.n_ff; ++r) {
        double g = 0.0, u = 0.0;
        for (int64_t i = 0; i < f.n_embd; ++i) {
            g += wg[(size_t) r * f.n_embd + (size_t) i] * act_dq[i];
            u += wu[(size_t) r * f.n_embd + (size_t) i] * act_dq[i];
        }
        ff[(size_t) r] = (g / (1.0 + std::exp(-g))) * u;
    }
    std::vector<double> t(dl.rank);
    for (uint32_t k = 0; k < dl.rank; ++k) {
        double s = 0.0;
        for (uint32_t i = 0; i < dl.in; ++i) s += (double) dl.a[(size_t) k * dl.in + i] * ff[i];
        t[k] = s;
    }
    for (uint32_t o = 0; o < dl.out; ++o) {
        double s = 0.0;
        for (uint32_t k = 0; k < dl.rank; ++k)
            s += (double) dl.b[(size_t) o * dl.rank * dl.n_expert + (size_t) k * dl.n_expert + (size_t) dl.e] * t[k];
        delta_out[o] = (double) dl.scale * s;
    }
}

// The fused adapter pair for `n_expert` experts: A [n_expert * RANK * F] (expert-major contiguous
// blocks) and B [E * n_expert * RANK] (rank-major strided columns), from a seeded Rng; expert e's
// descriptor points at its own A block and the shared B, scale 0.5.  The pair must outlive every
// descriptor taken from it (the pool reads A/B until the batch completes).
struct Lora {
    std::vector<float> A, B;
    int n_expert = 0;
    Lora(int n_expert_, uint64_t seed) : n_expert(n_expert_) {
        Rng rng(seed);
        A.assign((size_t) n_expert * RANK * F, 0.f);
        B.assign((size_t) E * (size_t) n_expert * RANK, 0.f);
        for (float& x : A) x = rng.f();
        for (float& x : B) x = rng.f();
    }
    cpu::ExpertLoraDelta desc(int e) const {
        return cpu::ExpertLoraDelta{A.data() + (size_t) e * RANK * F, B.data(), (int32_t) e, (uint32_t) RANK,
                                    (uint32_t) F, (uint32_t) E, (uint32_t) n_expert, 0.5f};
    }
};

// One token's gate/up activation as the kernels consume it: quantized by the fmt's quantizer into a
// 64-byte-aligned buffer.  native_fmt bounds act_bytes by kNativeActBytes, itself a multiple of 64.
struct alignas(64) Act {
    uint8_t b[cpu::kNativeActBytes];
};

// One run's output rows: rows[job * ntok + t] is the job's token t's E-float row.
struct Run {
    std::vector<std::vector<float>> rows;
};

// Point every job's out[t] at its slot in `store` (job-major: ntok rows of E floats per job).
void wire(std::vector<cpu::ExpertJobMulti>& jobs, int ntok, std::vector<float>& store) {
    store.assign(jobs.size() * (size_t) ntok * (size_t) E, 0.f);
    for (size_t j = 0; j < jobs.size(); ++j)
        for (int t = 0; t < jobs[j].nt; ++t)
            jobs[j].out[t] = store.data() + ((j * (size_t) ntok) + (size_t) t) * (size_t) E;
}

// Copy the store's rows back into a Run.
Run collect(const std::vector<cpu::ExpertJobMulti>& jobs, int ntok, const std::vector<float>& store) {
    Run r;
    r.rows.assign(jobs.size() * (size_t) ntok, std::vector<float>(E));
    for (size_t j = 0; j < jobs.size(); ++j)
        for (int t = 0; t < jobs[j].nt; ++t)
            std::memcpy(r.rows[j * (size_t) ntok + (size_t) t].data(),
                        store.data() + ((j * (size_t) ntok) + (size_t) t) * (size_t) E,
                        (size_t) E * sizeof(float));
    return r;
}

// wire + run_split_multi_native + collect.  The parity sections run the SAME jobs twice into separate
// stores - once with lora = nullptr, once with descriptors - and diff.
Run run_batch(cpu::ExpertPool& pool, const cpu::NativeFmt& f, std::vector<cpu::ExpertJobMulti>& jobs, int ntok,
              std::vector<float>& store) {
    wire(jobs, ntok, store);
    pool.run_split_multi_native(f, jobs.data(), (int) jobs.size());
    return collect(jobs, ntok, store);
}

// |delta_row - base_row - ref| <= kTol * (1 + |ref|) on every element.
bool within_tol(const std::vector<float>& base_row, const std::vector<float>& delta_row,
                const std::vector<double>& ref) {
    for (int o = 0; o < E; ++o) {
        const double d = (double) delta_row[o] - (double) base_row[o] - ref[(size_t) o];
        if (std::fabs(d) > kTol * (1.0 + std::fabs(ref[(size_t) o]))) return false;
    }
    return true;
}

// The delta row differs from the base row by more than 1e-6 somewhere (the delta actually applied).
bool moved(const std::vector<float>& base_row, const std::vector<float>& delta_row) {
    for (int o = 0; o < E; ++o)
        if (std::fabs((double) delta_row[o] - (double) base_row[o]) > 1e-6) return true;
    return false;
}

// The eight-expert fixture sections 1, 2 and 4 run over: eight filled blobs, one shared quantized
// activation, and one job per expert (nt = 1) over that activation.
struct Fix8 {
    std::vector<uint8_t> blob;
    Act act;
    std::vector<double> act_dq;
    std::vector<cpu::ExpertJobMulti> jobs;
};
Fix8 make_fix8(const cpu::NativeFmt& f) {
    Fix8 x;
    x.blob.resize((size_t) 8 * f.bytes);
    Rng rng(0xC0FFEEull);
    for (int e = 0; e < 8; ++e) fill_blob(x.blob.data() + (size_t) e * f.bytes, f.bytes, rng.g);
    float v[E];
    for (float& q : v) q = rng.f();
    cpu::native_quant_act(f, v, x.act.b);
    x.act_dq = dequant(f.gu_act, x.act.b, f.n_embd);   // n_embd VALUES (act_bytes is the quantized size)
    x.jobs.resize(8);
    for (int e = 0; e < 8; ++e) {
        x.jobs[e].blob = x.blob.data() + (size_t) e * f.bytes;
        x.jobs[e].nt = 1;
        x.jobs[e].nact[0] = x.act.b;
    }
    return x;
}

}  // namespace

int main() {
    // ---- the format: Q8_0 gate/up + Q8_0 down at 256 x 128.  native_fmt takes it (the Q8_0 traits
    // carry a vec_dot and a Q8_0 activation); a refusal here would fail every section below, so it is
    // reported and the test stops.
    cpu::NativeFmt f;
    std::string err;
    const bool fmt_ok = cpu::native_fmt(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0, E, F, f, err, 0.f, -1);
    check(fmt_ok, fmt_ok ? "the Q8_0/Q8_0 format at 256x128 is accepted by native_fmt"
                         : ("native_fmt refused Q8_0/Q8_0 at 256x128: " + err));
    if (!fmt_ok) {
        std::printf("%s\n", "FAILURES");
        return 1;
    }

    // ---- 1. single experts: the delta lands once, through the pool's own product.  Eight experts,
    // one job each over one shared activation; the pool runs the batch twice - null descriptors, then
    // descriptors (job e for expert e) - and every expert's (delta run - base run) is the fp64
    // reference's delta, and observably not zero.
    {
        cpu::ExpertPool pool(2);
        Fix8 fx = make_fix8(f);
        Lora lora(8, 777);
        std::vector<cpu::ExpertLoraDelta> descs(8);
        for (int e = 0; e < 8; ++e) descs[e] = lora.desc(e);
        std::vector<cpu::ExpertJobMulti> jobs_d = fx.jobs;
        for (int e = 0; e < 8; ++e) jobs_d[e].lora = &descs[e];
        std::vector<float> base_store, delta_store;
        const Run base = run_batch(pool, f, fx.jobs, 1, base_store);
        const Run delta = run_batch(pool, f, jobs_d, 1, delta_store);
        for (int e = 0; e < 8; ++e) {
            std::vector<double> ref(E);
            ref_row(f, fx.blob.data() + (size_t) e * f.bytes, fx.act_dq.data(), descs[e], ref.data());
            check(within_tol(base.rows[e], delta.rows[e], ref),
                  "single experts: expert " + std::to_string(e) +
                      "'s (delta run - base run) matches the fp64 reference within kTol*(1+|ref|)");
            check(moved(base.rows[e], delta.rows[e]),
                  "single experts: expert " + std::to_string(e) + "'s row observably moved from the base run");
        }
    }

    // ---- 2. determinism: two identical runs of the null-descriptor batch agree bitwise.
    {
        cpu::ExpertPool pool(2);
        Fix8 fx = make_fix8(f);
        std::vector<float> s1, s2;
        const Run r1 = run_batch(pool, f, fx.jobs, 1, s1);
        const Run r2 = run_batch(pool, f, fx.jobs, 1, s2);
        bool same = r1.rows.size() == r2.rows.size();
        for (size_t i = 0; same && i < r1.rows.size(); ++i)
            same = std::memcmp(r1.rows[i].data(), r2.rows[i].data(), (size_t) E * sizeof(float)) == 0;
        check(same, "determinism: two identical null-descriptor runs agree bitwise");
    }

    // ---- 3. multi-token jobs: ONE job, three tokens, three different activations - the last down
    // part applies the descriptor once per token, so each token's row gets its own delta.
    {
        cpu::ExpertPool pool(2);
        Fix8 fx = make_fix8(f);
        Lora lora(8, 777);
        const cpu::ExpertLoraDelta dl = lora.desc(0);
        std::vector<Act> acts(3);
        std::vector<std::vector<double>> acts_dq(3);
        Rng rng(4242);
        for (int t = 0; t < 3; ++t) {
            float v[E];
            for (float& q : v) q = rng.f();
            cpu::native_quant_act(f, v, acts[t].b);
            acts_dq[t] = dequant(f.gu_act, acts[t].b, f.n_embd);
        }
        cpu::ExpertJobMulti jb{};
        jb.blob = fx.blob.data();   // expert 0's blob
        jb.nt = 3;
        for (int t = 0; t < 3; ++t) jb.nact[t] = acts[t].b;
        cpu::ExpertJobMulti jd = jb;
        jd.lora = &dl;
        std::vector<cpu::ExpertJobMulti> jobs_base = {jb}, jobs_delta = {jd};
        std::vector<float> base_store, delta_store;
        const Run base = run_batch(pool, f, jobs_base, 3, base_store);
        const Run delta = run_batch(pool, f, jobs_delta, 3, delta_store);
        for (int t = 0; t < 3; ++t) {
            std::vector<double> ref(E);
            ref_row(f, fx.blob.data(), acts_dq[t].data(), dl, ref.data());
            check(within_tol(base.rows[t], delta.rows[t], ref),
                  "multi-token: token " + std::to_string(t) +
                      "'s (delta run - base run) matches its own fp64 reference");
            check(moved(base.rows[t], delta.rows[t]),
                  "multi-token: token " + std::to_string(t) + "'s row observably moved from the base run");
        }
    }

    // ---- 4. the start/finish protocol: workers claim the batch, not the host.  start publishes the
    // batch and returns (true: the caller owns the pool gate until finish); the host does a trivial
    // amount of other work while the workers claim and run it, then finish drains it - the same diff
    // as section 1, through drain() on the worker threads rather than the host join.
    {
        cpu::ExpertPool pool(2);
        Fix8 fx = make_fix8(f);
        Lora lora(8, 777);
        std::vector<cpu::ExpertLoraDelta> descs(8);
        for (int e = 0; e < 8; ++e) descs[e] = lora.desc(e);
        std::vector<cpu::ExpertJobMulti> jobs_d = fx.jobs;
        for (int e = 0; e < 8; ++e) jobs_d[e].lora = &descs[e];

        std::vector<float> base_store, delta_store;
        wire(fx.jobs, 1, base_store);
        wire(jobs_d, 1, delta_store);
        pool.run_split_multi_native(f, fx.jobs.data(), (int) fx.jobs.size());
        const Run base = collect(fx.jobs, 1, base_store);

        const bool cpu_batch_active = pool.start_split_multi_native(f, jobs_d.data(), (int) jobs_d.size());
        check(cpu_batch_active, "start/finish: start_split_multi_native left the 8-expert batch running");
        // a trivial amount of other work while the workers claim and run the batch: a volatile
        // checksum over the quantized activation (read-only; the batch's buffers stay untouched
        // until finish returns)
        volatile unsigned long sink = 0;
        for (size_t i = 0; i < f.act_bytes; ++i) sink += fx.act.b[i];
        (void) sink;
        pool.finish_split_multi_native();
        const Run delta = collect(jobs_d, 1, delta_store);
        for (int e = 0; e < 8; ++e) {
            std::vector<double> ref(E);
            ref_row(f, fx.blob.data() + (size_t) e * f.bytes, fx.act_dq.data(), descs[e], ref.data());
            check(within_tol(base.rows[e], delta.rows[e], ref),
                  "start/finish: expert " + std::to_string(e) +
                      "'s (delta run - base run) matches the fp64 reference within kTol*(1+|ref|)");
            check(moved(base.rows[e], delta.rows[e]),
                  "start/finish: expert " + std::to_string(e) + "'s row observably moved from the base run");
        }
    }

    // ---- 5. a batch wider than kMaxSplitMulti applies per chunk: 100 experts, 100 jobs (one per
    // expert, nt = 1, one shared activation) - the pool runs it in chunks of 96.  The experts checked
    // span the chunk boundary (0, 1 in the first chunk; 95 in it too; 96, 99 in the second).
    {
        constexpr int N = 100;
        cpu::ExpertPool pool(2);
        std::vector<uint8_t> blob((size_t) N * f.bytes);
        Rng rng(31337);
        for (int e = 0; e < N; ++e) fill_blob(blob.data() + (size_t) e * f.bytes, f.bytes, rng.g);
        float v[E];
        for (float& q : v) q = rng.f();
        Act act;
        cpu::native_quant_act(f, v, act.b);
        const std::vector<double> act_dq = dequant(f.gu_act, act.b, f.n_embd);
        std::vector<cpu::ExpertJobMulti> jobs(N);
        for (int e = 0; e < N; ++e) {
            jobs[e].blob = blob.data() + (size_t) e * f.bytes;
            jobs[e].nt = 1;
            jobs[e].nact[0] = act.b;
        }
        Lora lora(N, 99);
        std::vector<cpu::ExpertLoraDelta> descs(N);
        for (int e = 0; e < N; ++e) descs[e] = lora.desc(e);
        std::vector<cpu::ExpertJobMulti> jobs_d = jobs;
        for (int e = 0; e < N; ++e) jobs_d[e].lora = &descs[e];
        std::vector<float> base_store, delta_store;
        const Run base = run_batch(pool, f, jobs, 1, base_store);
        const Run delta = run_batch(pool, f, jobs_d, 1, delta_store);
        for (int e : {0, 1, 95, 96, 99}) {
            std::vector<double> ref(E);
            ref_row(f, blob.data() + (size_t) e * f.bytes, act_dq.data(), descs[e], ref.data());
            check(within_tol(base.rows[e], delta.rows[e], ref),
                  "chunked batch: expert " + std::to_string(e) +
                      "'s (delta run - base run) matches the fp64 reference within kTol*(1+|ref|)");
            check(moved(base.rows[e], delta.rows[e]),
                  "chunked batch: expert " + std::to_string(e) + "'s row observably moved from the base run");
        }
    }

    std::printf("%s\n", failures ? "FAILURES" : "all ok");
    return failures != 0;
}
