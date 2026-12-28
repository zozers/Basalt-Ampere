// tests/models/qwen4exp/lora_runtime_positive_test.cpp - the runtime per-request LoRA's happy path, host only:
// both checkpoint key spellings decompose, a mixed file (dense pairs, a fused routed-expert pair and an
// all-zero gate_up pair) collects onto the pack's canonical names with the zero pair skipped, rank/alpha
// resolve from the header or the sibling config, F32/BF16/F16 payloads round trip, the pair checks accept
// the right shapes and refuse the wrong ones, the fused gather reproduces PEFT's strided layout, and the
// FP64 references match hand-computed and independently written implementations.
#include "lora_runtime_fixture.hpp"

#include "models/qwen4exp/load/lora_runtime_internal.hpp"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

namespace lri = basalt::models::qwen4exp::lora_runtime_internal;
namespace li = basalt::models::qwen4exp::lora_internal;
namespace fx = basalt::tests::lora_fixture;
namespace rf = basalt::tests::lora_runtime_fixture;
namespace fs = std::filesystem;

// the test geometry: 8 layers, 4 experts, hidden 16, expert width 8, rank 2
static constexpr int64_t NL = 8, E = 4, NE = 16, NF = 8, RANK = 2;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
}
static void check_str(const std::string& got, const std::string& want, const std::string& what) {
    check(got == want, what + " (got '" + got + "', want '" + want + "')");
}
static void check_err(const std::string& err, const std::string& needle, const std::string& what) {
    check(err.find(needle) != std::string::npos, what + " (err '" + err + "' lacks '" + needle + "')");
}

static fx::TensorSpec spec(const std::string& name, const std::string& dtype, std::vector<int64_t> shape,
                           const std::vector<float>& vals) {
    fx::TensorSpec t;
    t.name = name;
    t.dtype = dtype;
    t.shape = std::move(shape);
    t.bytes = rf::payload_of(dtype, vals);
    return t;
}

static std::string tmp_dir() {
    const fs::path d = fs::temp_directory_path() / "basalt_lora_runtime_test";
    fs::create_directories(d);
    return d.string();
}

// ---- 1. key decomposition, both spellings, the wrapper on and off
static void decompose_keys() {
    lri::KeyPart kp;
    std::string err;
    check(lri::decompose_key("base_model.model.model.language_model.layers.3.linear_attn.out_proj.lora_A.weight", NL, kp, err)
              && kp.layer == 3 && kp.is_a && kp.module == "linear_attn.out_proj",
          "VLM spelling, wrapped, lora_A");
    check(lri::decompose_key("model.layers.3.self_attn.o_proj.lora_B.weight", NL, kp, err)
              && kp.layer == 3 && !kp.is_a && kp.module == "self_attn.o_proj",
          "plain spelling, unwrapped, lora_B");
    check(lri::decompose_key("model.language_model.layers.0.mlp.experts.lora_A.weight", NL, kp, err)
              && kp.layer == 0 && kp.module == "mlp.experts",
          "VLM spelling, fused down module");
    check(lri::decompose_key("model.layers.7.mlp.experts.base_layer.lora_B.weight", NL, kp, err)
              && kp.layer == 7 && !kp.is_a && kp.module == "mlp.experts.base_layer",
          "fused gate_up module");
    check(!lri::decompose_key("model.layers.8.self_attn.o_proj.lora_A.weight", NL, kp, err),
          "layer == n_layers refused");
    check_err(err, "8-layer model", "layer bound names the model");
    check(!lri::decompose_key("embeddings.tok_embeddings.lora_A.weight", NL, kp, err), "no layer prefix refused");
    check(!lri::decompose_key("model.layers.3.self_attn.o_proj.lora_magnitude.vector", NL, kp, err),
          "DoRA magnitude refused");
    check(!lri::decompose_key("model.layers.3.self_attn.o_proj.bias", NL, kp, err), "bias refused");
    check(!lri::decompose_key("model.language_model.layers.99999999999999999999.mlp.experts.lora_A.weight", NL, kp, err),
          "absurd layer number refused");
}

// ---- 2. rank/alpha from the header's metadata or the sibling config
static void rank_alpha_sources() {
    std::string err;
    int64_t rank = 0;
    double alpha = 0;
    // strings, as PEFT writes them
    const fs::path d = fs::path(tmp_dir()) / "ra_metadata";
    fs::create_directories(d);
    const std::string st = (d / "adapter_model.safetensors").string();
    std::vector<fx::TensorSpec> ts = {spec("model.layers.0.self_attn.o_proj.lora_A.weight", "BF16", {RANK, 4}, {1, 2, 3, 4})};
    check(fx::write_safetensors(st, ts, "{\"rank\": \"2\", \"alpha\": \"2\"}", err), "metadata file writes");
    std::vector<uint8_t> buf;
    std::map<std::string, li::Entry> entries;
    uint64_t base = 0;
    li::Json md;
    check(li::read_file(st, buf, err) && li::parse_safetensors(buf, entries, base, md, err), "metadata file parses");
    check(li::resolve_rank_alpha(st, md, rank, alpha, err) && rank == 2 && alpha == 2.0,
          "rank/alpha from metadata strings");
    // the sibling config, a fractional alpha kept as written
    const fs::path d2 = fs::path(tmp_dir()) / "ra_config";
    fs::create_directories(d2);
    const std::string st2 = (d2 / "adapter_model.safetensors").string();
    check(fx::write_safetensors(st2, ts, (const std::string*)nullptr, err), "config-path file writes");
    check(rf::write_adapter_config((d2 / "adapter_config.json").string(), {2, 1.5, false, false, false}, err),
          "config writes");
    check(li::read_file(st2, buf, err) && li::parse_safetensors(buf, entries, base, md, err), "config-path file parses");
    check(li::resolve_rank_alpha(st2, md, rank, alpha, err) && rank == 2 && alpha == 1.5,
          "rank/alpha from config, fractional alpha exact");
    // neither source: refused by name
    const fs::path d3 = fs::path(tmp_dir()) / "ra_none";
    fs::create_directories(d3);
    const std::string st3 = (d3 / "adapter_model.safetensors").string();
    check(fx::write_safetensors(st3, ts, (const std::string*)nullptr, err), "bare file writes");
    check(li::read_file(st3, buf, err) && li::parse_safetensors(buf, entries, base, md, err), "bare file parses");
    check(!li::resolve_rank_alpha(st3, md, rank, alpha, err), "no rank/alpha anywhere refused");
    check_err(err, "adapter_config.json", "the refusal names where to put them");
}

// ---- 3. a mixed file collects: dense pairs (VLM keys, wrapped), a fused expert pair, a zero gate_up pair skipped
static void collect_mixed_file() {
    std::string err;
    const fs::path d = fs::path(tmp_dir()) / "collect_mixed";
    fs::create_directories(d);
    const std::string st = (d / "adapter_model.safetensors").string();
    const std::vector<float> av = rf::flat_values(E * RANK * NF, 11u);
    const std::vector<float> bv = rf::flat_values(NE * E * RANK, 22u);
    const std::vector<float> zeros((size_t)E * RANK * NE, 0.0f);
    const std::vector<float> zeros2((size_t)2 * NF * E * RANK, 0.0f);
    std::vector<fx::TensorSpec> ts = {
        spec("base_model.model.model.language_model.layers.2.linear_attn.out_proj.lora_A.weight", "F32", {RANK, 4}, {1, 2, 3, 4}),
        spec("base_model.model.model.language_model.layers.2.linear_attn.out_proj.lora_B.weight", "F32", {8, RANK}, {1, 0, 0, 1, 1, 1, 0, 0}),
        spec("base_model.model.model.language_model.layers.5.self_attn.o_proj.lora_A.weight", "BF16", {RANK, 4}, {1, 2, 3, 4}),
        spec("base_model.model.model.language_model.layers.5.self_attn.o_proj.lora_B.weight", "BF16", {8, RANK}, {1, 0, 0, 1, 1, 1, 0, 0}),
        spec("base_model.model.model.language_model.layers.2.mlp.shared_expert.down_proj.lora_A.weight", "F16", {RANK, 4}, {1, 2, 3, 4}),
        spec("base_model.model.model.language_model.layers.2.mlp.shared_expert.down_proj.lora_B.weight", "F16", {8, RANK}, {1, 0, 0, 1, 1, 1, 0, 0}),
        spec("base_model.model.model.language_model.layers.3.mlp.experts.lora_A.weight", "F32", {E * RANK, NF}, av),
        spec("base_model.model.model.language_model.layers.3.mlp.experts.lora_B.weight", "F32", {NE, E * RANK}, bv),
        spec("base_model.model.model.language_model.layers.3.mlp.experts.base_layer.lora_A.weight", "BF16", {E * RANK, NE}, zeros),
        spec("base_model.model.model.language_model.layers.3.mlp.experts.base_layer.lora_B.weight", "BF16", {2 * NF, E * RANK}, zeros2),
    };
    check(fx::write_safetensors(st, ts, (const std::string*)nullptr, err), "mixed file writes");
    check(rf::write_adapter_config((d / "adapter_config.json").string(), {RANK, 2, false, false, false}, err),
          "mixed config writes");
    std::vector<uint8_t> buf;
    std::map<std::string, li::Entry> entries;
    uint64_t base = 0;
    li::Json md;
    check(li::read_file(st, buf, err) && li::parse_safetensors(buf, entries, base, md, err), "mixed file parses");
    lri::RuntimeAdapter ra;
    const lri::ExpertGeometry geo{E, NE, NF};
    check(lri::collect_runtime(entries, NL, geo, buf, base, ra, err), "mixed file collects");
    check_str(err, "", "no error on the happy path");
    check(ra.dense.size() == 3, "three dense pairs");
    check(ra.dense.count("blk.2.ssm_out.weight") && ra.dense.count("blk.5.attn_output.weight") &&
              ra.dense.count("blk.2.ffn_down_shexp.weight"),
          "canonical names (ssm_out, attn_output, ffn_down_shexp)");
    check(ra.dense.at("blk.2.ssm_out.weight").rule->perm == li::Perm::Cols, "ssm_out keeps the column permutation");
    check(ra.experts.size() == 1 && ra.experts.count({3, false}), "one fused down pair at layer 3");
    check(ra.zero_gate_up_skipped == 1, "the all-zero gate_up pair was skipped and counted");
    check(ra.experts.at({3, false}).a_key.find("layers.3.mlp.experts.lora_A.weight") != std::string::npos,
          "expert A key mapped");
}

// ---- 4. plain spelling without the wrapper collects too
static void collect_plain_no_wrapper() {
    std::string err;
    const fs::path d = fs::path(tmp_dir()) / "collect_plain";
    fs::create_directories(d);
    const std::string st = (d / "adapter_model.safetensors").string();
    std::vector<fx::TensorSpec> ts = {
        spec("model.layers.1.self_attn.q_proj.lora_A.weight", "BF16", {RANK, 4}, {1, 2, 3, 4}),
        spec("model.layers.1.self_attn.q_proj.lora_B.weight", "BF16", {8, RANK}, {1, 0, 0, 1, 1, 1, 0, 0}),
        spec("model.layers.1.mlp.experts.lora_A.weight", "BF16", {E * RANK, NF}, rf::flat_values(E * RANK * NF, 5u)),
        spec("model.layers.1.mlp.experts.lora_B.weight", "BF16", {NE, E * RANK}, rf::flat_values(NE * E * RANK, 6u)),
    };
    check(fx::write_safetensors(st, ts, (const std::string*)nullptr, err), "plain file writes");
    std::vector<uint8_t> buf;
    std::map<std::string, li::Entry> entries;
    uint64_t base = 0;
    li::Json md;
    check(li::read_file(st, buf, err) && li::parse_safetensors(buf, entries, base, md, err), "plain file parses");
    lri::RuntimeAdapter ra;
    const lri::ExpertGeometry geo{E, NE, NF};
    check(lri::collect_runtime(entries, NL, geo, buf, base, ra, err) && ra.dense.count("blk.1.attn_q.weight") &&
              ra.experts.count({1, false}),
          "plain spelling collects dense and expert");
}

// ---- 5. dtype acceptance and the F32/BF16/F16 round trip
static void dtype_roundtrips() {
    std::string err;
    check(lri::runtime_dtype_ok("F32", err) && lri::runtime_dtype_ok("BF16", err) && lri::runtime_dtype_ok("F16", err),
          "F32/BF16/F16 accepted");
    check(!lri::runtime_dtype_ok("Q8_0", err) && !lri::runtime_dtype_ok("F8_E4M3", err), "quantized dtypes refused");
    const std::vector<float> vals = {0.5f, -1.0f, 2.25f, 3.5f, 0.0f, -0.25f};
    for (const char* dt : {"F32", "BF16", "F16"}) {
        li::Entry e;
        e.dtype = dt;
        e.shape = {(int64_t)vals.size()};
        e.begin = 0;
        e.end = (int64_t)(vals.size() * lri::dtype_elem_size(dt));
        std::vector<uint8_t> buf = rf::payload_of(dt, vals);
        std::vector<float> got;
        check(lri::to_fp32(buf, 0, e, got, err), std::string("to_fp32 ") + dt);
        bool same = got.size() == vals.size();
        for (size_t i = 0; same && i < vals.size(); ++i) same = got[i] == vals[i];
        check(same, std::string("round trip exact in ") + dt);
    }
}

// ---- 6. the dense pair check: right shapes per dtype, wrong ones refused by name
static void pair_ok_shapes() {
    std::string err;
    const int64_t in = 4, out = 8;
    for (const char* dt : {"F32", "BF16", "F16"}) {
        const size_t es = (size_t)lri::dtype_elem_size(dt);
        li::Entry ae, be;
        ae.dtype = be.dtype = dt;
        ae.shape = {RANK, in};
        ae.begin = 0;
        ae.end = (int64_t)(es * RANK * in);
        be.shape = {out, RANK};
        be.begin = 0;
        be.end = (int64_t)(es * out * RANK);
        check(lri::runtime_pair_ok("blk.0.x", ae, be, in, out, RANK, err), std::string("pair ok in ") + dt);
        li::Entry bad = ae;
        bad.shape = {in, RANK};   // transposed
        bad.end = (int64_t)(es * in * RANK);
        check(!lri::runtime_pair_ok("blk.0.x", bad, be, in, out, RANK, err), "transposed A refused");
        check_err(err, "expected [rank", "the refusal names the expected shape");
        li::Entry shortb = be;
        shortb.end = be.end - 2;
        check(!lri::runtime_pair_ok("blk.0.x", ae, shortb, in, out, RANK, err), "short B bytes refused");
    }
    li::Entry ae, be;
    ae.dtype = be.dtype = "Q8_0";
    ae.shape = {RANK, in};
    be.shape = {out, RANK};
    check(!lri::runtime_pair_ok("blk.0.x", ae, be, in, out, RANK, err), "quantized dtype refused");
    check_err(err, "F32, BF16 and F16", "the refusal names the accepted set");
    // the overflow guard fires before the byte comparison
    li::Entry huge_ae, huge_be;
    huge_ae.dtype = huge_be.dtype = "F32";
    huge_ae.shape = {1LL << 62, 1LL << 3};
    huge_be.shape = {out, 1LL << 62};
    check(!lri::runtime_pair_ok("blk.0.x", huge_ae, huge_be, 1LL << 3, out, 1LL << 62, err), "overflowing rank refused");
    check_err(err, "overflow", "the refusal says overflow");
}

// ---- 7. the fused pair check reads the geometry: down is n_ff -> n_embd, gate_up n_embd -> 2 * n_ff
static void expert_pair_ok_shapes() {
    std::string err;
    const lri::ExpertGeometry geo{E, NE, NF};
    li::Entry ae, be;
    ae.dtype = be.dtype = "F32";
    ae.shape = {E * RANK, NF};
    ae.begin = 0;
    ae.end = (int64_t)(4 * E * RANK * NF);
    be.shape = {NE, E * RANK};
    be.begin = 0;
    be.end = (int64_t)(4 * NE * E * RANK);
    check(lri::expert_pair_ok("mlp.experts", ae, be, RANK, geo, false, err), "down pair accepted");
    ae.shape = {E * RANK, NE};
    ae.end = (int64_t)(4 * E * RANK * NE);
    be.shape = {2 * NF, E * RANK};
    be.end = (int64_t)(4 * 2 * NF * E * RANK);
    check(lri::expert_pair_ok("mlp.experts.base_layer", ae, be, RANK, geo, true, err), "gate_up pair accepted");
    ae.shape = {E * RANK, NE};   // down with the gate_up's input
    ae.end = (int64_t)(4 * E * RANK * NE);
    be.shape = {NE, E * RANK};
    be.end = (int64_t)(4 * NE * E * RANK);
    check(!lri::expert_pair_ok("mlp.experts", ae, be, RANK, geo, false, err), "swapped geometry refused");
    check_err(err, "expected [n_expert*rank", "the refusal names the fused expectation");
    ae.shape = {(E - 1) * RANK, NF};
    ae.end = (int64_t)(4 * (E - 1) * RANK * NF);
    be.shape = {NE, E * RANK};
    be.end = (int64_t)(4 * NE * E * RANK);
    check(!lri::expert_pair_ok("mlp.experts", ae, be, RANK, geo, false, err), "wrong expert count refused");
}

// ---- 8. the zero check sees every zero spelling and nothing else
static void zero_detection() {
    std::vector<uint8_t> z2(4, 0);            // two BF16/F16 zeros
    z2[2] = 0x00; z2[3] = 0x80;               // -0.0 in the second half
    std::vector<uint8_t> z4(8, 0);
    z4[4] = 0; z4[5] = 0; z4[6] = 0; z4[7] = 0x80;   // -0.0 F32
    std::vector<uint8_t> nz2 = {0x00, 0x00, 0x00, 0x3F};   // 1.0 in BF16
    std::vector<uint8_t> nz4(4, 0);
    nz4[3] = 0x01;
    li::Entry e2, e4;
    e2.dtype = "BF16";
    e2.begin = 0;
    e2.end = 4;
    e4.dtype = "F32";
    e4.begin = 0;
    e4.end = 8;
    check(lri::entry_all_zeros(z2, 0, e2), "BF16 zeros (incl -0)");
    check(lri::entry_all_zeros(z4, 0, e4), "F32 zeros (incl -0)");
    check(!lri::entry_all_zeros(nz2, 0, e2), "one nonzero BF16 element");
    check(!lri::entry_all_zeros(nz4, 0, e4), "one nonzero F32 element");
    e2.end = 3;   // byte count disagrees with the dtype
    check(!lri::entry_all_zeros(z2, 0, e2), "ragged bytes are not zeros");
}

// ---- 9. the fused gather reproduces PEFT's strided column layout exactly
static void fused_gather() {
    // A_f [E, RANK, in=3] row-major: expert e's block is the contiguous rows [e*RANK, (e+1)*RANK)
    std::vector<float> af(24);
    for (int i = 0; i < 24; ++i) af[i] = (float)i;
    for (int64_t e = 0; e < E; ++e) {
        const float* blk = lri::expert_a_block(af.data(), RANK, 3, e);
        check(blk == af.data() + (size_t)e * RANK * 3 && blk[0] == (float)(e * RANK * 3) && blk[5] == (float)(e * RANK * 3 + 5),
              "A block contiguous at expert " + std::to_string(e));
    }
    // B_f [out=5, RANK*E=8]: expert e's element (o, k) lives at column k*E + e
    std::vector<float> bf(40);
    for (int i = 0; i < 40; ++i) bf[i] = (float)i;
    std::vector<float> dst(10);
    lri::gather_expert_b(bf.data(), 5, RANK, 3, E, dst.data());
    bool ok = true;
    for (int64_t o = 0; o < 5 && ok; ++o)
        for (int64_t k = 0; k < RANK && ok; ++k)
            ok = dst[(size_t)o * RANK + k] == bf[(size_t)o * RANK * E + (size_t)k * E + 3];
    check(ok, "B gather reads the strided columns");
    // round trip: per-expert matrices placed into the fused layout come back out unchanged
    std::vector<float> be0 = fx::small_matrix(5, RANK, 77u), be1 = fx::small_matrix(5, RANK, 78u);
    std::vector<float> fused(40, 0.0f);
    for (int64_t o = 0; o < 5; ++o)
        for (int64_t k = 0; k < RANK; ++k) {
            fused[(size_t)o * RANK * E + (size_t)k * E + 0] = be0[(size_t)o * RANK + k];
            fused[(size_t)o * RANK * E + (size_t)k * E + 1] = be1[(size_t)o * RANK + k];
        }
    std::vector<float> back(10);
    lri::gather_expert_b(fused.data(), 5, RANK, 0, E, back.data());
    check(back == be0, "expert 0 round trips through the fused layout");
    lri::gather_expert_b(fused.data(), 5, RANK, 1, E, back.data());
    check(back == be1, "expert 1 round trips through the fused layout");
}

// ---- 10. the references: hand-computed values, then a randomly checked independent implementation
static std::vector<float> independent_apply(const std::vector<float>& a, const std::vector<float>& b, int64_t r,
                                            int64_t in, int64_t out, double scale, const std::vector<float>& x,
                                            const std::vector<float>& y0) {
    // delta first, then its action on x - a different order than the implementation's
    std::vector<double> delta((size_t)out * (size_t)in, 0.0);
    for (int64_t o = 0; o < out; ++o)
        for (int64_t i = 0; i < in; ++i) {
            double s = 0.0;
            for (int64_t k = 0; k < r; ++k) s += (double)b[(size_t)o * r + k] * (double)a[(size_t)k * in + i];
            delta[(size_t)o * in + i] = scale * s;
        }
    std::vector<float> y = y0;
    for (int64_t o = 0; o < out; ++o) {
        double s = 0.0;
        for (int64_t i = 0; i < in; ++i) s += delta[(size_t)o * in + i] * (double)x[i];
        y[o] += (float)s;
    }
    return y;
}

static void references() {
    std::string err;
    (void)err;
    // hand-computed: A = [[1,2],[3,4]], x = [10,100] -> Ax = [210,430]; B all ones, out 2 -> y = 640 each
    std::vector<float> a = {1, 2, 3, 4}, b(4, 1.0f), x = {10, 100}, y = {0, 0};
    lri::apply_delta_reference(a.data(), b.data(), 2, 2, 2, 1.0, x.data(), y.data());
    check(y[0] == 640.0f && y[1] == 640.0f, "apply_delta_reference hand-computed");
    y = {1, 1};
    lri::apply_delta_reference(a.data(), b.data(), 2, 2, 2, 0.5, x.data(), y.data());
    check(y[0] == 321.0f && y[1] == 321.0f, "scale 0.5 and accumulation into a nonzero y");
    // hand-computed expert delta: B_e rows pick A_e's rows
    std::vector<float> ae = {1, 2, 3, 4};
    std::vector<float> be = {1, 0, 0, 1, 1, 1, 0, 1};   // [out=4, r=2]
    std::vector<float> delta;
    lri::expert_delta_reference(ae.data(), be.data(), 2, 2, 4, 1.0, delta);
    const std::vector<float> want = {1, 2, 3, 4, 4, 6, 3, 4};
    check(delta == want, "expert_delta_reference hand-computed");
    // random cross-check against the independent implementation, every dtype-independent value exact
    for (uint32_t seed = 100; seed < 108; ++seed) {
        const int64_t r = 2 + (seed % 3), in = 3 + (seed % 5), out = 4 + (seed % 4);
        std::vector<float> ar = fx::small_matrix(r, in, seed);
        std::vector<float> br = fx::small_matrix(out, r, seed + 1000);
        std::vector<float> xr = fx::small_matrix(1, in, seed + 2000);
        std::vector<float> y0 = fx::small_matrix(1, out, seed + 3000);
        std::vector<float> y = y0;
        lri::apply_delta_reference(ar.data(), br.data(), r, in, out, 1.0, xr.data(), y.data());
        check(y == independent_apply(ar, br, r, in, out, 1.0, xr, y0), "apply matches the independent reference (seed " +
                                                                                               std::to_string(seed) + ")");
        std::vector<float> d1, d2;
        lri::expert_delta_reference(ar.data(), br.data(), r, in, out, 1.0, d1);
        // the independent expert delta: nested loops in the other order
        d2.assign((size_t)out * (size_t)in, 0.0f);
        for (int64_t i = 0; i < in; ++i)
            for (int64_t o = 0; o < out; ++o) {
                double s = 0.0;
                for (int64_t k = 0; k < r; ++k) s += (double)br[(size_t)o * r + k] * (double)ar[(size_t)k * in + i];
                d2[(size_t)o * in + i] = (float)s;
            }
        check(d1 == d2, "expert delta matches the independent reference (seed " + std::to_string(seed) + ")");
    }
}

int main() {
    decompose_keys();
    rank_alpha_sources();
    collect_mixed_file();
    collect_plain_no_wrapper();
    dtype_roundtrips();
    pair_ok_shapes();
    expert_pair_ok_shapes();
    zero_detection();
    fused_gather();
    references();
    std::filesystem::remove_all(fs::temp_directory_path() / "basalt_lora_runtime_test");
    std::printf("%s\n", failures ? "FAILURES" : "all ok");
    return failures ? 1 : 0;
}