// tests/models/qwen4exp/lora_runtime_negative_test.cpp - the runtime per-request LoRA's refusal suite, host only:
// every malformed key, every file shape the loader must turn down by name (unknown modules, expert tensors on a
// dense pack, non-zero gate_up deltas, half pairs, duplicate spellings, empty collections), the pair checks'
// shape/dtype/byte refusals, the config refusals (rslora, DoRA, per-module patterns, broken JSON, unusable
// rank/alpha), and the entry guards against inverted and ragged byte ranges.
#include "lora_runtime_fixture.hpp"

#include "models/qwen4exp/load/lora_runtime_internal.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace lri = basalt::models::qwen4exp::lora_runtime_internal;
namespace li = basalt::models::qwen4exp::lora_internal;
namespace fx = basalt::tests::lora_fixture;
namespace rf = basalt::tests::lora_runtime_fixture;
namespace fs = std::filesystem;

static constexpr int64_t NL = 8, E = 4, NE = 16, NF = 8, RANK = 2;

static int failures = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    if (!ok) ++failures;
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
    const fs::path d = fs::temp_directory_path() / "basalt_lora_runtime_neg_test";
    fs::create_directories(d);
    return d.string();
}

// parses a written file and collects it; returns false (with err) on any refusal, as the tests expect
static bool collect_file(const std::string& st, const std::vector<fx::TensorSpec>& ts,
                         const std::string* metadata, lri::RuntimeAdapter& ra, std::string& err,
                         const lri::ExpertGeometry& geo = {E, NE, NF}) {
    if (!fx::write_safetensors(st, ts, metadata, err)) return false;
    std::vector<uint8_t> buf;
    std::map<std::string, li::Entry> entries;
    uint64_t base = 0;
    li::Json md;
    if (!li::read_file(st, buf, err) || !li::parse_safetensors(buf, entries, base, md, err)) return false;
    return lri::collect_runtime(entries, NL, geo, buf, base, ra, err);
}

// ---- 1. keys that are not adapter tensors are refused by name
static void decompose_refusals() {
    lri::KeyPart kp;
    std::string err;
    check(!lri::decompose_key("", NL, kp, err), "empty key refused");
    check(!lri::decompose_key("model.layers.abc.self_attn.o_proj.lora_A.weight", NL, kp, err), "non-numeric layer refused");
    check_err(err, "not a model.layers.<n>.<module> tensor of this", "the refusal names the expected spelling");
    check(!lri::decompose_key("transformers.model.layers.3.self_attn.o_proj.lora_A.weight", NL, kp, err),
          "unknown wrapper prefix refused");
    check(!lri::decompose_key("model.layers.3.self_attn.o_proj.weight", NL, kp, err), "bare weight refused");
    check_err(err, "is not a lora_A/lora_B tensor", "the refusal names what is accepted");
    check(!lri::decompose_key("model.layers.3.self_attn.o_proj.lora_A.bias", NL, kp, err), "lora_A.bias refused");
    check(!lri::decompose_key("model.layers.-1.self_attn.o_proj.lora_A.weight", NL, kp, err), "negative layer refused");
    check(!lri::decompose_key("model.layers.3.self_attn.q_norm.lora_A.weight", NL, kp, err) == false,
          "q_norm decomposes (module check happens at collection)");
}

// ---- 2. files the loader must turn down, each by its own message
static void collect_refusals() {
    std::string err;
    lri::RuntimeAdapter ra;
    const lri::ExpertGeometry geo{E, NE, NF};
    const lri::ExpertGeometry dense_geo{0, NE, NF};

    // an empty file
    const fs::path d = fs::path(tmp_dir()) / "empty";
    fs::create_directories(d);
    check(!collect_file((d / "a.safetensors").string(), {}, nullptr, ra, err), "empty file refused");
    check_err(err, "holds no tensors", "the empty refusal names the cause");

    // a file with weights but no adapter tensors at all
    const fs::path d2 = fs::path(tmp_dir()) / "plain";
    fs::create_directories(d2);
    check(!collect_file((d2 / "a.safetensors").string(),
                        {spec("model.layers.0.self_attn.q_proj.weight", "BF16", {NE, NE}, rf::flat_values(NE * NE, 1u))},
                        nullptr, ra, err),
          "file without adapter tensors refused");
    check_err(err, "is not a lora_A/lora_B tensor", "the no-adapter refusal names the cause");

    // an unknown module: q_norm is no merge target
    const fs::path d3 = fs::path(tmp_dir()) / "unknown_module";
    fs::create_directories(d3);
    check(!collect_file((d3 / "a.safetensors").string(),
                        {spec("model.layers.0.self_attn.q_norm.lora_A.weight", "F32", {RANK, 4}, {1, 2, 3, 4}),
                         spec("model.layers.0.self_attn.q_norm.lora_B.weight", "F32", {NE, RANK}, rf::flat_values(NE * RANK, 2u))},
                        nullptr, ra, err),
          "unknown module refused");
    check_err(err, "is not a runtime merge target", "the unknown-module refusal names the module rule set");

    // expert tensors on a dense pack
    const fs::path d4 = fs::path(tmp_dir()) / "dense_pack";
    fs::create_directories(d4);
    check(!collect_file((d4 / "a.safetensors").string(),
                        {spec("model.layers.0.mlp.experts.lora_A.weight", "F32", {E * RANK, NF}, rf::flat_values(E * RANK * NF, 3u)),
                         spec("model.layers.0.mlp.experts.lora_B.weight", "F32", {NE, E * RANK}, rf::flat_values(NE * E * RANK, 4u))},
                        nullptr, ra, err, dense_geo),
          "expert tensors on a dense pack refused");
    check_err(err, "the pack has no routed experts", "the dense-pack refusal names the geometry");

    // a non-zero gate_up delta
    const fs::path d5 = fs::path(tmp_dir()) / "nonzero_gate_up";
    fs::create_directories(d5);
    check(!collect_file((d5 / "a.safetensors").string(),
                        {spec("model.layers.0.mlp.experts.base_layer.lora_A.weight", "BF16", {E * RANK, NE},
                                                  rf::flat_values(E * RANK * NE, 5u)),
                         spec("model.layers.0.mlp.experts.base_layer.lora_B.weight", "BF16", {2 * NF, E * RANK},
                                                  rf::flat_values(2 * NF * E * RANK, 6u))},
                        nullptr, ra, err),
          "non-zero gate_up refused");
    check_err(err, "holds a non-zero gate_up LoRA", "the gate_up refusal names the restriction");

    // half pairs: dense A without B, expert down A without B, gate_up B without A
    const std::vector<float> av = rf::flat_values(E * RANK * NF, 7u);
    const std::vector<float> bv = rf::flat_values(NE * E * RANK, 8u);
    const std::vector<float> gz = rf::flat_values(E * RANK * NE, 0u);
    const std::vector<float> gzero((size_t)2 * NF * E * RANK, 0.0f);
    const fs::path d6 = fs::path(tmp_dir()) / "half_pairs";
    fs::create_directories(d6);
    check(!collect_file((d6 / "a.safetensors").string(),
                        {spec("model.layers.1.self_attn.o_proj.lora_A.weight", "F32", {RANK, 4}, {1, 2, 3, 4})},
                        nullptr, ra, err),
          "dense A without B refused");
    check_err(err, "lora_A but no lora_B", "the half-pair refusal says which half is missing");
    check(!collect_file((d6 / "b.safetensors").string(),
                        {spec("model.layers.2.mlp.experts.lora_A.weight", "F32", {E * RANK, NF}, av)}, nullptr, ra, err),
          "expert A without B refused");
    check_err(err, "mlp.experts:", "the expert half-pair refusal names the module");
    check(!collect_file((d6 / "c.safetensors").string(),
                        {spec("model.layers.3.mlp.experts.base_layer.lora_B.weight", "BF16", {2 * NF, E * RANK}, gzero)},
                        nullptr, ra, err),
          "gate_up B without A refused");
    check_err(err, "base_layer", "the gate_up half-pair refusal names the module");

    // both spellings of the same module in one file: two lora_A tensors for one canonical name
    const fs::path d7 = fs::path(tmp_dir()) / "duplicate_spellings";
    fs::create_directories(d7);
    check(!collect_file((d7 / "a.safetensors").string(),
                        {spec("model.layers.3.self_attn.o_proj.lora_A.weight", "F32", {RANK, 4}, {1, 2, 3, 4}),
                         spec("model.language_model.layers.3.self_attn.o_proj.lora_A.weight", "F32", {RANK, 4}, {1, 2, 3, 4}),
                         spec("model.layers.3.self_attn.o_proj.lora_B.weight", "F32", {NE, RANK}, rf::flat_values(NE * RANK, 9u)),
                         spec("model.language_model.layers.3.self_attn.o_proj.lora_B.weight", "F32", {NE, RANK},
                                                  rf::flat_values(NE * RANK, 10u))},
                        nullptr, ra, err),
          "duplicate spellings of one module refused");
    check_err(err, "two lora_A tensors map to the same", "the duplicate refusal names the collision");
}

// ---- 3. the pair checks refuse wrong shapes, wrong dtypes and ragged bytes
static void pair_refusals() {
    std::string err;
    const int64_t in = 4, out = 8;
    li::Entry ae, be;
    ae.dtype = be.dtype = "F32";
    ae.shape = {RANK, in};
    ae.begin = 0;
    ae.end = (int64_t)(4 * RANK * in);
    be.shape = {out, RANK};
    be.begin = 0;
    be.end = (int64_t)(4 * out * RANK);
    li::Entry bad_a = ae;
    bad_a.shape = {3, in};   // rank 3 against a requested rank 2
    bad_a.end = (int64_t)(4 * 3 * in);
    check(!lri::runtime_pair_ok("blk.0.x", bad_a, be, in, out, RANK, err), "A with the wrong rank refused");
    check_err(err, "A is [", "the A refusal shows the expected shape");
    li::Entry bad_b = be;
    bad_b.shape = {7, RANK};
    bad_b.end = (int64_t)(4 * 7 * RANK);
    check(!lri::runtime_pair_ok("blk.0.x", ae, bad_b, in, out, RANK, err), "B with the wrong out refused");
    check_err(err, "B is [", "the B refusal shows the expected shape");
    li::Entry ragged = ae;
    ragged.end = ae.end - 2;
    check(!lri::runtime_pair_ok("blk.0.x", ragged, be, in, out, RANK, err), "ragged A bytes refused");
    check_err(err, "byte sizes disagree", "the ragged refusal names the byte check");
    li::Entry mixed = ae;
    mixed.dtype = "BF16";
    mixed.end = (int64_t)(2 * RANK * in);
    check(!lri::runtime_pair_ok("blk.0.x", mixed, be, in, out, RANK, err), "mixed A/B dtypes refused");
    check_err(err, "its A/B matrices are", "the mixed-dtype refusal names both");

    // the fused check reads its geometry strictly
    const lri::ExpertGeometry geo{E, NE, NF};
    li::Entry fe_a, fe_b;
    fe_a.dtype = fe_b.dtype = "F32";
    fe_a.shape = {E * RANK, NE};
    fe_a.begin = 0;
    fe_a.end = (int64_t)(4 * E * RANK * NE);
    fe_b.shape = {2 * NF, E * RANK};
    fe_b.begin = 0;
    fe_b.end = (int64_t)(4 * 2 * NF * E * RANK);
    li::Entry wrong_out = fe_b;
    wrong_out.shape = {NF, E * RANK};   // gate_up's B must be 2 * n_ff tall
    wrong_out.end = (int64_t)(4 * NF * E * RANK);
    check(!lri::expert_pair_ok("mlp.experts.base_layer", fe_a, wrong_out, RANK, geo, true, err),
          "gate_up B with the wrong out refused");
    check_err(err, "B is [", "the gate_up B refusal shows the expected shape");
    li::Entry ragged_fe = fe_a;
    ragged_fe.end = fe_a.end - 4;
    check(!lri::expert_pair_ok("mlp.experts.base_layer", ragged_fe, fe_b, RANK, geo, true, err),
          "ragged fused A bytes refused");
    check_err(err, "byte sizes disagree", "the ragged fused refusal names the byte check");
    li::Entry q_fe = fe_a;
    q_fe.dtype = q_fe.dtype = "F8_E4M3";
    q_fe.end = (int64_t)fe_a.shape[0] * fe_a.shape[1];   // one byte each
    li::Entry q_fe_b = fe_b;
    q_fe_b.dtype = "F8_E4M3";
    q_fe_b.end = (int64_t)fe_b.shape[0] * fe_b.shape[1];
    check(!lri::expert_pair_ok("mlp.experts.base_layer", q_fe, q_fe_b, RANK, geo, true, err),
          "F8 pair refused");
    check_err(err, "its A/B matrices are", "the F8 refusal names the accepted set");
}

// ---- 4. the sibling config and the header metadata refuse what v1 cannot merge
static void config_refusals() {
    std::string err;
    int64_t rank = 0;
    double alpha = 0;
    const std::vector<fx::TensorSpec> ts = {
        spec("model.layers.0.self_attn.o_proj.lora_A.weight", "BF16", {RANK, 4}, {1, 2, 3, 4}),
    };
    const fs::path base = fs::path(tmp_dir()) / "config_refusals";
    fs::create_directories(base);
    const std::string st = (base / "adapter_model.safetensors").string();
    check(fx::write_safetensors(st, ts, (const std::string*)nullptr, err), "config-refusal file writes");
    std::vector<uint8_t> buf;
    std::map<std::string, li::Entry> entries;
    uint64_t data_base = 0;
    li::Json md;
    check(li::read_file(st, buf, err) && li::parse_safetensors(buf, entries, data_base, md, err), "file parses");

    struct Case {
        const char* name;
        std::string json;
        const char* needle;
    };
    const std::vector<Case> cases = {
        {"rslora", R"({"r": 2, "lora_alpha": 2, "use_rslora": true})", "scales the delta with rslora"},
        {"DoRA", R"({"r": 2, "lora_alpha": 2, "use_dora": true})", "scales the delta with DoRA"},
        {"alpha_pattern", R"({"r": 2, "lora_alpha": 2, "alpha_pattern": {"a": 4}})", "per-module patterns are refused"},
        {"rank_pattern", R"({"r": 2, "lora_alpha": 2, "rank_pattern": {"a": 4}})", "per-module patterns are refused"},
        {"broken JSON", "{not json", "adapter_config.json: "},
    };
    for (const Case& c : cases) {
        {
            std::ofstream f((base / "adapter_config.json").string(), std::ios::binary | std::ios::trunc);
            f << c.json;
        }
        check(!li::resolve_rank_alpha(st, md, rank, alpha, err), std::string("config refuses ") + c.name);
        check_err(err, c.needle, std::string("the ") + c.name + " refusal says why");
    }
    fs::remove(base / "adapter_config.json");

    // metadata that cannot yield usable numbers
    const std::vector<std::pair<std::string, const char*>> bad_meta = {
        {"{\"rank\": \"abc\", \"alpha\": \"2\"}", "lacks a usable rank/alpha"},
        {"{\"rank\": \"2\", \"alpha\": \"abc\"}", "lacks a usable rank/alpha"},
        {"{}", "lacks a usable rank/alpha"},
    };
    for (const auto& [meta, needle] : bad_meta) {
        li::Json m;
        std::string merr;
        check(basalt::core::parse_json(meta.c_str(), meta.size(), m, merr), "bad metadata parses as JSON");
        check(!li::resolve_rank_alpha(st, m, rank, alpha, err), "metadata refuses unusable numbers");
        check_err(err, needle, "the metadata refusal says why");
    }
}

// ---- 5. the entry guards: inverted ranges, unknown dtypes, ragged bytes
static void entry_guards() {
    std::string err;
    std::vector<uint8_t> buf(16, 0);
    li::Entry e;
    e.dtype = "F32";
    e.begin = 8;
    e.end = 4;   // inverted
    std::vector<float> out;
    check(!lri::to_fp32(buf, 0, e, out, err), "inverted range refused");
    check_err(err, "byte range is inverted", "the inverted refusal says why");
    e.dtype = "Q8_0";
    e.begin = 0;
    e.end = 8;
    check(!lri::to_fp32(buf, 0, e, out, err), "unknown dtype refused");
    check_err(err, "dtype Q8_0", "the dtype refusal names it");
    e.dtype = "F32";
    e.end = 7;   // not a multiple of 4
    check(!lri::to_fp32(buf, 0, e, out, err), "ragged bytes refused");
    check_err(err, "byte count does not match", "the ragged refusal says why");
    e.end = 4;
    check(!lri::entry_all_zeros(buf, 0, e) == false, "plain zeros read as zeros");
    e.end = 3;
    check(!lri::entry_all_zeros(buf, 0, e), "ragged zeros are not zeros");
    e.dtype = "";
    e.end = 4;
    check(!lri::entry_all_zeros(buf, 0, e), "unknown dtype is not zeros");
    e.dtype = "F32";
    e.begin = 8;
    e.end = 4;
    check(!lri::entry_all_zeros(buf, 0, e), "inverted range is not zeros");
}

int main() {
    decompose_refusals();
    collect_refusals();
    pair_refusals();
    config_refusals();
    entry_guards();
    std::filesystem::remove_all(fs::temp_directory_path() / "basalt_lora_runtime_neg_test");
    std::printf("%s\n", failures ? "FAILURES" : "all ok");
    return failures ? 1 : 0;
}