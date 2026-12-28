// tests/models/qwen4exp/lora_runtime_plan_test.cpp - the runtime LoRA image builder, host only: slot
// indexing, the FP32 widening, the GDN stored-order permutation checked against hand-computed mappings on a
// small custom geometry (so an axis or position slip cannot hide inside a shared helper), expert slots with
// the fused tensors as on disk, blob alignment and sizes, and the whole-file path with its refusals.
#include "lora_runtime_fixture.hpp"

#include "models/qwen4exp/load/lora_runtime_plan.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

namespace lrplan = basalt::models::qwen4exp::lora_runtime_plan;
namespace li = basalt::models::qwen4exp::lora_internal;
namespace fx = basalt::tests::lora_fixture;
namespace rf = basalt::tests::lora_runtime_fixture;
namespace fs = std::filesystem;
using basalt::core::ModelGeometry;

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

// A small custom geometry: GDN k=2, v=4, d=2, so the stored-order maps are hand-computable.
// Rows (in_proj_qkv, first = 2*k*d = 8): out must be first + v*d = 16.
// Cols (ssm_out, first = 0): in must be v*d = 8.
static ModelGeometry small_geometry() {
    ModelGeometry g;
    g.n_layers = 8;
    g.n_expert = 4;
    g.n_embd = 16;
    g.n_ff = 8;
    g.ssm_k_heads = 2;
    g.ssm_v_heads = 4;
    g.ssm_state_size = 2;
    return g;
}

// ---- 1. slot indexing is the engine's contract
static void slot_indexing() {
    check(lrplan::runtime_lora_rule_count() == 10, "ten dense rules");
    check(lrplan::runtime_lora_slot_count(48) == 528, "528 slots at 48 layers");
    check(lrplan::dense_slot_index(0, 0, 48) == 0, "rule 0 layer 0 is slot 0");
    check(lrplan::dense_slot_index(2, 5, 48) == 101, "rule 2 layer 5 is slot 101");
    check(lrplan::expert_slot_index(0, 48) == 480, "expert slots start after the dense rules");
    check(lrplan::expert_slot_index(47, 48) == 527, "the last slot is the top layer's expert");
    check(sizeof(lrplan::RuntimeLoraSlot) == 40, "the slot stride is 40 bytes");
}

// ---- 2. a Perm::None pair widens and lands unchanged, at the right slot and alignment
static void none_perm_identity() {
    std::string err;
    const fs::path d = fs::temp_directory_path() / "lrplan_none";
    fs::create_directories(d);
    const std::string st = (d / "adapter_model.safetensors").string();
    const std::vector<float> av = {1.5f, -2.0f, 3.25f, 0.5f};
    const std::vector<float> bv = {2.0f, 0.0f, -1.5f, 1.0f, 0.5f, -0.25f, 1.0f, 2.0f};
    std::vector<fx::TensorSpec> ts = {
        spec("model.layers.3.self_attn.o_proj.lora_A.weight", "BF16", {2, 2}, av),
        spec("model.layers.3.self_attn.o_proj.lora_B.weight", "BF16", {4, 2}, bv),
    };
    check(fx::write_safetensors(st, ts, "{\"rank\": \"2\", \"alpha\": \"4\"}", err), "file writes");
    lrplan::RuntimeLoraImage img;
    ModelGeometry g = small_geometry();
    check(lrplan::plan_runtime_lora(st, g, img, err), "plans");
    check(err.empty(), "no error");
    check(img.tensors.size() == 1, "one tensor");
    check(img.tensors[0].name == "blk.3.attn_output.weight", "canonical name");
    check(img.tensors[0].slot == lrplan::dense_slot_index(6, 3, 8), "o_proj is rule 6's slot");
    check(img.slots[(size_t)img.tensors[0].slot].flags == lrplan::kSlotValid, "dense slot valid");
    check(img.slots[(size_t)img.tensors[0].slot].scale == 2.0f, "scale is alpha/rank = 2");
    check(img.tensors[0].a_off % 256 == 0 && img.tensors[0].b_off % 256 == 0, "tensor offsets 256-aligned");
    // the widened bytes: BF16 -> FP32, values exact
    std::vector<float> a_wide(img.tensors[0].a_bytes / 4), b_wide(img.tensors[0].b_bytes / 4);
    std::memcpy(a_wide.data(), img.blob.data() + img.tensors[0].a_off, img.tensors[0].a_bytes);
    std::memcpy(b_wide.data(), img.blob.data() + img.tensors[0].b_off, img.tensors[0].b_bytes);
    check(a_wide == av && b_wide == bv, "BF16 widened to the file's exact values");
    fs::remove_all(d);
}

// ---- 3. Rows permutes B's rows through gdn_src(j, first=2*k*d, ...), hand-computed on the small geometry
static void rows_permutation() {
    std::string err;
    const fs::path d = fs::temp_directory_path() / "lrplan_rows";
    fs::create_directories(d);
    const std::string st = (d / "adapter_model.safetensors").string();
    // in_proj_qkv: out = first + v*d = 8 + 4*2 = 16, in = 4, rank 2
    const std::vector<float> av = {1, 2, 3, 4, 5, 6, 7, 8};            // A [2, 4]
    std::vector<float> bv(32);                                          // B [16, 2]
    for (int i = 0; i < 32; ++i) bv[i] = (float)(i % 7) - 3.0f;
    std::vector<fx::TensorSpec> ts = {
        spec("model.layers.1.linear_attn.in_proj_qkv.lora_A.weight", "F32", {2, 4}, av),
        spec("model.layers.1.linear_attn.in_proj_qkv.lora_B.weight", "F32", {16, 2}, bv),
    };
    check(fx::write_safetensors(st, ts, "{\"rank\": \"2\", \"alpha\": \"2\"}", err), "file writes");
    lrplan::RuntimeLoraImage img;
    ModelGeometry g = small_geometry();
    check(lrplan::plan_runtime_lora(st, g, img, err), "plans");
    check(err.empty(), "no error");
    // hand-computed: gdn_src(j, 8, v=4, k=2, d=2) maps stored rows 8..15 to checkpoint rows
    // 8,9,12,13,10,11,14,15 (src_head = (b % k) * (v/k) + b/k with b = (j-8)/2, lane = (j-8)%2).
    const int64_t want_src[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 13, 10, 11, 14, 15};
    std::vector<float> b_perm(32);
    std::memcpy(b_perm.data(), img.blob.data() + img.tensors[0].b_off, 32 * sizeof(float));
    bool ok = true;
    for (int64_t j = 8; j < 16 && ok; ++j)
        for (int64_t k = 0; k < 2 && ok; ++k)
            ok = b_perm[j * 2 + k] == bv[want_src[j] * 2 + k];
    check(ok, "B's rows 8..15 permuted by the hand-computed map");
    // rows below `first` are the identity
    ok = true;
    for (int64_t j = 0; j < 8 && ok; ++j)
        for (int64_t k = 0; k < 2 && ok; ++k)
            ok = b_perm[j * 2 + k] == bv[j * 2 + k];
    check(ok, "rows below first are untouched");
    // A is untouched by a Rows rule
    std::vector<float> a_perm(8);
    std::memcpy(a_perm.data(), img.blob.data() + img.tensors[0].a_off, 8 * sizeof(float));
    check(a_perm == av, "A untouched under Rows");
    fs::remove_all(d);
}

// ---- 4. Cols permutes A's columns through col_src[c] = gdn_src(c, 0, ...), hand-computed
static void cols_permutation() {
    std::string err;
    const fs::path d = fs::temp_directory_path() / "lrplan_cols";
    fs::create_directories(d);
    const std::string st = (d / "adapter_model.safetensors").string();
    // ssm_out: in = v*d = 8, out = 4, rank 2
    std::vector<float> av(16);                                          // A [2, 8]
    for (int i = 0; i < 16; ++i) av[i] = (float)(i % 5) - 2.0f;
    const std::vector<float> bv = {1, 0, 0, 1, 1, 0, 0, 1};            // B [4, 2]
    std::vector<fx::TensorSpec> ts = {
        spec("model.layers.2.linear_attn.out_proj.lora_A.weight", "F32", {2, 8}, av),
        spec("model.layers.2.linear_attn.out_proj.lora_B.weight", "F32", {4, 2}, bv),
    };
    check(fx::write_safetensors(st, ts, "{\"rank\": \"2\", \"alpha\": \"2\"}", err), "file writes");
    lrplan::RuntimeLoraImage img;
    ModelGeometry g = small_geometry();
    check(lrplan::plan_runtime_lora(st, g, img, err), "plans");
    check(err.empty(), "no error");
    // hand-computed: col_src[c] = gdn_src(c, 0, v=4, k=2, d=2) = ((c/2 % 2) * 2 + c/2) * 2 + c%2
    // -> 0,1,4,5,2,3,6,7 for c = 0..7. Stored column c reads checkpoint column col_src[c].
    const int64_t want_src[8] = {0, 1, 4, 5, 2, 3, 6, 7};
    std::vector<float> a_perm(16);
    std::memcpy(a_perm.data(), img.blob.data() + img.tensors[0].a_off, 16 * sizeof(float));
    bool ok = true;
    for (int64_t k = 0; k < 2 && ok; ++k)
        for (int64_t c = 0; c < 8 && ok; ++c)
            ok = a_perm[k * 8 + c] == av[k * 8 + want_src[c]];
    check(ok, "A's columns permuted by the hand-computed map");
    // B is untouched by a Cols rule
    std::vector<float> b_perm(8);
    std::memcpy(b_perm.data(), img.blob.data() + img.tensors[0].b_off, 8 * sizeof(float));
    check(b_perm == bv, "B untouched under Cols");
    fs::remove_all(d);
}

// ---- 5. the fused expert pair lands as the file holds it, at the expert slot, with the expert flag
static void expert_image() {
    std::string err;
    const fs::path d = fs::temp_directory_path() / "lrplan_expert";
    fs::create_directories(d);
    const std::string st = (d / "adapter_model.safetensors").string();
    const int64_t E = 4, RANK = 2, NF = 8, NE = 16;
    const std::vector<float> av = rf::flat_values(E * RANK * NF, 11u);   // A [8, 8]
    const std::vector<float> bv = rf::flat_values(NE * E * RANK, 22u);   // B [16, 8]
    const std::vector<float> zeros((size_t)E * RANK * NE, 0.0f);
    const std::vector<float> zeros2((size_t)2 * NF * E * RANK, 0.0f);
    std::vector<fx::TensorSpec> ts = {
        spec("model.layers.5.mlp.experts.lora_A.weight", "F32", {E * RANK, NF}, av),
        spec("model.layers.5.mlp.experts.lora_B.weight", "F32", {NE, E * RANK}, bv),
        spec("model.layers.5.mlp.experts.base_layer.lora_A.weight", "BF16", {E * RANK, NE}, zeros),
        spec("model.layers.5.mlp.experts.base_layer.lora_B.weight", "BF16", {2 * NF, E * RANK}, zeros2),
    };
    check(fx::write_safetensors(st, ts, "{\"rank\": \"2\", \"alpha\": \"2\"}", err), "file writes");
    lrplan::RuntimeLoraImage img;
    ModelGeometry g = small_geometry();
    check(lrplan::plan_runtime_lora(st, g, img, err), "plans");
    check(err.empty(), "no error");
    check(img.tensors.size() == 1 && img.tensors[0].expert, "the zero gate_up pair left no tensor");
    const int64_t slot = lrplan::expert_slot_index(5, 8);
    check(img.tensors[0].slot == slot, "the expert slot");
    check(img.slots[(size_t)slot].flags == (lrplan::kSlotValid | lrplan::kSlotExpert), "expert flags set");
    check(img.slots[(size_t)slot].in == NF && img.slots[(size_t)slot].out == NE, "down geometry n_ff -> n_embd");
    std::vector<float> a_wide(img.tensors[0].a_bytes / 4), b_wide(img.tensors[0].b_bytes / 4);
    std::memcpy(a_wide.data(), img.blob.data() + img.tensors[0].a_off, img.tensors[0].a_bytes);
    std::memcpy(b_wide.data(), img.blob.data() + img.tensors[0].b_off, img.tensors[0].b_bytes);
    check(a_wide == av && b_wide == bv, "fused tensors land as on disk (F32 exact)");
    fs::remove_all(d);
}

// ---- 6. refusals propagate by name
static void refusals() {
    std::string err;
    const fs::path d = fs::temp_directory_path() / "lrplan_refusals";
    fs::create_directories(d);
    // a rank the file's A contradicts
    const std::string st = (d / "a.safetensors").string();
    check(fx::write_safetensors(st, {spec("model.layers.0.self_attn.o_proj.lora_A.weight", "F32", {3, 4},
                                          rf::flat_values(12, 1u)),
                                     spec("model.layers.0.self_attn.o_proj.lora_B.weight", "F32", {8, 3},
                                          rf::flat_values(24, 2u))},
                                "{\"rank\": \"2\", \"alpha\": \"2\"}", err),
          "rank-mismatch file writes");
    lrplan::RuntimeLoraImage img;
    ModelGeometry g = small_geometry();
    check(!lrplan::plan_runtime_lora(st, g, img, err), "rank mismatch refused");
    check_err(err, "carry rank", "the rank refusal says what disagrees");
    // an expert pair whose geometry disagrees
    const std::string st2 = (d / "b.safetensors").string();
    check(fx::write_safetensors(st2, {spec("model.layers.0.mlp.experts.lora_A.weight", "F32", {8, 4},
                                           rf::flat_values(32, 3u)),   // [E*r, 4] - n_ff is 8, not 4
                                     spec("model.layers.0.mlp.experts.lora_B.weight", "F32", {16, 8},
                                          rf::flat_values(128, 4u))},
                                "{\"rank\": \"2\", \"alpha\": \"2\"}", err),
          "bad-geometry expert file writes");
    check(!lrplan::plan_runtime_lora(st2, g, img, err), "expert geometry refused");
    check_err(err, "expected [n_expert*rank", "the expert refusal names the fused expectation");
    // rslora refuses before the image is built
    rf::write_adapter_config((d / "adapter_config.json").string(), {2, 2, true, false, false}, err);
    check(fx::write_safetensors(st, {spec("model.layers.0.self_attn.o_proj.lora_A.weight", "F32", {2, 4},
                                          rf::flat_values(8, 5u)),
                                     spec("model.layers.0.self_attn.o_proj.lora_B.weight", "F32", {8, 2},
                                          rf::flat_values(16, 6u))},
                                (const std::string*)nullptr, err),
          "rslora-case file writes");
    check(!lrplan::plan_runtime_lora(st, g, img, err), "rslora refused");
    check_err(err, "rslora", "the rslora refusal names the mode");
    // a hand-built adapter carrying a gate_up pair refuses at the builder
    basalt::models::qwen4exp::lora_runtime_internal::RuntimeAdapter ra;
    basalt::models::qwen4exp::lora_runtime_internal::ExpertPair ep;
    ep.layer = 0;
    ep.gate_up = true;
    ep.a_key = "x";
    ep.b_key = "y";
    ra.experts[{0, true}] = ep;
    std::map<std::string, li::Entry> entries;
    std::vector<uint8_t> empty_buf;
    check(!lrplan::build_runtime_lora_image(ra, entries, empty_buf, 0, g, 2, 2.0, img, err),
          "gate_up pair refused at the builder");
    check_err(err, "never a site", "the gate_up refusal says why");
    // A dense pair for a rule the decode epilogue does not hook (q_proj) plans and permutes like any
    // other - the builder's math is generic - but the start-path coverage check refuses it: a mapped
    // but inert slot would be a silently wrong model, not a smaller one.
    const std::string qk = "model.layers.0.self_attn." + std::string("q_proj");
    const fs::path cd = d / "cov";
    fs::create_directories(cd);
    const std::string st3 = (cd / "c.safetensors").string();
    check(fx::write_safetensors(st3, {spec(qk + ".lora_A.weight", "F32", {2, 8}, rf::flat_values(16, 7u)),
                                      spec(qk + ".lora_B.weight", "F32", {16, 2}, rf::flat_values(32, 8u))},
                                "{\"rank\": \"2\", \"alpha\": \"2\"}", err),
          "q_proj file writes");
    lrplan::RuntimeLoraImage img3;
    check(lrplan::plan_runtime_lora(st3, g, img3, err), "q_proj plans");
    std::string cerr;
    check(lrplan::runtime_lora_unhooked_targets(img3, cerr), "unhooked target detected");
    check_err(cerr, "no delta hook for self_attn.q_proj", "the coverage refusal names the module and the way out");
    // an image whose targets are all hooked passes the coverage check
    const std::string okm = "model.layers.0.self_attn." + std::string("o_proj");
    const std::string st4 = (cd / "d.safetensors").string();
    check(fx::write_safetensors(st4, {spec(okm + ".lora_A.weight", "F32", {2, 8}, rf::flat_values(16, 9u)),
                                      spec(okm + ".lora_B.weight", "F32", {16, 2}, rf::flat_values(32, 10u))},
                                "{\"rank\": \"2\", \"alpha\": \"2\"}", err),
          "o_proj file writes");
    lrplan::RuntimeLoraImage img4;
    check(lrplan::plan_runtime_lora(st4, g, img4, err), "o_proj plans");
    cerr.clear();
    check(!lrplan::runtime_lora_unhooked_targets(img4, cerr), "hooked target passes coverage");
    check(cerr.empty(), "no error on the covered path");
    fs::remove_all(d);
}

int main() {
    slot_indexing();
    none_perm_identity();
    rows_permutation();
    cols_permutation();
    expert_image();
    refusals();
    std::printf("%s\n", failures ? "FAILURES" : "all ok");
    return failures ? 1 : 0;
}