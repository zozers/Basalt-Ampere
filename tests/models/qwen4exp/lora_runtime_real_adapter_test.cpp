// tests/models/qwen4exp/lora_runtime_real_adapter_test.cpp - Tier 1: run the REAL Heretic adapter
// (nchapman/Qwen4-35B-A3B-Heretic-LoRA) through the runtime loader's host path and verify the delta the
// decode epilogue would apply is byte-for-byte the delta the adapter specifies. Host only; skips (exit 0)
// when the weights are absent, so it is safe to register unconditionally.
//
// The adapter is BF16, r=2, lora_alpha=2 (scale 1.0), extracted against the BF16 Qwen4-35B-A3B base. It
// carries 93 projections over layers 9-39: 62 dense - 23 linear_attn.out_proj (Perm::Cols), 8
// self_attn.o_proj (Perm::None), 31 mlp.shared_expert.down_proj (Perm::None) - and 31 fused routed-expert
// down pairs. The three dense modules are exactly the ones the verify epilogue hooks.
//
// Geometry is the engine's own Qwen4-35B-A3B assertion (load/memory_plan.cpp:532): n_layers=40, n_embd=2048,
// n_ff=512, n_expert=256, ssm_k_heads=16, ssm_v_heads=32, ssm_state_size=128.
//
// The test drives the same five steps plan_runtime_lora does (read, parse, resolve rank/alpha, collect,
// build) rather than calling it directly, because comparing the placed blob against the file's original
// tensors needs the collected adapter, the parsed entries and the raw bytes in hand.
//
// Inputs (skips if the weights are missing):
//   BASALT_LORA_REAL_ADAPTER  path to adapter_model.safetensors
//                             (default /tmp/heretic.safetensors, then ./heretic.safetensors)
//   BASALT_LORA_REAL_CONFIG   path to its adapter_config.json (default: a sibling adapter_config.json,
//                             else a {r:2, alpha:2} fixture - the runtime loader reads only r/alpha)

#include "models/qwen4exp/load/lora_runtime_plan.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace lrplan = basalt::models::qwen4exp::lora_runtime_plan;
namespace lri = basalt::models::qwen4exp::lora_runtime_internal;
namespace li = basalt::models::qwen4exp::lora_internal;
namespace fs = std::filesystem;
using basalt::core::ModelGeometry;

static int failures = 0;
static int checks = 0;
static void check(bool ok, const std::string& what) {
    std::printf("%s   %s\n", ok ? "ok" : "FAIL", what.c_str());
    ++checks;
    if (!ok) ++failures;
}

// The engine's Qwen4-35B-A3B geometry (load/memory_plan.cpp's own assertion for this model).
static ModelGeometry qwen4_35b_a3b() {
    ModelGeometry g;
    g.n_layers = 40;
    g.n_embd = 2048;
    g.n_ff = 512;
    g.n_expert = 256;
    g.ssm_k_heads = 16;
    g.ssm_v_heads = 32;
    g.ssm_state_size = 128;
    return g;
}

static std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v && *v) ? std::string(v) : fallback;
}

// Widen a file tensor to FP32 with the engine's own converter - the same one the builder uses - so the
// comparison is against exactly what the loader saw, not an independent (and possibly divergent) reader.
static bool widen(const std::vector<uint8_t>& buf, uint64_t data_base, const li::Entry& e, std::vector<float>& out,
                  std::string& err) {
    if (!lri::to_fp32(buf, data_base, e, out, err)) return false;
    return true;
}

int main() {
    const std::string adapter = env_or("BASALT_LORA_REAL_ADAPTER", "/tmp/heretic.safetensors");
    if (!fs::exists(adapter)) {
        const std::string local = "heretic.safetensors";
        if (!fs::exists(local)) {
            std::printf("skipped: no real adapter at '%s' (set BASALT_LORA_REAL_ADAPTER)\n", adapter.c_str());
            return 0;
        }
    }
    const std::string adapter_path = fs::exists(adapter) ? adapter : "heretic.safetensors";

    // Stage the file where resolve_rank_alpha can find a sibling adapter_config.json. The real weights are
    // symlinked (no 82 MB copy); the config comes from BASALT_LORA_REAL_CONFIG, else a sibling, else a
    // {r:2, alpha:2} fixture (the runtime loader reads only r/alpha; the real config carries those).
    const fs::path tmp = fs::temp_directory_path() / "basalt_lora_real_adapter";
    fs::remove_all(tmp);
    fs::create_directories(tmp);
    const fs::path staged = tmp / "adapter_model.safetensors";
    fs::create_symlink(fs::absolute(adapter_path), staged);

    std::string config_src = env_or("BASALT_LORA_REAL_CONFIG", "");
    if (config_src.empty()) {
        const fs::path sibling = fs::path(adapter_path).parent_path() / "adapter_config.json";
        config_src = fs::exists(sibling) ? sibling.string() : std::string();
    }
    if (!config_src.empty() && fs::exists(config_src)) {
        fs::copy_file(config_src, tmp / "adapter_config.json", fs::copy_options::overwrite_existing);
        std::printf("using real config: %s\n", config_src.c_str());
    } else {
        std::ofstream(tmp / "adapter_config.json") << "{\"r\": 2, \"lora_alpha\": 2}";
        std::printf("using fixture config {r:2, alpha:2} (set BASALT_LORA_REAL_CONFIG for the real one)\n");
    }

    const ModelGeometry g = qwen4_35b_a3b();
    std::string err;

    // ---- the five host steps, as plan_runtime_lora runs them
    std::vector<uint8_t> buf;
    check(li::read_file(staged.string(), buf, err), "the real adapter reads");
    std::map<std::string, li::Entry> entries;
    uint64_t data_base = 0;
    basalt::core::Json md;
    check(li::parse_safetensors(buf, entries, data_base, md, err), "the real adapter parses");
    check(entries.size() == 186, "186 tensors in the file (got " + std::to_string(entries.size()) + ")");

    int64_t rank = 0;
    double alpha = 0;
    check(li::resolve_rank_alpha(staged.string(), md, rank, alpha, err), "rank/alpha resolve");
    check(rank == 2, "rank is 2 (got " + std::to_string(rank) + ")");
    check(alpha == 2.0, "alpha is 2 (got " + std::to_string(alpha) + ")");

    lri::RuntimeAdapter ra;
    const lri::ExpertGeometry geo{g.n_expert, g.n_embd, g.n_ff};
    check(lri::collect_runtime(entries, g.n_layers, geo, buf, data_base, ra, err), "the real adapter collects");
    check(ra.dense.size() == 62, "62 dense pairs (got " + std::to_string(ra.dense.size()) + ")");
    check(ra.experts.size() == 31, "31 fused expert pairs (got " + std::to_string(ra.experts.size()) + ")");

    lrplan::RuntimeLoraImage img;
    check(lrplan::build_runtime_lora_image(ra, entries, buf, data_base, g, rank, alpha, img, err),
          "the real adapter builds an image");
    if (failures) {
        std::printf("FAILURES (early)\n");
        return 1;
    }

    // ---- image-level facts
    check(img.n_layers == 40, "image n_layers 40");
    check(img.rank == 2, "image rank 2");
    check(img.scale == 1.0f, "scale is alpha/rank = 1.0 (got " + std::to_string(img.scale) + ")");
    check(img.tensors.size() == 93, "93 placed tensors (got " + std::to_string(img.tensors.size()) + ")");

    int64_t n_valid = 0, n_dense = 0, n_expert = 0, n_out = 0, n_o = 0, n_shexp = 0;
    for (const auto& s : img.slots)
        if ((s.flags & lrplan::kSlotValid) != 0u) ++n_valid;
    check(n_valid == 93, "93 valid slots (got " + std::to_string(n_valid) + ")");

    // ---- per-tensor: slot indexing, flags, scale, and the placed values vs the file's
    const int64_t rule_out = lrplan::runtime_lora_rule_index("linear_attn.out_proj");
    const int64_t rule_o = lrplan::runtime_lora_rule_index("self_attn.o_proj");
    const int64_t rule_shexp = lrplan::runtime_lora_rule_index("mlp.shared_expert.down_proj");

    bool all_slot_idx = true, all_flags = true, all_scale = true, layers_ok = true;
    bool expert_exact = true, none_exact = true, cols_exact = true;
    std::string first_bad;

    for (const auto& t : img.tensors) {
        if (t.layer < 9 || t.layer > 39) layers_ok = false;

        if (t.expert) {
            ++n_expert;
            if (t.slot != lrplan::expert_slot_index(t.layer, 40)) all_slot_idx = false;
            if (img.slots[t.slot].flags != (lrplan::kSlotValid | lrplan::kSlotExpert)) all_flags = false;
            if (img.slots[t.slot].scale != 1.0f) all_scale = false;
            // the fused expert tensors land exactly as on disk: widen the file's pair, compare bit for bit
            auto it = ra.experts.find({t.layer, false});
            if (it == ra.experts.end()) { expert_exact = false; first_bad = "expert layer " + std::to_string(t.layer) + " missing"; continue; }
            std::vector<float> fa, fb, pa, pb;
            li::Entry ae = entries.at(it->second.a_key), be = entries.at(it->second.b_key);
            if (!widen(buf, data_base, ae, fa, err) || !widen(buf, data_base, be, fb, err)) { expert_exact = false; continue; }
            pa.assign(t.a_bytes / 4, 0.0f);
            pb.assign(t.b_bytes / 4, 0.0f);
            std::memcpy(pa.data(), img.blob.data() + t.a_off, t.a_bytes);
            std::memcpy(pb.data(), img.blob.data() + t.b_off, t.b_bytes);
            if (pa != fa || pb != fb) { expert_exact = false; if (first_bad.empty()) first_bad = "expert layer " + std::to_string(t.layer); }
            continue;
        }

        ++n_dense;
        if (t.rule_idx == rule_out) ++n_out;
        else if (t.rule_idx == rule_o) ++n_o;
        else if (t.rule_idx == rule_shexp) ++n_shexp;
        if (t.slot != lrplan::dense_slot_index(t.rule_idx, t.layer, 40)) all_slot_idx = false;
        if (img.slots[t.slot].flags != lrplan::kSlotValid) all_flags = false;
        if (img.slots[t.slot].scale != 1.0f) all_scale = false;

        // the file's pair for this canonical name
        auto dit = ra.dense.find(t.name);
        if (dit == ra.dense.end()) { none_exact = false; first_bad = "dense " + t.name + " not collected"; continue; }
        li::Entry ae = entries.at(dit->second.a_key), be = entries.at(dit->second.b_key);
        std::vector<float> fa, fb, pa, pb;
        if (!widen(buf, data_base, ae, fa, err) || !widen(buf, data_base, be, fb, err)) { none_exact = false; continue; }
        pa.assign(t.a_bytes / 4, 0.0f);
        pb.assign(t.b_bytes / 4, 0.0f);
        std::memcpy(pa.data(), img.blob.data() + t.a_off, t.a_bytes);
        std::memcpy(pb.data(), img.blob.data() + t.b_off, t.b_bytes);

        if (t.rule_idx == rule_out) {
            // Perm::Cols: A's columns permuted by col_src[c] = gdn_src(c, 0, v=32, k=16, d=128); B untouched.
            const int64_t in = t.in;
            bool ok = pb == fb;  // B unchanged
            for (int64_t k = 0; k < t.rank && ok; ++k)
                for (int64_t c = 0; c < in && ok; ++c) {
                    const int64_t src = li::gdn_src(c, 0, g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
                    ok = (pa[k * in + c] == fa[k * in + src]);
                }
            if (!ok) { cols_exact = false; if (first_bad.empty()) first_bad = "out_proj layer " + std::to_string(t.layer); }
        } else {
            // Perm::None (o_proj, shared_expert.down): A and B land unchanged.
            if (pa != fa || pb != fb) { none_exact = false; if (first_bad.empty()) first_bad = t.name; }
        }
    }

    check(layers_ok, "every placed tensor is on layer 9..39");
    check(all_slot_idx, "every slot index matches the engine contract");
    check(all_flags, "dense slots valid, expert slots valid|expert");
    check(all_scale, "every slot scale is 1.0");
    check(n_out == 23, "23 out_proj slots (got " + std::to_string(n_out) + ")");
    check(n_o == 8, "8 o_proj slots (got " + std::to_string(n_o) + ")");
    check(n_shexp == 31, "31 shared_expert.down slots (got " + std::to_string(n_shexp) + ")");
    check(n_expert == 31, "31 expert slots (got " + std::to_string(n_expert) + ")");
    check(expert_exact, "the 31 fused expert A/B land byte-exact as on disk" + (first_bad.empty() ? std::string() : " (first bad: " + first_bad + ")"));
    check(none_exact, "the 39 Perm::None dense A/B land byte-exact as on disk" + (first_bad.empty() ? std::string() : " (first bad: " + first_bad + ")"));
    check(cols_exact, "the 23 out_proj A columns match the gdn_src Cols permutation, B untouched" + (first_bad.empty() ? std::string() : " (first bad: " + first_bad + ")"));

    // ---- the start-path coverage check: every target is hooked, so nothing is mapped-but-inert
    std::string cerr;
    check(!lrplan::runtime_lora_unhooked_targets(img, cerr), "all targets are hooked (coverage check passes)");

    fs::remove_all(tmp);
    std::printf("%s (%d checks)\n", failures ? "FAILURES" : "all ok", checks);
    return failures ? 1 : 0;
}