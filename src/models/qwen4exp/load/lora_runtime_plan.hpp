// src/models/qwen4exp/load/lora_runtime_plan.hpp - the runtime per-request LoRA's host-only image builder:
// widen every collected pair to FP32, apply the GDN stored-order permutation exactly the way v1's merge does,
// and lay the result out as one contiguous blob plus the engine's fixed slot table. No CUDA, no device: the
// placement side (lora_runtime.cpp) cudaMallocs the blob and the table and turns the slot records' offsets
// into pointers, so everything order- and value-related here is testable without a card.
//
// Why the permutation lives here: the base matmuls consume the pack's STORED order (v1 merges its delta into
// that stored order, and the decode epilogue applies the delta with the same inputs the base matmul used),
// so the adapter's checkpoint-order A/B are permuted once at load - Rows rules permute B's rows through
// gdn_src(j, first, ...), Cols rules permute A's columns through col_src[c] = gdn_src(c, 0, ...) - and the
// epilogue's y += s * B * (A * x) then equals the delta v1's merge_rows added, minus the requantization.
//
// Slot indexing is fixed for the engine: dense slot = rule_idx * n_layers + layer (rule_idx is the position
// in kRules[]), expert slots follow at kRules.size() * n_layers + layer (the routed down delta; a gate_up
// delta is refused non-zero and skipped zero, so it is never a site). The graph captures bake in the
// active slot table's ADDRESS only; switching adapters copies a table in (~21 KB), never re-captures.
#pragma once

#include "lora_runtime_internal.hpp"

#include "basalt/kernels/lora_delta.hpp"
#include "basalt/models/qwen4exp/decode/layout.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora_runtime_plan {

using lora_internal::Entry;
using lora_internal::LoraPair;
using basalt::core::ModelGeometry;
using lora_runtime_internal::ExpertGeometry;
using lora_runtime_internal::RuntimeAdapter;
using lora_runtime_internal::ExpertPair;

// The device-visible slot record and its flags live with the kernels
// (include/basalt/kernels/lora_delta.hpp): ONE definition that the host image and the device epilogue
// kernels agree on by construction. The aliases below keep the plan-side spelling.
using basalt::kernels::LoraSlot;
using RuntimeLoraSlot = basalt::kernels::LoraSlot;

inline constexpr uint32_t kSlotValid = basalt::kernels::kLoraSlotValid;
inline constexpr uint32_t kSlotExpert = basalt::kernels::kLoraSlotExpert;

inline constexpr int64_t runtime_lora_rule_count() { return (int64_t)std::size(lora_internal::kRules); }
/// The engine's slot count: every dense rule at every layer, plus one routed-expert slot per layer.
inline constexpr int64_t runtime_lora_slot_count(int64_t n_layers) {
    return (runtime_lora_rule_count() + 1) * n_layers;
}
inline constexpr int64_t dense_slot_index(int64_t rule_idx, int64_t layer, int64_t n_layers) {
    return rule_idx * n_layers + layer;
}

// The dense rules the decode delta epilogue actually hooks (Phase 2): linear_attn.out_proj -> ssm_out
// (layer_ops.cpp), self_attn.o_proj -> attn_output (layer_run.cpp), mlp.shared_expert.down_proj ->
// ffn_down_shexp (moe_shared). Every other kRules module - q/k/v_proj, in_proj_qkv/z, shared gate/up -
// has no decode hook yet; an adapter targeting one would get a mapped-but-inert slot, so the builder
// refuses it by name (v1 --lora's static merge covers those modules today). The expert tensors hook the
// grouped down path and are not subject to this check.
inline bool runtime_lora_rule_hooked(const lora_internal::ModuleRule& rule) {
    const std::string s = rule.suffix;
    return s == "linear_attn.out_proj" || s == "self_attn.o_proj" || s == "mlp.shared_expert.down_proj";
}

// The index of the rule carrying this module suffix (a kRules name), or -1. The decode hooks name their
// site by the checkpoint module it projects.
inline int64_t runtime_lora_rule_index(const std::string& suffix) {
    for (int64_t i = 0; i < runtime_lora_rule_count(); ++i)
        if (std::string(lora_internal::kRules[(size_t) i].suffix) == suffix) return i;
    return -1;
}

inline constexpr int64_t expert_slot_index(int64_t layer, int64_t n_layers) {
    return runtime_lora_rule_count() * n_layers + layer;
}

/// One tensor pair's place in the blob. At build time the slot record's a_ptr/b_ptr hold BLOB OFFSETS;
/// placement rewrites them to device pointers (d_blob + offset) in place.
struct ImageTensor {
    std::string name;   // the pack's canonical name (dense) or "layer N mlp.experts" (expert)
    int64_t layer = -1;
    int64_t rule_idx = -1;   // dense: position in kRules[]; expert: -1
    bool expert = false;
    int64_t slot = -1;
    uint64_t a_off = 0, a_bytes = 0;
    uint64_t b_off = 0, b_bytes = 0;
    int64_t rank = 0, in = 0, out = 0;
    float scale = 0.0f;
};

struct RuntimeLoraImage {
    std::vector<uint8_t> blob;   // FP32 matrices, each tensor starting 256-byte aligned
    std::vector<ImageTensor> tensors;
    std::vector<RuntimeLoraSlot> slots;   // runtime_lora_slot_count(n_layers) records, invalid ones zero
    int64_t n_layers = 0;
    int64_t rank = 0;
    double alpha = 0;
    float scale = 0;
    uint64_t file_hash = 0;   // filled by the placement layer from the bytes it uploaded (v1 hashes in
                              // lora.cpp, not lora_internal.hpp, for the same reason: the host logic stays
                              // free of the conversation store's dependencies)
    uint64_t bytes() const { return blob.size() + slots.size() * sizeof(RuntimeLoraSlot); }
};

// The start-path coverage check. The builder maps every kRules module and permutes it correctly, but the
// decode epilogue only hooks three of them; an adapter carrying a delta for any other mapped rule would
// start with a silently inert slot - a wrong model, not a smaller one. This names the first offender; the
// load path refuses on it before anything is read or uploaded, and tools/check_lora_adapter.py mirrors
// the refusal so the file is caught before the download.
inline bool runtime_lora_unhooked_targets(const RuntimeLoraImage& img, std::string& err) {
    const int64_t nl = img.n_layers;
    for (int64_t rule = 0; rule < runtime_lora_rule_count(); ++rule) {
        const auto& krule = lora_internal::kRules[(size_t)rule];
        if (runtime_lora_rule_hooked(krule)) continue;
        for (int64_t layer = 0; layer < nl; ++layer) {
            const RuntimeLoraSlot& s = img.slots[(size_t)dense_slot_index(rule, layer, nl)];
            if ((s.flags & kSlotValid) != 0u) {
                err = lora_internal::canonical_name(krule, layer) +
                      ": the runtime decode path has no delta hook for " + krule.suffix +
                      " - the delta would be mapped but inert; load it with v1 --lora (static merge) instead";
                return true;
            }
        }
    }
    return false;
}

inline uint64_t align_up_256(uint64_t n) { return (n + 255u) & ~255ull; }

// ---- the builder. in/out come from the file's own shapes; the pack's tensors are checked against them at
// placement (runtime_pair_ok against the WeightRef's ne0/ne1), so a file whose dense shapes disagree with
// the pack refuses there, by name, before anything lands on the card.
inline bool build_runtime_lora_image(const RuntimeAdapter& ra, const std::map<std::string, Entry>& entries,
                                     const std::vector<uint8_t>& buf, uint64_t data_base, const ModelGeometry& g,
                                     int64_t rank, double alpha, RuntimeLoraImage& img, std::string& err) {
    img = RuntimeLoraImage{};
    img.n_layers = g.n_layers;
    img.rank = rank;
    img.alpha = alpha;
    img.scale = (float)((double)alpha / (double)rank);
    img.slots.assign((size_t)runtime_lora_slot_count(g.n_layers), RuntimeLoraSlot{});
    if (rank <= 0) {
        err = "the adapter's rank is not positive";
        return false;
    }
    if (rank > basalt::kernels::kLoraDeltaMaxRank) {
        err = "the adapter's rank " + std::to_string(rank) + " exceeds the epilogue's shared-memory tile ("
              + std::to_string(basalt::kernels::kLoraDeltaMaxRank) + ")";
        return false;
    }
    if (ra.dense.empty() && ra.experts.empty()) {
        err = "holds no mappable LoRA tensors";
        return false;
    }

    const ExpertGeometry geo{g.n_expert, g.n_embd, g.n_ff};
    auto append = [&](const std::vector<float>& vals) -> uint64_t {
        const uint64_t off = align_up_256(img.blob.size());
        while (img.blob.size() < off) img.blob.push_back(0);
        const uint8_t* p = reinterpret_cast<const uint8_t*>(vals.data());
        img.blob.insert(img.blob.end(), p, p + vals.size() * sizeof(float));
        return off;
    };
    auto widen = [&](const Entry& e, std::vector<float>& out) -> bool {
        if (!lora_runtime_internal::to_fp32(buf, data_base, e, out, err)) return false;
        return true;
    };

    for (const auto& kv : ra.dense) {
        const LoraPair& pr = kv.second;
        const auto ita = entries.find(pr.a_key);
        const auto itb = entries.find(pr.b_key);
        if (ita == entries.end() || itb == entries.end()) {
            err = pr.canonical + ": the collected pair names a tensor the parse does not hold";
            return false;
        }
        const Entry& ae = ita->second;
        const Entry& be = itb->second;
        // The file's own shapes decide in/out/rank here; the dtype, byte-count and overflow checks run on
        // them, and the pack's tensors are checked against the same numbers at placement.
        if (ae.shape.size() != 2 || be.shape.size() != 2) {
            err = pr.canonical + ": A is not 2-D or B is not 2-D";
            return false;
        }
        if (ae.shape[0] != rank || be.shape[1] != rank) {
            err = pr.canonical + ": its A/B matrices carry rank " + std::to_string(ae.shape[0]) + "/" +
                  std::to_string(be.shape[1]) + ", the adapter's rank is " + std::to_string(rank);
            return false;
        }
        const int64_t in = ae.shape[1], out = be.shape[0];
        if (!lora_runtime_internal::runtime_pair_ok(pr.canonical, ae, be, in, out, rank, err)) return false;

        // The stored-order permutation v1's merge applies, on the widened floats.
        int64_t first = 0;
        if (!lora_internal::gdn_order_ok(*pr.rule, g.ssm_k_heads, g.ssm_v_heads, g.ssm_state_size, out, in, first,
                                         err)) {
            err = pr.canonical + ": " + err;
            return false;
        }
        std::vector<float> a_f, b_f;
        if (!widen(ae, a_f) || !widen(be, b_f)) return false;
        std::vector<float> a_p = a_f, b_p = b_f;
        if (pr.rule->perm == lora_internal::Perm::Rows) {
            for (int64_t j = 0; j < out; ++j) {
                const int64_t src = lora_internal::gdn_src(j, first, g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
                for (int64_t k = 0; k < rank; ++k) b_p[(size_t)j * rank + k] = b_f[(size_t)src * rank + k];
            }
        } else if (pr.rule->perm == lora_internal::Perm::Cols) {
            std::vector<int64_t> col_src((size_t)in);
            for (int64_t c = 0; c < in; ++c)
                col_src[(size_t)c] =
                    lora_internal::gdn_src(c, 0, g.ssm_v_heads, g.ssm_k_heads, g.ssm_state_size);
            for (int64_t k = 0; k < rank; ++k)
                for (int64_t c = 0; c < in; ++c)
                    a_p[(size_t)k * in + c] = a_f[(size_t)k * in + (size_t)col_src[(size_t)c]];
        }

        const int64_t rule_idx = pr.rule - lora_internal::kRules;
        const int64_t slot = dense_slot_index(rule_idx, pr.layer, g.n_layers);
        if (img.slots[(size_t)slot].flags & kSlotValid) {
            err = pr.canonical + ": two pairs map to the same slot";
            return false;
        }
        const uint64_t a_off = append(a_p);
        const uint64_t b_off = append(b_p);
        ImageTensor t;
        t.name = pr.canonical;
        t.layer = pr.layer;
        t.rule_idx = rule_idx;
        t.slot = slot;
        t.a_off = a_off;
        t.a_bytes = (uint64_t)a_f.size() * sizeof(float);
        t.b_off = b_off;
        t.b_bytes = (uint64_t)b_f.size() * sizeof(float);
        t.rank = rank;
        t.in = in;
        t.out = out;
        t.scale = img.scale;
        img.tensors.push_back(t);
        RuntimeLoraSlot& s = img.slots[(size_t)slot];
        s.a_ptr = a_off;
        s.b_ptr = b_off;
        s.scale = img.scale;
        s.rank = (uint32_t)rank;
        s.in = (uint32_t)in;
        s.out = (uint32_t)out;
        s.flags = kSlotValid;
    }

    for (const auto& kv : ra.experts) {
        const ExpertPair& ep = kv.second;
        if (ep.gate_up) {
            err = "layer " + std::to_string(ep.layer) + " mlp.experts.base_layer: a gate_up delta is never a site";
            return false;
        }
        const auto ita = entries.find(ep.a_key);
        const auto itb = entries.find(ep.b_key);
        if (ita == entries.end() || itb == entries.end()) {
            err = "layer " + std::to_string(ep.layer) + " mlp.experts: the collected pair names a tensor the parse does not hold";
            return false;
        }
        const Entry& ae = ita->second;
        const Entry& be = itb->second;
        const std::string what = "layer " + std::to_string(ep.layer) + " mlp.experts";
        if (ae.shape.size() != 2 || be.shape.size() != 2 || ae.shape[0] != g.n_expert * rank) {
            err = what + ": its fused A is not [n_expert*rank, n_ff]";
            return false;
        }
        if (!lora_runtime_internal::expert_pair_ok(what, ae, be, rank, geo, false, err)) return false;
        const int64_t in = ae.shape[1], out = be.shape[0];
        std::vector<float> a_f, b_f;
        if (!widen(ae, a_f) || !widen(be, b_f)) return false;
        const int64_t slot = expert_slot_index(ep.layer, g.n_layers);
        if (img.slots[(size_t)slot].flags & kSlotValid) {
            err = what + ": two pairs map to the same slot";
            return false;
        }
        const uint64_t a_off = append(a_f);
        const uint64_t b_off = append(b_f);
        ImageTensor t;
        t.name = what;
        t.layer = ep.layer;
        t.expert = true;
        t.slot = slot;
        t.a_off = a_off;
        t.a_bytes = (uint64_t)a_f.size() * sizeof(float);
        t.b_off = b_off;
        t.b_bytes = (uint64_t)b_f.size() * sizeof(float);
        t.rank = rank;
        t.in = in;
        t.out = out;
        t.scale = img.scale;
        img.tensors.push_back(t);
        RuntimeLoraSlot& s = img.slots[(size_t)slot];
        s.a_ptr = a_off;
        s.b_ptr = b_off;
        s.scale = img.scale;
        s.rank = (uint32_t)rank;
        s.in = (uint32_t)in;
        s.out = (uint32_t)out;
        s.flags = kSlotValid | kSlotExpert;
    }
    return true;
}

// ---- the whole host path: read the file, resolve rank/alpha, collect, build the image. This is what the
// start path calls before anything touches the card. `consumed_buf`, when given, receives the file's bytes:
// the placement layer hashes exactly what it uploads for conversation identity, the way v1's merge hashes
// the bytes it merged (hashing lives with the device I/O, not here - see lora_runtime.cpp).
inline bool plan_runtime_lora(const std::string& path, const ModelGeometry& g, RuntimeLoraImage& img,
                              std::string& err, std::vector<uint8_t>* consumed_buf = nullptr) {
    std::vector<uint8_t> buf;
    if (!lora_internal::read_file(path, buf, err)) return false;
    std::map<std::string, Entry> entries;
    uint64_t data_base = 0;
    basalt::core::Json metadata;   // owned: the parse copies what it finds
    if (!lora_internal::parse_safetensors(buf, entries, data_base, metadata, err)) {
        err = path + ": " + err;
        return false;
    }
    int64_t rank = 0;
    double alpha = 0;
    if (!lora_internal::resolve_rank_alpha(path, metadata, rank, alpha, err)) return false;
    RuntimeAdapter ra;
    const ExpertGeometry geo{g.n_expert, g.n_embd, g.n_ff};
    if (!lora_runtime_internal::collect_runtime(entries, g.n_layers, geo, buf, data_base, ra, err)) {
        // the file's own key names lead most refusals; the whole-file ones read better with the path
        if (err == "holds no mappable LoRA tensors") err = path + ": " + err;
        return false;
    }
    if (!build_runtime_lora_image(ra, entries, buf, data_base, g, rank, alpha, img, err)) return false;
    if (consumed_buf != nullptr) *consumed_buf = std::move(buf);
    return true;
}

}  // namespace basalt::models::qwen4exp::lora_runtime_plan