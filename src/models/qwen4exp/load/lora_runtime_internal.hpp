// src/models/qwen4exp/load/lora_runtime_internal.hpp - the runtime per-request LoRA's parsing, validation and
// arithmetic, host-only, on the same boundary as lora_internal.hpp: lora_runtime.cpp is the device side around
// these, and the tests under tests/models/qwen4exp include this header directly and never touch a GPU.
//
// What differs from the v1 static merge (--lora, lora_internal.hpp): checkpoint keys under either
// model.layers. or model.language_model.layers. are accepted (adapters built from the VLM checkpoint write
// the latter), A/B matrices merge from F32, BF16 or F16, and PEFT's fused routed-expert tensors
// (target_parameters on mlp.experts) are collected with their stacked layout. The module rules, the GDN
// stored-order map, the safetensors reader and the rank/alpha resolution are v1's, reused unchanged.
//
// The fused layout is PEFT's (peft's lora layer get_delta_weight for a 3d parameter): lora_A is
// nn.Linear(in, r * n_expert), so its weight [r * E, in] holds expert e's [r, in] block in the contiguous
// rows [e * r, (e + 1) * r); lora_B is nn.Linear(r * n_expert, out), so its weight [out, r * E] holds
// expert e's [out, r] matrix strided - element (o, k) at column k * E + e. The gather below reproduces
// that slice exactly; a contiguous-block reading of B would silently misapply every expert but the first.
#pragma once

#include "lora_internal.hpp"

#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp::lora_runtime_internal {

using lora_internal::Entry;
using lora_internal::LoraPair;

// ---- the dtypes a runtime adapter may hold. Every one is two or four bytes a element; the sizes feed the
// byte-count checks the way v1's assumed two.
inline int dtype_elem_size(const std::string& dtype) {
    if (dtype == "F32") return 4;
    if (dtype == "BF16" || dtype == "F16") return 2;
    return 0;
}

inline bool runtime_dtype_ok(const std::string& dtype, std::string& err) {
    if (dtype_elem_size(dtype) != 0) return true;
    err = dtype;
    return false;
}

// The file's bytes for one tensor as float32: F32 copied, BF16 and F16 widened. The caller runs finite_ok on
// the result, as the converter refuses non-finite weights before storing them.
inline bool to_fp32(const std::vector<uint8_t>& buf, uint64_t data_base, const Entry& e, std::vector<float>& out,
                    std::string& err) {
    const int es = dtype_elem_size(e.dtype);
    if (es == 0) {
        err = "dtype " + e.dtype;
        return false;
    }
    if (e.end < e.begin) {
        err = "its byte range is inverted";
        return false;
    }
    const size_t n = (size_t)(e.end - e.begin);
    if (n % (size_t)es != 0) {
        err = "its byte count does not match its dtype";
        return false;
    }
    out.resize(n / (size_t)es);
    const uint8_t* p = buf.data() + data_base + e.begin;
    if (e.dtype == "F32") {
        for (size_t i = 0; i < out.size(); ++i) {
            uint32_t w = 0;
            for (int b = 0; b < 4; ++b) w |= (uint32_t)p[4 * i + b] << (8 * b);
            float f;
            std::memcpy(&f, &w, 4);
            out[i] = f;
        }
        return true;
    }
    for (size_t i = 0; i < out.size(); ++i) {
        uint16_t h = (uint16_t)(p[2 * i] | (p[2 * i + 1] << 8));
        out[i] = e.dtype == "BF16" ? basalt::bf16_to_fp32(h) : basalt::kernels::f32_from_f16(h);
    }
    return true;
}

// ---- key decomposition: both checkpoint spellings, the layer bound and the A/B suffix as v1 reads them
struct KeyPart {
    int64_t layer = 0;
    std::string module;
    bool is_a = false;
};

inline bool decompose_key(const std::string& key, int64_t n_layers, KeyPart& out, std::string& err) {
    std::string bare;
    lora_internal::peft_unwrap(key, bare);
    const bool is_a = bare.size() >= 7 && std::equal(bare.end() - 7, bare.end(), ".lora_A");
    const bool is_b = !is_a && bare.size() >= 7 && std::equal(bare.end() - 7, bare.end(), ".lora_B");
    if (!is_a && !is_b) {
        err = key + ": is not a lora_A/lora_B tensor; the runtime path merges whole adapters only (it does not "
              "merge modules_to_save weights, bias vectors or DoRA magnitude vectors)";
        return false;
    }
    const std::string base = bare.substr(0, bare.size() - 7);
    static const std::string kPlain = "model.layers.";
    static const std::string kVlm = "model.language_model.layers.";
    size_t p = 0;
    if (base.compare(0, kVlm.size(), kVlm) == 0) {
        p = kVlm.size();
    } else if (base.compare(0, kPlain.size(), kPlain) == 0) {
        p = kPlain.size();
    } else {
        err = key + ": not a model.layers.<n>.<module>.lora_A/B tensor (model.language_model.layers. is also "
              "accepted)";
        return false;
    }
    const size_t p0 = p;
    int64_t layer = 0;
    while (p < base.size() && base[p] >= '0' && base[p] <= '9') {
        if (layer > n_layers) break;
        layer = layer * 10 + (base[p++] - '0');
    }
    if (p == p0 || p >= base.size() || base[p] != '.' || layer >= n_layers) {
        err = key + ": not a model.layers.<n>.<module> tensor of this " + std::to_string(n_layers) + "-layer model";
        return false;
    }
    out.layer = layer;
    out.module = base.substr(p + 1);
    out.is_a = is_a;
    return true;
}

// ---- the pack's expert geometry the fused tensors are checked against: n_expert routed experts of width
// n_ff per layer, hidden width n_embd. n_expert == 0 is a dense model, which holds no expert tensors.
struct ExpertGeometry {
    int64_t n_expert = 0;
    int64_t n_embd = 0;
    int64_t n_ff = 0;
};

// True when every element of the entry is a zero of its dtype (+0 or -0). A fused gate_up pair that is all
// zeros changes nothing and is skipped, as the vLLM-oriented files carry one only to satisfy their loader.
inline bool entry_all_zeros(const std::vector<uint8_t>& buf, uint64_t data_base, const Entry& e) {
    const int es = dtype_elem_size(e.dtype);
    if (es == 0) return false;
    if (e.end < e.begin) return false;
    const size_t n = (size_t)(e.end - e.begin);
    if (n % (size_t)es != 0) return false;
    const uint8_t* p = buf.data() + data_base + e.begin;
    if (es == 4) {
        for (size_t i = 0; i < n; i += 4) {
            const uint32_t w = (uint32_t)p[i] | ((uint32_t)p[i + 1] << 8) | ((uint32_t)p[i + 2] << 16) |
                               ((uint32_t)p[i + 3] << 24);
            if (w != 0u && w != 0x80000000u) return false;
        }
        return true;
    }
    for (size_t i = 0; i < n; i += 2) {
        const uint16_t h = (uint16_t)(p[i] | (p[i + 1] << 8));
        if (h != 0u && h != 0x8000u) return false;
    }
    return true;
}

// ---- collection: the file's tensors onto the pack's projections. Dense pairs map through v1's rules to
// their canonical name; expert pairs are keyed by (layer, gate_up) - mlp.experts is the routed down_proj
// delta, mlp.experts.base_layer the fused gate_up one, which Phase 1 skips when all-zero and refuses
// otherwise. Every entry must be one of these; anything else is refused by name, as v1 refuses it.
struct ExpertPair {
    int64_t layer = 0;
    bool gate_up = false;
    std::string a_key, b_key;
};

struct RuntimeAdapter {
    std::map<std::string, LoraPair> dense;                                  // canonical name -> pair
    std::map<std::pair<int64_t, bool>, ExpertPair> experts;                 // (layer, gate_up) -> pair
    int64_t zero_gate_up_skipped = 0;
};

inline bool collect_runtime(const std::map<std::string, Entry>& entries, int64_t n_layers,
                            const ExpertGeometry& geo, const std::vector<uint8_t>& buf, uint64_t data_base,
                            RuntimeAdapter& out, std::string& err) {
    out = RuntimeAdapter{};   // a reused out must not carry a previous file's pairs into this file's checks
    for (const auto& kv : entries) {
        const std::string& key = kv.first;
        KeyPart kp;
        if (!decompose_key(key, n_layers, kp, err)) return false;
        const lora_internal::ModuleRule* rule = nullptr;
        for (const lora_internal::ModuleRule& r : lora_internal::kRules) {
            if (kp.module == r.suffix) {
                rule = &r;
                break;
            }
        }
        const bool is_down = kp.module == "mlp.experts";
        const bool is_gate_up = kp.module == "mlp.experts.base_layer";
        if (rule == nullptr && !is_down && !is_gate_up) {
            err = key + ": module '" + kp.module + "' is not a runtime merge target (attention, GDN input, "
                  "shared-expert and fused routed-expert projections only)";
            return false;
        }
        if ((is_down || is_gate_up) && geo.n_expert == 0) {
            err = key + ": the pack has no routed experts, so the file's expert tensors cannot merge";
            return false;
        }
        if (rule != nullptr) {
            const std::string canon = lora_internal::canonical_name(*rule, kp.layer);
            LoraPair& pr = out.dense[canon];
            pr.rule = rule;
            pr.layer = kp.layer;
            pr.canonical = canon;
            if (kp.is_a) {
                if (!pr.a_key.empty()) {
                    err = key + ": two lora_A tensors map to the same '" + canon + "'";
                    return false;
                }
                pr.a_key = key;
            } else {
                if (!pr.b_key.empty()) {
                    err = key + ": two lora_B tensors map to the same '" + canon + "'";
                    return false;
                }
                pr.b_key = key;
            }
            continue;
        }
        ExpertPair& ep = out.experts[{kp.layer, is_gate_up}];
        ep.layer = kp.layer;
        ep.gate_up = is_gate_up;
        const std::string what = is_gate_up ? "mlp.experts.base_layer" : "mlp.experts";
        if (kp.is_a) {
            if (!ep.a_key.empty()) {
                err = key + ": two lora_A tensors map to the same layer " + std::to_string(kp.layer) + " " + what;
                return false;
            }
            ep.a_key = key;
        } else {
            if (!ep.b_key.empty()) {
                err = key + ": two lora_B tensors map to the same layer " + std::to_string(kp.layer) + " " + what;
                return false;
            }
            ep.b_key = key;
        }
    }
    // Every dense pair needs both halves; every expert pair too, and an all-zero gate_up pair leaves the
    // collection (counted, so the start log can say so) while any other gate_up pair is refused by name.
    std::vector<std::pair<int64_t, bool>> zero_gate_up;
    for (auto& kv : out.dense) {
        const LoraPair& pr = kv.second;
        if (pr.a_key.empty() || pr.b_key.empty()) {
            err = pr.canonical + ": the file has " + (pr.a_key.empty() ? "lora_B but no lora_A" : "lora_A but no lora_B");
            return false;
        }
    }
    for (auto& kv : out.experts) {
        const ExpertPair& ep = kv.second;
        if (ep.a_key.empty() || ep.b_key.empty()) {
            err = std::string("layer ") + std::to_string(ep.layer) + (ep.gate_up ? " mlp.experts.base_layer" : " mlp.experts") +
                  ": the file has " + (ep.a_key.empty() ? "lora_B but no lora_A" : "lora_A but no lora_B");
            return false;
        }
        if (!ep.gate_up) continue;
        const Entry& ae = entries.at(ep.a_key);
        const Entry& be = entries.at(ep.b_key);
        if (entry_all_zeros(buf, data_base, ae) && entry_all_zeros(buf, data_base, be)) {
            zero_gate_up.emplace_back(kv.first);
            continue;
        }
        err = ep.a_key + ": holds a non-zero gate_up LoRA; the runtime path applies the routed down_proj delta only";
        return false;
    }
    for (const auto& k : zero_gate_up) {
        out.experts.erase(k);
        ++out.zero_gate_up_skipped;
    }
    if (out.dense.empty() && out.experts.empty()) {
        err = "holds no mappable LoRA tensors";
        return false;
    }
    return true;
}

// ---- pair checks against the pack's tensors. The dense one is v1's shape rule over the runtime's dtype set;
// the expert one reads the fused layout: A [E * rank, in], B [out, E * rank], with in and out from the
// geometry (down: n_ff -> n_embd; gate_up: n_embd -> 2 * n_ff).
inline bool runtime_pair_ok(const std::string& canon, const Entry& ae, const Entry& be, int64_t in, int64_t out,
                            int64_t rank, std::string& err) {
    if (!runtime_dtype_ok(ae.dtype, err) || !runtime_dtype_ok(be.dtype, err)) {
        err = canon + ": its A/B matrices are " + ae.dtype + "/" + be.dtype +
              "; the runtime path merges F32, BF16 and F16";
        return false;
    }
    if (ae.dtype != be.dtype) {
        err = canon + ": its A/B matrices are " + ae.dtype + "/" + be.dtype +
              "; a pair's halves must share one dtype";
        return false;
    }
    if (ae.shape.size() != 2 || ae.shape[0] != rank || ae.shape[1] != in) {
        err = canon + ": A is [" + std::to_string(ae.shape.size() > 0 ? ae.shape[0] : -1) + ", " +
              std::to_string(ae.shape.size() > 1 ? ae.shape[1] : -1) + "], expected [rank=" + std::to_string(rank) +
              ", in=" + std::to_string(in) + "]";
        return false;
    }
    if (be.shape.size() != 2 || be.shape[0] != out || be.shape[1] != rank) {
        err = canon + ": B is [" + std::to_string(be.shape.size() > 0 ? be.shape[0] : -1) + ", " +
              std::to_string(be.shape.size() > 1 ? be.shape[1] : -1) + "], expected [out=" + std::to_string(out) +
              ", rank=" + std::to_string(rank) + "]";
        return false;
    }
    const uint64_t rr = (uint64_t)rank, ii = (uint64_t)in, oo = (uint64_t)out;
    if ((ii != 0 && rr > UINT64_MAX / 2 / ii) || (rr != 0 && oo > UINT64_MAX / 2 / rr)) {
        err = canon + ": its declared rank and shapes overflow the expected byte counts";
        return false;
    }
    const size_t ea = (size_t)dtype_elem_size(ae.dtype), eb = (size_t)dtype_elem_size(be.dtype);
    if ((uint64_t)(ae.end - ae.begin) != (uint64_t)ea * (uint64_t)rank * (uint64_t)in ||
        (uint64_t)(be.end - be.begin) != (uint64_t)eb * (uint64_t)out * (uint64_t)rank) {
        err = canon + ": its A/B byte sizes disagree with their shapes";
        return false;
    }
    return true;
}

inline bool expert_pair_ok(const std::string& what, const Entry& ae, const Entry& be, int64_t rank,
                           const ExpertGeometry& geo, bool gate_up, std::string& err) {
    if (!runtime_dtype_ok(ae.dtype, err) || !runtime_dtype_ok(be.dtype, err)) {
        err = what + ": its A/B matrices are " + ae.dtype + "/" + be.dtype +
              "; the runtime path merges F32, BF16 and F16";
        return false;
    }
    if (ae.dtype != be.dtype) {
        err = what + ": its A/B matrices are " + ae.dtype + "/" + be.dtype +
              "; a pair's halves must share one dtype";
        return false;
    }
    const int64_t E = geo.n_expert;
    const int64_t in = gate_up ? geo.n_embd : geo.n_ff;
    const int64_t out = gate_up ? 2 * geo.n_ff : geo.n_embd;
    if (ae.shape.size() != 2 || ae.shape[0] != E * rank || ae.shape[1] != in) {
        err = what + ": A is [" + std::to_string(ae.shape.size() > 0 ? ae.shape[0] : -1) + ", " +
              std::to_string(ae.shape.size() > 1 ? ae.shape[1] : -1) + "], expected [n_expert*rank=" +
              std::to_string(E * rank) + ", in=" + std::to_string(in) + "]";
        return false;
    }
    if (be.shape.size() != 2 || be.shape[0] != out || be.shape[1] != E * rank) {
        err = what + ": B is [" + std::to_string(be.shape.size() > 0 ? be.shape[0] : -1) + ", " +
              std::to_string(be.shape.size() > 1 ? be.shape[1] : -1) + "], expected [out=" + std::to_string(out) +
              ", n_expert*rank=" + std::to_string(E * rank) + "]";
        return false;
    }
    const uint64_t rr = (uint64_t)rank, ii = (uint64_t)in, oo = (uint64_t)out, ee = (uint64_t)E;
    if ((ii != 0 && (rr > UINT64_MAX / 2 / ii || ee > UINT64_MAX / 2 / rr)) ||
        (rr != 0 && (oo > UINT64_MAX / 2 / rr || ee > UINT64_MAX / 2 / oo))) {
        err = what + ": its declared rank and shapes overflow the expected byte counts";
        return false;
    }
    const size_t ea = (size_t)dtype_elem_size(ae.dtype), eb = (size_t)dtype_elem_size(be.dtype);
    if ((uint64_t)(ae.end - ae.begin) != (uint64_t)ea * (uint64_t)E * (uint64_t)rank * (uint64_t)in ||
        (uint64_t)(be.end - be.begin) != (uint64_t)eb * (uint64_t)out * (uint64_t)E * (uint64_t)rank) {
        err = what + ": its A/B byte sizes disagree with their shapes";
        return false;
    }
    return true;
}

// ---- the fused layout's slices. expert_a_block is expert e's [rank, in] block of A, contiguous.
// gather_expert_b writes expert e's [out, rank] block of B contiguously: dst[o * rank + k] comes from
// b_f[o * (rank * E) + k * E + e], the stride being the layout's column order.
inline const float* expert_a_block(const float* a_f, int64_t rank, int64_t in, int64_t e) {
    return a_f + (size_t)e * (size_t)rank * (size_t)in;
}

inline void gather_expert_b(const float* b_f, int64_t out, int64_t rank, int64_t e, int64_t n_expert, float* dst) {
    for (int64_t o = 0; o < out; ++o) {
        for (int64_t k = 0; k < rank; ++k) {
            dst[(size_t)o * (size_t)rank + (size_t)k] =
                b_f[(size_t)o * (size_t)rank * (size_t)n_expert + (size_t)k * (size_t)n_expert + (size_t)e];
        }
    }
}

// ---- the references the kernels and the tests are checked against, accumulated in double precision
// (CONTRIBUTING's plain-CPU-reference rule). apply_delta_reference is the epilogue's arithmetic on one
// row's input: y[o] += scale * sum_k B[o, k] * (A[k] . x). expert_delta_reference materialises one
// expert's delta matrix, scale * B_e @ A_e, for the merge-style comparison.
inline void apply_delta_reference(const float* a, const float* b, int64_t rank, int64_t in, int64_t out, double scale,
                                  const float* x, float* y) {
    std::vector<double> t((size_t)rank);
    for (int64_t k = 0; k < rank; ++k) {
        double s = 0.0;
        for (int64_t i = 0; i < in; ++i) s += (double)a[(size_t)k * (size_t)in + (size_t)i] * (double)x[i];
        t[(size_t)k] = s;
    }
    for (int64_t o = 0; o < out; ++o) {
        double s = 0.0;
        for (int64_t k = 0; k < rank; ++k) s += (double)b[(size_t)o * (size_t)rank + (size_t)k] * t[(size_t)k];
        y[o] += (float)(scale * s);
    }
}

inline void expert_delta_reference(const float* a_e, const float* b_e, int64_t rank, int64_t in, int64_t out,
                                   double scale, std::vector<float>& delta) {
    std::vector<double> acc((size_t)out * (size_t)in, 0.0);
    for (int64_t o = 0; o < out; ++o) {
        for (int64_t k = 0; k < rank; ++k) {
            const double bv = (double)b_e[(size_t)o * (size_t)rank + (size_t)k];
            if (bv == 0.0) continue;
            for (int64_t i = 0; i < in; ++i) {
                acc[(size_t)o * (size_t)in + (size_t)i] += bv * (double)a_e[(size_t)k * (size_t)in + (size_t)i];
            }
        }
    }
    delta.assign((size_t)out * (size_t)in, 0.0f);
    for (size_t i = 0; i < delta.size(); ++i) delta[i] = (float)(scale * acc[i]);
}

}  // namespace basalt::models::qwen4exp::lora_runtime_internal