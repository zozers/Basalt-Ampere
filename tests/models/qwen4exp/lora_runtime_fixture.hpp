// tests/models/qwen4exp/lora_runtime_fixture.hpp - helpers shared by the runtime LoRA tests: F32 and F16
// payloads (BF16's are in lora_fixture.hpp), small-integer value builders for the fused-expert layout, and
// the adapter_config.json writer standing in for what save_pretrained leaves beside the file. Host only.
#pragma once

#include "lora_fixture.hpp"

#include "basalt/kernels/f16_bits.hpp"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::tests::lora_runtime_fixture {

using lora_fixture::TensorSpec;
using lora_fixture::write_safetensors;

inline std::vector<uint8_t> f32_payload(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 4);
    for (size_t i = 0; i < vals.size(); ++i) {
        uint32_t w = 0;
        std::memcpy(&w, &vals[i], 4);
        out[4 * i] = (uint8_t)(w & 0xFF);
        out[4 * i + 1] = (uint8_t)((w >> 8) & 0xFF);
        out[4 * i + 2] = (uint8_t)((w >> 16) & 0xFF);
        out[4 * i + 3] = (uint8_t)(w >> 24);
    }
    return out;
}

inline std::vector<uint8_t> f16_payload(const std::vector<float>& vals) {
    std::vector<uint8_t> out(vals.size() * 2);
    for (size_t i = 0; i < vals.size(); ++i) {
        const uint16_t h = basalt::kernels::f16_from_f32(vals[i]);
        out[2 * i] = (uint8_t)(h & 0xFF);
        out[2 * i + 1] = (uint8_t)(h >> 8);
    }
    return out;
}

// The payload a tensor spec of this dtype carries. Values stay small integers or short fractions, exact in
// all three dtypes, so a file round trip compares exactly.
inline std::vector<uint8_t> payload_of(const std::string& dtype, const std::vector<float>& vals) {
    if (dtype == "F32") return f32_payload(vals);
    if (dtype == "BF16") return lora_fixture::bf16_payload(vals);
    if (dtype == "F16") return f16_payload(vals);
    return {};
}

// The fused layout's flat values, row-major: A_f is [E * rank, in], B_f is [out, E * rank] with the
// rank-major columns (element (o, k, e) at o * rank * E + k * E + e).
inline std::vector<float> flat_values(int64_t elems, uint32_t seed) { return lora_fixture::small_matrix(1, elems, seed); }

struct ConfigSpec {
    int64_t r = 2;
    double alpha = 2.0;
    bool rslora = false;
    bool dora = false;
    bool patterns = false;   // non-empty alpha_pattern/rank_pattern, as a per-module config declares
};

inline bool write_adapter_config(const std::string& path, const ConfigSpec& c, std::string& err) {
    std::ostringstream j;
    j << "{\"r\": " << c.r << ", \"lora_alpha\": ";
    char ab[40];
    std::snprintf(ab, sizeof ab, "%.17g", c.alpha);
    j << ab << ", \"use_rslora\": " << (c.rslora ? "true" : "false") << ", \"use_dora\": " << (c.dora ? "true" : "false");
    if (c.patterns) {
        j << ", \"alpha_pattern\": {\"model.layers.0.self_attn.o_proj\": 4}, "
             "\"rank_pattern\": {\"model.layers.0.self_attn.o_proj\": 4}";
    } else {
        j << ", \"alpha_pattern\": {}, \"rank_pattern\": {}";
    }
    j << "}";
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) {
        err = "cannot write '" + path + "'";
        return false;
    }
    f << j.str();
    return true;
}

}  // namespace basalt::tests::lora_runtime_fixture