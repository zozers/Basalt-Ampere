// src/models/qwen4exp/load/lora_hooks.cpp - the decode hooks' implementation: the engine-global active
// slot table the captured graphs read, and the host-side slot queries the decode sites gate on. It sits
// beside the residency state it queries (lora_runtime.hpp) but compiles into the ENGINE library
// (qwen4exp.cmake): the decode sites - and the core layer functions pulled into their objects - call
// these, and the engine library must not reference the model library above it, so a test linking only
// the engine library has to resolve everything it pulls in from within itself. The queries read the
// resident adapter's HOST image, so a site the adapter does not target costs one cached load and no
// launch. See decode/lora_hooks.hpp for the contract.
#include "lora_runtime.hpp"

#include "basalt/models/qwen4exp/decode/lora_hooks.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp {

namespace lrplan = lora_runtime_plan;

ResidentLoraAdapter& resident_lora_slot() {
    static ResidentLoraAdapter slot;
    return slot;
}

bool resident_lora_placed() { return resident_lora_slot().d_blob != nullptr; }

namespace {
const lora_runtime_plan::RuntimeLoraSlot* g_engine_lora_active = nullptr;
}  // namespace

const lora_runtime_plan::RuntimeLoraSlot* engine_lora_active_slots() { return g_engine_lora_active; }
void set_engine_lora_active_slots(const lora_runtime_plan::RuntimeLoraSlot* p) { g_engine_lora_active = p; }

int64_t resident_lora_dense_slot(const char* module_suffix, int64_t layer) {
    if (!resident_lora_placed()) return -1;
    const lrplan::RuntimeLoraImage& img = resident_lora_slot().image;
    if (layer < 0 || layer >= img.n_layers) return -1;
    const int64_t rule = lrplan::runtime_lora_rule_index(module_suffix);
    if (rule < 0) return -1;
    const int64_t sl = lrplan::dense_slot_index(rule, layer, img.n_layers);
    const auto& s = img.slots[(size_t) sl];
    return (s.flags & lrplan::kSlotValid) != 0u ? sl : -1;
}

int64_t resident_lora_expert_slot(int64_t layer) {
    if (!resident_lora_placed()) return -1;
    const lrplan::RuntimeLoraImage& img = resident_lora_slot().image;
    if (layer < 0 || layer >= img.n_layers) return -1;
    const int64_t sl = lrplan::expert_slot_index(layer, img.n_layers);
    const auto& s = img.slots[(size_t) sl];
    return (s.flags & lrplan::kSlotValid) != 0u ? sl : -1;
}

}  // namespace basalt::models::qwen4exp