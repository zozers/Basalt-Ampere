// src/models/qwen4exp/load/lora_runtime.cpp - the card side of the runtime per-request LoRA: upload, the
// pack-shape check, the switch and the release. Everything order- and value-related was decided on the host
// (lora_runtime_plan.hpp); this file moves bytes and holds the one invariant the graphs depend on: the
// engine's active slot buffer is at a fixed address, and switching adapters copies a slot table into it.
//
// The pack-shape check is the runtime path's one contact with the pack, and it is deliberately weaker than
// v1's: v1 merges into the pack's int8 copies and refuses packs without them, while the epilogue here never
// reads pack weights - it only needs the file's in/out to agree with the tensors the base matmuls use, so
// GGUF-converted packs (no dense_i8 section) load adapters exactly as checkpoint packs do.
#include "lora_runtime.hpp"

#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/decode/lora_hooks.hpp"

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

namespace basalt::models::qwen4exp {

namespace lrplan = lora_runtime_plan;

bool place_runtime_lora(lrplan::RuntimeLoraImage& img, ResidentLoraAdapter& out, std::string& err) {
    out = ResidentLoraAdapter{};
    const uint64_t blob_bytes = img.blob.size();
    const uint64_t slots_bytes = img.slots.size() * sizeof(lrplan::RuntimeLoraSlot);
    if (blob_bytes == 0 || slots_bytes == 0) {
        err = "the runtime adapter image is empty";
        return false;
    }

    void* d_blob = nullptr;
    void* d_slots = nullptr;
    if (cudaMalloc(&d_blob, (size_t)blob_bytes) != cudaSuccess) {
        err = "the card could not hold the runtime adapter (" + std::to_string(blob_bytes / 1048576) +
              " MiB of matrices): " + cudaGetErrorString(cudaGetLastError());
        return false;
    }
    if (cudaMalloc(&d_slots, (size_t)slots_bytes) != cudaSuccess) {
        cudaFree(d_blob);
        err = "the card could not hold the runtime adapter's slot table";
        return false;
    }
    if (cudaMemcpy(d_blob, img.blob.data(), (size_t)blob_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_blob);
        cudaFree(d_slots);
        err = "uploading the adapter's matrices failed";
        return false;
    }

    // Materialize the slot table host-side - the records hold blob offsets until now - then copy it over.
    std::vector<lrplan::RuntimeLoraSlot> slots = img.slots;
    const uintptr_t blob_base = (uintptr_t)d_blob;
    for (lrplan::RuntimeLoraSlot& s : slots) {
        if (s.flags & lrplan::kSlotValid) {
            s.a_ptr = (uint64_t)(blob_base + s.a_ptr);
            s.b_ptr = (uint64_t)(blob_base + s.b_ptr);
        }
    }
    if (cudaMemcpy(d_slots, slots.data(), (size_t)slots_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_blob);
        cudaFree(d_slots);
        err = "uploading the adapter's slot table failed";
        return false;
    }

    // The "off" table: the same records with the validity flag cleared, so a per-request toggle can flip
    // the delta off without re-capturing - the captured kernels early-exit on a cleared flag.
    std::vector<lrplan::RuntimeLoraSlot> slots_off = slots;
    for (lrplan::RuntimeLoraSlot& s : slots_off) s.flags &= ~lrplan::kSlotValid;
    void* d_slots_off = nullptr;
    if (cudaMalloc(&d_slots_off, (size_t)slots_bytes) != cudaSuccess) {
        cudaFree(d_blob);
        cudaFree(d_slots);
        err = "the card could not hold the runtime adapter's off slot table";
        return false;
    }
    if (cudaMemcpy(d_slots_off, slots_off.data(), (size_t)slots_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(d_blob);
        cudaFree(d_slots);
        cudaFree(d_slots_off);
        err = "uploading the runtime adapter's off slot table failed";
        return false;
    }

    // Everything written must be visible before any graph captures or the first request reads it.
    if (cudaDeviceSynchronize() != cudaSuccess) {
        cudaFree(d_blob);
        cudaFree(d_slots);
        cudaFree(d_slots_off);
        err = "the adapter did not settle on the card";
        return false;
    }

    out.image = std::move(img);
    out.d_blob = d_blob;
    out.d_slots = d_slots;
    out.d_slots_off = d_slots_off;
    out.bytes = blob_bytes + 2 * slots_bytes;
    out.rank = out.image.rank;
    out.alpha = out.image.alpha;
    basalt::log::info(
        "basalt lora",
        "resident runtime adapter: %zu tensors (rank %lld, scale %.4f), %.1f MiB on the card",
        out.image.tensors.size(), (long long)out.rank, (double)out.image.scale, (double)out.bytes / 1048576.0);
    return true;
}

bool check_runtime_pairs_against_pack(const ResidentLoraAdapter& a, basalt::core::WeightTable& wt, std::string& err) {
    for (const lrplan::ImageTensor& t : a.image.tensors) {
        if (t.expert) continue;   // the routed delta applies per active expert; there is no pack tensor to match
        const basalt::core::WeightRef* ref = wt.find(t.name);
        if (ref == nullptr) {
            err = t.name + ": the pack has no such tensor";
            return false;
        }
        // ne0 is the pack's contiguous axis: the tensor is [out, in] = [ne1, ne0], as v1's merge read it.
        if (ref->ne0 != t.in || ref->ne1 != t.out) {
            err = t.name + ": the file's A/B carry [" + std::to_string(t.out) + ", " + std::to_string(t.in) +
                  "], the pack's tensor is [" + std::to_string(ref->ne1) + ", " + std::to_string(ref->ne0) + "]";
            return false;
        }
    }
    return true;
}

bool activate_runtime_lora(void* d_active_slots, const ResidentLoraAdapter& a, std::string& err) {
    if (d_active_slots == nullptr) {
        err = "the engine has no active slot buffer";
        return false;
    }
    if (a.d_slots == nullptr) {
        err = "the adapter is not resident on the card";
        return false;
    }
    const uint64_t n = a.image.slots.size() * sizeof(lrplan::RuntimeLoraSlot);
    if (cudaMemcpy(d_active_slots, a.d_slots, (size_t)n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        err = "switching to the adapter's slot table failed";
        return false;
    }
    return true;
}

void free_runtime_lora(ResidentLoraAdapter& a) {
    if (a.d_blob != nullptr) cudaFree(a.d_blob);
    if (a.d_slots != nullptr) cudaFree(a.d_slots);
    if (a.d_slots_off != nullptr) cudaFree(a.d_slots_off);
    a.d_blob = nullptr;
    a.d_slots = nullptr;
    a.d_slots_off = nullptr;
    a.bytes = 0;
}

ResidentLoraAdapter& resident_lora_slot() {
    static ResidentLoraAdapter slot;
    return slot;
}

bool resident_lora_placed() { return resident_lora_slot().d_blob != nullptr; }

void place_resident_lora(ResidentLoraAdapter&& a) {
    ResidentLoraAdapter& s = resident_lora_slot();
    free_runtime_lora(s);
    s = std::move(a);
}

// ================================ PER-REQUEST ON/OFF ================================
//
// The resident adapter's delta is applied or not per request by flipping which slot table sits in the
// engine's fixed active buffer. Its address is baked into the captured graphs, so a flip is a
// device-to-device copy of ~20 KB - never a re-capture. The caller toggles at a batch boundary
// (admission): an in-flight request reads the active table every decode step.

namespace {
void* g_lora_d_active = nullptr;  // the engine's fixed active slot buffer
bool g_lora_on = true;            // the resident adapter's delta applies until the first "off"
}  // namespace

bool init_runtime_lora_toggle(void* d_active_slots, std::string& err) {
    if (d_active_slots == nullptr) {
        err = "the engine has no active slot buffer to toggle";
        return false;
    }
    g_lora_d_active = d_active_slots;
    g_lora_on = true;
    return true;
}

bool set_runtime_lora_active(bool on, std::string& err) {
    if (g_lora_d_active == nullptr) {
        err = "the runtime LoRA toggle was not initialized";
        return false;
    }
    const ResidentLoraAdapter& a = resident_lora_slot();
    const void* src = on ? static_cast<const void*>(a.d_slots) : static_cast<const void*>(a.d_slots_off);
    if (src == nullptr) {
        err = on ? "the adapter is not resident on the card" : "the adapter has no off slot table";
        return false;
    }
    const uint64_t n = a.image.slots.size() * sizeof(lrplan::RuntimeLoraSlot);
    if (cudaMemcpy(g_lora_d_active, src, (size_t)n, cudaMemcpyDeviceToDevice) != cudaSuccess) {
        err = on ? "switching the adapter on failed" : "switching the adapter off failed";
        return false;
    }
    g_lora_on = on;
    return true;
}

bool runtime_lora_active() { return g_lora_on; }

// ================================ THE DECODE HOOKS' VIEW ================================
//
// The engine-global active table and the host-side slot queries the decode hooks gate on. See
// decode/lora_hooks.hpp for the contract; the queries read the resident adapter's HOST image, so a site
// the adapter does not target costs one cached load and no launch.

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