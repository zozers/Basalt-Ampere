// src/models/qwen4exp/load/lora_runtime.hpp - the runtime per-request LoRA's card side: residency and the
// switch. The host-side image building lives in lora_runtime_plan.hpp; this side is one cudaMalloc per
// adapter holding its FP32 blob and slot table, and one fixed active slot buffer per engine whose address
// the captured graphs bake in - switching adapters is a device-to-device copy of the slot table (~21 KB),
// never a re-capture. Mirrors v1's lora.hpp/lora.cpp split: the arithmetic and the layout stay host-side
// and tested, and this file is the device I/O around them.
#pragma once

#include "lora_runtime_plan.hpp"

#include "basalt/core/weights.hpp"

#include <cstdint>
#include <string>

namespace basalt::models::qwen4exp {

/// One adapter resident on the card: the planned image plus where it lives in VRAM.
struct ResidentLoraAdapter {
    std::string alias;   // the name requests address it by (vLLM-style "model": "alias:base")
    std::string path;    // the file it came from
    lora_runtime_plan::RuntimeLoraImage image;   // host copy: blob, slot records (offsets), shapes
    void* d_blob = nullptr;      ///< the FP32 matrices on the card
    void* d_slots = nullptr;     ///< the slot table on the card (pointers materialized) - the "on" table
    void* d_slots_off = nullptr; ///< the same records with validity flags cleared - the "off" table
    uint64_t bytes = 0;          ///< VRAM held: blob + both slot tables
    int64_t rank = 0;
    double alpha = 0;
    uint64_t file_hash = 0;   ///< the uploaded file's bytes, for conversation identity (set by the start path)
    /// The host-side mirror of the toggle: whether this adapter's delta is currently applied (set by
    /// set_runtime_lora_active beside the device table copy; false until the first "on" - the start path
    /// activates OFF).  The CPU expert path's descriptors are filled on the host, where there is no
    /// device-side validity flag to read; this is its on/off gate, written and read under the same
    /// batch-boundary protocol as the table flip.
    bool active = false;
};

/// Upload a planned image: allocate the blob and the slot table, materialize the slot pointers (d_blob +
/// offset), copy both over and synchronize, so everything is visible before any graph captures or the
/// first request reads it. `img` is consumed.
bool place_runtime_lora(lora_runtime_plan::RuntimeLoraImage& img, ResidentLoraAdapter& out, std::string& err);

/// The dense pairs against the pack: the image's in/out - from the file's own shapes - must agree with the
/// pack's tensors. Unlike v1's merge this does NOT require int8 copies: the epilogue never reads pack
/// weights, so GGUF-converted packs (no dense_i8 section) are the primary target here, not an edge case.
bool check_runtime_pairs_against_pack(const ResidentLoraAdapter& a, basalt::core::WeightTable& wt, std::string& err);

/// The switch: copy the resident adapter's slot table - `on`: the adapter's slots, `off`: the
/// validity-cleared one - into the engine's fixed active slot buffer. The graphs baked in d_active_slots'
/// address; this copy is the whole cost of a switch. Device-to-device. The start path activates OFF: the
/// adapter is opt-in per request ("lora": true, worklog 5g), so a fresh engine boots with the delta inert.
bool activate_runtime_lora(void* d_active_slots, const ResidentLoraAdapter& a, bool on, std::string& err);

/// The per-request on/off toggle (one adapter per model, applied or not per request). The adapter is
/// resident; this flips whether its delta applies by copying the "on" table (the adapter's slots) or the
/// "off" table (validity flags cleared - the captured kernels early-exit on a cleared flag) into the
/// engine's fixed active buffer: a ~20 KB device-to-device copy, no graph re-capture, no reload. Call at
/// a batch boundary (admission), never mid-replay - an in-flight request reads the active table each step.
bool init_runtime_lora_toggle(void* d_active_slots, std::string& err);
bool set_runtime_lora_active(bool on, std::string& err);
/// Whether the resident adapter's delta is currently applied (false until the first "on" - opt-in, worklog 5g).
bool runtime_lora_active();

/// Give the card's copy back (the host image goes with the struct).
void free_runtime_lora(ResidentLoraAdapter& a);

/// The process's resident adapter. v1's merged adapter lives in a process-wide slot too
/// (lora_internal::applied_adapter()); the mixed-adapter concurrency story replaces this with engine-scoped
/// residency. The slot starts unplaced (d_blob null, bytes 0).
ResidentLoraAdapter& resident_lora_slot();
/// Whether an adapter is resident on the card right now.
bool resident_lora_placed();
/// Replace the process's resident adapter, freeing the previous one's card copies first.
void place_resident_lora(ResidentLoraAdapter&& a);

}  // namespace basalt::models::qwen4exp