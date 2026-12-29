// include/basalt/models/qwen4exp/decode/lora_hooks.hpp - the decode side's view of the resident runtime
// LoRA adapter. The engine keeps ONE adapter resident (placed at start, `load/lora_runtime.cpp`); every
// captured graph bakes the address of the engine's fixed ACTIVE slot table, and switching adapters is a
// device-to-device copy of that table (~21 KB) - never a re-capture.
//
// The decode hooks (the delta epilogues in layer_ops / layer_run / expert_dispatch / session_loop) gate on
// these queries: when no adapter is resident, or the resident one carries no delta at this site, the slot
// query returns -1 and the hook launches nothing - so the no-adapter path stays bit-identical to a build
// without this feature, and an adapter that does not target a site costs nothing there. The queries read
// the resident adapter's HOST-side image: one cached load, no driver calls, and nothing allocated at
// capture time (the mrope table's setter is the same shape: engine-global state published before capture,
// its fixed address baked into the graphs).
#pragma once

#include "basalt/kernels/lora_delta.hpp"
#include "basalt/kernels/cpu/expert_lora.hpp"

#include <cstdint>

namespace basalt::models::qwen4exp {

/// The engine's fixed active slot table - the address every captured graph bakes - or null when no
/// adapter has been placed. Set once at start, after the resident adapter's table is uploaded and copied
/// into it. Typed like the mrope table's setter: the hooks pass it straight to the epilogue.
const basalt::kernels::LoraSlot* engine_lora_active_slots();
void set_engine_lora_active_slots(const basalt::kernels::LoraSlot* p);

/// The slot index of `module_suffix`'s dense site at `layer` - a `kRules` module name, e.g.
/// "linear_attn.out_proj" - or -1 when no adapter is resident, the module is not a mapped rule, the layer
/// is out of range, or the resident adapter carries no delta there.
int64_t resident_lora_dense_slot(const char* module_suffix, int64_t layer);

/// The same for `layer`'s routed-expert site.
int64_t resident_lora_expert_slot(int64_t layer);

/// Fills `out` with the routed-experts down delta descriptor for `layer`'s experts on the CPU pool -
/// the host-side counterpart of the expert epilogue's device slot table.  False when no adapter is
/// resident, its delta is toggled off (the CPU path has no device-side flag to read; the mirror is set
/// beside the table copy), or the resident adapter carries no expert delta for this layer.  `n_expert`
/// is the layer's routed-expert count (the descriptor's B column stride).  The returned prototype's `a`
/// is the FUSED A base and `e` is unset: the caller slides `a` to the expert's A block
/// (a + e * rank * in) and sets `e` per job.  Reads the resident adapter's HOST image - the CPU path
/// never touches the device, and the image outlives every batch (the adapter cannot be replaced while
/// a request runs).
bool resident_lora_expert_delta(int64_t layer, int64_t n_expert, basalt::kernels::cpu::ExpertLoraDelta& out);

}  // namespace basalt::models::qwen4exp