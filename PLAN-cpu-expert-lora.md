# Plan: the runtime LoRA delta on the CPU expert path

**Problem.** The runtime adapter is ~99% routed-expert down deltas (Heretic: 31 layers x {A_f, B_f},
~81 MB of ~82 MB; dense pairs ~1 MB). The delta is applied only where a GPU computes the expert:

- session hits: `expert_dispatch.cpp` `expert_hit_run` (epilogue into `hit_out`),
- verify VRAM/PCIe rows: `record_moe.cpp` dm/ar/host-planned epilogues,
- and tile (tty != 0) / EXL3-v8 GPU layers are refused with a warning.

Experts the pool computes on the CPU (`ExpertPool::run_split_multi_native`) write their output rows
directly and **never receive a delta** - on the session path (rows in `parts_out`) and on the verify
path (rows in the mapped `m_ymiss_`/`m_rows`). With most experts out of VRAM, the adapter is silently
inert where it matters: the model runs as the base. (Prefill on base weights is the separate, documented
P3 deferral - not this.)

**The asset.** The pool already materializes every expert's fp32 SwiGLU product in
`SplitBufMulti::ff[t]` (`pool_native.cpp`): Q2_0 writes `swiglu(g,u)` there; EXL3/STQ stage gate in
`ff` and up in `exl3_u` and `native_quantize` folds the product back into `ff` before any down part
runs; every other format goes through `native_gu_rows`, which applies SwiGLU per row. So at the moment
an expert's last down part completes, `ff[t]` holds exactly the activation the GPU epilogue consumes
(the raw product - EXL3's Hadamard is applied later, inside `exl3_prep`, and never touches `ff`).

## Design

**Where the delta lands: inside the pool batch, by the task that completes an expert's last down
part.** Not caller-side after the batch: the pool runs jobs in chunks of `kMaxSplitMulti` (a wide
window can exceed 96 distinct experts) and `ff` only holds the last chunk; and a shared pool has two
drivers, so post-return `ff` access is racy. At the last-down-part point:

- `ff[t]` is the full product for every format (quantize has run for EXL3/STQ; others swiglu per row),
- every other down part's writes to `out[t]` are visible (the counter is acq_rel - the same
  `gu_left`/`ready` discipline the pool already uses),
- it happens before the batch's done word, so the verify combine / `copy_rows_from_mapped` /
  `dec_moe_combine` all see it - no new GPU-side ordering anywhere,
- with no descriptor the code path is one null check per down task: the no-adapter path stays
  bit-identical and pays nothing.

**The arithmetic** (new `src/kernels/cpu/expert_lora.cpp`, plain fp32, no device):
`t[k] = sum_i A[k,i] * act[i]`, then `out[r] += scale * sum_k B(o,k,e) * t[k]`, with B read in the
PEFT-saved fused layout - element (o, k, e) at `b[o*(rank*n_expert) + k*n_expert + e]` (the strided
read `lora_delta.hpp` documents; the contiguous read corrupts every expert but the last). Cost at
Heretic geometry (rank 2, in 512, out 2048): ~5K MAC per expert-token vs the expert's own ~1M - 
~0.5%, negligible against the DRAM-bound expert read.

**Descriptor lifetime.** `ExpertJobMulti` gains `const ExpertLoraDelta* lora` (null = none). The
driver (ExpertDispatch) owns a `std::vector<ExpertLoraDelta>` sized with `jobs_multi`, filled during
job construction (before the batch publishes), pointed to by the job. Values are overwritten per
layer; the batch has returned by then.

**Toggle gating.** The GPU enforces on/off through the active slot table's validity flags at replay.
The CPU descriptor is filled on the host at batch setup, so the fill gates on
`resident_lora_expert_slot(layer) >= 0 && runtime_lora_active()` - the same guarantee the GPU path
has: admission flips the state at a batch boundary with a drain-wait, and requests are serialized, so
the state cannot change mid-request.

**One fill site covers every qwen4exp CPU path.** Session decode, verify windows, the split drive and
the dm window's CPU share all funnel through `expert_pool_dispatch_multi` (via
`engine_local.cpp`'s `drive_pool*`). The hook fills each CPU job's descriptor there; the pool applies.
(`ExpertTier::start_cpu*` serves other models - not wired now; the pool hook is ready for them.)

## Coverage after this change

| expert location | session | verify | after phase 1 |
|---|---|---|---|
| VRAM (CUDA0), grouped/glue/vram | hit epilogue | dm/ar/host-planned epilogue | unchanged (wired) |
| VRAM, tile (MXFP8) / EXL3-v8 GPU | - | refused + warning | unchanged (phase 3 option) |
| **CPU (pool)** | **nothing** | **nothing** | **delta at last down part** |
| peer GPU | nothing | nothing | phase 2 (needs the adapter on the peer + an epilogue on its stream; the peer runs the hit-path kernels, which leave the same fp32 planes) |
| prefill | base weights | base weights | documented P3 deferral, unchanged |

## Chunks

1. **Kernel** - `include/basalt/kernels/cpu/expert_lora.hpp` (self-contained: `ExpertLoraDelta` +
   `expert_lora_delta_apply` decl), `src/kernels/cpu/expert_lora.cpp`, standalone test
   `tests/kernels/cpu/expert_lora_cpu_test.cpp` (fp64 reference; rival detection: contiguous-B,
   wrong-e, wrong-scale must all differ; odd shapes; the real geometry as a sanity case). Compiles and
   runs with plain g++ - no CUDA, no build system.
2. **Pool** - `ExpertJobMulti.lora` + `FusedExpert.d_left` (pool.hpp); init `d_left` at the end of
   `split_multi_batch` (= `fused_d_parts_`) and in `start_split_multi_native`'s group branch
   (= `G * group_d_parts_`); the hook after `native_down_range` in `drain()` (mode 8) and
   `run_group_task()` (mode 9) via one private helper. No behaviour change when `lora` is null.
3. **Glue** - `resident_lora_expert_delta(layer, desc&)` in lora_hooks (reads the host image's
   `ImageTensor` a_off/b_off + blob; gates on slot-valid && active); ExpertDispatch gains the desc
   vector; `expert_pool_dispatch_multi` fills each CPU job. Plus review finding 3.1: the hit
   epilogue's H2D failure gets a warning instead of a silent skip.
4. **Gate + docs** - `lora_path_coverage_test.cpp`: table the CPU hook (pool.cpp/pool_native.cpp with
   the `expert_lora_delta_apply` marker) so removing it fails the gate; device-gate notes (small
   expert cache forcing CPU misses, lora on/off must now differ; hit-rate line; no skip warnings).

## Tests / gates

- Chunk 1's standalone test runs here (g++).
- Pool-level test (chunk 2): a real `run_split_multi_native` batch over a small native pack with and
  without descriptors - delta applied exactly once per expert-token, output == base + delta, and a
  >96-job batch applies per chunk. Template: `tests/models/inkling2/native_expert_cpu_parity.cpp`.
- Device gates (the Ampere box): existing parity/coverage/differential suites; then the new gate -
  expert cache sized so most experts miss, `lora` on vs off on the same prompt: outputs must differ
  (they were ~identical before), `decode expert cache hit rate` low, no `lora: ... skipped` warnings.

## Implementation notes (pin these in review)

1. **Job slots are reused across windows and layers.** `d.job_of`/`d.jobs_multi` persist between
   dispatches; a job index reused by a later layer must NOT inherit the previous layer's descriptor.
   The `jo < 0` (new job) branch in `expert_pool_dispatch_multi` therefore assigns `nj.lora` on
   EVERY new job: the descriptor pointer when the layer has an active expert delta, `nullptr`
   otherwise. The descriptor vector is resized with `jobs_multi` before the job loop (never during
   the batch) and values are overwritten per layer - the batch has returned by then.
2. **The memory-ordering chain that makes `ff` and `out` safe to read at the hook:** the last down
   part's `d_left.fetch_sub(acq_rel) == 1` synchronizes-with every other down part's release, so all
   `out[t]` writes are visible; `ff` is visible through the existing `ready` acquire (the quantize
   step's release store) that every down part already acquires before `native_down_range` - for
   EXL3/STQ the product is folded into `ff` by that same quantize step, which runs before any down
   part. No new fence is needed anywhere.
3. **`d_left` initialization**: `split_multi_batch` sets it to `fused_d_parts_` (mode 8, the
   synchronous path and the start path's default) AFTER all the parts adjustments (sectors /
   sparse_down / EXL3 / fused_stq_ / the 0xffff cap); `start_split_multi_native`'s group branch
   overrides it to `G * group_d_parts_` next to the existing `gu_left` store (mode 9). Empty row
   ranges still count as tasks (the counter counts tasks, not rows - same as `gu_left`).
4. **The hook fills one site for every qwen4exp CPU path**: session decode, verify windows, the
   split drive and the dm window's CPU share all go through `expert_pool_dispatch_multi` (via
   `engine_local.cpp`'s `drive_pool*`). `ExpertTier::start_cpu*` serves other models (glm5next,
   ernie55, deepseek41) - untouched; the pool hook is ready for them when wanted.
5. **The descriptor's host-image lifetime**: `ExpertLoraDelta` points into the resident adapter's
   host blob (`ImageTensor.a_off/b_off` + `image.blob` - the slot records' pointers are rewritten to
   device addresses at placement, so the hook reads the TENSOR records, not the slot records). The
   adapter cannot be replaced while a request runs (the GPU path would dangle the same way), so the
   descriptor is valid for the whole batch.

## Out of scope (explicit)

- Peer-GPU rows (phase 2), tile/EXL3-v8 GPU refusal (phase 3, keep + count skipped layers at start),
  prefill (P3), other models' ExpertTier wiring.

## Device gate (run this on the Ampere box)

The CPU tests prove the delta math (`expert_lora_cpu_test`, `expert_lora_pool_test` - both CPU-only,
runnable anywhere with `ctest -R expert_lora`). This gate proves the live server actually routes experts
through the fixed path and that the delta reaches the output.

1. Build with the normal settings and start the server with the expert cache sized so MOST experts miss
   VRAM (the usual RAM-expert setup). Check the startup log:
   - `experts live in VRAM ...` is small relative to the total expert footprint,
   - no `lora: layer N ... skipped` warning for layers whose routed experts run on CPU. (Tile/EXL3-v8
     GPU layers still warn - that is the phase-3 refusal and is expected.)
2. Run the SAME prompt twice, once with `"lora": true` in the request body and once with `"lora":
   false` (the adapter is OPT-IN - worklog 5g - a request without the field runs the base model).
   **The outputs must differ.** Identical outputs mean the delta is not reaching the CPU expert path -
   a regression of exactly this feature; stop and investigate. The sharpest form of this gate is a
   refusal canary: the base model refuses, the adapter-equipped model answers (or vice versa) -
   verified 2026-12-29 on the 8 GiB box: two safety canaries flip refuse->comply with `"lora": true`
   and refuse again with `"lora": false`, 3/3 runs stable despite the box's run-to-run nondeterminism.
3. After generating, check `decode expert cache hit rate: ...` - it must be LOW, proving the experts
   really ran on the CPU path this feature targets. A high hit rate means the run never exercised the fix.
4. Optional cross-check: the `lora`-on output with experts in RAM should agree with an all-VRAM `lora`-on
   run within the usual float tolerance (the two paths quantize activations slightly differently).
