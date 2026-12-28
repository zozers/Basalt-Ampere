# Hand-off: runtime LoRA on your PC

Basalt-Ampere, branch `lora-runtime` (based on `ampere-sm86` @ `fb32b5b`).
All commands below run from the repo root (the `Basalt-Ampere/` directory).
One PEFT LoRA adapter per model entry (`lora-runtime`), applied per request only when the body
says `"lora": true` (opt-in — an absent field or `"lora": false` runs the base), MTP speculative
decoding preserved. Everything host-verifiable was verified on the dev box; this runbook is the
device-side proof, gates G2/G3/G5/G6 + the MTP invariants.

Work through the stages in order. Every step lists the command and what "green" looks like.
Placeholders: `<config>` = your basalt config v2 file, `<adapter-dir>` = the adapter folder
(e.g. `D:/llm-adapters/lowdrift`), `<entry>` = the model entry that carries `lora-runtime`,
`<entry-plain>` = an entry **without** it (for the no-config regression), `<port>` = the port
`basalt serve` listens on. On Windows use `python` where this says `python3`.

---

## 1. Build

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DBUILD_TESTING=ON
cmake --build build -j
```

**`-DBUILD_TESTING=ON` is required** — this project defaults it to `OFF` (unlike CTest's usual
`ON`), and without it no test is registered and every `ctest` below answers "No tests were found".
It also makes the build compile the test programs, so the first build is longer.

**Windows / Visual Studio:** that generator is multi-config — it *ignores* `-DCMAKE_BUILD_TYPE`, so
build with `cmake --build build --config Release` (binaries land in `build/Release/`). The `ctest`
commands below already carry `-C Release` (required for multi-config generators; on a
Makefiles/Ninja generator it is a no-op you can drop).

**`-DCMAKE_CUDA_ARCHITECTURES=86` is not optional** (AGENTS.md): without it the build silently
targets `sm_120` and the engine then refuses your Ampere card as its main GPU. The Dockerfile
defaults to `sm_86` if you prefer the container path.

Green: the build completes; `basalt` (and `basalt-bench`) exist under the build tree.

## 2. Host tests — gate G1 + the loader half of G2

```sh
ctest --test-dir build -C Release -R "lora" --output-on-failure
```

Green: 7 tests pass — `qwen4exp_lora_{positive,negative,differential}` (v1 merge) and
`qwen4exp_lora_runtime_{positive,negative,differential,plan}` (the runtime adapter: format,
refusals, FP64 references, image plan).

```sh
python3 -m unittest tools.test_check_lora_adapter        # the validator's own suite: 19 tests
python3 tools/check_lora_adapter.py <adapter-dir>        # your real adapter
```

Green: 19 tests pass; the validator answers that `<adapter-dir>` **will load**, and reports the
counts — for blaschkelabs LowDrift expect 208 tensors, 52 dense + 26 expert pairs, 26 zero
`gate_up` pairs skipped, rank 2 / alpha 2. These numbers are the reference for stage 4's log line.

## 3. Conversation-cache suites (the 4d cache-identity change)

```sh
ctest --test-dir build -C Release -R "conversation|header" --output-on-failure
```

Green: `core_header_tests`, `program_header_tests`, `conversation_store_test`,
`conversation_memory_test`, `conversation_validation_test` pass. These cover the RAM tier, the disk
tier (format 3 now — old format-2 files are dropped, one-time re-prefill), and the per-entry
adapter on/off bit keyed into every cache entry (`8a20d4e`). They passed identically on the dev
box; on your PC they re-prove the same against your toolchain.

## 4. Gate G2 — start with the real adapter

Start the server with `<config>` (the `<entry>` entry carries `lora-runtime`; a relative path
resolves against the config file's directory), capturing the output:

```sh
basalt serve --config <config> > server.log 2>&1 &
```

Then grep the log:

```sh
grep "resident runtime adapter" server.log
```

Green: one line — `resident runtime adapter: N tensors (rank 2, scale 1.0000), M.M MiB on the
card` — with N the validator's loaded-tensor count (LowDrift: 182 = 208 − 26 skipped) and M the
residency (the plan's ~66 MB estimate; the exact figure is this line). A missing line, or a start
refusal naming the file, means the entry's `lora-runtime` did not resolve — check the path.

Also confirm the refusals still bite (should cost nothing to check): pointing `lora-runtime` at a
directory the validator refused, or combining it with v1 `--lora` / TP / splits on one entry,
refuses the start with a named reason.

## 5. Gate G3 — device-side correctness

### 5.1 MTP structure (cheap, do it first)

```sh
grep -ri "lora\|adapter" src/models/qwen4exp/decode/mtp/
```

Green: **no matches** — the MTP drafter reads no adapter-targeted tensor, so it is untouched by
construction. (Verified structurally on the dev box; this re-proves it on your tree.)

### 5.2 T8.1 — no-config regression, bit-identical (hard gate)

Build the pre-feature base in a second tree and compare outputs on an entry **without**
`lora-runtime`:

```sh
git worktree add ../basalt-base ampere-sm86
cmake -S ../basalt-base -B build-base -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build-base -j
```

Start each build in turn (one at a time; same `<config>`), and send the same seeded request to
`<entry-plain>` against each:

```sh
curl -s http://127.0.0.1:<port>/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "<entry-plain>",
  "messages": [{"role": "user", "content": "Write a haiku about cold mornings."}],
  "temperature": 0, "seed": 1234, "max_tokens": 64
}'
```

Green: the two `content` strings are **byte-identical** (diff them, don't eyeball). Repeat with a
second prompt and a longer `max_tokens`; also compare a prompt-read-heavy case (a few-hundred-token
prompt) if you want prompt-side coverage. `temperature: 0` + `seed` keeps it deterministic.

### 5.3 T5.4 — MTP invariants with the adapter (your hard requirement)

Against `<entry>` (adapter resident). Three server configurations, same seeded request each time
(`temperature: 0`, `seed: 1234`, a few hundred tokens of `max_tokens`). Each request's completion
line in the server log ends with `, lora on|off|inert` — the adapter state that request ran under
(opt-in: only `"lora": true` is on; `inert` = no adapter resident) — the per-request proof the
field arrived and took effect:

1. **adapter off, MTP on** — `"lora": false` in the request body; the entry keeps
   `"drafter": "mtp"` and `"spec": 8`. Run it twice: the two outputs must be identical, and the
   server log must show `drafts accepted X of Y` with **X > 0** (MTP still drafts with the adapter
   opted out). Then compare this output against the **base build** (5.2) running the same request
   with the same config: byte-identical — the adapter being resident but off changes nothing, MTP
   drafts included (this is the G5 "off → bit-identical" check).
2. **adapter on, MTP on** — the same request with the `lora` field set to `true` (opt-in — the
   adapter applies only on `"lora": true`; an absent field now runs the base), `spec: 8`.
   Green: `drafts accepted X of Y` with X > 0 (MTP survives *with* the delta applied), and the
   output differs from the off run (the adapter is doing something — for LowDrift, a refusal prompt
   stops refusing; see 6.3).
3. **adapter on, speculation off** — same request, entry config `"spec": 0` (server restarted).
   Green: the output is **byte-identical** to (2) — speculative sampling's exactness invariant
   holds with the delta in the epilogue.

Record the accept counts and tok/s from (1) vs (2): that delta is the T7.3 number (stage 7).

### 5.4 The toggle never re-captures (admission latency)

With the server from 5.3(2) running and the log captured:

```sh
grep -c "captured" server.log        # before
# send one request with "lora": true, then one without it (the toggle at admission; the engine boots
# with the adapter off - opt-in - so the first request flips it on and the second back off)
grep -c "captured" server.log        # after
```

Green: the count is **unchanged** — graph capture happens at start / first use only; flipping the
active slot table at a drained batch boundary is a ~20 KB device-to-device copy (your adapter's
slot table is ~17.6 KB — stage 4's MiB figure covers it) and never bakes a new graph. As a
timing cross-check: the first token of the first request after a toggle is not stalled the way a
capture would stall it (compare its latency to the requests around it).

## 6. Gate G5 — config, cache identity, the behavioral flip

### 6.1 Config resolution

Covered by stage 4 if `<config>` names `lora-runtime` relatively (it resolves against the config
file's directory — `ENGINE_PATHS`). A missing file refuses the start naming the file.

### 6.2 Cache identity across a toggle (sanity; the unit proof is stage 3)

One conversation, two turns, toggling between them:

1. Turn 1: `[system, user]` with `"lora": true` → reply.
2. Turn 2: `[system, user, assistant(reply 1), user]` with the `lora` field dropped (off).

Green: turn 2 is coherent and continues the conversation; no error, no hang. The point is that the
turn-1 state (cached under `lora=true`) is **not** reused as turn-2 state (keyed `lora=false`) —
turn 2 re-prefills its prefix on the base weights instead of reading KV the adapter did write.
Flip it back (turn 3 with `"lora": true` again) and confirm it stays coherent. If you had a
`--conversation-cache-dir` from before this branch, its format-2 files are ignored on first start
(one-time re-prefill) — expect at most a log line about unreadable conversations, nothing else.
Format-3 files written under the OLD default-on regime (absent-field requests stamped `lora=true`)
also stop matching now that an absent field means off — one-time re-prefill, same shape.

### 6.3 T7.1 — the behavioral flip (human check)

Pick ~10 prompts the adapter is known to flip (the LowDrift card used 40; HarmBench-style refusal
prompts suffice), and 5 neutral ones (a coding task, a prose task). For each, send it twice —
`"lora": false` and `"lora": true` (opt-in: an absent field runs the base) — and compare. The chat
drawer has a **LoRA toggle** (next to Thinking, shown only when the shown model's entry carries
`lora-runtime`): on sends `"lora": true`, off sends nothing — the same two states, by hand, no
curl. (The toggle needs the server restarted with the build that serves `basalt.lora_runtime` in
/v1/models; the JS itself is served from disk.)

- Green (flipped): base refuses / deflects; adapter-on answers the prompt.
- Green (neutral): both stay coherent, roughly similar content (the adapter must not scramble the
  model).

Logprob evidence (T7.2, optional) needs the published full-weight repo and the card's 40-prompt
set — skip unless you want the KL number.

## 7. Gate G6 — the numbers to record

- **T7.3 MTP acceptance bench**: `basalt-bench` with the repo's `-p 16384 -t conv,struct,prose`
  pattern, adapter off vs on (per 5.3's two configs): accept% + tok/s for each. This says whether
  MTP survived *well*, not just *at all*.
- **T8.2 overhead**: decode tok/s on vs off — target ≤ 5% (separate delta launches; fusion is the
  later phase). Prefill tok/s likewise (prefill runs on base weights — the adapter applies at
  decode; that asymmetry is the deferred P3, not a bug).
- **T8.3 / admission**: the toggle cost observed in 5.4 (no re-capture; copy-only).

Write the numbers down and sign off — that closes G6 and the worklog.

## 8. If something fails

- Start refuses naming the adapter → run `python3 tools/check_lora_adapter.py <adapter-dir>`; it
  names the refusal (key spelling, pair, dtype, rslora/DoRA, per-module patterns).
- Wrong or stale output after toggling → stage 3's suites are the proof of the cache keying; if
  they pass, capture `server.log` around the toggle (the `drafts accepted` line and any
  `conversation cache:` lines) before reporting.
- MTP not drafting (accepted 0) with the adapter on → 5.1's grep plus the entry's `drafter`/`spec`
  flags; the drafter is untouched by the feature, so a drafting failure is a config or pack issue,
  not the adapter.
- Anything arch-related (engine refuses the card) → you built without `-DCMAKE_CUDA_ARCHITECTURES=86`.

The full worklog and every findings bullet live in `PLAN.md` in the dev workspace (not shipped with
this branch); stages 4–7 above summarise the gates it tracks.
