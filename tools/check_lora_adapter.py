#!/usr/bin/env python3
"""check_lora_adapter.py - answer "will this PEFT adapter load at runtime?" before feeding it to the engine.

The runtime per-request LoRA path (src/models/qwen4exp/load/lora_runtime_internal.hpp) accepts standard
PEFT save_pretrained output as-is: base_model.model.<path>.lora_A/B.weight keys (the model.language_model.
VLM spelling too), F32/BF16/F16 payloads, fused routed-expert tensors in PEFT's stacked layout, and
all-zero mlp.experts.base_layer gate_up pairs skipped. This tool walks an adapter directory and reports
exactly what the loader would do - every pair it would collect, every zero it would skip, every refusal
by the same cause the engine names - so a 220 MB download is never wasted on a file the engine turns down.

Exit 0 when the adapter would load, 1 on any refusal. No dependencies beyond the standard library.

    tools/check_lora_adapter.py ADAPTER_DIR
    tools/check_lora_adapter.py ADAPTER_DIR --n-layers 48 --n-expert 512 --n-embd 2560 --n-ff 640
"""

import argparse
import json
import re
import struct
import sys
from pathlib import Path

ACCEPTED_DTYPES = {"F32": 4, "BF16": 2, "F16": 2}

# the same module rules the engine's kRules[] carries, in the same order
DENSE_RULES = {
    "linear_attn.in_proj_qkv": "blk.{}.attn_qkv.weight",
    "linear_attn.in_proj_z": "blk.{}.attn_gate.weight",
    "linear_attn.out_proj": "blk.{}.ssm_out.weight",
    "self_attn.q_proj": "blk.{}.attn_q.weight",
    "self_attn.k_proj": "blk.{}.attn_k.weight",
    "self_attn.v_proj": "blk.{}.attn_v.weight",
    "self_attn.o_proj": "blk.{}.attn_output.weight",
    "mlp.shared_expert.gate_proj": "blk.{}.ffn_gate_shexp.weight",
    "mlp.shared_expert.up_proj": "blk.{}.ffn_up_shexp.weight",
    "mlp.shared_expert.down_proj": "blk.{}.ffn_down_shexp.weight",
}

# The dense modules the engine's decode delta epilogue actually hooks (runtime_lora_rule_hooked in
# lora_runtime_plan.hpp); the rest would be mapped into a slot nothing reads, and the engine refuses them.
HOOKED_MODULES = {"linear_attn.out_proj", "self_attn.o_proj", "mlp.shared_expert.down_proj"}

KEY_RE = re.compile(r"^(?:model\.)?(?:language_model\.)?layers\.(\d+)\.(.+)\.lora_([AB])$")
WRAPPER = "base_model.model."
SUFFIX = ".weight"


def unwrap(kname):
    """PEFT's save_pretrained decorations, removed exactly as the engine does: the .weight suffix, then the
    LoraModel/PeftModel wrapper prefix. Files written without either still match."""
    bare = kname
    if bare.endswith(SUFFIX):
        bare = bare[: -len(SUFFIX)]
    if bare.startswith(WRAPPER):
        bare = bare[len(WRAPPER):]
    return bare


def read_header(path):
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) < 8:
            raise ValueError(f"{path}: truncated safetensors header length")
        hlen = struct.unpack("<Q", raw)[0]
        head = f.read(hlen)
        if len(head) < hlen:
            raise ValueError(f"{path}: truncated safetensors header")
        return json.loads(head), 8 + hlen


def elem_zero_bytes(dtype):
    return b"\x00" * ACCEPTED_DTYPES[dtype] if dtype == "F32" else b"\x00\x00"


def entry_all_zeros(path, data_base, entry):
    """±0 detection per dtype, mirroring the engine's entry_all_zeros: F32 zero is 0x00000000 or 0x80000000,
    BF16/F16 zero is 0x0000 or 0x8000."""
    lo, hi = entry["data_offsets"]
    dtype = entry["dtype"]
    es = ACCEPTED_DTYPES[dtype]
    with open(path, "rb") as f:
        f.seek(data_base + lo)
        blob = f.read(hi - lo)
    if len(blob) != hi - lo or (hi - lo) % es:
        return False
    if dtype == "F32":
        for i in range(0, len(blob), 4):
            w = struct.unpack("<I", blob[i:i + 4])[0]
            if w not in (0, 0x80000000):
                return False
        return True
    for i in range(0, len(blob), 2):
        h = struct.unpack("<H", blob[i:i + 2])[0]
        if h not in (0, 0x8000):
            return False
    return True


def meta_number(metadata, name):
    """PEFT writes rank/alpha into the header as strings or numbers; alpha keeps any fractional value."""
    if not isinstance(metadata, dict):
        return None
    v = metadata.get(name)
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return v
    if isinstance(v, str):
        try:
            f = float(v)
        except ValueError:
            return None
        return f
    return None


def resolve_rank_alpha(metadata, config):
    """The file's own statements first (header metadata), then the sibling adapter_config.json. rslora, DoRA
    and per-module patterns are refused by name - the runtime path scales B @ A * alpha / rank only."""
    refusals = []
    if config is not None:
        if config.get("use_rslora") is True:
            refusals.append("its adapter scales the delta with rslora; the runtime path applies B @ A * alpha / rank only")
        if config.get("use_dora") is True:
            refusals.append("its adapter scales the delta with DoRA; the runtime path applies B @ A * alpha / rank only")
        if isinstance(config.get("alpha_pattern"), dict) and config["alpha_pattern"]:
            refusals.append("its adapter sets alpha_pattern; per-module patterns are refused")
        if isinstance(config.get("rank_pattern"), dict) and config["rank_pattern"]:
            refusals.append("its adapter sets rank_pattern; per-module patterns are refused")
    rank = meta_number(metadata, "rank")
    alpha = meta_number(metadata, "alpha")
    if rank is None or alpha is None:
        if config is not None:
            rank = config.get("r", rank) if isinstance(config.get("r"), (int, float)) else rank
            alpha = config.get("lora_alpha", alpha) if isinstance(config.get("lora_alpha"), (int, float)) else alpha
    if rank is None or alpha is None:
        refusals.append(
            "its metadata lacks a usable rank/alpha (PEFT writes both into the safetensors header, or keeps "
            "them in an adapter_config.json beside the file)")
        return None, None, refusals
    if float(rank) != int(rank) or int(rank) <= 0:
        refusals.append(f"its rank {rank} is not a positive whole number")
        return None, None, refusals
    if int(rank) > 256:
        # Mirrors the engine's epilogue tile (basalt/kernels/lora_delta.hpp kLoraDeltaMaxRank)
        refusals.append(f"its rank {rank} exceeds the epilogue's shared-memory tile (256)")
        return None, None, refusals
    return int(rank), float(alpha), refusals


def check(adapter_dir, n_layers=None, geo=None):
    """Walk the adapter directory; return (lines, ok). Lines are the report; ok is whether the engine would
    load it. Mirrors collect_runtime + the pair checks, refusal by refusal."""
    d = Path(adapter_dir)
    st_path = d / "adapter_model.safetensors"
    if not st_path.is_file():
        return [f"{d}: no adapter_model.safetensors"], False
    cfg_path = d / "adapter_config.json"
    config = None
    if cfg_path.is_file():
        try:
            config = json.loads(cfg_path.read_text())
        except (ValueError, OSError) as e:
            return [f"{d}: adapter_config.json cannot be read: {e}"], False
    try:
        header, data_base = read_header(st_path)
    except (ValueError, OSError) as e:
        return [str(e)], False

    lines = []
    refusals = []
    metadata = header.get("__metadata__")
    rank, alpha, rank_refusals = resolve_rank_alpha(metadata, config)
    refusals.extend(rank_refusals)

    dense = {}    # canonical -> {"a": entry, "b": entry, "a_k":, "b_k":}
    experts = {}  # (layer, gate_up) -> same shape
    seen = {}     # (layer, module, "a"/"b") -> original key, to name duplicate collisions
    zero_skipped = 0
    n_tensors = 0
    for kname, entry in header.items():
        if kname == "__metadata__":
            continue
        n_tensors += 1
        if not isinstance(entry, dict) or "shape" not in entry:
            refusals.append(f"{kname}: not a tensor entry")
            continue
        dtype = entry.get("dtype", "")
        if dtype not in ACCEPTED_DTYPES:
            refusals.append(f"{kname}: dtype {dtype} is not F32, BF16 or F16")
            continue
        bare = unwrap(kname)
        m = KEY_RE.match(bare)
        if not m:
            refusals.append(
                f"{kname}: is not a lora_A/lora_B tensor; the runtime path merges whole adapters only "
                f"(it does not merge modules_to_save weights, bias vectors or DoRA magnitude vectors)")
            continue
        layer = int(m.group(1))
        module = m.group(2)
        half = m.group(3).lower()
        if n_layers is not None and layer >= n_layers:
            refusals.append(f"{kname}: not a model.layers.<n>.<module> tensor of this {n_layers}-layer model")
            continue
        if module not in DENSE_RULES and module not in ("mlp.experts", "mlp.experts.base_layer"):
            refusals.append(f"{kname}: module '{module}' is not a runtime merge target")
            continue
        elif module in DENSE_RULES and module not in HOOKED_MODULES:
            # The engine's decode epilogue hooks only three dense rules (runtime_lora_rule_hooked in
            # lora_runtime_plan.hpp); anything else would be mapped into a slot nothing reads.
            refusals.append(
                f"{kname}: the runtime decode path has no delta hook for module '{module}' - the delta "
                f"would be mapped but inert; load it with v1 --lora (static merge) instead")
            continue
        slot = (layer, module, half)
        if slot in seen:
            refusals.append(f"{kname}: two lora_{half.upper()} tensors map to the same {module} of layer {layer}")
            continue
        seen[slot] = kname
        if module == "mlp.experts":
            experts.setdefault((layer, False), {})[half] = (entry, kname)
        elif module == "mlp.experts.base_layer":
            experts.setdefault((layer, True), {})[half] = (entry, kname)
        else:
            canon = DENSE_RULES[module].format(layer)
            dense.setdefault(canon, {})[half] = (entry, kname)

    if n_tensors == 0:
        refusals.append("the safetensors file holds no tensors")

    # dense pairs: completeness and the pair's own shape rule (A [rank, in], B [out, rank])
    dense_pairs = []
    for canon in sorted(dense):
        halves = dense[canon]
        if "a" not in halves or "b" not in halves:
            missing = "lora_B but no lora_A" if "a" not in halves else "lora_A but no lora_B"
            refusals.append(f"{canon}: the file has {missing}")
            continue
        ae, ak = halves["a"]
        be, bk = halves["b"]
        if ae["dtype"] != be["dtype"]:
            refusals.append(f"{canon}: its A/B matrices are {ae['dtype']}/{be['dtype']}; a pair's halves must share one dtype")
            continue
        sh_a, sh_b = ae["shape"], be["shape"]
        if len(sh_a) != 2 or len(sh_b) != 2:
            refusals.append(f"{canon}: A is {sh_a}, B is {sh_b}; expected 2-D matrices")
            continue
        if rank is not None and sh_a[0] != rank:
            refusals.append(f"{canon}: A is {sh_a}, expected [rank={rank}, in=...]")
            continue
        if sh_a[0] != sh_b[1]:
            refusals.append(f"{canon}: A is {sh_a}, B is {sh_b}; the pair's ranks disagree")
            continue
        dense_pairs.append((canon, ak, bk, ae["dtype"], sh_a, sh_b))

    # expert pairs: fused layout A [E*rank, in], B [out, E*rank]; gate_up must be all zero
    expert_pairs = []
    for (layer, gate_up) in sorted(experts):
        halves = experts[(layer, gate_up)]
        what = "mlp.experts.base_layer" if gate_up else "mlp.experts"
        if "a" not in halves or "b" not in halves:
            missing = "lora_B but no lora_A" if "a" not in halves else "lora_A but no lora_B"
            refusals.append(f"layer {layer} {what}: the file has {missing}")
            continue
        ae, ak = halves["a"]
        be, bk = halves["b"]
        if ae["dtype"] != be["dtype"]:
            refusals.append(f"layer {layer} {what}: its A/B matrices are {ae['dtype']}/{be['dtype']}; a pair's halves must share one dtype")
            continue
        sh_a, sh_b = ae["shape"], be["shape"]
        if len(sh_a) != 2 or len(sh_b) != 2:
            refusals.append(f"layer {layer} {what}: A is {sh_a}, B is {sh_b}; expected 2-D matrices")
            continue
        if sh_a[0] != sh_b[1]:
            refusals.append(f"layer {layer} {what}: A is {sh_a}, B is {sh_b}; the fused ranks disagree")
            continue
        if geo is not None:
            n_expert, n_embd, n_ff = geo
            rank_eff = rank if rank is not None else sh_a[0] // max(n_expert, 1)
            want_a = [n_expert * rank_eff, n_embd if gate_up else n_ff]
            want_b = [2 * n_ff if gate_up else n_embd, n_expert * rank_eff]
            if sh_a != want_a or sh_b != want_b:
                refusals.append(
                    f"layer {layer} {what}: A is {sh_a}, B is {sh_b}; expected {want_a} and {want_b} "
                    f"for n_expert={n_expert}, n_embd={n_embd}, n_ff={n_ff}")
                continue
        if gate_up:
            if not (entry_all_zeros(st_path, data_base, ae) and entry_all_zeros(st_path, data_base, be)):
                refusals.append(
                    f"layer {layer} {what}: holds a non-zero gate_up LoRA; the runtime path applies the "
                    f"routed down_proj delta only")
                continue
            zero_skipped += 1
            continue
        expert_pairs.append((layer, ak, bk, ae["dtype"], sh_a, sh_b))

    if not refusals and not dense_pairs and not expert_pairs:
        refusals.append("holds no mappable LoRA tensors")

    lines.append(f"{st_path}: {n_tensors} tensors")
    if rank is not None and alpha is not None:
        lines.append(f"rank {rank}, alpha {alpha} (scale {alpha / rank:g})")
    for canon, ak, bk, dtype, sh_a, sh_b in dense_pairs:
        lines.append(f"dense  {canon}: A {sh_a} / B {sh_b} {dtype}  ({ak} + {bk})")
    for layer, ak, bk, dtype, sh_a, sh_b in expert_pairs:
        lines.append(f"expert layer {layer}: A {sh_a} / B {sh_b} {dtype}  ({ak} + {bk})")
    if zero_skipped:
        lines.append(f"skipped {zero_skipped} all-zero mlp.experts.base_layer gate_up pair(s)")
    for r in refusals:
        lines.append(f"REFUSED: {r}")
    lines.append("verdict: would load" if not refusals else f"verdict: {len(refusals)} refusal(s)")
    return lines, not refusals


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("adapter_dir", help="a PEFT save_pretrained directory")
    ap.add_argument("--n-layers", type=int, default=None, help="the model's layer count (refuses out-of-range layers)")
    ap.add_argument("--n-expert", type=int, default=None, help="routed expert count (checks fused shapes strictly)")
    ap.add_argument("--n-embd", type=int, default=None, help="hidden width (checks fused shapes strictly)")
    ap.add_argument("--n-ff", type=int, default=None, help="expert width (checks fused shapes strictly)")
    args = ap.parse_args(argv)
    geo = None
    if args.n_expert is not None or args.n_embd is not None or args.n_ff is not None:
        if None in (args.n_expert, args.n_embd, args.n_ff):
            print("--n-expert, --n-embd and --n-ff must be given together", file=sys.stderr)
            return 2
        geo = (args.n_expert, args.n_embd, args.n_ff)
    lines, ok = check(args.adapter_dir, args.n_layers, geo)
    for line in lines:
        print(line)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())