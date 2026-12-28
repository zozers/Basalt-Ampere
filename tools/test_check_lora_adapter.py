#!/usr/bin/env python3
"""test_check_lora_adapter.py - round-trip test for tools/check_lora_adapter.py (gate G1).

Builds synthetic PEFT save_pretrained directories - including the fused routed-expert layout written by
PEFT's own formula (A expert-major rows, B rank-major strided columns) - and asserts the checker reaches
the same verdict the runtime loader would: accepted as-is when the file is well formed, refused by the
same cause when it is not. The fused round trip also re-gathers every expert's matrices out of the file
with the engine's strided indexing and compares them to what was written, so the layout the test writes
is provably the layout the engine reads.
"""

import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_lora_adapter as cla  # noqa: E402


def f32_payload(vals):
    return b"".join(struct.pack("<f", v) for v in vals)


def bf16_payload(vals):
    # exact for the small test values: BF16 is the top half of an F32 word
    out = bytearray()
    for v in vals:
        w = struct.unpack("<I", struct.pack("<f", v))[0]
        out += struct.pack("<H", w >> 16)
    return bytes(out)


def write_safetensors(path, tensors, metadata=None):
    header = {}
    if metadata is not None:
        header["__metadata__"] = metadata
    off = 0
    blobs = b""
    for name, dtype, shape, payload in tensors:
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(payload)]}
        off += len(payload)
        blobs += payload
    hj = json.dumps(header).encode()
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        f.write(blobs)


def write_config(path, **over):
    cfg = {"r": 2, "lora_alpha": 2, "use_rslora": False, "use_dora": False,
           "alpha_pattern": {}, "rank_pattern": {}}
    cfg.update(over)
    Path(path).write_text(json.dumps(cfg))


def small(seed, n):
    # deterministic small values, exact in F32/BF16
    return [((seed * 37 + i * 13) % 9) - 4 + 0.5 * ((i * 7 + seed) % 3 - 1) for i in range(n)]


def fused_from_experts(ae_list, be_list, r, in_, out):
    """PEFT's stacked layout from per-expert matrices: A_f = cat([A_e], 0) (expert-major rows);
    B_f[o, k*E + e] = B_e[o, k] (rank-major strided columns)."""
    E = len(ae_list)
    a_f = []
    for e in range(E):
        a_f.extend(ae_list[e])
    b_f = [0.0] * (out * r * E)
    for e in range(E):
        for o in range(out):
            for k in range(r):
                b_f[o * r * E + k * E + e] = be_list[e][o * r + k]
    return a_f, b_f


class AdapterBuilder:
    """Assembles a synthetic adapter directory; every test bends exactly one thing."""

    def __init__(self, tmp):
        self.dir = Path(tmp)
        self.dir.mkdir(parents=True, exist_ok=True)

    SPELLINGS = {
        "plain": "model.",
        "vlm": "model.language_model.",
        "wrapped_plain": "base_model.model.model.",
        "wrapped_vlm": "base_model.model.model.language_model.",
    }

    def dense_pair(self, spelling, layer, module, dtype="F32", rank=2, in_=8, out=16, seed=1):
        p = self.SPELLINGS[spelling]
        a = small(seed, rank * in_)
        b = small(seed + 100, out * rank)
        pa = f32_payload(a) if dtype == "F32" else bf16_payload(a)
        pb = f32_payload(b) if dtype == "F32" else bf16_payload(b)
        return [
            (f"{p}layers.{layer}.{module}.lora_A.weight", dtype, [rank, in_], pa),
            (f"{p}layers.{layer}.{module}.lora_B.weight", dtype, [out, rank], pb),
        ]

    def expert_pair(self, layer, gate_up=False, E=4, r=2, dtype="F32", zero=False, seed=7):
        if gate_up:
            in_, out = 16, 16   # n_embd -> 2 * n_ff
        else:
            in_, out = 8, 16    # n_ff -> n_embd
        ae_list = [[0.0] * (r * in_) for _ in range(E)] if zero else [small(seed + e, r * in_) for e in range(E)]
        be_list = [[0.0] * (out * r) for _ in range(E)] if zero else [small(seed + 50 + e, out * r) for e in range(E)]
        a_f, b_f = fused_from_experts(ae_list, be_list, r, in_, out)
        module = "mlp.experts.base_layer" if gate_up else "mlp.experts"
        pa = f32_payload(a_f) if dtype == "F32" else bf16_payload(a_f)
        pb = f32_payload(b_f) if dtype == "F32" else bf16_payload(b_f)
        return [
            (f"base_model.model.model.language_model.layers.{layer}.{module}.lora_A.weight", dtype, [E * r, in_], pa),
            (f"base_model.model.model.language_model.layers.{layer}.{module}.lora_B.weight", dtype, [out, E * r], pb),
        ], (ae_list, be_list, E, r, in_, out)

    def write(self, tensors, metadata=None, **cfg_over):
        write_safetensors(self.dir / "adapter_model.safetensors", tensors, metadata)
        write_config(self.dir / "adapter_config.json", **cfg_over)
        return str(self.dir)


class CheckLoraAdapterTest(unittest.TestCase):
    def run_check(self, d, **kw):
        return cla.check(d, **kw)

    def test_valid_mixed_adapter_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            tensors = []
            tensors += b.dense_pair("wrapped_plain", 2, "linear_attn.out_proj")
            tensors += b.dense_pair("plain", 5, "self_attn.o_proj", dtype="BF16")
            tensors += b.dense_pair("wrapped_vlm", 3, "mlp.shared_expert.down_proj", dtype="F16")
            exp, _ = b.expert_pair(3)
            tensors += exp
            zg, _ = b.expert_pair(3, gate_up=True, zero=True)
            tensors += zg
            d = b.write(tensors, metadata={"rank": "2", "alpha": "2"})
            lines, ok = self.run_check(d)
            text = "\n".join(lines)
            self.assertTrue(ok, text)
            self.assertIn("blk.2.ssm_out.weight", text)
            self.assertIn("blk.5.attn_output.weight", text)
            self.assertIn("blk.3.ffn_down_shexp.weight", text)
            self.assertIn("expert layer 3", text)
            self.assertIn("skipped 1 all-zero", text)
            self.assertIn("rank 2, alpha 2", text)

    def test_fused_round_trip_per_expert(self):
        # the layout the test writes is provably the layout the engine gathers: re-derive every expert's
        # matrices from the file with the strided indexing and compare to what was written
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            E, r, in_, out = 6, 2, 8, 16
            exp, truth = b.expert_pair(1, E=E, r=r)
            ae_list, be_list, *_ = truth
            d = b.write(exp)
            lines, ok = self.run_check(d)
            self.assertTrue(ok, "\n".join(lines))
            header, data_base = cla.read_header(Path(d) / "adapter_model.safetensors")
            kname = f"base_model.model.model.language_model.layers.1.mlp.experts.lora_B.weight"
            entry = header[kname]
            lo, hi = entry["data_offsets"]
            blob = (Path(d) / "adapter_model.safetensors").read_bytes()[data_base + lo: data_base + hi]
            b_f = list(struct.unpack("<%df" % (len(blob) // 4), blob))
            for e in range(E):
                for o in range(out):
                    for k in range(r):
                        got = b_f[o * r * E + k * E + e]
                        want = be_list[e][o * r + k]
                        self.assertEqual(got, want, f"expert {e} element ({o},{k})")

    def test_rslora_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            d = b.write(b.dense_pair("plain", 0, "self_attn.o_proj"), use_rslora=True)
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("rslora", "\n".join(lines))

    def test_dora_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            d = b.write(b.dense_pair("plain", 0, "self_attn.o_proj"), use_dora=True)
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("DoRA", "\n".join(lines))

    def test_patterns_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            d = b.write(b.dense_pair("plain", 0, "self_attn.o_proj"), alpha_pattern={"x": 4})
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("per-module patterns are refused", "\n".join(lines))

    def test_nonzero_gate_up_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            zg, _ = b.expert_pair(2, gate_up=True, zero=False)
            d = b.write(zg)
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("non-zero gate_up", "\n".join(lines))

    def test_half_pairs_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            pair = b.dense_pair("plain", 1, "self_attn.o_proj")
            d = b.write([pair[0]])
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("lora_A but no lora_B", "\n".join(lines))
            exp, _ = b.expert_pair(1)
            d2 = b.write([exp[0]])
            lines2, ok2 = self.run_check(d2)
            self.assertFalse(ok2)
            self.assertIn("mlp.experts", "\n".join(lines2))

    def test_unknown_module_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            d = b.write([
                ("model.layers.0.self_attn.q_norm.lora_A.weight", "F32", [2, 4], f32_payload(small(1, 8))),
                ("model.layers.0.self_attn.q_norm.lora_B.weight", "F32", [8, 2], f32_payload(small(2, 16))),
            ])
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("not a runtime merge target", "\n".join(lines))

    def test_mixed_pair_dtypes_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            pair = b.dense_pair("plain", 0, "self_attn.o_proj")
            tensors = [pair[0],
                       ("base_model.model.model.layers.0.self_attn.o_proj.lora_B.weight", "BF16", [16, 2],
                        bf16_payload(small(101, 32)))]
            d = b.write(tensors)
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("must share one dtype", "\n".join(lines))

    def test_quantized_dtype_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            d = b.write([("model.layers.0.self_attn.o_proj.lora_A.weight", "Q8_0", [2, 8], b"\x00" * 16)])
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("is not F32, BF16 or F16", "\n".join(lines))

    def test_geometry_strict_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            exp, _ = b.expert_pair(1, E=4, r=2)   # A [8, 8], B [16, 8]: n_ff 8 -> n_embd 16
            d = b.write(exp)
            _, ok = self.run_check(d, geo=(4, 16, 8))
            self.assertTrue(ok)
            _, ok2 = self.run_check(d, geo=(4, 16, 4))   # wrong n_ff
            self.assertFalse(ok2)
            lines, _ = self.run_check(d, geo=(4, 16, 4))
            self.assertIn("expected", "\n".join(lines))

    def test_layer_bound_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            d = b.write(b.dense_pair("plain", 8, "self_attn.o_proj"))
            lines, ok = self.run_check(d, n_layers=8)
            self.assertFalse(ok)
            self.assertIn("8-layer model", "\n".join(lines))

    def test_duplicate_spellings_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            tensors = b.dense_pair("plain", 3, "self_attn.o_proj")
            tensors += b.dense_pair("vlm", 3, "self_attn.o_proj", seed=50)
            d = b.write(tensors)
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("two lora_A tensors map to the same", "\n".join(lines))

    def test_rank_alpha_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            pair = b.dense_pair("plain", 0, "self_attn.o_proj")
            d = b.write(pair, metadata={"rank": "2", "alpha": "3.5"})
            lines, ok = self.run_check(d)
            self.assertTrue(ok)
            self.assertIn("rank 2, alpha 3.5 (scale 1.75)", "\n".join(lines))
            d2 = b.write(pair)   # no metadata: the sibling config carries r=2, alpha=2
            lines2, ok2 = self.run_check(d2)
            self.assertTrue(ok2)
            self.assertIn("rank 2, alpha 2", "\n".join(lines2))

    def test_unhooked_module_refused(self):
        # The decode epilogue hooks only out_proj/o_proj/down_proj (and experts); an adapter targeting
        # q_proj would get a mapped-but-inert delta, so the engine refuses it by name.
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            pair = b.dense_pair("plain", 0, "self_attn.q_proj")
            d = b.write(pair)
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("no delta hook for module 'self_attn.q_proj'", "\n".join(lines))

    def test_unknown_module_refused_without_crash(self):
        # Regression: an unknown module used to fall through to DENSE_RULES[module] and KeyError.
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            pair = b.dense_pair("plain", 0, "embed_tokens")
            d = b.write(pair)
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("is not a runtime merge target", "\n".join(lines))

    def test_rank_beyond_epilogue_tile_refused(self):
        # The engine's epilogue holds a fixed shared-memory tile (kLoraDeltaMaxRank = 256); the validator
        # mirrors the refusal so an oversized adapter is caught before the download.
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            pair = b.dense_pair("plain", 0, "self_attn.o_proj")
            d = b.write(pair, metadata={"rank": "300", "alpha": "2"})
            lines, ok = self.run_check(d)
            self.assertFalse(ok)
            self.assertIn("exceeds the epilogue's shared-memory tile (256)", "\n".join(lines))

    def test_missing_file_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            lines, ok = self.run_check(tmp)
            self.assertFalse(ok)
            self.assertIn("no adapter_model.safetensors", "\n".join(lines))

    def test_cli_exit_codes(self):
        with tempfile.TemporaryDirectory() as tmp:
            b = AdapterBuilder(tmp)
            d = b.write(b.dense_pair("plain", 0, "self_attn.o_proj"))
            self.assertEqual(cla.main([d]), 0)
            self.assertEqual(cla.main([str(Path(tmp) / "missing")]), 1)


if __name__ == "__main__":
    unittest.main()