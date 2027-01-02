"""Tests for Mamad8 / Diffusers / sound-only LoRA interoperability in MAGI-2-ComfyUI."""

from __future__ import annotations

import importlib.util
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

import torch
from safetensors.torch import save_file

from backend.long_video import moe_mlp_forward
from backend.lora import (
    active,
    apply_lora_delta,
    is_active_spec,
    load_lora_entries,
    parse_sound_strength,
    schedule,
    slice_sizes,
    spec_strengths,
)
from backend.native.config import MoEConfig, ModelConfig
from backend.native.transformer import ForwardContext, MoELayer
from backend.pipeline import _make_checkpoint_path

ROOT = Path(__file__).resolve().parents[1]


def _load_pkg():
    sys.path.insert(0, str(ROOT.parent))
    name = "magi2_w4a8_lora_interop_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


class LoraInteropTests(unittest.TestCase):
    def test_parse_sound_strength_and_spec_strengths(self):
        self.assertIsNone(parse_sound_strength(None))
        self.assertIsNone(parse_sound_strength(""))
        self.assertIsNone(parse_sound_strength("same"))
        self.assertIsNone(parse_sound_strength("  SAME "))
        self.assertEqual(parse_sound_strength("1"), 1.0)
        self.assertEqual(parse_sound_strength("0,75"), 0.75)
        self.assertEqual(parse_sound_strength(-0.5), -0.5)
        for bad in ("abc", "nan", "inf", "101", "-101"):
            with self.assertRaises(ValueError):
                parse_sound_strength(bad)

        self.assertEqual(spec_strengths({"strength": 0.0, "sound_strength": "1"}), (0.0, 1.0))
        self.assertEqual(spec_strengths({"strength": 0.6, "sound_strength": "same"}), (0.6, 0.6))
        self.assertTrue(is_active_spec({"strength": 0.0, "sound_strength": "1"}))
        self.assertFalse(is_active_spec({"strength": 0.0, "sound_strength": "0"}))
        self.assertFalse(is_active_spec({"strength": 0.0, "sound_strength": "same"}))

    def test_slice_sizes(self):
        sizes = [10, 4, 3]
        self.assertEqual(slice_sizes(sizes, 0, 6), [6, 0, 0])
        self.assertEqual(slice_sizes(sizes, 6, 12), [4, 2, 0])
        self.assertEqual(slice_sizes(sizes, 10, 17), [0, 4, 3])
        self.assertEqual(slice_sizes(sizes, 0, 17), [10, 4, 3])
        self.assertEqual(slice_sizes(sizes, 11, 13), [0, 2, 0])

    def test_shared_2d_lora_on_num_modality_3_sound_only(self):
        """Matches magi2_sound_lora_v1_experimental_mamad8.safetensors exact tensor layout:
        2D [r, in] / [out, r] on num_modality=3 layers with strength=0, sound_strength=1."""
        torch.manual_seed(0)
        sizes = [5, 3, 2]
        x = torch.randn(sum(sizes), 8, dtype=torch.bfloat16)
        base_out = torch.randn(sum(sizes), 6, dtype=torch.bfloat16)
        a = torch.randn(4, 8, dtype=torch.bfloat16)
        b = torch.randn(6, 4, dtype=torch.bfloat16)

        got = apply_lora_delta(base_out, x, sizes, num_modality=3, adapters=[(a, b, 0.0, 1.0)])
        # Video (0..5) and text (8..10) must be bit-for-bit untouched
        self.assertTrue(torch.equal(got[:5], base_out[:5]))
        self.assertTrue(torch.equal(got[8:], base_out[8:]))
        # Audio (5..8) must get the exact LoRA delta
        expected_aud = base_out[5:8] + (x[5:8] @ a.t() @ b.t())
        self.assertTrue(torch.allclose(got[5:8], expected_aud, atol=1e-2, rtol=1e-2))

    def test_num_modality_1_sound_only_splits_modalities(self):
        torch.manual_seed(1)
        sizes = [6, 4, 2]
        x = torch.randn(sum(sizes), 8, dtype=torch.bfloat16)
        base_out = torch.randn(sum(sizes), 10, dtype=torch.bfloat16)
        a = torch.randn(4, 8, dtype=torch.bfloat16)
        b = torch.randn(10, 4, dtype=torch.bfloat16)

        got = apply_lora_delta(base_out, x, sizes, num_modality=1, adapters=[(a, b, 0.0, 0.75)])
        self.assertTrue(torch.equal(got[:6], base_out[:6]))
        self.assertTrue(torch.equal(got[10:], base_out[10:]))
        expected_aud = base_out[6:10] + ((x[6:10] @ a.t() @ b.t()) * 0.75).to(base_out.dtype)
        self.assertTrue(torch.allclose(got[6:10], expected_aud, atol=1e-2, rtol=1e-2))

    def test_stacked_and_3d_and_legacy_3tuple_backcompat(self):
        torch.manual_seed(2)
        sizes = [3, 2, 1]
        x = torch.randn(6, 4, dtype=torch.bfloat16)
        base = torch.zeros(6, 6, dtype=torch.bfloat16)
        # 3D [M, r, in] / [M, out, r] with split strength
        a3 = torch.randn(3, 2, 4, dtype=torch.bfloat16)
        b3 = torch.randn(3, 6, 2, dtype=torch.bfloat16)
        out3 = apply_lora_delta(base, x, sizes, num_modality=3, adapters=[(a3, b3, 0.5, 2.0)])
        self.assertTrue(torch.allclose(out3[:3], (x[:3] @ a3[0].t() @ b3[0].t()) * 0.5, atol=1e-2))
        self.assertTrue(torch.allclose(out3[3:5], (x[3:5] @ a3[1].t() @ b3[1].t()) * 2.0, atol=1e-2))
        self.assertTrue(torch.allclose(out3[5:], (x[5:] @ a3[2].t() @ b3[2].t()) * 0.5, atol=1e-2))

        # Stacked 2D B [3*out, r] with legacy 3-tuple (a, b, scale)
        a2 = torch.randn(2, 4, dtype=torch.bfloat16)
        b2_stacked = torch.randn(18, 2, dtype=torch.bfloat16)
        out_st = apply_lora_delta(base, x, sizes, num_modality=3, adapters=[(a2, b2_stacked, 1.0)])
        self.assertTrue(torch.allclose(out_st[3:5], x[3:5] @ a2.t() @ b2_stacked[6:12].t(), atol=1e-2))

        # Legacy 5-tuple entry in active()
        a1 = torch.ones(2, 4, dtype=torch.bfloat16)
        b1 = torch.ones(6, 2, dtype=torch.bfloat16)
        self.assertEqual(len(active([(a1, b1, 0.5, 1, 10)], 0)), 1)
        self.assertEqual(active([(a1, b1, 0.5, 1, 10)], 0)[0][2:], (0.5, 0.5))

    def test_suffix_formats_prefixes_and_use_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            cases = [
                ("mamad.safetensors", "block.layers.0.attention.linear_qkv.lora_A", "block.layers.0.attention.linear_qkv.lora_B"),
                ("peft.safetensors", "base_model.model.diffusion_model.block.layers.2.mlp.split_linear.lora_A.default.weight",
                 "base_model.model.diffusion_model.block.layers.2.mlp.split_linear.lora_B.default.weight"),
                ("diffusers.safetensors", "transformer.block.layers.5.attention.linear_proj.lora_A.weight",
                 "transformer.block.layers.5.attention.linear_proj.lora_B.weight"),
                ("kohya.safetensors", "model.block.layers.7.mlp.shared_down_proj.lora_down.weight",
                 "model.block.layers.7.mlp.shared_down_proj.lora_up.weight"),
            ]
            expected_pfxs = [
                "block.layers.0.attention.linear_qkv",
                "block.layers.2.mlp.split_linear",
                "block.layers.5.attention.linear_proj",
                "block.layers.7.mlp.shared_down_proj",
            ]
            for (fname, ka, kb), want_pfx in zip(cases, expected_pfxs):
                p = Path(d) / fname
                save_file(
                    {ka: torch.ones(4, 8), kb: torch.ones(6, 4)},
                    str(p),
                    metadata={"use": "strength_model 0, sound_strength 1"},
                )
                # Sound-only load: strength=0, sound_strength="1"
                loaded = load_lora_entries([{"path": p, "strength": 0.0, "sound_strength": "1"}])
                self.assertIn(want_pfx, loaded)
                _, _, v_sc, s_sc, _, _ = loaded[want_pfx][0]
                self.assertEqual(v_sc, 0.0)
                self.assertEqual(s_sc, 1.0)

            # Loading with default strength=1, sound_strength="same" prints helpful note from "use" metadata
            buf = io.StringIO()
            with redirect_stdout(buf):
                load_lora_entries([{"path": Path(d) / "mamad.safetensors", "strength": 1.0, "sound_strength": "same"}])
            self.assertIn("recommends strength=0, sound_strength=1", buf.getvalue())

    def test_single_modality_3d_squeeze_and_alpha_scaling(self):
        """Verify [1, r, in] / [1, out, r] single-modality 3D LoRA tensors (e.g. RadixArk/MAGI-2-Ludicrous-Preview)
        are squeezed to 2D on load and that lora_alpha / rank scaling works for both [1, r, in] and [3, r, in] layouts."""
        torch.manual_seed(7)
        rank, in_f, out_f = 16, 12, 10
        a1_3d = torch.randn(1, rank, in_f, dtype=torch.bfloat16)
        b1_3d = torch.randn(1, out_f, rank, dtype=torch.bfloat16)
        a3_3d = torch.randn(3, rank, in_f, dtype=torch.bfloat16)
        b3_3d = torch.randn(3, out_f, rank, dtype=torch.bfloat16)
        # Separate module with per-module .alpha tensor overriding metadata lora_alpha
        a1_ov = torch.randn(1, 8, in_f, dtype=torch.bfloat16)
        b1_ov = torch.randn(1, out_f, 8, dtype=torch.bfloat16)
        a3_ov = torch.randn(3, 8, in_f, dtype=torch.bfloat16)
        b3_ov = torch.randn(3, out_f, 8, dtype=torch.bfloat16)

        pfx_single = "block.layers.2.mlp.shared_down_proj"
        pfx_multi = "block.layers.2.attention.linear_qkv"
        pfx_single_ov = "block.layers.3.mlp.shared_down_proj"
        pfx_multi_ov = "block.layers.3.attention.linear_qkv"

        with tempfile.TemporaryDirectory() as d:
            # 1) File metadata lora_alpha=4 with rank=16 -> ratio 0.25 (same ratio as alpha=32, rank=128)
            p_meta = Path(d) / "ludicrous_like.safetensors"
            save_file(
                {
                    f"{pfx_single}.lora_A": a1_3d,
                    f"{pfx_single}.lora_B": b1_3d,
                    f"{pfx_multi}.lora_A": a3_3d,
                    f"{pfx_multi}.lora_B": b3_3d,
                    f"{pfx_single_ov}.lora_A": a1_ov,
                    f"{pfx_single_ov}.lora_B": b1_ov,
                    f"{pfx_single_ov}.alpha": torch.tensor(2.0),
                    f"{pfx_multi_ov}.lora_A": a3_ov,
                    f"{pfx_multi_ov}.lora_B": b3_ov,
                    f"{pfx_multi_ov}.alpha": torch.tensor(6.0),
                },
                str(p_meta),
                metadata={"lora_alpha": "4"},
            )
            loaded = load_lora_entries([{"path": p_meta, "strength": 0.8, "sound_strength": "0.4"}])

            # [1, r, in] / [1, out, r] squeezed to 2D with metadata alpha/rank = 4/16 = 0.25
            a_s, b_s, v_s, s_s, _, _ = loaded[pfx_single][0]
            self.assertEqual(tuple(a_s.shape), (rank, in_f))
            self.assertEqual(tuple(b_s.shape), (out_f, rank))
            self.assertAlmostEqual(v_s, 0.8 * (4.0 / rank), places=6)
            self.assertAlmostEqual(s_s, 0.4 * (4.0 / rank), places=6)

            # [3, r, in] / [3, out, r] preserved as 3D with metadata alpha/rank = 4/16 = 0.25
            a_m, b_m, v_m, s_m, _, _ = loaded[pfx_multi][0]
            self.assertEqual(tuple(a_m.shape), (3, rank, in_f))
            self.assertEqual(tuple(b_m.shape), (3, out_f, rank))
            self.assertAlmostEqual(v_m, 0.8 * (4.0 / rank), places=6)
            self.assertAlmostEqual(s_m, 0.4 * (4.0 / rank), places=6)

            # Per-module .alpha overrides metadata lora_alpha for both [1, r, in] and [3, r, in]
            a_so, b_so, v_so, s_so, _, _ = loaded[pfx_single_ov][0]
            self.assertEqual(tuple(a_so.shape), (8, in_f))
            self.assertEqual(tuple(b_so.shape), (out_f, 8))
            self.assertAlmostEqual(v_so, 0.8 * (2.0 / 8.0), places=6)
            self.assertAlmostEqual(s_so, 0.4 * (2.0 / 8.0), places=6)

            a_mo, b_mo, v_mo, s_mo, _, _ = loaded[pfx_multi_ov][0]
            self.assertEqual(tuple(a_mo.shape), (3, 8, in_f))
            self.assertEqual(tuple(b_mo.shape), (3, out_f, 8))
            self.assertAlmostEqual(v_mo, 0.8 * (6.0 / 8.0), places=6)
            self.assertAlmostEqual(s_mo, 0.4 * (6.0 / 8.0), places=6)

            # 2) Default alpha == rank (ratio 1.0) when neither metadata nor .alpha is set
            p_def = Path(d) / "default_alpha.safetensors"
            save_file(
                {
                    f"{pfx_single}.lora_A": a1_3d,
                    f"{pfx_single}.lora_B": b1_3d,
                    f"{pfx_multi}.lora_A": a3_3d,
                    f"{pfx_multi}.lora_B": b3_3d,
                },
                str(p_def),
            )
            loaded_def = load_lora_entries([{"path": p_def, "strength": 1.0, "sound_strength": "same"}])
            self.assertEqual(loaded_def[pfx_single][0][2:4], (1.0, 1.0))
            self.assertEqual(loaded_def[pfx_multi][0][2:4], (1.0, 1.0))

        # 3) Apply loaded adapters on num_modality=1 (uniform and split) and num_modality=3
        sizes = [4, 3, 2]
        x = torch.randn(sum(sizes), in_f, dtype=torch.bfloat16)
        base = torch.randn(sum(sizes), out_f, dtype=torch.bfloat16)

        # num_modality=1 uniform
        out_m1_u = apply_lora_delta(base, x, sizes, num_modality=1, adapters=[(a_s, b_s, v_s, v_s)])
        ref_m1_u = base + ((x @ a1_3d[0].t() @ b1_3d[0].t()) * v_s).to(base.dtype)
        self.assertTrue(torch.allclose(out_m1_u, ref_m1_u, atol=2e-2, rtol=2e-2))

        # num_modality=1 split video/text vs audio
        out_m1_s = apply_lora_delta(base, x, sizes, num_modality=1, adapters=[(a_s, b_s, v_s, s_s)])
        ref_vid = base[:4] + ((x[:4] @ a1_3d[0].t() @ b1_3d[0].t()) * v_s).to(base.dtype)
        ref_aud = base[4:7] + ((x[4:7] @ a1_3d[0].t() @ b1_3d[0].t()) * s_s).to(base.dtype)
        ref_txt = base[7:] + ((x[7:] @ a1_3d[0].t() @ b1_3d[0].t()) * v_s).to(base.dtype)
        self.assertTrue(torch.allclose(out_m1_s[:4], ref_vid, atol=2e-2, rtol=2e-2))
        self.assertTrue(torch.allclose(out_m1_s[4:7], ref_aud, atol=2e-2, rtol=2e-2))
        self.assertTrue(torch.allclose(out_m1_s[7:], ref_txt, atol=2e-2, rtol=2e-2))

        # num_modality=3 with [3, r, in] / [3, out, r]
        out_m3 = apply_lora_delta(base, x, sizes, num_modality=3, adapters=[(a_m, b_m, v_m, s_m)])
        self.assertTrue(
            torch.allclose(out_m3[:4], base[:4] + ((x[:4] @ a3_3d[0].t() @ b3_3d[0].t()) * v_m).to(base.dtype), atol=2e-2, rtol=2e-2)
        )
        self.assertTrue(
            torch.allclose(out_m3[4:7], base[4:7] + ((x[4:7] @ a3_3d[1].t() @ b3_3d[1].t()) * s_m).to(base.dtype), atol=2e-2, rtol=2e-2)
        )
        self.assertTrue(
            torch.allclose(out_m3[7:], base[7:] + ((x[7:] @ a3_3d[2].t() @ b3_3d[2].t()) * v_m).to(base.dtype), atol=2e-2, rtol=2e-2)
        )

    def test_schedule_respects_sound_only_lora(self):
        late = schedule([{"strength": 0.0, "sound_strength": "1", "first_step": 5}], 8)
        self.assertEqual(late.tolist(), [1, 0.9375, 0.875, 0.8125, 0.75, 0.5625, 0.375, 0.1875, 0])

    def test_moe_layer_and_long_video_pass_sizes_to_shared_and_split_merge(self):
        """End-to-end check that sound-only LoRAs on split_linear / merge_linear / shared_* / modality_*
        never perturb video or text tokens in either MoELayer.forward or long_video.moe_mlp_forward."""
        torch.manual_seed(3)
        cfg = ModelConfig(
            hidden_size=16,
            num_heads_q=2,
            num_heads_kv=1,
            head_dim=8,
            moe_config=MoEConfig(
                num_heads=2,
                num_experts=4,
                top_k=1,
                expert_intermediate_size=8,
                split_merge_intermediate_size=16,
                shared_expert_intermediate_size=8,
                modality_specific_expert_intermediate_size=8,
            ),
        )
        moe = MoELayer(cfg).to(torch.bfloat16)
        with torch.no_grad():
            for p in moe.parameters():
                p.normal_(0, 0.05)

        modality = torch.tensor([0, 0, 0, 0, 1, 1, 2, 2], dtype=torch.int64)
        ctx = ForwardContext(modality, valid=len(modality))
        x = torch.randn(len(modality), 16, dtype=torch.bfloat16)

        with torch.no_grad():
            ref_native = moe(x, ctx)
            ref_long = moe_mlp_forward(moe, x, ctx)

        # Wrap all 6 MoELayer GroupedLinear modules with sound-only (v=0, s=1) 2D LoRAs
        for name in (
            "split_linear",
            "merge_linear",
            "shared_gate_up_proj",
            "shared_down_proj",
            "modality_gate_up_proj",
            "modality_down_proj",
        ):
            mod = getattr(moe, name)
            a = torch.randn(4, mod.in_features, dtype=torch.bfloat16) * 0.2
            b = torch.randn(mod.out_features, 4, dtype=torch.bfloat16) * 0.2
            orig = mod.forward

            def _wrap(m, fn, aa, bb):
                def _fwd(inp, sizes=None):
                    out = fn(inp, sizes) if m.num_modality > 1 else fn(inp)
                    return apply_lora_delta(out, inp, sizes, m.num_modality, [(aa, bb, 0.0, 1.0)])

                return _fwd

            mod.forward = _wrap(mod, orig, a, b)

        with torch.no_grad():
            got_native = moe(x, ctx)
            got_long = moe_mlp_forward(moe, x, ctx)

        for got, ref in ((got_native, ref_native), (got_long, ref_long)):
            # Video (0..4) and text (6..8) must be bit-identical
            self.assertTrue(torch.equal(got[:4], ref[:4]))
            self.assertTrue(torch.equal(got[6:], ref[6:]))
            # Audio (4..6) must actually change
            self.assertGreater((got[4:6] - ref[4:6]).abs().max().item(), 1e-3)

    def test_node_widget_order_and_ckpt_hash_stability(self):
        mod = _load_pkg()
        cls = mod.NODE_CLASS_MAPPINGS["MAGI2W4A8LoadLoRA"]
        opt_keys = list(cls.INPUT_TYPES()["optional"].keys())
        self.assertEqual(opt_keys[:4], ["lora_path_override", "skip_layers", "first_step", "last_step"])
        self.assertEqual(opt_keys[-1], "sound_strength")

        # Checkpoint hash unchanged when sound_strength == "same" vs omitted, distinct when "1"
        base_kwargs = dict(
            model_path=Path("m"), width=512, height=512, seconds=3.0, fps=12.5, steps=8, seed=42, batch_n=1,
            prompt_texts=[torch.zeros(2, 4)], first_frame=None,
            cache_mode="Off (Exact)", video_shift=5.0, audio_shift=5.0, sampler_name="euler",
            scheduler="magi2_shifted", top_k=2, attention_backend="Auto",
        )
        with tempfile.TemporaryDirectory() as d:
            p_old = _make_checkpoint_path(**base_kwargs, loras=[{"path": "x.safetensors", "strength": 1.0}], checkpoint_dir=d)
            p_same = _make_checkpoint_path(
                **base_kwargs,
                loras=[{"path": "x.safetensors", "strength": 1.0, "sound_strength": "same"}],
                checkpoint_dir=d,
            )
            p_snd = _make_checkpoint_path(
                **base_kwargs,
                loras=[{"path": "x.safetensors", "strength": 0.0, "sound_strength": "1"}],
                checkpoint_dir=d,
            )
            self.assertEqual(p_old, p_same)
            self.assertNotEqual(p_old, p_snd)


if __name__ == "__main__":
    unittest.main()
