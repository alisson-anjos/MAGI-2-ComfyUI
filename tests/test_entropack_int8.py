"""Tests for optional EntroPack INT8 (Fast) compute mode (CPU-safe + CUDA parity)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_pkg():
    sys.path.insert(0, str(ROOT.parent))
    name = "magi2_w4a8_ep_int8_test"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_load_model_exposes_entropack_compute_advanced_option():
    mod = _load_pkg()
    cls = mod.NODE_CLASS_MAPPINGS["MAGI2LoadModel"]
    opt = cls.INPUT_TYPES()["optional"]
    assert "entropack_compute" in opt
    # Must remain at the end so saved ComfyUI workflows do not shift widget indices
    assert list(opt.keys())[-1] == "entropack_compute"
    choices, cfg = opt["entropack_compute"]
    assert choices == ["BF16 (Exact)", "INT8 (Fast)"]
    assert cfg["default"] == "BF16 (Exact)"
    assert cfg["advanced"] is True


def test_swap_config_defaults_and_custom_value():
    sys.path.insert(0, str(ROOT))
    from backend.pipeline import SwapConfig

    default_cfg = SwapConfig()
    assert default_cfg.entropack_compute == "BF16 (Exact)"

    fast_cfg = SwapConfig(entropack_compute="INT8 (Fast)")
    assert fast_cfg.entropack_compute == "INT8 (Fast)"


def test_int8_experts_rotate_quant_weights_symbol_and_cpu_guard():
    sys.path.insert(0, str(ROOT))
    import torch
    from backend import int8_experts

    assert callable(int8_experts.rotate_quant_weights)
    assert int8_experts.usable(torch.device("cpu")) is False


def test_perexpert_tiers_in_advisor_and_downloader(tmp_path):
    sys.path.insert(0, str(ROOT))
    from backend import advisor
    import download_models

    expected = {
        "entropack-pe-1.8b": "entropack_perexpert_1.8b_sharded",
        "entropack-pe-2.2b": "entropack_perexpert_2.2b_sharded",
        "entropack-pe-3b": "entropack_perexpert_3b_sharded",
        "entropack-pe-3.4b": "entropack_perexpert_3.4b_sharded",
    }
    catalog_folders = {v["folder"] for v in advisor._QUANT_INFO.values()}
    for label in (
        "EntroPack Per-Expert 1.8b (~124 GB)",
        "EntroPack Per-Expert 2.2b (~147 GB)",
        "EntroPack Per-Expert 3b (~193 GB)",
        "EntroPack Per-Expert 3.4b (~217 GB)",
    ):
        assert label in advisor.MODEL_CHOICES
        assert label in advisor._QUANT_INFO
    for q, folder in expected.items():
        assert folder in catalog_folders, f"{folder} missing from advisor._QUANT_INFO"
        plan = download_models._build_plan(tmp_path, True, q, "sharded", "auto", skip_te=True, skip_aux=True)
        assert any(folder in str(item.get("allow_patterns", "")) for item in plan)
        assert download_models._name_in_list(q, "sharded", "auto") == folder


def test_int8_attention_exposed_in_samplers_and_cpu_guard():
    mod = _load_pkg()
    for name in ("MAGI2Sampler", "MAGI2W4A8Sampler"):
        choices = mod.NODE_CLASS_MAPPINGS[name].INPUT_TYPES()["optional"]["attention_backend"][0]
        assert "Mamad INT8" in choices
        assert "INT8 Attention" in choices
        assert "Kitchen Attention" in choices
    sys.path.insert(0, str(ROOT))
    import torch
    from backend import int8_attention, mamad_attention

    assert callable(int8_attention.attention)
    assert callable(mamad_attention.attention)
    assert int8_attention.usable(torch.device("cpu")) is False
    assert mamad_attention.usable(torch.device("cpu")) is False
    for cubin in ("attn.cubin", "attn.sm86.cubin", "attn.sm80.cubin"):
        p = ROOT / "backend" / "mamad_attn" / cubin
        assert p.is_file() and p.read_bytes()[:4] == b"\x7fELF", f"Missing/invalid {p}"
