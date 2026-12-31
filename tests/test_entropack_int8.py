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
