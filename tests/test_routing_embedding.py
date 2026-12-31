"""Unit tests for shareable canonical [36, 16, 256] Routing & Pruning Profiles and MAGI2RoutingEmbedding node."""

from __future__ import annotations

import json
import sys
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from safetensors.numpy import save_file as save_np
from safetensors.torch import save_file

import backend.entropack_ops as eo
from backend.entropack_dynamic import DYNAMIC_MANIFEST_NAME, DynamicEntroPackSlabReader
from backend.routing_embedding import (
    RoutingContext,
    RoutingEmbeddingBank,
    build_router_prune_mask,
    discover_compatible_dynamic_tiers,
    extract_prompt_embedding,
    project_experts_to_slabs,
    write_dynamic_manifest,
)


def test_shareable_canonical_147k_profile_roundtrip_and_pruning(tmp_path: Path) -> None:
    bank_path = tmp_path / "community_styles.safetensors"
    bank = RoutingEmbeddingBank(author="alisson", description="Photorealism & Anime routing profiles")

    e_real = np.zeros(64, dtype=np.float32)
    e_real[:32] = 1.0
    e_anime = np.zeros(64, dtype=np.float32)
    e_anime[32:] = 1.0

    # Canonical [36, 16, 256]: realism uses experts 0..63; anime uses experts 192..255
    ex_real = np.full((36, 16, 256), 0.01, dtype=np.float32)
    ex_real[:, :, :64] = 10.0
    ex_anime = np.full((36, 16, 256), 0.01, dtype=np.float32)
    ex_anime[:, :, 192:] = 10.0

    bank.update_style("realism", e_real, layer_expert_masses=ex_real, n_samples=10, prompts=["portrait in rain"])
    bank.update_style("anime", e_anime, layer_expert_masses=ex_anime, n_samples=12, prompts=["anime samurai"])
    saved = bank.save(bank_path)

    # Tiny shareable file (~1.2 MB for 2 full 147k-expert styles, ~600 KB per style!)
    assert saved.stat().st_size < 1_500_000

    reloaded = RoutingEmbeddingBank.load(saved)
    assert reloaded.author == "alisson"
    assert set(reloaded.expert_scores.keys()) == {"realism", "anime"}

    # Match anime prompt -> experts 192..255 win, and project cleanly to ANY chunk size (32 or 64) + permutation!
    exp_prior, _, weights = reloaded.match_prompt(e_anime + 0.05 * e_real, temperature=0.15)
    assert weights["anime"] > 0.95
    assert exp_prior is not None and exp_prior.shape == (36, 16, 256)

    # Project to unpermuted chunk=64: slabs 3, 7, 11... (experts 192..255) dominate
    slabs_64 = project_experts_to_slabs(exp_prior, chunk_experts=64, perm=None)
    assert slabs_64.shape == (36, 64)
    assert slabs_64[0, 3] > slabs_64[0, 0] * 10.0

    # Project to reversed permutation chunk=32: now slab 0 (which holds orig 224..255) dominates!
    rev_perm = np.broadcast_to(np.arange(255, -1, -1, dtype=np.int64), (36, 16, 256)).copy()
    slabs_32_perm = project_experts_to_slabs(exp_prior, chunk_experts=32, perm=rev_perm)
    assert slabs_32_perm.shape == (36, 128)
    assert slabs_32_perm[0, 0] > slabs_32_perm[0, 7] * 10.0

    # Dynamic inference pruning mask at 50% (slab-aligned chunk=32): prunes 4 coldest slabs/head (128 experts),
    # keeps all 64 hot anime experts, AND outputs exact pruned_slab_keys for 0 SSD / 0 RAM skipping!
    keep, pruned_keys = build_router_prune_mask(exp_prior, prune_ratio=0.5, perm=None, chunk_experts=32, slab_aligned=True)
    assert keep.shape == (36, 16, 256)
    assert int(keep[0, 0].sum()) == 128
    assert bool(keep[0, 0, 192:].all())
    # 36 layers * 16 heads * 4 pruned slabs * 2 matrices (W_gate_up + W_down) = 4,608 skipped slabs!
    assert len(pruned_keys) == 36 * 16 * 4 * 2


def test_dynamic_reader_applies_prompt_prior_and_records_canonical(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(eo, "_import_entropack", lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))

    tier_dirs = []
    for tag, bpp in [("1b", 1.0), ("8b", 8.0)]:
        d = tmp_path / f"entropack_perexpert_{tag}_sharded"
        d.mkdir()
        shard = d / "model-00004-of-00041.safetensors"
        gu_p = "block.layers.2.mlp.moe_mlp.W_gate_up"
        dn_p = "block.layers.2.mlp.moe_mlp.W_down"
        tensors = {
            f"{gu_p}.ep_slab_000": torch.ones(4, dtype=torch.uint8),
            f"{gu_p}.ep_slab_001": torch.ones(4, dtype=torch.uint8),
            f"{dn_p}.ep_slab_000": torch.ones(4, dtype=torch.uint8),
            f"{dn_p}.ep_slab_001": torch.ones(4, dtype=torch.uint8),
        }
        save_file(tensors, str(shard), metadata={"entropack_meta": json.dumps({})})
        (d / "model.safetensors.index.json").write_text(
            json.dumps(
                {
                    "metadata": {
                        "format": "magi2_entropack_v1",
                        "target_bpp": bpp,
                        "non_moe_bpp": 8.0,
                        "chunk_experts": 2,
                        "per_expert_permuted": True,
                    },
                    "weight_map": {k: shard.name for k in tensors},
                }
            )
        )
        tier_dirs.append(d)

    found = discover_compatible_dynamic_tiers(tier_dirs[0])
    assert [p.name for p in found] == [d.name for d in tier_dirs]
    dyn_dir = write_dynamic_manifest(tmp_path / "dyn_auto", found, target_avg_bpp=4.5)
    assert (dyn_dir / DYNAMIC_MANIFEST_NAME).is_file()

    dyn = DynamicEntroPackSlabReader(dyn_dir, device="cpu", pin_memory=False, direct_io=False)
    picked: dict[int, float] = {}
    for r, marker in zip(dyn.readers, [1.0, 8.0]):
        def _make(m):
            def _dec(key, role):
                s = int(key.rsplit("_", 1)[1])
                if role == "gu":
                    picked[s] = m
                    return torch.ones(2, 2, 1)
                return torch.full((2, 1, 1), m)
            return _dec
        r.decode_slab_gpu = _make(marker)

    prior = np.zeros((36, 2), dtype=np.float32)
    prior[0, 1] = 0.95
    prior[0, 0] = 0.05
    dyn._routing_ctx = RoutingContext(
        mode="apply",
        embedding_path=tmp_path / "styles.safetensors",
        slab_prior=prior,
        prior_strength=0.5,
        target_avg_bpp=4.5,
    )
    ids = torch.tensor([[[0, 2], [0, 2]]])
    probs = torch.tensor([[[0.5, 0.5], [0.5, 0.5]]])
    inputs = [torch.tensor([[1.0], [1.0]])]
    dyn.run_layer_experts(2, inputs, probs, ids, [0], 0, 4, 2, lambda x: x[:, :1], 1)
    assert picked[1] == 8.0
    assert picked[0] == 1.0

    # Test canonical [36, 16, 256] recording & unpermuting when perm file exists
    perm = np.broadcast_to(np.arange(255, -1, -1, dtype=np.int64), (36, 16, 256)).copy()
    save_np({"perm": perm.astype(np.int64)}, str(dyn_dir / "expert_perm.safetensors"))
    emb_out = tmp_path / "recorded.safetensors"
    cond = {"texts": [torch.ones(5, 32)], "prompts": ["anime sword fight"]}
    p_emb, p_list = extract_prompt_embedding(cond)
    rec_ctx = RoutingContext(mode="record", embedding_path=emb_out, style_name="anime", prompt_emb=p_emb, prompts=p_list)
    rec_ctx.bind_to_model(dyn_dir, chunk_experts=32)
    rec_ctx.record_layer_experts(
        2,
        head_start=0,
        active_heads=[0],
        expert_masses_by_head=[np.array([5.0] + [0.0] * 255)],  # model expert 0 -> canonical expert 255!
        num_slabs=128,
    )
    saved = rec_ctx.flush_recording(chunk_experts=32, per_expert_permuted=True)
    assert saved is not None and saved.is_file()
    loaded = RoutingEmbeddingBank.load(saved)
    assert "anime" in loaded.expert_scores
    assert loaded.expert_scores["anime"][0, 0, 255] > 0.99
    dyn.close()


def test_comfyui_routing_embedding_node_registered(tmp_path: Path) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "magi2_routing_node_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["magi2_routing_node_test"] = mod
    spec.loader.exec_module(mod)

    assert "MAGI2RoutingEmbedding" in mod.NODE_CLASS_MAPPINGS
    assert mod.NODE_DISPLAY_NAME_MAPPINGS["MAGI2RoutingEmbedding"] == "MAGI-2 · Routing Embedding (Dynamic)"

    node = mod.NODE_CLASS_MAPPINGS["MAGI2RoutingEmbedding"]()
    fake_model_dir = tmp_path / "entropack_perexpert_2.2b_sharded"
    fake_model_dir.mkdir()
    model_in = {"model_path": fake_model_dir}
    cond_in = {"text": torch.randn(8, 32), "prompt": "cinematic neon city"}
    emb_file = tmp_path / "bank.safetensors"

    out_m, summary = node.apply(
        model=model_in,
        mode="Record / Update Expert Profile",
        embedding_path=str(emb_file),
        style_name="cinematic",
        target_avg_bpp=2.6,
        prune_ratio=0.25,
        author="alisson",
    )
    assert out_m["model_path"] == fake_model_dir
    assert "cinematic" in summary
    pkg_re = sys.modules["magi2_routing_node_test.backend.routing_embedding"]
    ctx = pkg_re.consume_routing_context(fake_model_dir)
    assert ctx is not None and ctx.mode == "record" and ctx.style_name == "cinematic" and ctx.author == "alisson" and ctx.prompt_emb is None

    # Save directly without any text embedding and verify Apply works with cond=None!
    ex = np.full((36, 16, 256), 0.1, dtype=np.float32)
    ex[:, :, :32] = 10.0
    ctx.recorded_experts = ex.astype(np.float64)
    saved = ctx.flush_recording(chunk_experts=32, per_expert_permuted=True)
    assert saved is not None and saved.is_file()
    out_m2, summary2 = node.apply(
        model=model_in,
        mode="Apply Expert Profile (Pre-Select / Prune)",
        embedding_path=str(emb_file),
        style_name="cinematic",
        target_avg_bpp=2.6,
        prune_ratio=0.30,
    )
    assert "cinematic: 100.0%" in summary2
    ctx2 = pkg_re.consume_routing_context(fake_model_dir)
    assert ctx2 is not None and ctx2.expert_prior is not None and ctx2.prune_ratio == 0.30


def test_pruned_slabs_never_read_or_cached(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(eo, "_import_entropack", lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))
    gu_p = "block.layers.2.mlp.moe_mlp.W_gate_up"
    dn_p = "block.layers.2.mlp.moe_mlp.W_down"
    tensors = {
        f"{gu_p}.ep_slab_000": torch.ones(4096, dtype=torch.uint8),
        f"{dn_p}.ep_slab_000": torch.ones(4096, dtype=torch.uint8),
        f"{gu_p}.ep_slab_001": torch.ones(4096, dtype=torch.uint8),
        f"{dn_p}.ep_slab_001": torch.ones(4096, dtype=torch.uint8),
    }
    shard = tmp_path / "model-00004-of-00041.safetensors"
    save_file(tensors, str(shard), metadata={"entropack_meta": json.dumps({})})
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.2, "non_moe_bpp": 8.0, "chunk_experts": 32},
                "weight_map": {k: shard.name for k in tensors},
            }
        )
    )
    r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=1 << 20, pin_memory=False, direct_io=False)
    r._pruned_slabs = {f"{gu_p}.ep_slab_001", f"{dn_p}.ep_slab_001"}
    r._slab_plan()
    assert f"{gu_p}.ep_slab_000" in r._order
    assert f"{gu_p}.ep_slab_001" not in r._order
    assert f"{dn_p}.ep_slab_001" not in r._order
    # Prefetch must also skip pruned slabs (0 SSD reads!)
    r.prefetch_slabs(list(tensors.keys()))
    assert f"{gu_p}.ep_slab_001" not in r._inflight
    assert f"{dn_p}.ep_slab_001" not in r._inflight
    r.close()


def test_record_layer_experts_balances_video_audio_text_modalities(tmp_path: Path) -> None:
    import pytest
    from backend.routing_embedding import compute_modality_expert_masses

    # Real MultiHeadMoE._route shape: [lH, S, top_k] (torch.Tensor path + numpy path)
    # Extreme real-world imbalance: 115,200 video vs 360 audio vs 439 text (scaled 10x for fast CPU test)
    n_vid, n_aud, n_txt = 11520, 36, 44
    total = n_vid + n_aud + n_txt
    lH, top_k = 4, 8
    ids_t = torch.zeros((lH, total, top_k), dtype=torch.long)
    # Video routes to expert 10 on head 0 and expert 20 on head 2
    ids_t[0, :n_vid, :] = 10
    ids_t[2, :n_vid, :] = 20
    # Audio routes to expert 11 on head 0 and expert 21 on head 2
    ids_t[0, n_vid : n_vid + n_aud, :] = 11
    ids_t[2, n_vid : n_vid + n_aud, :] = 21
    # Text routes to expert 12 on head 0 and expert 22 on head 2
    ids_t[0, n_vid + n_aud :, :] = 12
    ids_t[2, n_vid + n_aud :, :] = 22
    probs_t = torch.full((lH, total, top_k), 0.125, dtype=torch.float32)

    # Swapped [S, lH, top_k] must fail loudly instead of silently miscounting!
    with pytest.raises(ValueError, match="axis order"):
        compute_modality_expert_masses(ids_t.transpose(0, 1), probs_t.transpose(0, 1), [n_vid, n_aud, n_txt])

    mod_masses_t = compute_modality_expert_masses(ids_t, probs_t, [n_vid, n_aud, n_txt], active_heads=[0, 2])
    mod_masses_np = compute_modality_expert_masses(
        ids_t.numpy(), probs_t.numpy(), [n_vid, n_aud, n_txt], active_heads=[0, 2]
    )
    assert set(mod_masses_t.keys()) == {"video", "audio", "text"}
    for mod in ("video", "audio", "text"):
        for hi in range(2):
            assert np.allclose(mod_masses_t[mod][hi], mod_masses_np[mod][hi], rtol=1e-5, atol=1e-5)

    emb_out = tmp_path / "balanced_modalities.safetensors"
    ctx = RoutingContext(mode="record", embedding_path=emb_out, style_name="balanced", prompts=["p1"])
    ctx.record_layer_experts(
        2,
        head_start=0,
        active_heads=[0, 2],
        expert_masses_by_head=None,
        num_slabs=64,
        modality_masses_by_head=mod_masses_t,
    )
    saved = ctx.flush_recording(chunk_experts=64, per_expert_permuted=False)
    assert saved is not None
    bank = RoutingEmbeddingBank.load(saved)
    # Across the 2 active heads, each modality has equal normalized weight (1/3 total -> 1/6 per head)
    s_h0 = bank.expert_scores["balanced"][0, 0]
    s_h2 = bank.expert_scores["balanced"][0, 2]
    for e in (10, 11, 12):
        assert abs(float(s_h0[e]) - 1.0 / 6.0) < 1e-4
    for e in (20, 21, 22):
        assert abs(float(s_h2[e]) - 1.0 / 6.0) < 1e-4
    assert abs(float(s_h0.sum() + s_h2.sum()) - 1.0) < 1e-4


def test_prune_mask_rounds_down_and_reports_actual_for_chunk64(tmp_path: Path) -> None:
    from backend.routing_embedding import actual_slab_prune_stats

    # chunk_experts=64 -> 4 slabs/head. 0.375 * 4 = 1.5 MUST floor to 1/4 (25%), NOT round up to 2/4 (50%)!
    n_pruned, n_tot, actual = actual_slab_prune_stats(0.375, chunk_experts=64, slab_aligned=True)
    assert (n_pruned, n_tot) == (1, 4) and abs(actual - 0.25) < 1e-9

    # 0.20 * 4 = 0.8 -> floors to 0/4 (0%)
    n0, t0, a0 = actual_slab_prune_stats(0.20, chunk_experts=64, slab_aligned=True)
    assert (n0, t0) == (0, 4) and a0 == 0.0

    # Exact multiple 0.25 * 4 = 1.0 -> 1/4 (25%)
    n1, t1, a1 = actual_slab_prune_stats(0.25, chunk_experts=64, slab_aligned=True)
    assert (n1, t1) == (1, 4) and abs(a1 - 0.25) < 1e-9

    scores = np.arange(256, dtype=np.float32).reshape(1, 1, 256).repeat(36, axis=0).repeat(16, axis=1)
    keep, pruned_keys = build_router_prune_mask(scores, prune_ratio=0.375, chunk_experts=64, slab_aligned=True)
    assert int(keep[0, 0].sum()) == 192  # 3 of 4 slabs kept (64 pruned, not 128!)
    assert len(pruned_keys) == 36 * 16 * 1 * 2

    # RoutingContext.bind_to_model exposes actual_prune_ratio & counts
    ctx = RoutingContext(
        mode="apply",
        embedding_path=tmp_path / "dummy.safetensors",
        expert_prior=scores,
        prune_ratio=0.375,
    )
    ctx.bind_to_model(tmp_path, chunk_experts=64)
    assert ctx.pruned_slabs_per_head == 1
    assert ctx.total_slabs_per_head == 4
    assert abs(ctx.actual_prune_ratio - 0.25) < 1e-9
