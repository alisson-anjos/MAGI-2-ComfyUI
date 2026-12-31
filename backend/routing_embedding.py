"""Shareable EntroPack Routing & Dynamic Pruning Profiles (~600 KB .safetensors).

Zero torch import at module load time (ComfyUI lazy-import safe).

Each saved style inside a ``.safetensors`` profile bank contains **zero model weights**
(safe and tiny to share with the community!):
- ``emb.<style>`` (``[D_text]`` float32): unit-L2 mean-pooled ``Qwen3.5`` prompt embedding.
- ``experts.<style>`` (``[36, 16, 256]`` float32): canonical per-expert routing importance
  across all 147,456 MAGI-2 experts (stored in original ``sand-ai/MAGI-2`` expert order).
- Optional ``slabs.<style>`` (``[36, S]`` float32) for backward compatibility with v1 banks.
- Metadata: ``author``, ``description``, ``styles``, ``sample_counts``, ``sample_prompts``.

Because ``experts.<style>`` is stored in canonical ``sand-ai/MAGI-2`` expert order
(``[36 layers, 16 heads, 256 experts]``), ONE ~600 KB file works across **any**
EntroPack layout (uniform ``chunk=64``, Per-Expert ``chunk=32``, or Dynamic multi-tier):
1. **Dynamic Precision (EntroPack Dynamic):** projects ``[36, 16, 256]`` to the loaded
   model's ``chunk_experts`` & permutation, promoting hot slabs to higher-bit tiers and
   keeping cold slabs at lower-bit tiers.
2. **Dynamic Inference Pruning (``prune_ratio > 0``):** masks out the bottom whole slabs
   per head (rounded down so actual pruning never exceeds ``prune_ratio``) so cold slabs
   are skipped (0 SSD/RAM reads) without modifying a single weight on disk!
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np

EMBEDDING_FORMAT_V1 = "magi2_routing_embedding_v1"
EMBEDDING_FORMAT = "magi2_routing_embedding_v2"
MOE_LAYER_START = 2
NUM_MOE_LAYERS = 36
NUM_HEADS = 16
EXPERTS_PER_HEAD = 256


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        return arr
    return arr / norm


def load_expert_perm(model_dir: str | Path) -> np.ndarray | None:
    """Load optional ``expert_perm.safetensors`` (``[36, 16, 256]`` int64/uint8: perm[L,h,new_id]=orig_id)."""
    p = Path(model_dir)
    if p.is_file():
        p = p.parent
    perm_file = p / "expert_perm.safetensors"
    if not perm_file.is_file():
        return None
    try:
        from safetensors.numpy import load_file

        tensors = load_file(str(perm_file))
        arr = tensors.get("perm")
        if arr is not None and arr.shape == (NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD):
            return np.asarray(arr, dtype=np.int64)
    except Exception:
        pass
    return None


def project_experts_to_slabs(
    expert_scores: np.ndarray,
    chunk_experts: int,
    perm: np.ndarray | None = None,
) -> np.ndarray:
    """Map canonical ``[36, 16, 256]`` expert scores -> model-order ``[36, 16 * (256 // chunk)]`` slab priors."""
    assert EXPERTS_PER_HEAD % chunk_experts == 0
    slabs_per_head = EXPERTS_PER_HEAD // chunk_experts
    ordered = np.take_along_axis(expert_scores, perm, axis=2) if perm is not None else expert_scores
    slabs = ordered.reshape(NUM_MOE_LAYERS, NUM_HEADS, slabs_per_head, chunk_experts).sum(axis=3)
    flat = slabs.reshape(NUM_MOE_LAYERS, NUM_HEADS * slabs_per_head).astype(np.float32)
    row_sums = flat.sum(axis=1, keepdims=True)
    return np.where(row_sums > 1e-12, flat / np.maximum(row_sums, 1e-12), 0.0).astype(np.float32)


def combine_modality_expert_masses(
    modality_experts: dict[str, np.ndarray],
    modality_weights: dict[str, float] | None = None,
) -> np.ndarray:
    """Normalize video, audio, and text expert masses separately per layer, then combine.

    Prevents video tokens (~115k) from drowning out audio (~360) and text (~439) tokens.
    Each non-empty modality is L1-normalized per MoE layer before weighted averaging.
    """
    combined = np.zeros((NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD), dtype=np.float64)
    total_w = np.zeros((NUM_MOE_LAYERS, 1, 1), dtype=np.float64)
    for mod, arr in modality_experts.items():
        a = np.asarray(arr, dtype=np.float64)
        if a.shape != (NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD):
            raise ValueError(
                f"Expected modality '{mod}' shape {(NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD)}, got {a.shape}"
            )
        w = float((modality_weights or {}).get(mod, 1.0))
        if w <= 0.0:
            continue
        layer_sums = a.sum(axis=(1, 2), keepdims=True)
        active = layer_sums > 1e-12
        norm = np.where(active, a / np.maximum(layer_sums, 1e-12), 0.0)
        combined += np.where(active, w * norm, 0.0)
        total_w += np.where(active, w, 0.0)
    return np.where(total_w > 1e-12, combined / np.maximum(total_w, 1e-12), 0.0).astype(np.float32)


def compute_modality_expert_masses(
    ids: Any,
    probs: Any,
    modality_sizes: list[int] | tuple[int, ...],
    active_heads: list[int] | None = None,
    num_experts: int = EXPERTS_PER_HEAD,
    modality_names: tuple[str, ...] = ("video", "audio", "text"),
) -> dict[str, list[np.ndarray]]:
    """Compute per-head ``[num_experts]`` squared routing masses split by modality token slices.

    Expects ``ids`` and ``probs`` of shape ``[lH, S, top_k]`` (matching ``MultiHeadMoE._route``)
    and ``modality_sizes`` (e.g. ``ctx.sizes = [n_vid, n_aud, n_txt]`` summing to ``S``).
    When given PyTorch tensors, all ``scatter_add_`` reductions run vectorized on the tensor's
    device (GPU) with a single tiny ``[n_mods, len(heads), num_experts]`` D2H transfer.
    """
    if len(ids.shape) != 3 or tuple(probs.shape) != tuple(ids.shape):
        raise ValueError(
            f"Expected ids/probs of matching shape [lH, S, top_k], got {tuple(ids.shape)} vs {tuple(probs.shape)}"
        )
    local_h, total_tok, _ = (int(ids.shape[0]), int(ids.shape[1]), int(ids.shape[2]))
    counts = [max(0, int(c)) for c in modality_sizes]
    if sum(counts) != total_tok:
        raise ValueError(
            f"sum(modality_sizes)={sum(counts)} != S={total_tok} for [lH, S, top_k] shape {tuple(ids.shape)} "
            "(check axis order: expected [lH, S, top_k], not [S, lH, top_k])"
        )
    heads = list(range(local_h)) if active_heads is None else [int(h) for h in active_heads]
    for h in heads:
        if not (0 <= h < local_h):
            raise ValueError(f"active_heads index {h} out of range for lH={local_h}")
    if not heads:
        return {}

    slices: list[tuple[str, int, int]] = []
    off = 0
    for idx, n in enumerate(counts):
        mod = modality_names[idx] if idx < len(modality_names) else f"mod_{idx}"
        if n > 0:
            slices.append((mod, off, off + n))
        off += n
    if not slices:
        return {}

    # Fast vectorized device-side path for torch.Tensor (runs on GPU without copying ~15M items to CPU)
    if hasattr(ids, "scatter_add_") and hasattr(probs, "scatter_add_"):
        import torch

        with torch.no_grad():
            if heads == list(range(local_h)):
                h_ids = ids
                h_probs = probs
            else:
                h_idx = torch.tensor(heads, dtype=torch.long, device=ids.device)
                h_ids = ids.index_select(0, h_idx)
                h_probs = probs.index_select(0, h_idx)
            w_sq = h_probs.float().pow(2)
            n_h = len(heads)
            accs = []
            for _mod, s0, s1 in slices:
                sl_ids = h_ids[:, s0:s1, :].reshape(n_h, -1).to(dtype=torch.long)
                sl_w = w_sq[:, s0:s1, :].reshape(n_h, -1)
                acc = torch.zeros((n_h, int(num_experts)), dtype=torch.float32, device=w_sq.device)
                acc.scatter_add_(1, sl_ids, sl_w)
                accs.append(acc)
            # Single tiny [n_mods, n_h, num_experts] D2H transfer
            stacked = torch.stack(accs, dim=0).cpu().numpy().astype(np.float64, copy=False)
        return {mod: [stacked[mi, hi] for hi in range(n_h)] for mi, (mod, _, _) in enumerate(slices)}

    # Pure NumPy fallback (CPU tests / non-torch callers)
    ids_np = np.asarray(ids)
    w_sq_np = np.asarray(probs, dtype=np.float64) ** 2
    out: dict[str, list[np.ndarray]] = {}
    for mod, s0, s1 in slices:
        per_head: list[np.ndarray] = []
        for h in heads:
            m = np.zeros(int(num_experts), dtype=np.float64)
            np.add.at(m, ids_np[h, s0:s1, :].reshape(-1), w_sq_np[h, s0:s1, :].reshape(-1))
            per_head.append(m)
        out[mod] = per_head
    return out


def actual_slab_prune_stats(
    prune_ratio: float,
    chunk_experts: int = 32,
    min_keep_per_head: int = 16,
    slab_aligned: bool = True,
) -> tuple[int, int, float]:
    """Return ``(n_pruned_units, total_units_per_head, actual_prune_ratio)`` rounding DOWN.

    Guarantees actual pruning never exceeds the requested ``prune_ratio`` (e.g. for
    ``chunk_experts=64`` with 4 slabs/head, ``prune_ratio=0.375`` floors to 1/4 = 25.0%,
    never rounding up to 2/4 = 50.0%).
    """
    ratio = max(0.0, min(0.85, float(prune_ratio)))
    if slab_aligned and chunk_experts > 0 and EXPERTS_PER_HEAD % chunk_experts == 0:
        slabs_per_head = EXPERTS_PER_HEAD // chunk_experts
        min_keep_slabs = max(1, math.ceil(max(8, int(min_keep_per_head)) / chunk_experts))
        n_prune = min(slabs_per_head - min_keep_slabs, int(math.floor(slabs_per_head * ratio + 1e-9)))
        n_prune = max(0, n_prune)
        return n_prune, slabs_per_head, n_prune / float(slabs_per_head)
    n_prune = min(EXPERTS_PER_HEAD - max(8, int(min_keep_per_head)), int(math.floor(EXPERTS_PER_HEAD * ratio + 1e-9)))
    n_prune = max(0, n_prune)
    return n_prune, EXPERTS_PER_HEAD, n_prune / float(EXPERTS_PER_HEAD)


def build_router_prune_mask(
    expert_scores: np.ndarray,
    prune_ratio: float,
    perm: np.ndarray | None = None,
    min_keep_per_head: int = 16,
    chunk_experts: int = 32,
    slab_aligned: bool = True,
) -> tuple[np.ndarray, set[str]]:
    """Return ``(keep_mask [36, 16, 256] in MODEL order, pruned_slab_keys)``.

    When ``slab_aligned=True`` (default), prunes whole contiguous ``chunk_experts`` slabs
    with the lowest total profile importance per head, rounding **down** so the actual
    pruned fraction never exceeds ``prune_ratio``. ``EntroPackSlabReader`` and
    ``slab_plan.py`` skip pruned slabs completely (0 SSD reads, 0 RAM/VRAM cache, 0 decode).
    Guarantees at least ``min_keep_per_head`` (>= top_k) experts stay active in every head.
    """
    ratio = max(0.0, min(0.85, float(prune_ratio)))
    ordered = np.take_along_axis(expert_scores, perm, axis=2) if perm is not None else expert_scores
    keep = np.ones((NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD), dtype=bool)
    pruned_keys: set[str] = set()
    if ratio <= 0.0:
        return keep, pruned_keys

    if slab_aligned and chunk_experts > 0 and EXPERTS_PER_HEAD % chunk_experts == 0:
        n_prune_slabs, slabs_per_head, _actual = actual_slab_prune_stats(
            ratio, chunk_experts=chunk_experts, min_keep_per_head=min_keep_per_head, slab_aligned=True
        )
        if n_prune_slabs <= 0:
            return keep, pruned_keys
        slab_totals = ordered.reshape(NUM_MOE_LAYERS, NUM_HEADS, slabs_per_head, chunk_experts).sum(axis=3)
        slab_order = np.argsort(slab_totals, axis=2)  # ascending slab importance
        for li_pos in range(NUM_MOE_LAYERS):
            li = li_pos + MOE_LAYER_START
            gu_p = f"block.layers.{li}.mlp.moe_mlp.W_gate_up.ep_slab_"
            dn_p = f"block.layers.{li}.mlp.moe_mlp.W_down.ep_slab_"
            for h in range(NUM_HEADS):
                for s_local in slab_order[li_pos, h, :n_prune_slabs].tolist():
                    e0 = s_local * chunk_experts
                    keep[li_pos, h, e0 : e0 + chunk_experts] = False
                    gs = h * slabs_per_head + s_local
                    pruned_keys.add(f"{gu_p}{gs:03d}")
                    pruned_keys.add(f"{dn_p}{gs:03d}")
        return keep, pruned_keys

    n_prune, _, _ = actual_slab_prune_stats(
        ratio, chunk_experts=chunk_experts, min_keep_per_head=min_keep_per_head, slab_aligned=False
    )
    if n_prune <= 0:
        return keep, pruned_keys
    order = np.argsort(ordered, axis=2)
    prune_idx = order[:, :, :n_prune]
    np.put_along_axis(keep, prune_idx, False, axis=2)
    return keep, pruned_keys


def extract_prompt_embedding(cond: dict[str, Any]) -> tuple[np.ndarray, list[str]]:
    """Extract a unit-L2 mean-pooled Qwen3.5 prompt embedding from a ``MAGI2_COND`` dict."""
    if not isinstance(cond, dict):
        raise ValueError("Expected MAGI2_COND dictionary from MAGI-2 · Text Encode or Prompt Batch.")
    raw_texts = cond.get("texts")
    if raw_texts is None:
        single = cond.get("text")
        if single is None:
            single = cond.get("text_feat")
        if single is None:
            raise ValueError("MAGI2_COND is missing 'text' / 'texts' tensor.")
        raw_texts = [single]

    vecs: list[np.ndarray] = []
    for t in raw_texts:
        if hasattr(t, "detach"):
            arr = t.detach().float().cpu().numpy()
        else:
            arr = np.asarray(t, dtype=np.float32)
        if arr.ndim == 1:
            v = arr
        else:
            v = arr.reshape(-1, arr.shape[-1]).mean(axis=0)
        vecs.append(_l2_normalize(v))
    if not vecs:
        raise ValueError("MAGI2_COND contained no text embeddings.")
    pooled = _l2_normalize(np.mean(np.stack(vecs, axis=0), axis=0))

    raw_prompts = cond.get("prompts")
    if isinstance(raw_prompts, list):
        prompts = [str(p) for p in raw_prompts]
    elif cond.get("prompt"):
        prompts = [str(cond["prompt"])]
    else:
        prompts = []
    return pooled, prompts


class RoutingEmbeddingBank:
    """Portable ``.safetensors`` bank mapping style names -> ``(prompt_emb, experts[36,16,256])``."""

    def __init__(
        self,
        chunk_experts: int = 32,
        per_expert_permuted: bool = True,
        author: str = "",
        description: str = "",
    ) -> None:
        self.chunk_experts = int(chunk_experts)
        self.per_expert_permuted = bool(per_expert_permuted)
        self.author = str(author or "")
        self.description = str(description or "")
        self.embeddings: dict[str, np.ndarray] = {}
        self.expert_scores: dict[str, np.ndarray] = {}  # [36, 16, 256] canonical order
        self.slab_scores: dict[str, np.ndarray] = {}    # optional legacy [36, S]
        self.sample_counts: dict[str, int] = {}
        self.sample_prompts: dict[str, list[str]] = {}

    @classmethod
    def load(cls, path: str | Path) -> "RoutingEmbeddingBank":
        from safetensors.numpy import load_file
        from safetensors import safe_open

        p = Path(path).expanduser().resolve()
        with safe_open(str(p), framework="numpy") as f:
            meta = f.metadata() or {}
        fmt = meta.get("format")
        if fmt not in (EMBEDDING_FORMAT, EMBEDDING_FORMAT_V1):
            raise ValueError(f"Not a valid {EMBEDDING_FORMAT} file: {p}")
        info = json.loads(meta.get("routing_bank_meta", "{}"))
        bank = cls(
            chunk_experts=int(info.get("chunk_experts", 32)),
            per_expert_permuted=bool(info.get("per_expert_permuted", True)),
            author=str(info.get("author", "")),
            description=str(info.get("description", "")),
        )
        tensors = load_file(str(p))
        for style in info.get("styles", []):
            ek, exk, sk = f"emb.{style}", f"experts.{style}", f"slabs.{style}"
            has_any = False
            if exk in tensors:
                bank.expert_scores[style] = np.asarray(tensors[exk], dtype=np.float32)
                has_any = True
            if sk in tensors:
                bank.slab_scores[style] = np.asarray(tensors[sk], dtype=np.float32)
                has_any = True
            if has_any:
                if ek in tensors:
                    bank.embeddings[style] = _l2_normalize(tensors[ek])
                bank.sample_counts[style] = int(info.get("sample_counts", {}).get(style, 1))
                bank.sample_prompts[style] = list(info.get("sample_prompts", {}).get(style, []))
        return bank

    def style_names(self) -> list[str]:
        return sorted(set(self.expert_scores.keys()) | set(self.slab_scores.keys()) | set(self.embeddings.keys()))

    def save(self, path: str | Path) -> Path:
        from safetensors.numpy import save_file

        p = Path(path).expanduser().resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        styles = self.style_names()
        tensors: dict[str, np.ndarray] = {}
        for s in styles:
            if s in self.embeddings:
                tensors[f"emb.{s}"] = np.ascontiguousarray(self.embeddings[s], dtype=np.float32)
            if s in self.expert_scores:
                tensors[f"experts.{s}"] = np.ascontiguousarray(self.expert_scores[s], dtype=np.float32)
            if s in self.slab_scores:
                tensors[f"slabs.{s}"] = np.ascontiguousarray(self.slab_scores[s], dtype=np.float32)
        meta_obj = {
            "chunk_experts": self.chunk_experts,
            "per_expert_permuted": self.per_expert_permuted,
            "author": self.author,
            "description": self.description,
            "styles": styles,
            "has_canonical_experts": bool(self.expert_scores),
            "sample_counts": {s: int(self.sample_counts.get(s, 1)) for s in styles},
            "sample_prompts": {s: self.sample_prompts.get(s, [])[-256:] for s in styles},
        }
        tmp = p.with_suffix(p.suffix + ".tmp")
        save_file(
            tensors,
            str(tmp),
            metadata={"format": EMBEDDING_FORMAT, "routing_bank_meta": json.dumps(meta_obj)},
        )
        tmp.replace(p)
        return p

    def update_style(
        self,
        style_name: str,
        prompt_emb: np.ndarray | None = None,
        layer_slab_masses: np.ndarray | None = None,
        layer_expert_masses: np.ndarray | None = None,
        n_samples: int = 1,
        prompts: list[str] | None = None,
        author: str = "",
        description: str = "",
    ) -> None:
        """Merge a new observed routing run into ``style_name`` via running weighted mean."""
        style = (style_name or "default").strip().lower().replace(" ", "_")
        w_new = max(1, int(n_samples))
        w_old = max(1, int(self.sample_counts.get(style, 1))) if style in self.sample_counts else 0
        tot = w_old + w_new

        if prompt_emb is not None:
            emb = _l2_normalize(prompt_emb)
            if w_old > 0 and style in self.embeddings and self.embeddings[style].shape == emb.shape:
                self.embeddings[style] = _l2_normalize((self.embeddings[style] * w_old + emb * w_new) / tot)
            else:
                self.embeddings[style] = emb

        if layer_expert_masses is not None:
            em = np.asarray(layer_expert_masses, dtype=np.float32)
            assert em.shape == (NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD)
            lsum = em.sum(axis=(1, 2), keepdims=True)
            norm_e = np.where(lsum > 1e-12, em / np.maximum(lsum, 1e-12), 0.0).astype(np.float32)
            if w_old > 0 and style in self.expert_scores:
                self.expert_scores[style] = (self.expert_scores[style] * w_old + norm_e * w_new) / tot
            else:
                self.expert_scores[style] = norm_e

        if layer_slab_masses is not None:
            sm = np.asarray(layer_slab_masses, dtype=np.float32)
            rsum = sm.sum(axis=1, keepdims=True)
            norm_s = np.where(rsum > 1e-12, sm / np.maximum(rsum, 1e-12), 0.0).astype(np.float32)
            if w_old > 0 and style in self.slab_scores and self.slab_scores[style].shape == norm_s.shape:
                self.slab_scores[style] = (self.slab_scores[style] * w_old + norm_s * w_new) / tot
            else:
                self.slab_scores[style] = norm_s

        self.sample_counts[style] = tot
        if author:
            self.author = author
        if description:
            self.description = description

        if prompts:
            prev = self.sample_prompts.setdefault(style, [])
            for pr in prompts:
                clean_p = pr.strip()
                if clean_p and clean_p not in prev:
                    prev.append(clean_p)
            self.sample_prompts[style] = prev[-256:]

    def get_style(self, style_name: str = "") -> tuple[np.ndarray | None, np.ndarray | None, dict[str, float]]:
        """Directly select a recorded style without needing any text embedding."""
        styles = self.style_names()
        if not styles:
            raise ValueError("Routing profile file has no recorded styles yet.")
        clean = (style_name or "").strip().lower().replace(" ", "_")
        if clean and clean in styles:
            chosen = clean
        elif len(styles) == 1:
            chosen = styles[0]
        else:
            raise ValueError(f"Style '{style_name}' not found in profile (available: {', '.join(styles)}).")
        return self.expert_scores.get(chosen), self.slab_scores.get(chosen), {chosen: 1.0}

    def match_prompt(
        self,
        prompt_emb: np.ndarray | None = None,
        temperature: float = 0.15,
        style_name: str = "",
    ) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, float]]:
        """Return ``(expert_prior, slab_prior, weights)`` directly by ``style_name`` or via optional prompt match."""
        styles = self.style_names()
        if not styles:
            raise ValueError("Routing profile file has no recorded styles yet.")
        clean = (style_name or "").strip().lower().replace(" ", "_")
        # Direct style selection (no text embedding needed!) if explicit style given, only 1 style, or no prompt_emb
        if (clean and clean not in ("auto", "auto_(match_prompt)")) or prompt_emb is None or len(styles) == 1 or not all(s in self.embeddings for s in styles):
            return self.get_style(clean if clean not in ("auto", "auto_(match_prompt)") else styles[0])

        q = _l2_normalize(prompt_emb)
        sims = []
        for s in styles:
            e = self.embeddings[s]
            if e.shape != q.shape:
                raise ValueError(
                    f"Prompt embedding dim {q.shape} does not match style '{s}' dim {e.shape}."
                )
            sims.append(float(np.dot(q, e)))

        temp = max(1e-3, float(temperature))
        max_s = max(sims)
        exps = [math.exp((v - max_s) / temp) for v in sims]
        denom = sum(exps) or 1.0
        weights = [e / denom for e in exps]

        expert_prior: np.ndarray | None = None
        if all(s in self.expert_scores for s in styles):
            expert_prior = np.zeros((NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD), dtype=np.float32)
            for s, w in zip(styles, weights):
                expert_prior += w * self.expert_scores[s]

        slab_prior: np.ndarray | None = None
        if all(s in self.slab_scores for s in styles):
            slab_prior = np.zeros_like(self.slab_scores[styles[0]], dtype=np.float32)
            for s, w in zip(styles, weights):
                slab_prior += w * self.slab_scores[s]

        return expert_prior, slab_prior, {s: round(w, 4) for s, w in zip(styles, weights)}


def discover_compatible_dynamic_tiers(
    model_path: str | Path,
    explicit_tiers: str = "",
) -> list[Path]:
    """Find 2+ slab-interchangeable EntroPack folders (matching ``chunk_experts`` & permutation)."""
    p = Path(model_path).expanduser().resolve()
    parent = p.parent if p.exists() else Path.cwd()

    candidates: list[Path] = []
    if explicit_tiers and explicit_tiers.strip().lower() not in ("auto", ""):
        for part in explicit_tiers.replace(";", ",").split(","):
            tok = part.strip()
            if not tok:
                continue
            cp = Path(tok).expanduser()
            if not cp.is_absolute():
                cp = (parent / cp).resolve()
            if cp.is_dir() and (cp / "model.safetensors.index.json").is_file():
                candidates.append(cp)
    else:
        search_root = parent
        if p.is_dir() and (p / "entropack_dynamic.json").is_file():
            try:
                cfg = json.loads((p / "entropack_dynamic.json").read_text(encoding="utf-8"))
                for t in cfg.get("tiers", []):
                    tp = Path(t)
                    if not tp.is_absolute():
                        tp = (p / tp).resolve()
                    if tp.is_dir() and (tp / "model.safetensors.index.json").is_file():
                        candidates.append(tp)
            except Exception:
                pass
        if not candidates and search_root.is_dir():
            for child in sorted(search_root.iterdir()):
                if child.is_dir() and (child / "model.safetensors.index.json").is_file():
                    candidates.append(child)

    groups: dict[tuple[int, bool], list[tuple[float, Path]]] = {}
    ref_group: tuple[int, bool] | None = None
    for cp in candidates:
        try:
            meta = json.loads((cp / "model.safetensors.index.json").read_text(encoding="utf-8")).get("metadata", {})
            if meta.get("format") not in ("magi2_entropack_v1", "magi2_entropack_v2"):
                continue
            key = (int(meta.get("chunk_experts", 64)), bool(meta.get("per_expert_permuted", False)))
            bpp = float(meta.get("target_bpp", 2.3))
            groups.setdefault(key, []).append((bpp, cp))
            if cp.resolve() == p:
                ref_group = key
        except Exception:
            continue

    if ref_group is not None and len(groups.get(ref_group, [])) >= 2:
        chosen = groups[ref_group]
    else:
        if (32, True) in groups and len(groups[(32, True)]) >= 2:
            chosen = groups[(32, True)]
        else:
            chosen = max(groups.values(), key=len, default=[])

    chosen.sort(key=lambda item: item[0])
    seen: set[Path] = set()
    out: list[Path] = []
    for _, cp in chosen:
        if cp not in seen:
            seen.add(cp)
            out.append(cp)
    return out


def write_dynamic_manifest(
    output_dir: str | Path,
    tier_dirs: list[Path],
    target_avg_bpp: float = 2.6,
) -> Path:
    """Create ``output_dir/entropack_dynamic.json`` pointing to ``tier_dirs``."""
    from .entropack_dynamic import DYNAMIC_FORMAT, DYNAMIC_MANIFEST_NAME

    if len(tier_dirs) < 2:
        raise ValueError(
            f"Need at least 2 compatible EntroPack folders (same chunk_experts & permutation); found {len(tier_dirs)}."
        )
    out = Path(output_dir).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    rel_tiers: list[str] = []
    for td in tier_dirs:
        try:
            rel_tiers.append(str(td.relative_to(out)))
        except ValueError:
            try:
                rel_tiers.append(str(Path("..") / td.relative_to(out.parent)))
            except ValueError:
                rel_tiers.append(str(td))
    manifest = {
        "format": DYNAMIC_FORMAT,
        "target_avg_bpp": round(float(target_avg_bpp), 3),
        "tiers": rel_tiers,
    }
    mp = out / DYNAMIC_MANIFEST_NAME
    mp.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


@dataclass
class RoutingContext:
    """Runtime hook passed from ``MAGI2RoutingEmbedding`` to ``EntroPackMagi2Wrapper``."""

    mode: str  # "apply" or "record"
    embedding_path: Path
    style_name: str = "default"
    author: str = ""
    description: str = ""
    prompt_emb: np.ndarray | None = None
    prompts: list[str] = field(default_factory=list)
    expert_prior: np.ndarray | None = None  # [36, 16, 256] canonical order
    slab_prior: np.ndarray | None = None    # [36, num_slabs] model order (auto-projected if expert_prior is set)
    prune_mask: np.ndarray | None = None    # [36, 16, 256] bool keep-mask in model order
    pruned_slab_keys: set[str] = field(default_factory=set)
    prune_ratio: float = 0.0
    actual_prune_ratio: float = 0.0
    pruned_slabs_per_head: int = 0
    total_slabs_per_head: int = 0
    prior_strength: float = 0.35
    target_avg_bpp: float | None = None
    match_weights: dict[str, float] = field(default_factory=dict)
    expert_perm: np.ndarray | None = None   # [36, 16, 256] perm[L,h,model_id]=canonical_id
    recorded_experts: np.ndarray | None = None  # [36, 16, 256] canonical order
    recorded_modality_experts: dict[str, np.ndarray] = field(default_factory=dict)
    modality_weights: dict[str, float] | None = None
    recorded_masses: np.ndarray | None = None   # [36, num_slabs] model order
    recorded_steps: int = 0

    def bind_to_model(self, model_dir: str | Path, chunk_experts: int) -> None:
        """Bind canonical ``expert_prior`` to a specific model's permutation & ``chunk_experts``."""
        if self.expert_perm is None:
            self.expert_perm = load_expert_perm(model_dir)
        if self.mode == "apply" and self.expert_prior is not None:
            self.slab_prior = project_experts_to_slabs(self.expert_prior, chunk_experts, perm=self.expert_perm)
            if self.prune_ratio > 0.0:
                n_pruned, n_tot, actual = actual_slab_prune_stats(
                    self.prune_ratio, chunk_experts=chunk_experts, slab_aligned=True
                )
                self.pruned_slabs_per_head = n_pruned
                self.total_slabs_per_head = n_tot
                self.actual_prune_ratio = actual
                self.prune_mask, self.pruned_slab_keys = build_router_prune_mask(
                    self.expert_prior,
                    self.prune_ratio,
                    perm=self.expert_perm,
                    chunk_experts=chunk_experts,
                    slab_aligned=True,
                )
                if abs(actual - self.prune_ratio) > 1e-4:
                    extra = f"; need >= {100.0 / n_tot:.1f}% for 1 slab" if n_pruned == 0 and n_tot > 0 else ""
                    print(
                        f"[MAGI2-RoutingEmb] Dynamic pruning: requested {self.prune_ratio * 100:.1f}% -> "
                        f"actual {actual * 100:.1f}% ({n_pruned}/{n_tot} slabs/head, chunk_experts={chunk_experts}{extra})",
                        flush=True,
                    )
                else:
                    print(
                        f"[MAGI2-RoutingEmb] Dynamic pruning: {actual * 100:.1f}% "
                        f"({n_pruned}/{n_tot} slabs/head, chunk_experts={chunk_experts})",
                        flush=True,
                    )

    def record_layer_experts(
        self,
        layer_idx: int,
        head_start: int,
        active_heads: list[int],
        expert_masses_by_head: list[np.ndarray] | None,
        num_slabs: int,
        slab_masses: dict[int, float] | None = None,
        modality_masses_by_head: dict[str, list[np.ndarray]] | None = None,
    ) -> None:
        """Record canonical ``[36, 16, 256]`` expert masses (unpermuting automatically if needed).

        When ``modality_masses_by_head`` is provided (e.g. ``{"video": [...], "audio": [...], "text": [...]}``),
        each modality is accumulated separately and L1-normalized per layer before combining on flush,
        so video tokens (~115k) never drown out audio (~360) or text (~439).
        """
        li_pos = int(layer_idx) - MOE_LAYER_START
        if not (0 <= li_pos < NUM_MOE_LAYERS):
            return

        def _accum(buf: np.ndarray, heads_masses: list[np.ndarray]) -> None:
            for h_local, masses_256 in zip(active_heads, heads_masses):
                gh = head_start + h_local
                if not (0 <= gh < NUM_HEADS):
                    continue
                arr = np.asarray(masses_256, dtype=np.float64)
                if len(arr) != EXPERTS_PER_HEAD:
                    continue
                if self.expert_perm is not None:
                    # expert_perm[li_pos, gh, model_e] = canonical_e
                    np.add.at(buf[li_pos, gh], self.expert_perm[li_pos, gh], arr)
                else:
                    buf[li_pos, gh] += arr

        if modality_masses_by_head:
            for mod, heads_masses in modality_masses_by_head.items():
                if not heads_masses:
                    continue
                mbuf = self.recorded_modality_experts.get(mod)
                if mbuf is None:
                    mbuf = np.zeros((NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD), dtype=np.float64)
                    self.recorded_modality_experts[mod] = mbuf
                _accum(mbuf, heads_masses)
        elif expert_masses_by_head is not None:
            if self.recorded_experts is None:
                self.recorded_experts = np.zeros((NUM_MOE_LAYERS, NUM_HEADS, EXPERTS_PER_HEAD), dtype=np.float64)
            _accum(self.recorded_experts, expert_masses_by_head)

        if slab_masses is not None:
            if self.recorded_masses is None:
                self.recorded_masses = np.zeros((NUM_MOE_LAYERS, int(num_slabs)), dtype=np.float64)
            for s_idx, val in slab_masses.items():
                if 0 <= s_idx < self.recorded_masses.shape[1]:
                    self.recorded_masses[li_pos, s_idx] += float(val)

        if li_pos == NUM_MOE_LAYERS - 1:
            self.recorded_steps += 1

    def record_layer_masses(self, layer_idx: int, num_slabs: int, slab_masses: dict[int, float]) -> None:
        li_pos = int(layer_idx) - MOE_LAYER_START
        if not (0 <= li_pos < NUM_MOE_LAYERS):
            return
        if self.recorded_masses is None:
            self.recorded_masses = np.zeros((NUM_MOE_LAYERS, int(num_slabs)), dtype=np.float64)
        for s_idx, val in slab_masses.items():
            if 0 <= s_idx < self.recorded_masses.shape[1]:
                self.recorded_masses[li_pos, s_idx] += float(val)
        if li_pos == NUM_MOE_LAYERS - 1:
            self.recorded_steps += 1

    def flush_recording(self, chunk_experts: int, per_expert_permuted: bool) -> Path | None:
        if self.mode != "record":
            return None
        if self.recorded_modality_experts:
            combined_experts: np.ndarray | None = combine_modality_expert_masses(
                self.recorded_modality_experts,
                modality_weights=self.modality_weights,
            )
        elif self.recorded_experts is not None:
            combined_experts = self.recorded_experts.astype(np.float32)
        else:
            combined_experts = None
        if combined_experts is None and self.recorded_masses is None:
            return None
        if self.embedding_path.is_file():
            bank = RoutingEmbeddingBank.load(self.embedding_path)
        else:
            bank = RoutingEmbeddingBank(
                chunk_experts=chunk_experts,
                per_expert_permuted=per_expert_permuted,
                author=self.author,
                description=self.description,
            )
        n_samp = max(1, len(self.prompts))
        bank.update_style(
            style_name=self.style_name,
            prompt_emb=self.prompt_emb,
            layer_slab_masses=self.recorded_masses.astype(np.float32) if self.recorded_masses is not None else None,
            layer_expert_masses=combined_experts,
            n_samples=n_samp,
            prompts=self.prompts,
            author=self.author,
            description=self.description,
        )
        saved = bank.save(self.embedding_path)
        kb = saved.stat().st_size / 1024.0
        mods = sorted(self.recorded_modality_experts.keys())
        mod_note = f", balanced_modalities={mods}" if mods else ""
        print(
            f"[MAGI2-RoutingEmb] Saved shareable profile '{self.style_name}' "
            f"({bank.sample_counts.get(self.style_name.strip().lower().replace(' ', '_'), n_samp)} prompt(s), "
            f"{kb:.1f} KB, canonical 147k experts={combined_experts is not None}{mod_note}) -> {saved}",
            flush=True,
        )
        return saved


_CTX_LOCK = threading.Lock()
_ACTIVE_CTX: dict[str, RoutingContext] = {}


def set_routing_context(model_path: str | Path, ctx: RoutingContext) -> None:
    key = str(Path(model_path).expanduser().resolve())
    with _CTX_LOCK:
        _ACTIVE_CTX[key] = ctx


def consume_routing_context(model_path: str | Path) -> RoutingContext | None:
    key = str(Path(model_path).expanduser().resolve())
    with _CTX_LOCK:
        return _ACTIVE_CTX.pop(key, None)
