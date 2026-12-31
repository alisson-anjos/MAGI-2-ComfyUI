"""Experts profiles: which neurons of the experts work more in one style than in another, and by how much.

Nothing is removed from the model and nothing is converted. While a video is made, the neurons that work more in the
style get more strength and the others less, only for the picture (sound and text stay as they are).

A file keeps one of five levels per neuron, always in the order of the original MAGI-2. Most quantizations keep that
order. The per-expert EntroPacks move whole experts to other places: ``expert_order`` says where they went.
"""

from __future__ import annotations

import json
import zlib
from pathlib import Path

import torch
from torch import Tensor

FORMAT = "magi2_experts_profile_v1"
LEVELS = 5
STEP = 1.5  # between two levels, in the logarithm of (work in the style / work in the other one)
ROWS = 16384  # tokens at a time: little memory on the card
ORDER_FILE = Path(__file__).resolve().parent / "native" / "per_expert_order.safetensors"


def expert_order(model_path: str | Path) -> Tensor | None:
    """[layer - 2, head, place in this model] -> place in the original model, or None when nothing was moved."""
    from safetensors import safe_open

    path = Path(model_path)
    if path.is_file():
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
        find = lambda key: path  # noqa: E731
    else:
        index = path / "model.safetensors.index.json"
        if not index.is_file():
            return None
        index = json.loads(index.read_text())
        meta, find = index.get("metadata", {}), lambda key: path / index["weight_map"][key]
    if str(meta.get("per_expert_permuted", "")).lower() not in ("true", "1"):
        return None
    with safe_open(str(ORDER_FILE), framework="pt") as f:
        order, bias = f.get_tensor("order"), f.get_tensor("bias")
    for li in (2, 20, 37):  # another order would strengthen the wrong neurons without any error
        key = f"block.layers.{li}.mlp.moe_mlp.router.expert_bias"
        with safe_open(str(find(key)), framework="pt") as f:
            if not torch.equal(f.get_tensor(key).float().flatten(), bias[li - 2].flatten()):
                raise ValueError(f"{path.name} has its experts in an order that this version of the nodes does not know. Update the nodes, or use another EntroPack.")
    return order.long()


def pack_levels(levels: Tensor) -> Tensor:
    """uint8 levels 0..4 -> compressed bytes (three levels in one byte, then zlib)."""
    flat = levels.flatten().cpu()
    flat = torch.cat([flat, flat.new_zeros(-flat.numel() % 3)]).view(-1, 3)
    packed = flat[:, 0] + flat[:, 1] * LEVELS + flat[:, 2] * LEVELS**2
    return torch.frombuffer(bytearray(zlib.compress(packed.numpy().tobytes(), 6)), dtype=torch.uint8)


def unpack_levels(data: Tensor, shape: tuple[int, ...]) -> Tensor:
    packed = torch.frombuffer(bytearray(zlib.decompress(data.numpy().tobytes())), dtype=torch.uint8)
    flat = torch.stack([packed % LEVELS, packed // LEVELS % LEVELS, packed // LEVELS**2], 1).flatten()
    return flat[: torch.Size(shape).numel()].view(shape)


def compare(style: Tensor, base: Tensor) -> tuple[Tensor, Tensor]:
    """Work of every neuron of one head [experts, neurons] in both styles -> (levels, share of the work per level)."""
    style, base = (work.float() / work.float().sum().clamp_min(1e-30) for work in (style, base))
    even = 0.05 / style.numel()  # neurons that hardly work say nothing about the style
    levels = ((style + even) / (base + even)).log().div_(STEP).round_().clamp_(-2, 2).add_(2).to(torch.uint8)
    work = (style + base).flatten() / 2
    return levels, torch.zeros(LEVELS, device=work.device).index_add_(0, levels.flatten().long(), work)


def gains(work: Tensor, strength: float) -> Tensor:
    """The strength of each level in one head. The work of the whole head stays the same."""
    level = (torch.arange(LEVELS, device=work.device) - LEVELS // 2) * STEP
    gain = (level * strength * 0.5).exp().clamp(0.35, 2.5)
    return gain / ((work * gain.square()).sum() / work.sum().clamp_min(1e-30)).sqrt().clamp_min(1e-6)


def experts_of(counts: list[int], device) -> Tensor:
    """The expert of every row, for rows that are sorted by expert."""
    return torch.repeat_interleave(torch.arange(len(counts), device=device), torch.tensor(counts, device=device))


class ExpertsProfile:
    """Gives the neurons of a profile more or less strength."""

    order = None  # see ``expert_order``

    def __init__(self, path: str | Path, strength: float, first_step: int = 1, last_step: int = 0) -> None:
        from safetensors import safe_open

        self.path, self.strength = Path(path), float(strength)
        self.first_step, self.last_step = int(first_step), int(last_step)  # last 0 = to the end
        with safe_open(str(self.path), framework="pt") as f:
            meta = f.metadata() or {}
            if meta.get("format") != FORMAT:
                raise ValueError(f"{self.path.name} is not a MAGI-2 experts profile.")
            self.info = json.loads(meta["info"])
            self.data = {key: f.get_tensor(key) for key in f.keys()}
        self.label = f"{self.path.name}:{self.path.stat().st_mtime_ns}:{self.strength:g}:{self.first_step}-{self.last_step}"
        self.shape = tuple(self.info["shape"])  # heads, experts, neurons
        self._layer, self._levels, self._gains = None, None, None

    def works_in(self, step: int) -> bool:
        """``step`` counts from 0."""
        return self.first_step <= step + 1 and (not self.last_step or step + 1 <= self.last_step)

    def begin_layer(self, li: int, device, num_experts: int, d_expert: int) -> None:
        if (num_experts, d_expert) != self.shape[1:]:
            raise ValueError(
                f"The profile {self.path.name} is for a model with {self.shape[1]} experts of {self.shape[2]} neurons, "
                f"this one has {num_experts} of {d_expert}. A model with parts removed cannot use it."
            )
        if f"levels.{li}" not in self.data:
            raise ValueError(f"The profile {self.path.name} has nothing for layer {li} of this model.")
        levels = unpack_levels(self.data[f"levels.{li}"], self.shape)
        if self.order is not None:
            levels = torch.stack([one[places] for one, places in zip(levels, self.order[li - 2])])
        self._levels = levels.to(device)
        self._gains = torch.stack([gains(work, self.strength) for work in self.data[f"work.{li}"].to(device)])

    def end_layer(self) -> None:
        self._levels = self._gains = None

    def hidden(self, hid: Tensor, head: int, first: int, counts: list[int], tokens: Tensor, weights: Tensor, w_down: Tensor,
               pictures: int) -> None:
        """Changes ``hid`` [rows, neurons]. ``first`` is the first expert, rows are sorted by expert."""
        table = self._gains[head][self._levels[head, first : first + len(counts)].long()].to(hid.dtype)
        expert = experts_of(counts, hid.device)
        for lo in range(0, hid.shape[0], ROWS):
            part = slice(lo, lo + ROWS)
            gain = table[expert[part]]
            gain.masked_fill_((tokens[part] >= pictures)[:, None], 1.0)
            hid[part] *= gain


class ProfileRecorder:
    """Measures the work of every neuron in two groups of clips, for the picture only. Changes nothing."""

    order = None  # see ``expert_order``

    def works_in(self, step: int) -> bool:
        return True

    def __init__(self, groups: list[int]) -> None:
        self.groups = groups  # per clip: 1 = the style, 0 = the other one
        self.work: dict[int, Tensor] = {}
        self._card = None
        self.on_layer = None  # called with what was learned about a layer so far

    def begin_layer(self, li: int, device, num_experts: int, d_expert: int, heads: int = 16) -> None:
        self._li, self._head = li, None
        if li not in self.work:
            self.work[li] = torch.zeros(heads, 2, num_experts, d_expert)
        self._card = torch.zeros(2 * num_experts, d_expert, device=device)

    def _put_away(self) -> None:
        if self._head is not None:
            self.work[self._li][self._head] += self._card.view(2, -1, self._card.shape[1]).cpu()
            self._card.zero_()

    def end_layer(self) -> None:
        self._put_away()
        if self._head is not None and self.on_layer is not None:
            self.on_layer({"layer": self._li, **self.learned(self._li, self._card.device)})
        self._head = self._card = None

    def learned(self, li: int, device) -> dict[str, float]:
        """The share of the work that neurons which prefer the style do in this layer, and those which prefer the other look."""
        work = torch.stack([compare(both[1].to(device), both[0].to(device))[1] for both in self.work[li]]).mean(0).tolist()
        return {"style": round(sum(work[LEVELS // 2 + 1 :]), 4), "other": round(sum(work[: LEVELS // 2]), 4)}

    def hidden(self, hid: Tensor, head: int, first: int, counts: list[int], tokens: Tensor, weights: Tensor, w_down: Tensor,
               pictures: int, group: Tensor | None = None) -> None:
        if head != self._head:
            self._put_away()
            self._head = head
        expert = experts_of(counts, hid.device)
        out = w_down.float().square().sum(1)  # [experts, neurons]: how much a neuron adds to the result
        work = torch.zeros(2 * len(counts), hid.shape[1], device=hid.device)
        for lo in range(0, hid.shape[0], ROWS):
            part = slice(lo, lo + ROWS)
            at = (tokens[part] < pictures).nonzero().flatten()
            if at.numel():
                rows = group[tokens[part][at]] * len(counts) + expert[part][at]
                work.index_add_(0, rows, (hid[part][at].float() * weights[part][at, None]).square_())
        experts = self._card.shape[0] // 2
        for g in (0, 1):
            self._card[g * experts + first : g * experts + first + len(counts)] += work[g * len(counts) : (g + 1) * len(counts)] * out

    def save(self, path: str | Path, info: dict) -> Path:
        from safetensors.torch import save_file

        device = "cuda" if torch.cuda.is_available() else "cpu"
        data, shape = {}, None
        for li, work in sorted(self.work.items()):
            if self.order is not None:  # back to the order of the original model
                work = torch.stack([one[:, places.argsort()] for one, places in zip(work, self.order[li - 2])])
            heads = [compare(both[1].to(device), both[0].to(device)) for both in work]
            data[f"levels.{li}"] = pack_levels(torch.stack([levels for levels, _ in heads]))
            data[f"work.{li}"] = torch.stack([share for _, share in heads]).cpu()
            shape = [work.shape[0], work.shape[2], work.shape[3]]
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_name(path.name + ".part")
        save_file(data, str(part), metadata={"format": FORMAT, "info": json.dumps({**info, "shape": shape})})
        part.replace(path)
        return path


def read_scenes(text: str, file: str = "") -> list[str]:
    """The scenes of the text field, or of a .txt file when there is one.

    Scenes are separated by a line with ---. Without such a line, every line is one scene."""
    file = file.strip().strip('"')
    if file:
        path = Path(file).expanduser()
        if path.suffix.lower() != ".txt":
            raise ValueError(f"scenes_file must be a .txt file: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"scenes_file was not found: {path}")
        text = path.read_text(encoding="utf-8-sig")
    lines = [line.strip() for line in text.splitlines()]
    if "---" not in lines:
        return [line for line in lines if line]
    scenes = [[]]
    for line in lines:
        if line == "---":
            scenes.append([])
        elif line:
            scenes[-1].append(line)
    return [" ".join(scene) for scene in scenes if scene]


def picture_groups(sizes: list[int], rows: list[tuple[int, int, int]] | None, groups: list[int], device) -> Tensor:
    """The group of every picture token. ``rows``: (clip, first row, rows) of joined clips, sorted by kind, then clip."""
    if rows is None:
        return torch.full((sizes[0],), groups[0], device=device)
    out, at = torch.zeros(sizes[0], dtype=torch.long), 0
    for clip, _, n in rows:
        if at >= sizes[0]:
            break
        out[at : at + n] = groups[clip]
        at += n
    return out.to(device)
