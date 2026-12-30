"""The latent upscaler: enlarges a clip without going through its pictures. Optional in Grow.

A small network of convolutions (8 million weights) that corrects a bicubic resize. It was trained on pairs of the same
clip in two sizes, 1.33 to 2 times, and also on blurred and noisy small ones, as they come out of the first steps."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn

FILE = "latent_upscaler_wan22_48ch_v2.safetensors"
FORMAT = "latent_upscaler_wan22_48ch_v1"


def find() -> Path:
    from .paths import _folder_roots, magi2_roots

    roots = [*_folder_roots(("latent_upscale_models", "upscale_models", "vae", "diffusion_models")), *magi2_roots()]
    for root in dict.fromkeys(roots):
        for file in sorted(root.glob("*latent_upscaler_wan22*.safetensors"), reverse=True) + \
                sorted(root.glob("*/*latent_upscaler_wan22*.safetensors"), reverse=True):
            return file
    raise FileNotFoundError(
        f"Grow: {FILE} was not found. Download it (16 MB) from "
        f"https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/latent_upscaler/{FILE} into "
        "ComfyUI/models/latent_upscale_models, or set 'grow_upscaler' of the Sampler to 'Pixels (Wan2.2 VAE)'.")


class Block(nn.Module):
    def __init__(self, width: int, groups: int, given: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.GroupNorm(groups, width), nn.GroupNorm(groups, width)
        self.spatial1, self.spatial2 = nn.Conv2d(width, width, 3, padding=1), nn.Conv2d(width, width, 3, padding=1)
        self.temporal = nn.Conv3d(width, width, (3, 1, 1), padding=(1, 0, 0))
        self.film = nn.Linear(given, width * 2)

    def forward(self, x: Tensor, given: Tensor) -> Tensor:
        scale, shift = self.film(given)[..., None, None, None].chunk(2, dim=1)
        h = frames(self.spatial1, F.silu(self.norm1(x) * (1.0 + scale) + shift))
        return x + self.temporal(frames(self.spatial2, F.silu(self.norm2(h))))


def frames(layer: nn.Module, x: Tensor) -> Tensor:
    """A 2D layer on every frame of [B, C, T, H, W]."""
    return layer(x.transpose(1, 2).flatten(0, 1)).unflatten(0, (x.shape[0], x.shape[2])).transpose(1, 2)


class LatentUpscaler(nn.Module):
    def __init__(self, in_ch: int = 48, hidden_ch: int = 192, num_blocks: int = 10, groups: int = 16, cond_dim: int = 64) -> None:
        super().__init__()
        self.cond_mlp = nn.Sequential(nn.Linear(2, cond_dim), nn.SiLU(), nn.Linear(cond_dim, cond_dim), nn.SiLU())
        self.head = nn.Conv2d(in_ch + 1, hidden_ch, 3, padding=1)
        self.blocks = nn.ModuleList(Block(hidden_ch, groups, cond_dim) for _ in range(num_blocks))
        self.norm_out = nn.GroupNorm(groups, hidden_ch)
        self.tail = nn.Conv2d(hidden_ch, in_ch, 3, padding=1)

    def forward(self, clean: Tensor, height: int, width: int) -> Tensor:
        """[C, T, h, w] to [C, T, height, width]."""
        from .small_start import resize

        larger = (height / clean.shape[-2] + width / clean.shape[-1]) / 2
        given = self.cond_mlp(torch.tensor([[math.log2(larger), larger - 1.0]], dtype=torch.float32, device=clean.device))
        base = resize(clean.float(), height, width)[None]
        x = frames(self.head, torch.cat([base, torch.full_like(base[:, :1], math.log2(larger))], dim=1))
        for block in self.blocks:
            x = block(x, given)
        return (base + frames(self.tail, F.silu(self.norm_out(x))))[0]


def load(path: str | Path, device: torch.device | str) -> LatentUpscaler:
    from safetensors import safe_open

    with safe_open(str(path), "pt") as file:
        about = json.loads((file.metadata() or {}).get("config_json", "{}"))
        if about.get("format") != FORMAT:
            raise ValueError(f"{Path(path).name} is not a latent upscaler of MAGI-2 ({FORMAT}).")
        net = LatentUpscaler(**{k: about[k] for k in ("in_ch", "hidden_ch", "num_blocks", "groups", "cond_dim")})
        net.load_state_dict({name: file.get_tensor(name).float() for name in file.keys()})
    return net.to(device).eval()


@torch.no_grad()
def enlarge(clean: Tensor, height: int, width: int, path: str | Path) -> Tensor:
    net = load(path, clean.device)
    with torch.autocast(clean.device.type, torch.bfloat16):
        return net(clean, height, width).float().to(clean.dtype)
