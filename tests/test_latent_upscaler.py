import json

import pytest
import torch

from backend import latent_upscaler as U, small_start


def saved(path, **about):
    torch.manual_seed(1)
    config = dict(in_ch=4, hidden_ch=16, num_blocks=2, groups=4, cond_dim=8, format=U.FORMAT)
    net = U.LatentUpscaler(**{k: v for k, v in config.items() if k != "format"})
    from safetensors.torch import save_file
    save_file(net.state_dict(), str(path), {"config_json": json.dumps({**config, **about})})
    return net


def test_any_size_and_length(tmp_path):
    net = saved(tmp_path / "a.safetensors")
    clean = torch.randn(4, 5, 6, 10)
    for height, width in ((12, 20), (8, 13)):
        assert U.enlarge(clean, height, width, tmp_path / "a.safetensors").shape == (4, 5, height, width)
    assert U.enlarge(clean[:, :1], 12, 20, tmp_path / "a.safetensors").isfinite().all()
    for p in net.tail.parameters():
        torch.nn.init.zeros_(p)
    with torch.no_grad():   # without a correction it is the plain resize
        assert torch.equal(net(clean, 12, 20), small_start.resize(clean, 12, 20))


def test_another_file_is_refused(tmp_path):
    saved(tmp_path / "a.safetensors", format="something else")
    with pytest.raises(ValueError, match="is not a latent upscaler"):
        U.load(tmp_path / "a.safetensors", "cpu")


def test_where_the_file_may_be(tmp_path, monkeypatch):
    from backend import paths
    monkeypatch.setattr(paths, "_folder_roots", lambda kinds: [tmp_path / k for k in kinds])
    monkeypatch.setattr(paths, "magi2_roots", lambda: [])
    with pytest.raises(FileNotFoundError, match="models/latent_upscale_models"):
        U.find()
    for folder in ("diffusion_models/latent_upscaler", "latent_upscale_models"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / U.FILE).touch()
        assert U.find() == tmp_path / folder / U.FILE
