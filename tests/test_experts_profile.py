"""Experts profiles: the levels, the strength, and what they do to the hidden values."""

import json

import pytest
import torch

from backend import paths
from backend import experts_profile as sp

HEADS, EXPERTS, NEURONS = 2, 8, 32


def recorded(tmp_path):
    """A file in which the first half of the neurons works more in the style."""
    recorder = sp.ProfileRecorder([0, 1])
    work = torch.ones(HEADS, 2, EXPERTS, NEURONS)
    work[:, 1, :, : NEURONS // 2] = 20.0
    recorder.work[2] = work
    return recorder.save(tmp_path / "x.safetensors", {"style": "x"})


def test_levels_survive_packing():
    for n in (3, 4, 5):
        levels = torch.randint(0, sp.LEVELS, (n, 7, 11), dtype=torch.uint8)
        assert torch.equal(sp.unpack_levels(sp.pack_levels(levels), levels.shape), levels)


def test_strength_keeps_the_work_of_a_head():
    work = torch.rand(sp.LEVELS)
    for strength in (-2.0, 0.5, 1.0, 2.0):
        gain = sp.gains(work, strength)
        assert torch.isclose((work * gain.square()).sum(), work.sum())
        assert torch.equal(gain.sort(descending=strength < 0).values, gain)
    assert torch.allclose(sp.gains(work, 0.0), torch.ones(sp.LEVELS))


def test_only_the_picture_changes(tmp_path):
    style = sp.ExpertsProfile(recorded(tmp_path), 1.0)
    style.begin_layer(2, "cpu", EXPERTS, NEURONS)
    hid = torch.ones(6, NEURONS)
    tokens = torch.tensor([0, 5, 1, 2, 6, 3])  # 0..3 are the picture
    style.hidden(hid, 1, 4, [2, 0, 3, 1], tokens, torch.ones(6), None, pictures=4)
    assert torch.equal(hid[[1, 4]], torch.ones(2, NEURONS))
    picture = hid[[0, 2, 3, 5]]
    assert (picture[:, : NEURONS // 2] > 1).all() and (picture[:, NEURONS // 2 :] < 1).all()


@pytest.mark.parametrize("rows_at_a_time", [2, 1000])
def test_recorder_measures_each_neuron(monkeypatch, rows_at_a_time):
    monkeypatch.setattr(sp, "ROWS", rows_at_a_time)
    torch.manual_seed(0)
    recorder = sp.ProfileRecorder([0, 1])
    want = torch.zeros(HEADS, 2, EXPERTS, NEURONS)
    group = torch.tensor([0, 0, 1, 1])
    recorder.begin_layer(2, "cpu", EXPERTS, NEURONS, heads=HEADS)
    for head in range(HEADS):
        for first in (0, 4):
            counts, tokens = [2, 0, 3, 1], torch.tensor([0, 5, 1, 2, 4, 3])
            hid, weights, down = torch.randn(6, NEURONS), torch.rand(6), torch.randn(4, 16, NEURONS)
            before = hid.clone()
            recorder.hidden(hid, head, first, counts, tokens, weights, down, pictures=4, group=group)
            assert torch.equal(hid, before)
            for row, expert in enumerate([0, 0, 2, 2, 2, 3]):
                if tokens[row] < 4:
                    want[head, group[tokens[row]], first + expert] += (hid[row] * weights[row]).square() * down[expert].square().sum(0)
    recorder.end_layer()
    assert torch.allclose(recorder.work[2], want, rtol=1e-4)


def test_groups_follow_the_joined_clips():
    rows = [(0, 0, 2), (1, 0, 3), (0, 2, 4), (1, 3, 4)]  # the picture of both clips, then their sound
    assert sp.picture_groups([5, 8, 0], rows, [0, 1], "cpu").tolist() == [0, 0, 1, 1, 1]
    assert sp.picture_groups([3, 1, 0], None, [1], "cpu").tolist() == [1, 1, 1]


def test_wrong_models_and_files_are_refused(tmp_path):
    style = sp.ExpertsProfile(recorded(tmp_path), 1.0)
    with pytest.raises(ValueError, match="parts removed"):
        style.begin_layer(2, "cpu", EXPERTS, NEURONS - 1)
    with pytest.raises(ValueError, match="nothing for layer"):
        style.begin_layer(3, "cpu", EXPERTS, NEURONS)
    from safetensors.torch import save_file

    save_file({"a": torch.zeros(1)}, str(tmp_path / "lora.safetensors"), metadata={"info": json.dumps({})})
    with pytest.raises(ValueError, match="not a MAGI-2 experts profile"):
        sp.ExpertsProfile(tmp_path / "lora.safetensors", 1.0)


def test_a_new_file_stays_in_its_folder(monkeypatch, tmp_path):
    monkeypatch.setattr(paths, "_folder_roots", lambda _: [tmp_path])
    assert paths.new_profile_path("../../my anime.safetensors").parent == tmp_path
    assert paths.new_profile_path("anime").name == "anime.safetensors"
    with pytest.raises(ValueError):
        paths.new_profile_path(" .. ")


def test_scenes_from_the_field_and_from_a_file(tmp_path):
    assert sp.read_scenes("a fox\nin snow\n---\n\na city\n---\n") == ["a fox in snow", "a city"]
    assert sp.read_scenes("a fox\n\na city\n") == ["a fox", "a city"]
    file = tmp_path / "my scenes.txt"
    file.write_bytes("\ufeffum c\u00e3o\r\n---\r\numa rua\r\n".encode())  # saved by Notepad on Windows
    assert sp.read_scenes("not used", f'"{file}"') == ["um c\u00e3o", "uma rua"]
    with pytest.raises(FileNotFoundError):
        sp.read_scenes("", str(tmp_path / "none.txt"))
    with pytest.raises(ValueError, match="must be a .txt"):
        sp.read_scenes("", str(tmp_path / "secret.json"))


def test_the_list_shows_only_experts_profiles(monkeypatch, tmp_path):
    from safetensors.torch import save_file

    monkeypatch.setattr(paths, "_folder_roots", lambda _: [tmp_path])
    recorded(tmp_path)
    save_file({"a": torch.zeros(1)}, str(tmp_path / "other.safetensors"), metadata={"format": "magi2_routing_embedding_v2"})
    (tmp_path / "broken.safetensors").write_bytes(b"123")
    assert paths.choices_for("experts_profile") == ["x.safetensors"]


def test_what_was_learned_is_told_after_every_layer():
    recorder, told = sp.ProfileRecorder([0, 1]), []
    recorder.on_layer = told.append
    recorder.begin_layer(2, "cpu", EXPERTS, NEURONS, heads=HEADS)
    hid = torch.ones(2, NEURONS)
    hid[0, NEURONS // 2 :] = hid[1, : NEURONS // 2] = 0.05  # each clip uses its own half of the neurons
    for head in range(HEADS):
        recorder.hidden(hid, head, 0, [2] + [0] * (EXPERTS - 1), torch.tensor([0, 1]), torch.ones(2), torch.ones(EXPERTS, 4, NEURONS), pictures=2,
                        group=torch.tensor([0, 1]))
    recorder.end_layer()
    assert told[0]["layer"] == 2 and told[0]["style"] > 0.4 and told[0]["other"] > 0.4


def test_a_stopped_video_is_not_continued_with_another_style(tmp_path):
    from backend import pipeline

    def path(profile):
        return pipeline._make_checkpoint_path(tmp_path, 640, 352, 1.0, 12.5, 8, 1, 1, [torch.zeros(2, 4)], None, "Off (Exact)",
                                              checkpoint_dir=tmp_path, profile=profile)

    file = recorded(tmp_path)
    labels = ["", sp.ExpertsProfile(file, 1.0).label, sp.ExpertsProfile(file, 0.5).label]
    assert len({path(label) for label in labels}) == 3
    assert path(labels[1]) == path(sp.ExpertsProfile(file, 1.0).label)


def per_expert_model(folder, bias):
    import json

    from safetensors.torch import save_file

    keys = [f"block.layers.{li}.mlp.moe_mlp.router.expert_bias" for li in (2, 20, 37)]
    save_file({key: bias[int(key.split(".")[2]) - 2].clone() for key in keys}, str(folder / "a.safetensors"))
    index = {"metadata": {"per_expert_permuted": "True"}, "weight_map": {key: "a.safetensors" for key in keys}}
    (folder / "model.safetensors.index.json").write_text(json.dumps(index))


def test_the_order_of_a_per_expert_model(tmp_path):
    from safetensors.torch import load_file

    known = load_file(str(sp.ORDER_FILE))
    per_expert_model(tmp_path, known["bias"])
    order = sp.expert_order(tmp_path)
    assert order.shape == (36, 16, 256)
    assert torch.equal(order.sort(-1).values, torch.arange(256).expand(36, 16, 256))  # every expert once

    other = tmp_path / "other"
    other.mkdir()
    per_expert_model(other, known["bias"].flip(-1))
    with pytest.raises(ValueError, match="order"):
        sp.expert_order(other)


def test_a_profile_follows_experts_that_moved(tmp_path):
    order = torch.stack([torch.randperm(EXPERTS) for _ in range(HEADS)])[None]
    work = torch.rand(HEADS, 2, EXPERTS, NEURONS) + 0.01
    files = []
    for name, moved in (("original", None), ("moved", order)):
        recorder = sp.ProfileRecorder([0, 1])
        recorder.order = moved
        recorder.work[2] = work if moved is None else torch.stack([one[:, places] for one, places in zip(work, order[0])])
        files.append(recorder.save(tmp_path / f"{name}.safetensors", {}))
    first, second = (sp.ExpertsProfile(file, 1.0) for file in files)
    assert torch.equal(first.data["levels.2"], second.data["levels.2"])  # the same file from both models
    first.begin_layer(2, "cpu", EXPERTS, NEURONS)
    second.order = order
    second.begin_layer(2, "cpu", EXPERTS, NEURONS)
    for head in range(HEADS):
        assert torch.equal(second._levels[head], first._levels[head][order[0, head]])


def test_only_some_steps(tmp_path):
    file = recorded(tmp_path)
    assert all(sp.ExpertsProfile(file, 1.0).works_in(step) for step in range(50))
    part = sp.ExpertsProfile(file, 1.0, first_step=2, last_step=4)
    assert [part.works_in(step) for step in range(6)] == [False, True, True, True, False, False]
    assert part.label != sp.ExpertsProfile(file, 1.0).label
