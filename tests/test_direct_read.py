"""CPU tests for routing aligned safetensors reads. No GPU or direct-I/O disk required."""
import json
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend"))
import pread_safetensors as reader
sys.path.pop(0)


class TestDirectRead(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "a.safetensors"
        header = json.dumps({"x": {"dtype": "U8", "shape": [12288], "data_offsets": [0, 12288]}}).encode()
        self.contents = len(header).to_bytes(8, "little") + header + bytes(range(256)) * 48
        self.path.write_bytes(self.contents)
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": self.path.name}}))

    def jobs(self, model):
        shard = model._get_shard("x")
        n = len(self.contents) - 53
        with patch.object(reader, "_DIRECT_CHUNK", 4096):
            return shard._prepare_direct_job(
                53, n, torch.uint8, 1, [n], reader.AlignedPinnedBuffer(pin_memory=False)
            )

    def test_routes_and_fallback(self):
        side = self.root / "copy"
        side.write_bytes(self.contents[4096:8192])
        calls = []
        reads = []

        def route(path, offset, dst):
            self.assertEqual(path, self.path)
            calls.append(offset)
            if offset == 4096:
                with side.open("rb") as f:
                    return f.readinto(dst)
            return None

        def primary(fd, views, offset):
            reads.append(offset)
            with self.path.open("rb") as f:
                f.seek(offset)
                return f.readinto(views[0])

        for path in (self.path, self.root):
            for callback in (None, route):
                calls.clear()
                reads.clear()
                with reader.PreadSafetensors(path, direct_io=False, direct_read=callback) as model:
                    finish, jobs = self.jobs(model)
                    with patch.object(os, "preadv", primary, create=True):
                        for job in reversed(jobs):
                            job()
                    self.assertEqual(finish().numpy().tobytes(), self.contents[53:])
                    self.assertEqual(calls, [8192, 4096, 0] if callback else [])
                    self.assertEqual(reads, [12288, 8192, 0] if callback else [12288, 8192, 4096, 0])

    def test_primary_timing_excludes_routing_and_padded_tail(self):
        def primary(fd, views, offset):
            data = self.contents[offset:offset + len(views[0])]
            views[0][:len(data)] = data
            return len(data)

        def route(path, offset, dst):
            if offset == 4096:
                dst[:] = self.contents[offset:offset + len(dst)]
                return len(dst)
            return None

        for source in (self.path, self.root):
            for callback in (None, route):
                seen = []
                with reader.PreadSafetensors(source, direct_io=False, direct_read=callback,
                        on_primary_read=lambda *args: seen.append(args)) as model:
                    finish, jobs = self.jobs(model)
                    with patch.object(os, "preadv", primary, create=True), patch.object(
                        reader.time, "perf_counter", side_effect=[1., 1.25] * 3
                    ):
                        for job in reversed(jobs):
                            job()
                    self.assertEqual(finish().numpy().tobytes(), self.contents[53:])
                    offsets = [8192, 0] if callback else [8192, 4096, 0]
                    self.assertEqual(seen, [(self.path, off, 4096, .25) for off in offsets])

    def test_no_timing_on_native_failure_or_when_not_requested(self):
        seen = []
        with reader.PreadSafetensors(self.path, direct_io=False, on_primary_read=lambda *a: seen.append(a)) as model:
            _, jobs = self.jobs(model)
            with patch.object(os, "preadv", return_value=0, create=True):
                with self.assertRaisesRegex(RuntimeError, "Short O_DIRECT"):
                    jobs[0]()
            self.assertFalse(seen)
        with reader.PreadSafetensors(self.path, direct_io=False, direct_read=lambda *_: None) as model:
            _, jobs = self.jobs(model)
            with patch.object(os, "preadv", return_value=4096, create=True), patch.object(
                reader.time, "perf_counter", side_effect=AssertionError("unexpected clock")
            ):
                jobs[0]()

    def test_observer_failure_propagates(self):
        def fail(*args):
            raise ValueError("observer failed")

        with reader.PreadSafetensors(self.path, direct_io=False, on_primary_read=fail) as model:
            _, jobs = self.jobs(model)
            with patch.object(os, "preadv", return_value=4096, create=True):
                with self.assertRaisesRegex(ValueError, "observer failed"):
                    jobs[0]()

    def test_bad_counts(self):
        for count in (0, 4095, 4097, True):
            with reader.PreadSafetensors(self.path, direct_io=False, direct_read=lambda *_: count) as model:
                _, jobs = self.jobs(model)
                with self.assertRaisesRegex(RuntimeError, "Invalid direct read"):
                    jobs[0]()

    def test_failure_drains_other_writers(self):
        done = threading.Event()

        def fail():
            raise OSError("sidecar")

        with self.assertRaisesRegex(OSError, "sidecar"):
            reader._run_direct_jobs([fail, done.set])
        self.assertTrue(done.is_set())

    def test_routing_in_windows_branch(self):
        def read(path, offset, dst):
            dst[:] = self.contents[offset:offset + len(dst)]
            return len(dst)

        with reader.PreadSafetensors(self.path, direct_io=False, direct_read=read) as model:
            shard = model._get_shard("x")
            with patch.object(shard, "_win_direct", True), patch.object(reader, "_DIRECT_CHUNK", 4096):
                finish, jobs = shard._prepare_direct_job(
                    53, 8100, torch.uint8, 1, [8100], reader.AlignedPinnedBuffer(pin_memory=False)
                )
                reader._run_direct_jobs(jobs)
                self.assertEqual(finish().numpy().tobytes(), self.contents[53:8153])


if __name__ == "__main__":
    unittest.main()

if __name__ == "__main__":
    unittest.main()


def test_a_passing_slab_does_not_take_the_room_of_the_largest_one() -> None:
    import threading
    import types

    from backend.entropack_ops import EntroPackSlabReader as R

    made = []
    r = types.SimpleNamespace(_lock=threading.RLock(), _leaving=[], _staging=[], _staging_made=0, _look_ahead=lambda: 16,
                              _size={"block.layers.2.mlp.moe_mlp.W_down.ep_slab_000": 5_000, "pre_adapter.x.ep_slab_000": 900_000},
                              _alloc_exact_pinned=lambda shape, dtype, pin_memory: made.append(shape[0]) or shape)
    R._staging_buffer(r, 4_000)
    R._staging_buffer(r, 900_000)
    assert made[0] < 20_000 and made[1] >= 900_000
