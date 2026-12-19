"""Exercise the plugin-only rustc path with no running game."""

import ctypes
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from earth_perf import resident  # noqa: E402


class ResidentBuild(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="earth resident ")
        self.addCleanup(temp.cleanup)
        root = Path(temp.name).resolve()
        self.home = root / "state"
        self.native = root / "native"
        self.src = self.native / "eo-app/src/play/resident"
        self.src.mkdir(parents=True)
        (self.src / "kernel.rs").write_text("""
mod abi;
mod camera;
mod gameplay;
#[unsafe(no_mangle)]
pub extern "C" fn current() -> i32 { abi::BASE + camera::X + gameplay::Y }
""")
        (self.src / "abi.rs").write_text("pub const BASE: i32 = 100;")
        (self.src / "camera.rs").write_text("pub const X: i32 = 1;")
        (self.src / "gameplay.rs").write_text("pub const Y: i32 = 10;")
        for name in (*resident.SOURCES, *resident.CONTRACT):
            path = self.native.parent / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch(exist_ok=True)

    def build(self):
        return resident.build(self.home, self.native)

    def test_exact_editable_sources_only(self):
        base = "native/eo-app/src/play/resident/"
        plan = {base + name: None for name in ("kernel.rs", "camera.rs", "gameplay.rs")}
        self.assertTrue(resident.only(plan))
        self.assertTrue(resident.only(("native/eo-render/src/view_detail/predict.rs",
                                      "native/eo-player/src/momentum/physics.rs", base + "world.rs")))
        for shared in resident.CONTRACT:
            self.assertFalse(resident.only((*plan, shared)))
        self.assertFalse(resident.only({}))
        for name in ("host.rs", "abi.rs", "mod.rs", "loader.rs", "child/camera.rs", "../kernel.rs",
                     "camera.wgsl", "unknown.rs", "camera.rs.bak"):
            self.assertFalse(resident.only({**plan, base + name: None}), name)

    def test_same_inputs_reuse_one_immutable_library_and_old_calls_still_work(self):
        with ThreadPoolExecutor(max_workers=2) as pool:
            a, b = list(pool.map(lambda _: self.build(), range(2)))
        self.assertEqual(a, b)
        self.assertEqual(a.parent, self.home / "hot/resident")
        self.assertEqual(a.stat().st_mode & 0o222, 0)
        self.assertRegex(a.name, r"^[a-f0-9]{64}\.(dylib|so)$")
        old = ctypes.CDLL(str(a))
        self.assertEqual(old.current(), 111)
        old_id = a.stat().st_ino
        (self.src / "camera.rs").write_text("pub const X: i32 = 2;")
        c = self.build()
        self.assertNotEqual(c, a)
        self.assertEqual(ctypes.CDLL(str(c)).current(), 112)
        self.assertEqual(old.current(), 111)
        (self.src / "camera.rs").write_text("pub const X: i32 = 1;")
        self.assertEqual(self.build().stat().st_ino, old_id)
        self.assertFalse((self.native / "target").exists())

    def test_real_renderer_motion_and_world_build_as_one_generation(self):
        # Exercise the same relative paths and compiler as the watcher. A
        # hand-built test library could pass with missing cache dependencies.
        repo = Path(__file__).resolve().parents[3]
        for name in (*resident.SOURCES, *resident.CONTRACT):
            (self.native.parent / name).write_bytes((repo / name).read_bytes())
        generation = self.build()
        image = ctypes.CDLL(str(generation))
        image.eo_resident_v2.restype = ctypes.POINTER(ctypes.c_uint64)
        self.assertEqual(image.eo_resident_v2()[0], 2)
        for name in (*resident.SOURCES, *resident.CONTRACT):
            with self.subTest(file=name):
                source = self.native.parent / name
                original = source.read_bytes()
                source.write_bytes(original + b"\n")
                self.assertNotEqual(resident._inputs(self.native)[1], generation.stem)
                source.write_bytes(original)
        self.assertEqual(self.build(), generation)
        self.assertFalse((self.native / "target").exists())

    def test_abi_compiler_and_flags_are_in_the_key(self):
        initial = self.build()
        (self.src / "abi.rs").write_text("pub const BASE: i32 = 200;")
        second = self.build()
        self.assertNotEqual(initial, second)
        self.assertEqual(ctypes.CDLL(str(second)).current(), 211)
        rustc = resident._rustc
        with patch.object(resident, "_rustc", side_effect=lambda *a: rustc(*a) + b" other compiler"):
            self.assertNotEqual(second, self.build())
        with patch.object(resident, "_FLAGS", (*resident._FLAGS, "-C", "debug-assertions=yes")):
            self.assertNotEqual(second, self.build())

    def test_bad_rust_keeps_previous_generation_and_diagnostics(self):
        good = self.build()
        (self.src / "gameplay.rs").write_text('compile_error!("missing input");')
        with self.assertRaisesRegex(ValueError, "missing input"):
            self.build()
        self.assertEqual(list(good.parent.glob("*" + good.suffix)), [good])
        self.assertEqual(ctypes.CDLL(str(good)).current(), 111)

    def test_reject_links_and_unkeyed_inputs(self):
        outside = self.native / "other.rs"
        outside.write_text("pub const X: i32 = 7;")
        camera = self.src / "camera.rs"
        camera.unlink()
        camera.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.build()
        camera.unlink()
        camera.write_text(f'include!("{outside}");')
        with self.assertRaisesRegex(ValueError, "outside"):
            self.build()
        camera.write_text("pub const X: i32 = 1;")
        artifact = self.build()
        artifact.unlink()
        artifact.symlink_to(outside)
        with self.assertRaises(ValueError):
            self.build()
        self.assertEqual(outside.read_text(), "pub const X: i32 = 7;")

    def test_no_writes_through_redirected_cache(self):
        self.home.mkdir()
        os.symlink(self.native, self.home / "hot")
        with self.assertRaises(ValueError):
            self.build()
        self.assertFalse((self.native / "resident").exists())


class ResidentSwap(unittest.TestCase):
    """A fake host claims requests only in this test's private cache."""

    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="earth resident ")
        self.addCleanup(temp.cleanup)
        self.home = Path(temp.name).resolve()
        self.cache = self.home / "hot/resident"
        self.cache.mkdir(parents=True)
        self.path = self.cache / ("a" * 64 + resident._EXT)
        self.path.write_bytes(b"test generation")
        self.path.with_suffix(".sha256").write_bytes(hashlib.sha256(self.path.read_bytes()).digest())
        self.pending = self.cache / "request.json"
        self.claimed = self.cache / "active.json"
        self.pid = os.getpid()

    def send(self, name, data):
        tmp = self.cache / "tmp"
        tmp.write_text(json.dumps(data))
        tmp.replace(self.cache / name)

    def claim(self):
        self.pending.replace(self.claimed)
        request = json.loads(self.claimed.read_text())
        self.assertEqual(request, dict(id=request["id"], pid=self.pid, generation=self.path.stem))
        self.assertIn(request["id"], range(2**64))
        return request

    def publish(self):
        return resident.publish(self.home, self.pid, self.path)

    def test_only_the_matching_receipt_completes_the_swap(self):
        receipts = []

        def host(_):
            if not receipts:
                request = self.claim()
                self.assertIsNone(resident.active(self.home, self.pid))
                result = dict(request, ok=True, frames=123)
                receipts.extend([dict(result, id=-1), dict(result, pid=-1), dict(result, generation="b" * 64), result])
            answer = receipts.pop(0)
            if not receipts:
                self.send("current.json", answer)
                self.claimed.unlink()
            self.send("applied.json", answer)

        with patch.object(resident.time, "sleep", side_effect=host):
            answer = self.publish()
        self.assertEqual(answer["frames"], 123)
        self.assertFalse(receipts)
        self.assertEqual(resident.active(self.home, self.pid), self.path)
        self.assertIsNone(resident.active(self.home, self.pid + 1))
        with patch.object(resident.os, "kill", side_effect=ProcessLookupError):
            self.assertIsNone(resident.active(self.home, self.pid))

    def test_host_rejection_includes_the_diagnostic(self):
        def host(_):
            self.send("applied.json", dict(self.claim(), ok=False, error="bad ABI version"))
            self.claimed.unlink()

        with patch.object(resident.time, "sleep", side_effect=host):
            with self.assertRaisesRegex(ValueError, "bad ABI version"):
                self.publish()

    def test_second_publisher_cannot_overwrite_an_unread_receipt(self):
        def host(_):
            self.send("applied.json", dict(self.claim(), ok=True, frames=55))
            self.claimed.unlink()
            with self.assertRaisesRegex(ValueError, "Another publisher"):
                resident.publish(self.home, self.pid, self.path, timeout=0)
            self.assertFalse(self.pending.exists())

        with patch.object(resident.time, "sleep", side_effect=host):
            self.assertEqual(self.publish()["frames"], 55)

    def test_timeout_or_host_exit_withdraws_only_our_pending_request(self):
        with self.assertRaisesRegex(ValueError, "withdrawn"):
            resident.publish(self.home, self.pid, self.path, timeout=0)
        self.assertFalse(self.pending.exists())
        with patch.object(resident.os, "kill", side_effect=[None, ProcessLookupError()]):
            with self.assertRaisesRegex(ValueError, "exited"):
                self.publish()
        self.assertFalse(self.pending.exists())
        self.send("current.json", dict(pid=self.pid + 1, generation=self.path.stem))
        with self.assertRaisesRegex(ValueError, "PID changed"):
            self.publish()
        self.assertFalse(self.pending.exists())
        self.send("request.json", dict(id=9))
        with self.assertRaisesRegex(ValueError, "pending"):
            self.publish()
        self.assertEqual(json.loads(self.pending.read_text()), dict(id=9))

    def test_host_can_claim_at_the_instant_of_withdrawal(self):
        unlink = Path.unlink

        def race(path, *args, **kwargs):
            if path == self.pending:
                self.send("applied.json", dict(self.claim(), ok=True, frames=42))
            return unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", race):
            receipt = resident.publish(self.home, self.pid, self.path, timeout=0)
        self.assertEqual(receipt["frames"], 42)
        self.assertTrue(self.claimed.exists())

    def without_receipt(self, previous=False):
        with patch.object(resident, "time") as clock:
            clock.monotonic.return_value = 0

            def host(_):
                if self.pending.exists():
                    request = self.claim()
                    self.send("current.json", dict(request, id=0) if previous else request)
                clock.monotonic.return_value += 15
                self.assertLessEqual(clock.monotonic.return_value, 105)

            clock.sleep.side_effect = host
            try:
                return self.publish()
            finally:
                self.assertEqual(clock.monotonic.return_value, 105)

    def test_a_claimed_request_gets_grace_then_reconciles_with_current(self):
        answer = self.without_receipt()
        self.assertTrue(answer["ok"] and answer["reconciled"])
        self.assertTrue(self.claimed.exists())
        with self.assertRaisesRegex(ValueError, "pending"):
            self.publish()

    def test_a_previous_load_of_the_same_generation_cannot_confirm_a_new_claim(self):
        with self.assertRaisesRegex(ValueError, "outcome is unknown"):
            self.without_receipt(previous=True)
        self.assertTrue(self.claimed.exists())

    def test_no_request_for_a_dead_pid_or_a_redirected_or_damaged_generation(self):
        with self.assertRaises(ValueError):
            resident.publish(self.home, 0, self.path)
        link = self.home / self.path.name
        link.symlink_to(self.path)
        with self.assertRaises(ValueError):
            resident.publish(self.home, self.pid, link)
        self.send("current.json", dict(pid=self.pid, generation="../outside"))
        self.assertIsNone(resident.active(self.home, self.pid))
        self.path.write_bytes(b"tampered")
        self.send("current.json", dict(pid=self.pid, generation=self.path.stem))
        self.assertIsNone(resident.active(self.home, self.pid))
        with self.assertRaisesRegex(ValueError, "Damaged"):
            self.publish()
        self.assertFalse(self.pending.exists())


if __name__ == "__main__":
    unittest.main()
