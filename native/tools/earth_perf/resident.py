"""Compile one isolated generation of the shared engine's live algorithms."""

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import stat
import subprocess
import sys
import tempfile
import time


_MODULE = Path("eo-app/src/play/resident")
_VIEW = Path("eo-render/src/view_detail")
_MOTION = Path("eo-player/src/momentum")
_EDITABLE = (*(_MODULE / f for f in ("kernel.rs", "camera.rs", "gameplay.rs", "world.rs")),
             _VIEW / "predict.rs", _MOTION / "physics.rs")
_SHARED = (_MODULE / "abi.rs", _MODULE / "world_abi.rs", _VIEW / "abi.rs", _MOTION / "abi.rs")
SOURCES = tuple(str(Path("native") / name) for name in _EDITABLE)
CONTRACT = tuple(str(Path("native") / name) for name in _SHARED)
_FLAGS = ("--crate-type", "cdylib", "--edition=2024", "-C", "opt-level=3", "-C", "panic=abort",
          "--crate-name", "eo_resident", "--emit", "link,dep-info")
_EXT = ".dylib" if sys.platform == "darwin" else ".so"
_CLAIM_GRACE = 90


def only(plan):
    """ABI, loader and host edits must go through the normal Rust guard."""
    return bool(plan) and all(name in SOURCES for name in plan)


def _read(path):
    with open(path, "rb", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK)) as f:
        info = os.fstat(f.fileno())
        if info.st_nlink == 0:  # An atomic replacement raced this read.
            raise FileNotFoundError(path)
        if (not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_uid != os.getuid()
                or info.st_mode & 0o022):
            raise ValueError(f"Untrusted resident file: {path}")
        return f.read()


def _cache(home, create=False):
    root = home / "hot" / "resident"
    for path in (home, root.parent, root):
        if create:
            path.mkdir(mode=0o700, exist_ok=True)
        info = path.lstat()
        if not stat.S_ISDIR(info.st_mode) or info.st_uid != os.getuid() or info.st_mode & 0o022:
            raise ValueError(f"Untrusted resident cache directory: {path}")
    return root.resolve()


def _lockfile(path):
    return open(path, "a", opener=lambda name, flags: os.open(name, flags | os.O_NOFOLLOW | os.O_NONBLOCK, 0o600))


def _verified(cache, generation):
    if not isinstance(generation, str) or not re.fullmatch("[a-f0-9]{64}", generation):
        raise ValueError("Invalid resident generation")
    library = cache / (generation + _EXT)
    if _read(cache / (generation + ".sha256")) != hashlib.sha256(_read(library)).digest():
        raise ValueError(f"Damaged resident generation: {library}")
    return library


def _rustc(native, *args):
    result = subprocess.run(["rustc", *args], cwd=native, capture_output=True, timeout=90)
    if result.returncode:
        raise ValueError("Resident kernel build failed:\n" + result.stderr.decode(errors="replace")[:4000])
    return result.stdout


def _inputs(native):
    if native.is_symlink():
        raise ValueError("Use the managed native directory without a symlink")
    root = native.resolve(strict=True)
    files = {}
    for name in (*_EDITABLE, *_SHARED):
        path = root / name
        if path.resolve(strict=True) != path:
            raise ValueError(f"Refusing symlink in {path}")
        files[str(name)] = _read(path)
    version = _rustc(native, "-vV").decode()
    settings = {k: os.environ.get(k) for k in ("SDKROOT", "MACOSX_DEPLOYMENT_TARGET", "DEVELOPER_DIR")}
    digest = hashlib.sha256(json.dumps([version, _FLAGS, settings]).encode())
    for name, data in files.items():
        digest.update(name.encode() + b"\0" + hashlib.sha256(data).digest())
    return files, digest.hexdigest()


def build(home, native):
    """Freeze every source and wire record, preserving paths across crates."""
    try:
        native = Path(native)
        files, key = _inputs(native)
        cache = _cache(Path(home), create=True)
        library = cache / (key + _EXT)
        checksum = cache / (key + ".sha256")
        # Serialize publication even when a preview and the shared host ask
        # for the same generation. Never replace a library already in use.
        with _lockfile(cache / ".build.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if os.path.lexists(library):
                return _verified(cache, key)
            with tempfile.TemporaryDirectory(prefix=".build-", dir=cache) as directory:
                work = Path(directory)
                for name, data in files.items():
                    (work / name).parent.mkdir(parents=True, exist_ok=True)
                    (work / name).write_bytes(data)
                _rustc(native, *_FLAGS, "--out-dir", work, work / _MODULE / "kernel.rs")
                # Reject dependencies missing from the key (including env!
                # and include! of files outside the captured source set).
                deps = (work / "eo_resident.d").read_text().splitlines()
                allowed = {work / name for name in files}
                if any((line.endswith(":") and Path(line[:-1].replace("\\ ", " ")).resolve() not in allowed)
                       or line.startswith("# env-dep:") for line in deps):
                    raise ValueError("Resident kernel depends on files or environment outside its snapshot")
                built = work / ("libeo_resident" + _EXT)
                stamp = work / "sha256"
                stamp.write_bytes(hashlib.sha256(_read(built)).digest())
                built.chmod(0o500)
                os.replace(stamp, checksum)
                os.replace(built, library)
                return library
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError(f"Cannot build resident kernel: {exc}") from exc


def _alive(pid):
    if type(pid) is not int or not 0 < pid < 2**31:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _message(path):
    try:
        data = json.loads(_read(path))
        return data if isinstance(data, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def _host(cache, pid):
    if not _alive(pid):
        raise ValueError("Resident host exited or is not running")
    current = _message(cache / "current.json")
    if current and current.get("pid") != pid:
        raise ValueError("Resident host PID changed")
    return current


def active(home, pid):
    """Return the verified image loaded by this host, never a pending request."""
    try:
        cache = _cache(Path(home))
        current = _host(cache, pid)
        if current:
            return _verified(cache, current.get("generation"))
    except (OSError, ValueError):
        pass
    return None


def _withdraw(path, request):
    # Publishers hold .publish.lock. Only the host can win the race between
    # this unlink and its atomic rename to active.json.
    if _message(path) == request:
        try:
            path.unlink()
            return True
        except FileNotFoundError:
            pass
    return False


def _receipt(cache, request, timeout):
    deadline = time.monotonic() + timeout
    claimed = False
    while True:
        current = _host(cache, request["pid"])
        answer = _message(cache / "applied.json")
        if request.items() <= answer.items():
            if answer.get("ok") is not True:
                raise ValueError(answer.get("error") or "Resident host rejected the swap")
            return answer
        if time.monotonic() >= deadline:
            if claimed:
                if request.items() <= current.items():
                    return dict(current, ok=True, reconciled=True)
                raise ValueError("Resident host claimed the swap but its outcome is unknown")
            if _withdraw(cache / "request.json", request):
                raise ValueError("Resident swap timed out before claim and was withdrawn")
            claimed = True
            deadline = time.monotonic() + _CLAIM_GRACE
        time.sleep(0.025)


def publish(home, pid, path, timeout=15):
    """Ask one host to install a built image. Only unclaimed requests can be cancelled."""
    try:
        cache = _cache(Path(home))
        path = Path(path)
        if path != _verified(cache, path.stem):
            raise ValueError("Resident library must be in the host's generation cache")
        # Zero is the host's initial generation ID.
        request = dict(id=secrets.randbelow(2**64 - 1) + 1, pid=pid, generation=path.stem)
        pending = cache / "request.json"
        with _lockfile(cache / ".publish.lock") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if os.path.lexists(pending) or os.path.lexists(cache / "active.json"):
                raise ValueError("Another resident swap is pending")
            _host(cache, pid)
            with tempfile.TemporaryDirectory(prefix=".swap-", dir=cache) as directory:
                tmp = Path(directory) / "request.json"
                tmp.write_text(json.dumps(request))
                os.replace(tmp, pending)
                try:
                    return _receipt(cache, request, timeout)
                finally:
                    _withdraw(pending, request)
    except BlockingIOError as exc:
        raise ValueError("Another publisher is waiting for the resident host") from exc
    except OSError as exc:
        raise ValueError(f"Cannot publish resident kernel: {exc}") from exc
