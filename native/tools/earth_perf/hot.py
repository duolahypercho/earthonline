"""Changed Rust code in the running shared engine, without a restart (eo-hot; its lib.rs says how).

`<home>/hot`: `running` (the program file the engine was started from), `base` (the build its code
is at now), `room.json` (the memory it keeps for new code), `swap.json` (code that waits to go in)
and `applied.json` (the engine's answer)."""
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

FEATURE = "engine"


def tool(native):
    return Path(native) / "target/hot-tool/release/eo-hot"


def build(native, side=False):
    """Build the engine: its own build, or (`side`) one whose code only an A/B side runs."""
    native = Path(native)
    env = dict(os.environ, RUSTFLAGS="-C llvm-args=-aarch64-enable-global-merge=false", CARGO_INCREMENTAL="1")
    if native.parts[-3:] == ("sync", "engine", "native"):
        env["EO_RESIDENT_HOST"] = "1"
    if side:
        # (a folder of its own, so that a restart never starts a side's build; the first is a clone: no time, no space)
        target = native / "target/side"
        if not (target / "release").is_dir() and (native / "target/release").is_dir():
            target.mkdir(parents=True, exist_ok=True)
            subprocess.run(["cp", "-c", "-R", "-p", str(native / "target/release"), str(target / "release.tmp")], check=True)
            os.replace(target / "release.tmp", target / "release")
        env["CARGO_TARGET_DIR"] = str(target)
    return subprocess.run(["cargo", "build", "--release", "-p", "eo-app", "--features", FEATURE], cwd=native, env=env, capture_output=True, text=True)


def program(native, side=False):
    return Path(native) / ("target/side/release/eo-app" if side else "target/release/eo-app")


def ask(native, *args):
    done = subprocess.run([str(tool(native)), *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        raise ValueError(done.stderr.strip().removeprefix("eo-hot: ") or "eo-hot failed")
    return json.loads(done.stdout) if done.stdout.strip() else {}


def start(home, native):
    """Before the engine starts: keep what its program was built from."""
    folder = Path(home) / "hot"
    folder.mkdir(exist_ok=True)
    (folder / "room.json").unlink(missing_ok=True)
    if tool(native).is_file():
        ask(native, "start", "--dir", folder, "--program", program(native), "--native", native)


def ready(home):
    """Whether the engine that runs takes swaps."""
    try:
        room = json.loads((Path(home) / "hot/room.json").read_text())
        os.kill(room["pid"], 0)
        return (Path(home) / "hot/base/objects.json").is_file()
    except (OSError, ValueError, KeyError):
        return False


def clear_answer(folder):
    # The engine can answer as soon as swap.json is published, even before the linker exits.
    for old in ("applied.json", "called.json"):
        (folder / old).unlink(missing_ok=True)


def link(home, native, side=None):
    """What a build changes, laid out for the running engine: {state: ready | nothing changed | needs a restart}."""
    if not side:
        clear_answer(Path(home) / "hot")
    more = ["--side", side] if side else []
    return ask(native, "link", "--dir", Path(home) / "hot", "--program", program(native, bool(side)), "--native", native, *more)


def for_swap(path, swap_id):
    """Read only the message belonging to this swap, including after the engine consumes swap.json."""
    try:
        message = json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return message if message.get("id") == swap_id else None


def apply(home, native, wait_s=400, refresh=False, swap_id=None):
    """Have the engine take the swap that waits. `refresh`: only its pipelines again, from the shader files as they are now."""
    folder = Path(home) / "hot"
    if refresh:
        clear_answer(folder)
        swap_id = int(time.time() * 1000)
        room = json.loads((folder / "room.json").read_text())
        (folder / "swap.bin").write_bytes(b"")
        tmp = folder / "swap.tmp"
        tmp.write_text(json.dumps(dict(id=swap_id, pid=room["pid"], bytes="swap.bin", what="shader files")))
        os.replace(tmp, folder / "swap.json")
    elif swap_id is None:
        raise ValueError("a code swap needs the ID returned by the linker")
    deadline = time.monotonic() + wait_s
    while (answer := for_swap(folder / "applied.json", swap_id)) is None:
        if time.monotonic() >= deadline:
            if for_swap(folder / "swap.json", swap_id) is not None:
                (folder / "swap.json").unlink(missing_ok=True)
            raise ValueError("the engine did not take the new code in time")
        if not ready(home):
            raise ValueError("the engine ended while it took the new code (tools/one_engine.sh log)")
        time.sleep(0.05)
    if (answer["ok"] or answer.get("loaded")) and not refresh:
        # the code is in: the next change is compared with this build
        for name in ("room", "names"):
            os.replace(folder / f"{name}.next.json", folder / f"{name}.json")
        ask(native, "snapshot", "--program", program(native), "--native", native, "--to", folder / "base")
        # (the engine says a moment later which of the new functions it has called)
        deadline = time.monotonic() + 6
        while answer["ok"] and time.monotonic() < deadline and ready(home):
            called = for_swap(folder / "called.json", swap_id)
            if called is not None and "not_called" in called:
                answer["not_called"] = called["not_called"]
                break
            time.sleep(0.1)
    return answer


def prune(home, keep_s=2 * 86400):
    """Sides' code no job will ask for again."""
    for folder in (Path(home) / "ab/code").glob("*"):
        if time.time() - folder.stat().st_mtime > keep_s:
            shutil.rmtree(folder, ignore_errors=True)
