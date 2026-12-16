"""Local play transport. One short request per Unix connection."""
from __future__ import annotations

import base64
import json
import os
import shlex
import shutil
import socket
import subprocess
import threading
import time
from pathlib import Path


# Leave the user's saved configuration unchanged. Keep this list identical
# across both worktrees when a compact comparison is explicitly requested.
COMPACT = ["--no-tunnels", "--no-structures", "--no-car-rt", "--no-car-finish", "--no-car-signals",
           "--no-rt-reflect", "--no-realtime-gi", "--no-soft-shadows", "--no-interior-volumes",
           "--no-people-capsules", "--no-night-photometry", "--no-cinematic-shaders"]

PREVIEWS = {"watch", "reload", "preview_status", "preview_frame", "show_preview", "hide_preview", "unwatch"}
RECORD = {"record_start", "record_status", "record_stop", "record_cancel"}


def ffmpeg():
    if os.environ.get("EO_FFMPEG"):
        return os.environ["EO_FFMPEG"]
    for bindir in (Path.home() / ".local/bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
        binary = bindir / "ffmpeg"
        if binary.is_file() and os.access(binary, os.X_OK):
            return str(binary)
    return shutil.which("ffmpeg") or "ffmpeg"


def recorded_frame(home, actor, index):
    status = request(home, actor, "earth_record_status", {})
    if status["state"] != "ready":
        raise ValueError("Wait for earth_record_status to return ready.")
    if not 0 <= index < status["frames"]:
        raise ValueError("Frame index outside this recording.")
    path = Path(status["path"])
    root = Path(home).resolve() / "recordings"
    if (path.resolve().parent != root or path.suffix != ".mp4" or path.is_symlink()
            or not path.is_file() or path.stem != status["id"]):
        raise ValueError("Recording file missing or invalid.")
    try:
        result = subprocess.run([ffmpeg(), "-nostdin", "-v", "error", "-threads", "2", "-ss",
                                 f"{index / 60:.9f}", "-protocol_whitelist", "file,pipe", "-i", str(path),
                                 "-frames:v", "1", "-vf", "scale=w='min(960,iw)':h='min(960,ih)':force_original_aspect_ratio=decrease",
                                 "-threads", "1", "-f", "image2pipe", "-c:v", "png", "pipe:1"],
                                stdin=subprocess.DEVNULL, capture_output=True, timeout=12, check=True)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ValueError("Could not decode the MP4 frame. Check local FFmpeg.") from exc
    if not result.stdout.startswith(b"\x89PNG\r\n\x1a\n") or len(result.stdout) > 4 * 1024 * 1024:
        raise ValueError("No image for this frame.")
    status.update(index=index, time_seconds=index/60, image=dict(type="image", mimeType="image/png",
                  data=base64.b64encode(result.stdout).decode()))
    return status


def worktree():
    here = Path.cwd()
    for root in (here, *here.parents):
        if (root / ".git").exists() and (root / "native/eo-render").is_dir():
            return str(root.resolve())
    raise ValueError("Specify the absolute Earth Online worktree root for this MCP session.")


def benchmark(home, actor, name, args):
    options = dict(args)
    delay = options.pop("wait_ms", 0 if name.endswith("_status") else 700)
    deadline = time.monotonic() + delay / 1000
    result = request(home, actor, name, options)
    event = threading.Event()
    while result["state"] in ("queued", "running") and time.monotonic() < deadline:
        event.wait(min(0.09, max(0, deadline - time.monotonic())))
        latest = request(home, actor, "earth_benchmark_status", {})
        if latest.get("job") != result.get("job") or latest["generation"] != result["generation"]:
            raise ValueError("Preview benchmark changed. Read earth_benchmark_status for the latest generation.")
        result = latest
    return result


def request(home, actor, name, args):
    op = name.removeprefix("earth_")
    command = dict(args)
    preview_image = op == "preview_frame"
    if op.startswith("benchmark_"):
        command = dict(action=op.removeprefix("benchmark_"), actor=actor, options=command)
        op = "benchmark"
    if op in RECORD:
        command.update(action=op.removeprefix("record_"), actor=actor)
        op = "record"
    if op in PREVIEWS:
        if op == "watch" and "worktree" not in command:
            command["worktree"] = worktree()
        command.update(action=op, actor=actor)
        op = "reload"
    if op == "play":
        command["changes"] = command.pop("input")
    if op == "activate":
        command["changes"] = {"object": command.pop("object")}
    if op in {"apply", "preview", "undo", "redo", "play", "activate"}:
        command.update(action=op, actor=actor)
        op = "edit"
    if op in {"status", "assets"}:
        command["actor"] = actor
    line = json.dumps(dict(command, op=op), allow_nan=False, separators=(",", ":")).encode() + b"\n"
    if len(line) > 65536:
        raise ValueError("Game request exceeds 64 KiB")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.settimeout(10)
        try:
            sock.connect(str(home / "game.sock"))
        except (FileNotFoundError, ConnectionRefusedError):
            raise ValueError("No live game. Start tools/earth_perf_mcp.py --play from native/ on this machine.") from None
        sock.sendall(line)
        with sock.makefile("rb") as f:
            try:
                header = f.readline(4 * 1024 * 1024)
            except socket.timeout:
                raise ValueError("Game timed out. Check the game window and memory pressure before retrying.") from None
            if not header.endswith(b"\n"):
                raise ValueError("Game busy, closed or response too large")
            reply = json.loads(header)
            if "error" in reply:
                raise ValueError(reply["error"])
            result = reply["result"]
            n = reply["png_bytes"]
            if n:
                if (op != "frame" and not preview_image) or not 0 < n < 4 * 1024 * 1024:
                    raise ValueError("Unexpected frame payload")
                png = f.read(n)
                if len(png) != n or not png.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Invalid preview")
                result["image"] = dict(type="image", mimeType="image/png", data=base64.b64encode(png).decode())
            return result


def play(home, args, read_only, compact, allow_record_step=False, offscreen=False):
    native = Path.cwd()
    if (native / "native/eo-app").is_dir():
        native /= "native"
    binary = native / "target/release/eo-app"
    if not binary.is_file():
        raise ValueError("Run cargo build --release from native/ first")
    env = dict(os.environ, EO_LIVE="read" if read_only else "edit", EO_LIVE_DIR=str(home),
               EO_LIVE_OFFSCREEN="1" if offscreen else "0",
               EO_FFMPEG=ffmpeg(), EO_LIVE_RECORD_STEP="1" if allow_record_step else "0",
               EO_PERF_LOG=str(home / "play.log"), EO_PERF_TAGS="CONFIG,WINDOW,CPU,GPU,HITCH",
               EO_PERF_INTERVAL_MS="1000")
    wrapper = shlex.split(env.get("EO_RUN_WRAPPER", ""))
    os.chdir(native)
    if compact:
        env["EO_COMPACT_AGENT_PIPELINES"] = "1"
        args = COMPACT + args
    command = wrapper + [str(binary), "--play"] + args
    os.execvpe(command[0], command, env)
