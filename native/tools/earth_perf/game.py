"""Local play transport. One short request per Unix connection."""
from __future__ import annotations

import base64
import json
import os
import shlex
import socket
from pathlib import Path


# Leave the user's saved configuration unchanged. Keep this list identical
# across both worktrees when a compact comparison is explicitly requested.
COMPACT = ["--no-tunnels", "--no-structures", "--no-car-rt", "--no-car-finish", "--no-car-signals",
           "--no-rt-reflect", "--no-realtime-gi", "--no-soft-shadows", "--no-interior-volumes",
           "--no-people-capsules", "--no-night-photometry", "--no-cinematic-shaders"]


def request(home, actor, name, args):
    op = name.removeprefix("earth_")
    command = dict(args)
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
                if op != "frame" or not 0 < n < 4 * 1024 * 1024:
                    raise ValueError("Unexpected frame payload")
                png = f.read(n)
                if len(png) != n or not png.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("Invalid preview")
                result["image"] = dict(type="image", mimeType="image/png", data=base64.b64encode(png).decode())
            return result


def play(home, args, read_only, compact):
    native = Path.cwd()
    if (native / "native/eo-app").is_dir():
        native /= "native"
    binary = native / "target/release/eo-app"
    if not binary.is_file():
        raise ValueError("Run cargo build --release from native/ first")
    env = dict(os.environ, EO_LIVE="read" if read_only else "edit", EO_LIVE_DIR=str(home),
               EO_PERF_LOG=str(home / "play.log"), EO_PERF_TAGS="CONFIG,WINDOW,CPU,GPU,HITCH",
               EO_PERF_INTERVAL_MS="1000")
    wrapper = shlex.split(env.get("EO_RUN_WRAPPER", ""))
    os.chdir(native)
    if compact:
        env["EO_COMPACT_AGENT_PIPELINES"] = "1"
        args = COMPACT + args
    command = wrapper + [str(binary), "--play"] + args
    os.execvpe(command[0], command, env)
