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
                if job := busy(home):
                    raise ValueError(f"The game is running the A/B job {job}. Ask again in a few seconds.") from None
                raise ValueError("Game timed out. Check the game window and memory pressure before retrying.") from None
            if not header.endswith(b"\n"):
                raise ValueError("Game busy, closed or response too large")
            reply = json.loads(header)
            if "error" in reply:
                job = busy(home)
                raise ValueError(f"The game is running the A/B job {job}. Ask again in a few seconds." if job else reply["error"])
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


def play(home, args, read_only, compact, allow_record_step=False, offscreen=False,
         live_restart=None, rebuild_on_change=False):
    native = Path.cwd()
    if (native / "native/eo-app").is_dir():
        native /= "native"
    if live_restart is not None:
        root = Path(live_restart).resolve()
        native = root / "native" if (root / "native/eo-app").is_dir() else root
    binary = native / "target/release/eo-app"
    if not binary.is_file():
        raise ValueError("Run cargo build --release from native/ first")
    env = dict(os.environ, EO_LIVE="read" if read_only else "edit", EO_LIVE_DIR=str(home),
               EO_LIVE_OFFSCREEN="1" if offscreen else "0",
               EO_FFMPEG=ffmpeg(), EO_LIVE_RECORD_STEP="1" if allow_record_step else "0",
               EO_PERF_LOG=str(home / "play.log"), EO_PERF_TAGS="CONFIG,WINDOW,CPU,GPU,HITCH,SHADER",
               EO_PERF_INTERVAL_MS="1000")
    wrapper = shlex.split(env.get("EO_RUN_WRAPPER", ""))
    os.chdir(native)
    if compact:
        env["EO_COMPACT_AGENT_PIPELINES"] = "1"
        args = COMPACT + args
    command = wrapper + [str(binary), "--play"] + args
    if live_restart is None:
        os.execvpe(command[0], command, env)
    if wrapper and os.environ.get("EO_LIVE_SLOT_HELD") != "1":
        # Take the run slot once for the supervisor, so a restart never queues again.
        import sys
        script = Path(__file__).resolve().parents[1] / "earth_perf_mcp.py"
        os.execvpe(wrapper[0], wrapper + [sys.executable, "-I", str(script), *sys.argv[1:]],
                   dict(os.environ, EO_LIVE_SLOT_HELD="1"))
    return Supervisor(Path(home), binary, [str(binary), "--play"] + args, env, rebuild_on_change).run()


def launch_id(home):
    """The current live launch, written by a --live-restart host. None otherwise."""
    try:
        return json.loads((Path(home) / "launch.json").read_text())
    except (OSError, ValueError):
        return None


def busy(home):
    """The A/B job the live game draws now (between two frames, so it presents none), or None."""
    try:
        status = json.loads((Path(home) / "ab" / "status.json").read_text())
        os.kill(status["pid"], 0)
        return status.get("job") if status.get("state") == "running" else None
    except (OSError, ValueError, KeyError):
        return None


def request_restart(home, actor):
    current = launch_id(home)
    if not current or not current.get("supervised"):
        raise ValueError("Start the shared game with --live-restart WORKTREE to restart it over MCP.")
    path = Path(home) / "restart.request"
    path.write_text(json.dumps(dict(actor=actor, at=time.time())))
    return dict(state="queued", launch=current["launch"], binary=current["binary"],
                note="The game saves its state, exits, starts the newest binary and restores. Poll earth_status; a new launch id means done.")


class Supervisor:
    """Opt-in (--live-restart): keep one shared game alive across Rust rebuilds.

    Restart = snapshot (status values, player feet/yaw, camera) -> stop -> start the
    newest binary with EO_LIVE_RESUME -> re-apply changed editor fields -> one frame.
    Timings go to restart.log as JSON lines."""

    def __init__(self, home, binary, command, env, rebuild_on_change):
        self.home, self.binary, self.command, self.env = home, binary, command, env
        self.rebuild_on_change = rebuild_on_change
        self.actor = os.urandom(16).hex()
        self.snapshot = home / "restart-snapshot.json"
        self.proc = None

    def stamp(self):
        try:
            st = self.binary.stat()
            return (st.st_mtime_ns, st.st_size)
        except OSError:
            return None

    def start(self, resume):
        env = dict(self.env)
        if resume:
            env["EO_LIVE_RESUME"] = str(self.snapshot)
        self.built = self.stamp()
        from . import hot
        try:
            hot.start(self.home, self.binary.parents[2])
        except (OSError, ValueError) as exc:
            print(f"Earth live restart: changed Rust code will need a restart: {exc}", flush=True)
        self.proc = subprocess.Popen(self.command, env=env)
        self.launch = f"{time.time_ns():x}"
        tmp = self.home / "launch.json.tmp"
        tmp.write_text(json.dumps(dict(launch=self.launch, pid=self.proc.pid, binary=str(self.binary),
                                       binary_mtime_ns=self.built and self.built[0], supervised=True,
                                       started=time.time())))
        os.replace(tmp, self.home / "launch.json")

    def ask(self, name, args, wait_s):
        deadline = time.monotonic() + wait_s
        while True:
            try:
                return request(self.home, self.actor, name, args)
            except (ValueError, OSError):
                if time.monotonic() > deadline or self.proc.poll() is not None:
                    raise
                time.sleep(0.25)

    def save(self):
        # (an A/B job holds the game for up to five minutes: it ends first, the queue waits for the new launch)
        status = self.ask("earth_status", {}, 330)
        snap = {k: status.get(k) for k in ("values", "player", "camera", "placement_m", "revision")}
        snap["values"] = {k: v for k, v in (snap["values"] or {}).items() if k != "panel"}
        snap["saved"] = time.time()
        tmp = self.snapshot.with_suffix(".tmp")
        tmp.write_text(json.dumps(snap))
        os.replace(tmp, self.snapshot)
        return snap

    def stop(self):
        self.proc.terminate()
        try:
            self.proc.wait(20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()

    def restore(self, snap):
        status = self.ask("earth_status", {}, 600)
        changes = {k: v for k, v in snap["values"].items() if status["values"].get(k, v) != v}
        keys = sorted(changes)
        revision = status["revision"]
        for i in range(0, len(keys), 64):
            part = {k: changes[k] for k in keys[i:i + 64]}
            reply = self.ask("earth_apply", dict(revision=revision, request=f"restart-{self.launch}-{i}", changes=part), 10)
            revision = reply["revision"]
        self.ask("earth_frame", {}, 30)
        return self.ask("earth_status", {}, 10), len(changes)

    def restart(self, reason):
        # No A/B job starts until the new game has its state back (the queue waits).
        hold = self.home / "ab" / "hold"
        if hold.parent.is_dir():
            hold.touch()
        try:
            self.swap(reason)
        finally:
            hold.unlink(missing_ok=True)

    def swap(self, reason):
        t0 = time.monotonic()
        snap = self.save()
        t1 = time.monotonic()
        self.stop()
        t2 = time.monotonic()
        self.start(resume=True)
        after, changed = self.restore(snap)
        t3 = time.monotonic()
        feet = (after.get("player") or {}).get("feet") or [0, 0, 0]
        want = (snap.get("player") or {}).get("feet") or feet
        entry = dict(reason=reason, launch=self.launch, save_s=round(t1 - t0, 3), exit_s=round(t2 - t1, 3),
                     load_and_restore_s=round(t3 - t2, 3), exit_to_restored_frame_s=round(t3 - t1, 3),
                     fields_restored=changed, feet_error_m=round(sum((a - b) ** 2 for a, b in zip(feet, want)) ** 0.5, 3))
        with open(self.home / "restart.log", "a") as log:
            log.write(json.dumps(entry) + "\n")
        print("Earth live restart " + json.dumps(entry), flush=True)

    def run(self):
        request_file = self.home / "restart.request"
        request_file.unlink(missing_ok=True)
        self.start(resume=os.environ.get("EO_LIVE_RESUME_AT_START") == "1" and self.snapshot.is_file())
        seen, since = self.built, None
        try:
            while True:
                time.sleep(0.5)
                if self.proc.poll() is not None:
                    return self.proc.returncode
                reason = None
                if request_file.exists():
                    request_file.unlink(missing_ok=True)
                    reason = "request"
                elif self.rebuild_on_change:
                    now = self.stamp()
                    if now and now != self.built:
                        # Wait for the linker: the same stamp twice, a second apart.
                        if now != seen:
                            seen, since = now, time.monotonic()
                        elif time.monotonic() - since >= 1.0:
                            reason = "binary"
                if reason:
                    try:
                        self.restart(reason)
                    except (ValueError, OSError) as exc:
                        print(f"Earth live restart failed: {exc}", flush=True)
                        if self.proc.poll() is not None:
                            self.start(resume=False)
                    seen = self.built
        finally:
            (self.home / "launch.json").unlink(missing_ok=True)
            if self.proc and self.proc.poll() is None:
                self.stop()
