#!/usr/bin/env python3
"""Exercise 30 independent stdio adapters against one real, temporary play session."""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path

NATIVE = Path(__file__).resolve().parents[1]
OUT = NATIVE / "bench-out/earth-live-check"


class Client:
    def __init__(self, command, cwd=NATIVE):
        self.proc = subprocess.Popen(command, cwd=cwd, text=True, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.seq = 0

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        self.proc.stdout.close()

    def rpc(self, method, **params):
        self.seq += 1
        msg = dict(jsonrpc="2.0", method=method, params=params)
        if not method.startswith("notifications/"):
            msg["id"] = self.seq
        print(json.dumps(msg), file=self.proc.stdin, flush=True)
        if "id" in msg:
            reply = json.loads(self.proc.stdout.readline())
            assert reply["id"] == self.seq, reply
            return reply["result"]

    def start(self):
        self.rpc("initialize", protocolVersion="2025-06-18", capabilities={}, clientInfo=dict(name="test", version="1"))
        self.rpc("notifications/initialized")
        names = [t["name"] for t in self.rpc("tools/list")["tools"]]
        assert "earth_apply" in names and "performance_live" in names

    def call(self, tool, expect_error=None, save=None, **args):
        reply = self.rpc("tools/call", name=tool, arguments=args)
        content = reply["content"]
        if expect_error:
            assert reply["isError"] and expect_error in content[0]["text"], content[0]
            return
        assert not reply["isError"], content[0]
        if save:
            assert content[1]["mimeType"] == "image/png"
            (OUT / save).write_bytes(base64.b64decode(content[1]["data"], validate=True))
        return json.loads(content[0]["text"])


def check(clients, pool, command):
    a, b = clients[:2]
    def status(c):
        start = time.monotonic()
        s = c.call("earth_status")
        return s, (time.monotonic() - start) * 1000
    results = list(pool.map(status, clients))
    assert len({r["actor"] for r, _ in results}) == 30
    assert len({r["revision"] for r, _ in results}) == 1
    s = results[0][0]
    print("30 live clients, p95 status ms", round(sorted(t for _, t in results)[28], 2), "frame", s["presented_frame"],
          "viewport", s["viewport"], "assets", s["assets"], flush=True)
    assert s["editable"]
    assert subprocess.run(command + ["--drain"], cwd=NATIVE).returncode == 2
    features = a.call("earth_features")
    assert "flags" in features and features["boolean"]
    print("Panels", len(features["panels"]), "memory", a.call("earth_memory"), flush=True)
    flags_off = a.call("earth_apply", revision=s["revision"], request="flags-cloud-off",
                       changes={"flags": {"action": "off", "prefix": "cloud"}})
    assert flags_off["applied"]["clouds"] is False and flags_off["applied"]["cloud_shadows"] is False, flags_off
    flags_on = a.call("earth_apply", revision=flags_off["revision"], request="flags-cloud-on",
                      changes={"flags": {"action": "on", "prefix": "cloud"}})
    assert flags_on["applied"]["clouds"] is True and flags_on["applied"]["cloud_shadows"] is True, flags_on
    flag_param = a.call("earth_apply", revision=flags_on["revision"], request="flags-param-off",
                        changes={"--no-fog": True})
    assert flag_param["applied"]["fog"] is False, flag_param
    flag_restore = a.call("earth_apply", revision=flag_param["revision"], request="flags-toggle",
                          changes={"flags": "toggle"})
    assert flag_restore["applied"]["fog"] is True, flag_restore
    s = a.call("earth_status")
    a.call("earth_frame", revision=s["revision"], save="play.png")
    args = dict(revision=s["revision"], changes={"hour": 18.5, "weather": "clear"})
    a.call("earth_preview", **args, request="preview")
    x = a.call("earth_apply", **args, request="lighting")
    assert a.call("earth_apply", **args, request="lighting")["replayed"]
    b.call("earth_apply", **args, request="conflict", expect_error="conflict")
    y = b.call("earth_apply", revision=s["revision"], changes={"panel": "Create"}, request="drawer")
    b.call("earth_frame", revision=y["revision"], save="create.png")
    z = b.call("earth_status")
    assert z["values"]["hour"] == 18.5 and z["values"]["panel"] == "Create", z["values"]
    u = a.call("earth_undo", revision=z["revision"], request="undo", id=x["change"])
    a.call("earth_redo", revision=u["revision"], request="redo", id=x["change"])
    assets = a.call("earth_assets", prefix="vehicle/")
    print("Available vehicles", assets["total"], "examples", assets["assets"][:4], flush=True)
    assert assets["total"]
    state = a.call("earth_status")
    pos = state["placement_m"]
    a.call("earth_save", revision=state["revision"], name="evening")
    lamp = dict(position=[pos[0], pos[1] + 2, pos[2]], candela=400, kelvin=3100, range=12)
    lit = b.call("earth_apply", revision=state["revision"], changes={"light.test": lamp}, request="new-light")
    assert a.call("earth_status")["values"]["light.test"] == lamp
    restored = a.call("earth_restore", revision=lit["revision"], name="evening", request="restore")
    state = b.call("earth_status")
    assert "light.test" not in state["values"] and state["revision"] == restored["revision"]
    assert state["values"]["panel"] == "Create"
    print("Shared light added and removed by checkpoint restore", flush=True)
    vehicle = dict(asset="vehicle/sedan", position=pos, yaw=45, color="cc3420")
    assert vehicle["asset"] in assets["assets"], assets
    def place(i):
        instance = dict(vehicle, position=[pos[0] + 7 * (i % 6), pos[1], pos[2] + 8 * (i // 6)])
        return clients[i].call("earth_apply", changes={"object.test-%02d" % i: instance},
                               revision=state["revision"], request="place")
    edits = list(pool.map(place, range(len(clients))))
    assert len(set(e["change"] for e in edits)) == 30
    scene = b.call("earth_status")
    assert sum(k.startswith("object.") for k in scene["values"]) == 30
    print("30 simultaneous disjoint placements, revision", scene["revision"], "position", pos, flush=True)
    def contend(i):
        try:
            return clients[i].call("earth_apply", changes={"fov": 55 + i}, revision=scene["revision"], request="contend")
        except AssertionError as exc:
            if "conflict on fov" not in str(exc):
                raise
            return None
    winners = [r for r in pool.map(contend, range(30)) if r is not None]
    assert len(winners) == 1, winners
    scene = b.call("earth_status")
    assert scene["values"]["fov"] == winners[0]["applied"]["fov"]
    print("Contested edit: one commit and 29 explicit conflicts", flush=True)
    scene = b.call("earth_apply", revision=scene["revision"], request="lens", changes={"fov": None})
    for panel in ["Objects", "Performance", None]:
        scene = b.call("earth_apply", revision=scene["revision"], changes={"panel": panel}, request="select-" + str(panel))
        a.call("earth_frame", revision=scene["revision"], save=(panel or "placed") + ".png")
    a.call("earth_logs", limit=5)
    assert len(a.call("earth_events")["events"]) >= 35
    active = a.call("earth_activate", revision=scene["revision"], request="drive", object="object.test-00")
    player = a.call("earth_status")["player"]
    assert player["activated"] == 1 and player["vehicles"] == state["player"]["vehicles"] + 1
    move = dict(revision=active["revision"], input={"turn": 30, "forward": 1, "duration_ms": 1000})
    a.call("earth_play", request="move", **move)
    b.call("earth_play", request="other", expect_error="another session", **move)
    a.call("earth_frame", revision=active["revision"], save="physics.png")
    moved = b.call("earth_status")["player"]
    assert moved["yaw"] != player["yaw"] and moved["feet"] != player["feet"], (player, moved)
    print("Player movement", player["feet"], "to", moved["feet"], "vehicle count", moved["vehicles"], flush=True)
    live = list(pool.map(lambda c: c.call("performance_live"), clients))
    assert all(r["state"] == "live" for r in live), live[0]
    cpu, gpu = live[0]["cpu"], live[0]["gpu"]
    assert "p95" in cpu["wall_ms"] and gpu and gpu.get("top_serial_ms"), (cpu, gpu)
    end = b.call("earth_status")
    assert end["presented_frame"] > s["presented_frame"] and end["performance"]["gpu"]["passes_ms"]
    print("Shared sample", cpu["id"], "FPS", cpu["fps"], "wall ms", cpu["wall_ms"],
          "GPU ms", gpu["total_ms"], "latest frame", end["presented_frame"], flush=True)


def main():
    global OUT
    other = None
    recording = len(sys.argv) == 3 and sys.argv[1] == "--record"
    benchmark = len(sys.argv) == 3 and sys.argv[1] == "--benchmark"
    if len(sys.argv) == 3 and sys.argv[1] in ("--reload", "--record", "--benchmark"):
        other = Path(sys.argv[2]).resolve()
        assert other != NATIVE.parent and (other / "native/eo-render").is_dir()
        OUT = NATIVE / "bench-out/earth-reload-check"
        sys.path.insert(0, str(NATIVE / "tools"))
        if benchmark:
            OUT = NATIVE / "bench-out/earth-benchmark-check"
            from verify_earth_benchmark import verify
        elif recording:
            OUT = NATIVE / "bench-out/earth-record-check"
            from verify_earth_record import verify
        else:
            from verify_earth_reload import verify
    elif len(sys.argv) != 1:
        raise SystemExit("usage: verify_earth_live.py [--reload | --record | --benchmark SECOND_WORKTREE]")
    OUT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="eo-live-", dir="/tmp") as home, ExitStack() as stack:
        command = [sys.executable, "-I", str(NATIVE / "tools/earth_perf_mcp.py"), "--home", home]
        clients = []
        for i in range(30):
            c = Client(command, other if other and i % 2 else NATIVE)
            stack.callback(c.close)
            clients.append(c)
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=len(clients)))
        list(pool.map(lambda c: c.start(), clients))
        args = ["--compact", "--play", "--width", "1080", "--height", "720", "--quality", "low", "--no-settings-apply",
                "--no-audio", "--no-external", "--no-kit", "--no-models", "--devlogs"]
        if benchmark:
            args.insert(0, "--offscreen")
            # Trial meshes come from each watch. Avoid cooking an unrelated
            # crowd and background prop library on a shared test machine.
            args.extend(["--no-vsync", "--no-agents", "--no-props",
                         "--no-cc0-4k", "--no-clump-sward", "--no-lawn-blades"])
        if recording:
            args.insert(0, "--allow-record-step")
            args.append("--no-vsync")
        proc = stack.enter_context(subprocess.Popen(command + args, cwd=NATIVE, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, env=dict(os.environ, EO_LIVE_TEST_SECONDS="180" if other else "35"),
                                   text=True, errors="replace"))
        ready = threading.Event()
        done = threading.Event()
        failures = []
        def stream(log):
            started = False
            for line in proc.stdout:
                log.write(line)
                if any(issue in line for issue in ("uncaptured error:", "XPC_ERROR_CONNECTION_INTERRUPTED", "agents: renderer failed:")):
                    if not failures:
                        print("GPU rejected a command. See play.log.", flush=True)
                    failures.append(line[:150])
                if "Earth live READY" in line:
                    started = True
                    print("First game frame presented", flush=True)
                if started and "[PERF:GPU]" in line:
                    # One slow first frame during startup cannot sustain
                    # concurrent preview requests. Wait for a multi-frame interval.
                    interval = re.search(r"\[PERF:GPU\] n=(\d+)", line)
                    if not benchmark or (interval and int(interval[1]) >= 4):
                        ready.set()
            done.set()
            ready.set()
        with (OUT / "play.log").open("w", buffering=1) as log:
            reader = threading.Thread(target=stream, args=(log,))
            reader.start()
            ready.wait()
            try:
                assert not done.is_set(), f"Live check did not start. See {OUT}/play.log"
                if not (recording or benchmark):
                    check(clients, pool, command)
                if other:
                    verify(clients, pool, NATIVE.parent, other, OUT)
            except Exception:
                import traceback
                traceback.print_exc()
                raise
            finally:
                reader.join()
        assert proc.wait() == 0, f"Live check did not finish. See {OUT}/play.log"
        assert not failures, failures[:1]
    print("LIVE_CHECK_PASSED")


if __name__ == "__main__":
    main()
