"""One real play process, separate worktrees and time-coded private MP4s."""
import json
import shutil
import subprocess
import tempfile
import threading
import time
from contextlib import ExitStack
from pathlib import Path

from earth_perf.game import ffmpeg
from verify_earth_reload import ready, update


def wait_clip(client, *, after=0):
    deadline = time.monotonic() + 90
    delay = threading.Event()
    while time.monotonic() < deadline:
        data = client.call("earth_record_status")
        if data["state"] in ("error", "cancelled"):
            raise AssertionError(data)
        if data["state"] == "ready" or (after and data.get("captured_frames", 0) >= after):
            return data
        delay.wait(0.15)
    raise AssertionError(data)


def inspect(path, status, channel):
    # Decode every frame, counting actual changes in a clock-driven test strip.
    # The moving white tick traverses 75% of the image once per world second.
    w, h = status["size"]
    process = subprocess.run([ffmpeg(), "-nostdin", "-hide_banner", "-threads", "2",
                              "-i", str(path), "-filter_threads", "1", "-vf", f"crop={w}:8:0:0",
                              "-fps_mode", "passthrough", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                             check=True, capture_output=True, timeout=30)
    info = process.stderr.decode(errors="replace")
    assert "60 fps" in info and "Video: h264" in info and f"{w}x{h}" in info, info[-1400:]
    stride = w * 8 * 3
    assert len(process.stdout) == stride * status["frames"], (len(process.stdout), status)
    if channel is None:
        return
    ticks = []
    for i in range(0, len(process.stdout), stride):
        line = process.stdout[i:i+3*w]
        assert line[3*10+channel] > 200 and line[3*10+(channel+1)%3] < 60, (line[30:33], channel)
        white = [x for x in range(w) if min(line[x*3:x*3+3]) > 200]
        assert white, "clock marker missing"
        ticks.append(sum(white)/len(white))
    moved = sum(abs(x-y)>1 for x,y in zip(ticks,ticks[1:]))
    print(path.name, "decoded frames", len(ticks), "marker changes", moved,
          "repeated slots", status["repeated_frames"], "wall ms", status["capture_ms"], flush=True)
    if status["mode"] == "step":
        assert status["captured_frames"] == status["frames"] == status["requested_frames"]
        assert status["repeated_frames"] == 0
        period = w * 0.75
        deltas = [(y-x) % period for x,y in zip(ticks, ticks[1:])]
        assert all(abs(delta-period/60) < 2.5 for delta in deltas), deltas[:80]
    assert status["captured_frames"] + status["repeated_frames"] == status["frames"]


def verify(clients, pool, root, other, out):
    a, b, c = clients[:3]
    feature = a.call("earth_features")["recording"]
    assert feature["enabled"] and feature["step_enabled"] and feature["fps"] == 60
    src = (root / "native/eo-render/src/look_post.wgsl").read_text()
    with ExitStack() as stack:
        paths = []
        for base in (root, other):
            (base / "tmp").mkdir(exist_ok=True)
            tmp = stack.enter_context(tempfile.TemporaryDirectory(dir=base / "tmp", prefix="record-"))
            paths.append(Path(tmp) / "look_post.wgsl")

        def marker(i, color):
            patch = f"""if (pos.y < 16.) {{
        let x = dims.x * (0.125 + 0.75 * fract(skyu.eye.w));
        if (abs(pos.x - x) < 6.) {{ return vec4f(1.); }}
        return vec4f({color}, 1.);
    }}
    c = max(c, vec3<f32>(0.0));"""
            update(paths[i], src.replace("c = max(c, vec3<f32>(0.0));", patch).encode())

        marker(0, "1.,0.,0.")
        marker(1, "0.,0.,1.")

        def watch(i):
            p = paths[i % 2].relative_to((root,other)[i % 2])
            clients[i].call("earth_watch", sources={"shaders":[str(p)]})
            return ready(clients[i])

        watched = list(pool.map(watch, range(len(clients))))
        assert len({s["source_sha256"] for s in watched}) == 2
        a.call("earth_record_start", generation=999, expect_error="generation changed")
        red = a.call("earth_record_start", seconds=3, mode="step", generation=1)
        b.call("earth_record_status", expect_error="earth_record_start")
        b.call("earth_record_stop", expect_error="earth_record_start")
        blue = b.call("earth_record_start", seconds=2, mode="step", generation=1)
        assert red["id"] != blue["id"] and blue["ahead"] == 1
        a.call("earth_record_start", expect_error="already has")
        def queue(i):
            job = clients[i].call("earth_record_start", seconds=1, generation=1)
            assert job["state"] == "queued", job
            return job["id"]
        queued = list(pool.map(queue, range(2,len(clients))))
        assert len(set(queued)) == 28
        assert all(r["state"] == "cancelled" for r in pool.map(lambda x:x.call("earth_record_cancel"), clients[2:]))
        print("30 recording requests, cancelled 28 waiting requests", flush=True)
        marker(0, "0.,1.,0.")
        ready(a, 1)
        # Another session takes a screenshot while the old version is pinned.
        b.call("earth_preview_frame", generation=1, save="concurrent.png")
        status = a.call("earth_status")
        a.call("earth_play", request="turn", revision=status["revision"],
               input={"duration_ms":1000, "turn":30,"forward":0.4})
        results = []
        def review(client, name, channel, expected):
            status = wait_clip(client)
            if expected:
                assert status["id"] == expected["id"] and status["generation"] == expected["generation"]
            dest = out / (name+".mp4")
            shutil.copyfile(status["path"], dest)
            status["path"] = str(dest)
            results.append(status)
            (out / "clips.json").write_text(json.dumps(results, indent=2))
            client.call("earth_record_frame", index=status["frames"]//2, save=name+".png")
            client.call("earth_record_frame", index=status["frames"], expect_error="outside")
            inspect(dest,status,channel)
            return status
        review(a,"red",0,red)
        review(b,"blue",2,blue)
        green = a.call("earth_record_start",seconds=3,mode="live",generation=2)
        wait_clip(a, after=4)
        s = b.call("earth_status")
        b.call("earth_play", request="return", revision=s["revision"],
               input={"duration_ms":1000, "turn":-30,"forward":0.4})
        live = review(a,"live",1,green)
        assert live["frames"] == 180
        window = c.call("earth_record_start",source="window",seconds=10)
        wait_clip(c,after=10)
        c.call("earth_record_stop")
        stopped = review(c,"window",None,window)
        assert 10 <= stopped["frames"] < 600
        assert not list(Path(c.call("earth_record_status")["path"]).parent.glob("*.partial"))
        list(pool.map(lambda x:x.call("earth_unwatch"),clients))
    print("RECORD_CHECK_PASSED", flush=True)
