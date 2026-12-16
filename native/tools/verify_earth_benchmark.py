"""Live GPU trial through 30 independent MCP sessions, no offline queue."""
from pathlib import Path
import json
import statistics
import tempfile
import time

from verify_earth_reload import ready, update


def verify(clients, pool, root, other, out):
    a, b = clients[:2]
    report = {}
    dest = out / "results.json"

    def save(label, value):
        report[label] = value
        dest.write_text(json.dumps(report, indent=2, sort_keys=True))

    def finish(c, r):
        if r["state"] in ("queued", "running"):
            final = c.call("earth_benchmark_status", wait_ms=5000)
            assert final["job"] == r["job"]
            r = final
        assert r["state"] == "ready" and r["current"] and r["estimate"] and not r["budget_gate"], r
        gpu = r["gpu_ms"]
        assert len(gpu["base"]["samples"]) == len(gpu["candidate"]["samples"]) == r["completed_pairs"] == r["pairs"]
        assert min(gpu["candidate"]["min"], gpu["base"]["min"]) > 0
        assert r["viewport"] == [1080, 720], r
        return r

    def run(c, case, **args):
        start = time.monotonic()
        r = finish(c, c.call("earth_benchmark_"+case, **args))
        r["client_ms"] = round(1000 * (time.monotonic()-start), 2)
        return r

    start = a.call("earth_status")
    assert start["offscreen"]
    assert a.call("earth_features")["benchmark"]["gpu_timestamps"]
    pose = a.call("earth_frame", save="play.png")["camera"]
    position = [p+4*f for p, f in zip(pose["eye_m"], pose["forward"])]
    position[1] -= 1.25
    palm = "public/assets/street-props/palm-v2.glb"
    far = "public/assets/street-props/palmFar-v2.glb"
    def model(name):
        return dict(file=name, position=position, scale=0.25)
    def watch(i):
        c = clients[i]
        name = palm if i%2 == 0 else far
        c.call("earth_watch", sources=dict(models=[model(name)]))
        return ready(c)

    views = list(pool.map(watch, range(len(clients))))
    assert len({v["source_sha256"] for v in views}) == 2
    assert [v["models"][0]["triangles"] for v in views] == [6368, 920]*15
    print("Watched two shipped palm meshes in 30 sessions", flush=True)
    t = time.monotonic()
    tickets = list(pool.map(lambda c: c.call("earth_benchmark_asset", wait_ms=0, generation=1), clients))
    ids = {v["job"] for v in tickets}
    assert 2 <= len(ids) < 30, ids
    assert not {v["job"] for v in tickets[::2]} & {v["job"] for v in tickets[1::2]}
    clients[-1].call("earth_benchmark_cancel")
    clients[-1].call("earth_benchmark_status", expect_error="no benchmark")
    results = list(pool.map(finish, clients[:-1], tickets[:-1]))
    wall = round(1000*(time.monotonic()-t), 2)
    save("concurrent", dict(client_ms=wall, jobs=len(ids), requested=30, cancelled=1, results=results))
    assert all(r["source_sha256"] == v["source_sha256"] and r["candidate_visible_pairs"] == r["pairs"]
               for v, r in zip(views, results))
    print("30 calls, one withdrawn, GPU jobs", len(ids), "wall ms", wall, flush=True)
    trials = [run(a, "asset") for _ in range(5)]
    save("palm", trials)
    print("Five 6-pair palm checks. Median MCP ms", statistics.median(t["client_ms"] for t in trials), flush=True)
    stresses = []
    for copies in (1, 10, 100, 1000):
        r = run(a, "stress", copies=copies)
        stresses.append(r)
        save("stress", stresses)
        assert r["asset"]["triangles"] == 6368*copies and r["asset"]["draw_calls"] == copies
        assert r["candidate_visible_pairs"] == r["pairs"] and r["base_visible_pairs"] == 0
    print("1 / 10 / 100 / 1000 palms submitted. Paired GPU ms",
          [round(r["gpu_ms"]["paired_delta"], 4) for r in stresses], flush=True)
    a.call("earth_benchmark_asset", model=2, expect_error="outside watched")
    a.call("earth_benchmark_compare", expect_error="earth_benchmark_pin")
    for c in clients[2:]:
        c.call("earth_unwatch")
    a.call("earth_watch", sources=dict(models=[model(palm), model(far), model(palm)]))
    current = ready(a, after=1)
    a.call("earth_benchmark_asset", generation=1, expect_error="generation changed")
    group = run(a, "selection", models=[0, 2])
    save("selection", group)
    assert group["asset"]["geometry_bytes"] == trials[0]["asset"]["geometry_bytes"]
    assert group["asset"]["bound_rgba8_bytes"] == trials[0]["asset"]["bound_rgba8_bytes"]
    assert group["asset"]["triangles"] == 12736
    compare = run(a, "compare", base=0, model=1, copies=100)
    save("comparison", compare)
    assert compare["base_visible_pairs"] == compare["candidate_visible_pairs"] == compare["pairs"]
    assert compare["asset"]["triangles"] == 92000 and compare["base"]["asset"]["triangles"] == 636800
    a.call("earth_benchmark_stress", copies=1000, model=0, pairs=24, wait_ms=0)
    a.call("earth_benchmark_cancel")
    a.call("earth_benchmark_status", expect_error="no benchmark")
    (root / "tmp").mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root / "tmp", prefix="trial-") as folder:
        path = Path(folder) / "tree.glb"
        update(path, (root/palm).read_bytes())
        a.call("earth_watch", sources=dict(models=[model(str(path.relative_to(root)))]), benchmark="asset")
        original = ready(a, current["generation"])
        save("automatic", finish(a, original["benchmark"]))
        pin = a.call("earth_benchmark_pin", generation=original["generation"])
        update(path, (root/far).read_bytes())
        changed = ready(a, original["generation"])
        changed_trial = finish(a, changed["benchmark"])
        assert changed_trial["asset"]["triangles"] == 920 and changed_trial["source_sha256"] != pin["source_sha256"]
        save("after_save", changed_trial)
        paired = run(a, "compare", copies=100)
        save("pinned", paired)
        assert paired["base"]["source_sha256"] == pin["source_sha256"]
        assert paired["source_sha256"] == changed_trial["source_sha256"]
        print("Private selection, matched comparison, automatic reload and pinned baseline passed", flush=True)
        behind = [p-10*f for p, f in zip(pose["eye_m"], pose["forward"])]
        a.call("earth_watch", sources=dict(models=[dict(model(far),position=behind)]))
        hidden = ready(a, changed["generation"])
        r = run(a, "asset")
        save("behind_camera", r)
        assert r["signal"] == "inconclusive_visibility" and not r["candidate_visible_pairs"], r
        for shader, scope in [("look_post.wgsl", "post"), ("look_sky.wgsl", "raster")]:
            f = Path(folder)/shader
            src = (root/"native/eo-render/src"/shader).read_text()
            if scope == "post":
                src = src.replace("c = max(c, vec3<f32>(0.0));", "c = clamp(c, vec3f(0.), vec3f(0.5));")
            else:
                src = src.replace("return sky_color(in.ndc);", "return vec4f(0., 2., 0., 1.);")
            assert src != (root/"native/eo-render/src"/shader).read_text()
            update(f, src.encode())
            a.call("earth_watch", sources=dict(shaders=[str(f.relative_to(root))]))
            hidden = ready(a, hidden["generation"])
            r = run(a, "shader")
            save(scope, r)
            assert r["scope"] == scope
            print(shader, scope, "live comparison ms", r["client_ms"], flush=True)
        a.call("earth_unwatch")
        b.call("earth_unwatch")
    end = b.call("earth_status")
    assert end["presented_frame"] > start["presented_frame"] and end["revision"] == start["revision"]
    save("shared_game", dict(first=start["presented_frame"], last=end["presented_frame"], revision=end["revision"]))
    print("Game kept presenting. No scene edits.", flush=True)
