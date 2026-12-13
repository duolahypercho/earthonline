#!/usr/bin/env python3
"""Capture a critic round: every card one pose per eo-app process, in the play look.

  capture_round.py capture --round ID --side before|after|sentinel|NAME [--cards FILE] [--only a,b]
                   [--binary PATH [--checkout NATIVE_DIR]] [--width 1920 --height 1080] [--play-look auto|native|explicit]
                   [--switch=--no-cine-camera ...] [--allow-dirty] [--wait-lock S]
  capture_round.py bench --round ID --side NAME [--segments a,b] [--switch=...]   # per-pass timings, under the lock
  capture_round.py place-eyes --cards SRC.json --write DST.json [--binary PATH]    # eye 1.6 m over the drawn ground
  capture_round.py noise --round ID [--repeats 3] [--no-warmup] [--measure-only] [capture's options]
  capture_round.py show --round ID

Each card runs alone: `eo-app --shots <round>/cards/<card>.shots.json
--shots-only <card> --play-look --out <round>/captures/<side>`, so no
temporal state carries from one pose into the next. The GPU lock is held for
the whole side and every eo-app outside this run's process tree marks the
capture invalid. round.json records the binary's commit and digest, the
checkout's state, the full command line, every PNG's and manifest's SHA-256
and the switch set's digest.

A capture whose manifest lacks `play_look: true` is refused. Until the binary
has `--play-look` (detected from the binary), `--play-look explicit` draws
with the play defaults spelled out (PLAY_LOOK_EXPLICIT, from play.rs at
8ab8707d) and records the round as provisional.

`noise` measures the noise floor (Docs/VEGETATION-PLAN.md section 8.3): one
warm-up side, discarded, then `--repeats` sides of the same binary and
switches (noise-a, noise-b, ...), each card captured as `capture` captures
it; metrics.py noise-round then compares every pair of those sides and keeps
the largest value of each statistic per card as its floor
(`<round>/metrics/noise.json`). `metrics.py round --noise` sets a
before/after against it.
"""

import argparse
import hashlib
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import common  # noqa: E402
import gpu_lock  # noqa: E402

DEFAULT_CARDS = os.path.join(common.TOOLS, "cards", "veg-cards.shots.json")
DEFAULT_BINARY = os.path.join(common.REPO, "native", "target", "release", "eo-app")
PROCESS_TIMEOUT_S = 2400  # one eo-app run, from the moment it starts
QUEUE_LIMIT_S = 8 * 3600  # waiting for the shared runner's turn (run-eo.sh is first come, first served)

# The `--play` defaults as main.rs's `--shots` accepts them (eo-app play.rs
# `parse_full`, 8ab8707d): the High tier with the grade-separated roads and
# tunnels, then every promoted feature. The three `--reef-*` defaults have no
# main.rs switch (they follow `--rocky-reef` there). Re-check when play.rs
# changes; superseded by `--play-look` once the binary has it.
PLAY_LOOK_EXPLICIT = [
    "--quality", "high", "--structures", "--tunnels",
    "--ocean-life", "--ocean-reef", "--coastal-habitat", "--rocky-reef", "--dive-detail", "--reef-materials", "--dive-daylight",
    "--water-optics", "--cove-detail", "--cove-canopy", "--cove-sediment", "--cove-daylight", "--cove-pile-contact",
    "--black-point-intertidal", "--black-point-rockweed", "--underwater-habitats", "--dive-exposure",
    "--beaver-house", "--house-finishes", "--house-patina", "--house-furniture", "--house-photo",
    "--yard-detail", "--tree-keep", "--tree-sizes", "--tree-species",
    "--road-wear", "--pavement-age", "--street-tapers", "--bikeways", "--survey-parking", "--midblock-crossings",
    "--dome-env", "--ao-albedo", "--occluder-light", "--sun-bounce", "--screen-gi", "--soft-shadows",
    "--wet-surfaces", "--screen-reflect", "--wet-relief", "--lamp-streaks",
    "--car-materials", "--car-contact", "--car-reflections", "--car-finish", "--car-panels", "--car-density",
    "--crowd", "--people-groups", "--people-crosswalks", "--people-windows", "--people-stagger", "--people-evening",
    "--people-space", "--people-shading", "--people-bounce", "--people-capsules", "--people-lamps", "--people-motion", "--people-idles",
    "--night-photometry", "--lamp-bounce", "--urban-sky", "--office-floors", "--room-depth", "--lamp-units", "--luminaires",
    "--rear-lamps", "--signal-spill", "--lit-rooms", "--wire-light",
    "--foliage-light", "--temporal-lod-fade", "--turf", "--palm-detail", "--hill-cover", "--ground-cover", "--bare-ground",
    "--palm-variety", "--crown-light", "--far-palms", "--prop-far-shadow", "--hill-relief", "--leaf-shade", "--wet-foliage", "--lawn-albedo",
    "--cine-camera", "--camera-tone", "--white-balance", "--lens-halation", "--camera-sharpen", "--lens-flare", "--camera-resolve", "--camera-print",
]

# Manifest notes that make a capture unusable for the panel.
BAD_NOTES = ("did not settle", "inside building", "under the drawn ground", "did not converge", "blocked view")
# `--play-look` shots never settle on the shop lights by day ("shop lights pending true"): wait at most this long.
PLAY_LOOK_SETTLE_S = 150


def settled_but_shop_lights(unsettled):
    """Whether eo-app's `unsettled` line (models.rs `unsettled`) shows everything resident except the shop lights."""
    import re
    if not isinstance(unsettled, str) or "shop lights pending true" not in unsettled:
        return False
    flags = re.findall(r"(kit maps ready|models done|kit settled|street settled|structures settled|far settled|cc0 settled) (true|false)", unsettled)
    pending = re.search(r"uploads pending (\d+)", unsettled)
    trees = re.search(r"far trees state (\d+)", unsettled)
    return bool(flags) and all(v == "true" for _, v in flags) and pending and pending.group(1) == "0" and trees and trees.group(1) == "0"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def accepts(binary, flag):
    """Whether eo-app's parser takes `flag`: it parses every switch before it loads anything, so an unknown one fails at once."""
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        try:
            r = subprocess.run([binary, flag, "--shots", os.path.join(d, "none.json"), "--out", d], capture_output=True, text=True, timeout=120)
        except (OSError, subprocess.TimeoutExpired):
            return False
    return f"unknown argument {flag}" not in (r.stdout + r.stderr)


def play_mode(binary, want, probe=accepts):
    native = probe(binary, "--play-look")
    if want == "auto":
        return "native" if native else "explicit"
    if want == "native" and not native:
        raise common.Refused(f"{binary} has no --play-look; use --play-look explicit until it lands")
    return want


def play_flags(mode, settle=True):
    if mode == "native":
        return ["--play-look"] + (["--settle-timeout", str(PLAY_LOOK_SETTLE_S)] if settle else [])
    return list(PLAY_LOOK_EXPLICIT)


# The sessions' shared runner (one eo-app at a time across them, a free-memory floor, the GPU
# slots, peak memory logged), looked for in the critic folder when EO_GPU_GATE names none.
SHARED_RUNNER = os.path.join("tools", "run-eo.sh")

# Switches added to every --play-look run while a known defect stands (recorded per side).
# --no-boat-motion: the boats' sea sampling leaks ~0.33 GB/s while a shot settles (eo-player
# harbour Sea::try_sample); drop it once that fix lands.
PLAY_LOOK_WORKAROUNDS = ["--no-boat-motion"]


def gate_command():
    """`EO_GPU_GATE` (a command that runs its arguments holding the shared slot), else the critic folder's tools/run-eo.sh when present."""
    gate = os.environ.get("EO_GPU_GATE")
    if gate:
        return shlex.split(gate)
    try:
        runner = os.path.join(common.critic_dir(create=False), SHARED_RUNNER)
    except common.Refused:
        return []
    return [runner] if os.path.isfile(runner) and os.access(runner, os.X_OK) else []


def gated(cmd):
    """The eo-app command behind the shared runner (gate_command), so no two eo-app processes load the city at once."""
    return gate_command() + cmd


def workarounds(binary, mode, probe=None):
    """PLAY_LOOK_WORKAROUNDS the binary accepts, for a --play-look run."""
    probe = probe or accepts
    return [f for f in PLAY_LOOK_WORKAROUNDS if mode == "native" and probe(binary, f)]


def native_dir(binary):
    # <repo>/native/target/release/eo-app -> <repo>/native
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(binary))))


def checkout_dir(binary, checkout=None):
    """The native/ folder eo-app runs in, so it reads that checkout's public/ data: `checkout`, else the one the binary sits in.

    A binary also reads native/ tables from the folder it was built in while that folder
    exists (eo-data `native_dir`), so a prebuilt binary is run in its own build checkout.
    """
    nd = os.path.abspath(os.path.expanduser(checkout)) if checkout else native_dir(binary)
    if not os.path.isdir(os.path.join(nd, "eo-data")) or not os.path.isfile(os.path.join(os.path.dirname(nd), "public", "data", "sf", "sf-city.json.gz")):
        raise common.Refused(f"{nd} is not a checkout's native/ folder (eo-data/ beside ../public/data/sf/sf-city.json.gz); pass --checkout")
    return nd


def run_gated(cmd, cwd, out, watch, run_limit_s=PROCESS_TIMEOUT_S, queue_limit_s=QUEUE_LIMIT_S, poll_s=2.0):
    """Run `gated(cmd)`; the run's time limit starts when its eo-app does (`watch.own_started`), so waiting in the
    shared runner's queue is not counted against it. Returns (exit code, or "timeout" / "queue timeout", seconds queued, seconds run).

    The runner, its GPU gate and eo-app share one new process group, stopped together (SIGTERM, then SIGKILL) at a limit.
    """
    import signal
    t0 = time.time()
    p = subprocess.Popen(cmd, cwd=cwd, stdout=out, stderr=subprocess.STDOUT, start_new_session=True)
    code = None
    while code is None:
        try:
            code = p.wait(timeout=poll_s)
        except subprocess.TimeoutExpired:
            now, started = time.time(), watch.own_started
            if (started and now - started > run_limit_s) or (not started and now - t0 > queue_limit_s):
                for sig, grace in ((signal.SIGTERM, 15), (signal.SIGKILL, 15)):
                    try:
                        os.killpg(p.pid, sig)
                    except (ProcessLookupError, PermissionError):
                        break
                    try:
                        p.wait(timeout=grace)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                code = "timeout" if started else "queue timeout"
    end = time.time()
    began = watch.own_started or end
    return code, round(min(began, end) - t0, 1), round(max(0.0, end - began), 1)


def checkout_moved(was, now):
    """Why the checkout no longer matches the side's record (None: it does)."""
    if now.get("commit") != was.get("commit") or now.get("changed_tracked_files") != was.get("changed_tracked_files"):
        return f"the checkout changed during the side: {str(was.get('commit'))[:8]} with {was.get('changed_tracked_files')} changed files, now {str(now.get('commit'))[:8]} with {now.get('changed_tracked_files')}"
    return None


def switch_digest(flags):
    """SHA-256 of the switch set (order kept: a later switch can override an earlier one)."""
    return hashlib.sha256("\0".join(flags).encode()).hexdigest()


def check_manifest(m, mode, flags):
    """Problems that refuse this capture (empty: usable)."""
    problems = []
    sw = m.get("switches") or {}
    if mode == "native":
        if sw.get("play_look") is not True:
            problems.append("manifest lacks play_look: true")
    else:
        cl = m.get("command_line") or []
        missing = [f for f in PLAY_LOOK_EXPLICIT if f not in cl]
        if missing:
            problems.append(f"explicit play look: missing on the command line {missing[:5]}")
    shop_only = settled_but_shop_lights((m.get("settle") or {}).get("unsettled"))
    for n in m.get("notes") or []:
        if shop_only and n.startswith("streaming did not settle"):
            continue  # the shop lights never settle by day: the frame itself is resident
        if any(b in n for b in BAD_NOTES):
            problems.append(f"note: {n}")
    if (m.get("taa") or {}).get("converged") is not True:
        problems.append("temporal resolve did not converge")
    if (m.get("settle") or {}).get("settled") is not True and not shop_only:
        problems.append("streaming did not settle")
    return problems


def card_list(path):
    cards = common.load_json(path)
    if not isinstance(cards, list) or not all(isinstance(c, dict) and c.get("name") for c in cards):
        raise common.Refused(f"{path}: a JSON array of shots with names")
    names = [c["name"] for c in cards]
    if len(set(names)) != len(names):
        raise common.Refused(f"{path}: card names repeat")
    return cards


def load_round(rd):
    p = os.path.join(rd, "round.json")
    return common.load_json(p) if os.path.exists(p) else None


def cmd_capture(a):
    binary = os.path.abspath(a.binary)
    if not os.path.exists(binary):
        raise common.Refused(f"no binary at {binary}")
    rd = common.round_dir(a.round)
    cards = card_list(a.cards)
    only = [s for s in (a.only or "").split(",") if s]
    if only:
        cards = [c for c in cards if c["name"] in only]
        if len(cards) != len(only):
            raise common.Refused(f"--only names cards that are not in {a.cards}: {sorted(set(only) - {c['name'] for c in cards})}")
    mode = play_mode(binary, a.play_look)
    nd = checkout_dir(binary, a.checkout)
    co = common.checkout_state(nd)
    if co["changed_tracked_files"] and not a.allow_dirty:
        raise common.Refused(f"the checkout at {nd} has {co['changed_tracked_files']} changed tracked files: capture from a clean worktree at the recorded commit (or --allow-dirty, recorded)")
    wk = workarounds(binary, mode)
    flags = play_flags(mode) + wk + ["--width", str(a.width), "--height", str(a.height)] + list(a.switch or [])
    man = load_round(rd) or {"id": a.round, "made": common.now_iso(), "cards": {}, "sides": {}, "captures": {}}
    man["cards_file"] = os.path.basename(a.cards)
    man["cards_sha256"] = common.sha256_file(a.cards)
    side = {
        "binary": binary, "binary_sha256": common.sha256_file(binary), "checkout": co, "checkout_dir": nd, "play_look": mode,
        "provisional": mode != "native", "switches": list(a.switch or []), "flags": flags, "switch_digest": switch_digest(flags),
        "size": [a.width, a.height], "started": common.now_iso(), "gpu_gate": gate_command(), "workarounds": wk,
        "environment": {k: v for k, v in sorted(os.environ.items()) if k.startswith("EO_")},
    }
    if mode != "native":
        side["provisional_reason"] = "the binary has no --play-look: the play defaults spelled out (capture_round.PLAY_LOOK_EXPLICIT)"
    os.makedirs(os.path.join(rd, "cards"), exist_ok=True)
    out_dir = os.path.join(rd, "captures", a.side)
    os.makedirs(out_dir, exist_ok=True)
    lock = gpu_lock.GpuLock(f"critic capture {a.round}/{a.side}", " ".join([binary] + flags))
    lock.acquire(a.wait_lock, log=log)
    try:
        for c in cards:
            name = c["name"]
            man["cards"][name] = c
            one = os.path.join(rd, "cards", name + ".shots.json")
            common.save_json(one, [c])
            cmd = [binary, "--shots", one, "--shots-only", name, "--out", out_dir] + flags
            attempts = []
            for attempt in range(a.retries + 1):
                log(f"{a.side}/{name}: {' '.join(shlex.quote(x) for x in cmd[:6])} ... ({len(flags)} flags)")
                waited = gpu_lock.wait_quiet(a.quiet, a.wait_lock, log=log)
                watch = gpu_lock.OverlapWatch().start()
                t0 = time.time()
                with open(os.path.join(out_dir, name + ".log"), "w") as lf:
                    code, queued, ran = run_gated(gated(cmd), nd, lf, watch, queue_limit_s=a.queue_limit)
                watch.stop()
                secs = time.time() - t0
                moved = checkout_moved(co, common.checkout_state(nd))
                png, mj = os.path.join(out_dir, name + ".png"), os.path.join(out_dir, name + ".json")
                entry = {"side": a.side, "exit_code": code, "waited_for_quiet_s": round(waited, 1), "seconds": round(secs, 1), "queued_s": queued, "run_s": ran, "command": cmd, "overlap": watch.report(),
                         "log": os.path.relpath(os.path.join(out_dir, name + ".log"), rd)}
                problems = [moved] if moved else []
                if code != 0 or not os.path.exists(png) or not os.path.exists(mj):
                    problems.append(f"eo-app exit {code}; png {os.path.exists(png)}, manifest {os.path.exists(mj)}")
                else:
                    m = common.load_json(mj)
                    problems += check_manifest(m, mode, flags)
                    entry.update({
                        "png": os.path.relpath(png, rd), "sha256": common.sha256_file(png),
                        "manifest": os.path.relpath(mj, rd), "manifest_sha256": common.sha256_file(mj),
                        "build_commit": (m.get("build") or {}).get("commit"),
                        "look_digest": (m.get("switches") or {}).get("look_digest"),
                        "resolved": m.get("resolved"), "time_of_day": m.get("time_of_day"), "weather": m.get("weather"),
                        "notes": m.get("notes"),
                    })
                    if entry["build_commit"] and co["commit"] and not co["commit"].startswith(entry["build_commit"][:7]) and not entry["build_commit"].startswith(co["commit"][:7]):
                        problems.append(f"binary built from {entry['build_commit']}, checkout at {co['commit']}")
                if not entry["overlap"]["valid"]:
                    who = [o["pid"] for o in entry["overlap"]["overlapping_eo_app"]]
                    if a.accept_overlap:
                        # a converged still does not depend on GPU time: kept, flagged, never used for timing
                        entry["overlap_accepted"] = f"another eo-app overlapped {who}: kept as a still (settled and converged), not valid for timing"
                    else:
                        problems.append(f"another eo-app overlapped: {who}")
                entry["problems"] = problems
                entry["valid"] = not problems
                attempts.append({"exit_code": code, "seconds": entry["seconds"], "problems": problems})
                only_overlap = problems and all(p.startswith("another eo-app overlapped") for p in problems)
                if only_overlap and attempt < a.retries:
                    log(f"{a.side}/{name}: another eo-app overlapped; capturing again ({attempt + 2} of {a.retries + 1})")
                    continue
                break
            entry["attempts"] = attempts
            man["captures"].setdefault(name, {})[a.side] = entry
            log(f"{a.side}/{name}: {'ok' if not problems else 'REFUSED: ' + '; '.join(problems)} ({secs:.0f} s)")
            side["ended"] = common.now_iso()
            man["sides"][a.side] = side
            common.save_json(os.path.join(rd, "round.json"), man)
    finally:
        lock.release()
    bad = [n for n, s in man["captures"].items() if a.side in s and not s[a.side]["valid"]]
    if bad:
        log(f"refused captures on side {a.side}: {bad}")
        return 1
    return 0


def cmd_bench(a):
    binary = os.path.abspath(a.binary)
    rd = common.round_dir(a.round)
    mode = play_mode(binary, a.play_look)
    nd = checkout_dir(binary, a.checkout)
    out_dir = os.path.join(rd, "bench", a.side)
    os.makedirs(out_dir, exist_ok=True)
    flags = ["--bench", "--check-max", "--out", out_dir, "--label", a.side] + play_flags(mode, settle=False) + workarounds(binary, mode) + (["--segments", a.segments] if a.segments else []) + list(a.switch or [])
    lock = gpu_lock.GpuLock(f"critic bench {a.round}/{a.side}", " ".join([binary] + flags))
    lock.acquire(a.wait_lock, log=log)
    try:
        gpu_lock.wait_quiet(a.quiet, a.wait_lock, log=log)
        watch = gpu_lock.OverlapWatch().start()
        with open(os.path.join(out_dir, "bench.log"), "w") as lf:
            code, queued, ran = run_gated(gated([binary] + flags), nd, lf, watch, queue_limit_s=a.queue_limit)
        watch.stop()
    finally:
        lock.release()
    man = load_round(rd) or {"id": a.round, "cards": {}, "sides": {}, "captures": {}}
    man.setdefault("bench", {})[a.side] = {"flags": flags, "exit_code": code, "queued_s": queued, "run_s": ran, "overlap": watch.report(), "play_look": mode,
                                           "files": sorted(f for f in os.listdir(out_dir) if f.endswith(".json"))}
    common.save_json(os.path.join(rd, "round.json"), man)
    log(f"bench {a.side}: exit {code}, valid {watch.report()['valid']}")
    return 0


def cmd_place_eyes(a):
    """Probe each card's `_place` (lat, lon, heading, pitch, fov, height_m) and write game poses 1.6 m over the drawn ground."""
    binary = os.path.abspath(a.binary)
    src = card_list(a.cards)
    probe_dir = os.path.join(common.critic_dir(), "probes", time.strftime("%Y%m%d-%H%M%S"))
    os.makedirs(probe_dir, exist_ok=True)
    shots = []
    for c in src:
        p = c.get("_place")
        if not p:
            continue
        # a geo pose 5 cm from its target, 200 m up: the eye's x and z are the place's; the probe reads the drawn ground under it
        shots.append({"name": c["name"], "geo": {"lat": p["lat"], "lon": p["lon"], "alt": 200.0, "range": 0.05, "heading": p.get("heading", 0.0), "tilt": 90.0, "fov": p.get("fov", 50.0)}})
    pf = os.path.join(probe_dir, "probe.shots.json")
    common.save_json(pf, shots)
    cmd = [binary, "--shots", pf, "--out", probe_dir, "--width", "160", "--height", "90", "--settle-timeout", "60"]
    lock = gpu_lock.GpuLock("critic place-eyes probe", " ".join(cmd))
    lock.acquire(a.wait_lock, log=log)
    try:
        gpu_lock.wait_quiet(a.quiet, a.wait_lock, log=log)  # --quiet 0: the probe reads ground heights, not pixels or timings
        watch = gpu_lock.OverlapWatch().start()
        with open(os.path.join(probe_dir, "probe.log"), "w") as lf:
            code, _, _ = run_gated(gated(cmd), checkout_dir(binary, a.checkout), lf, watch, queue_limit_s=a.queue_limit)
        watch.stop()
    finally:
        lock.release()
    if code != 0:
        raise common.Refused(f"the probe failed (exit {code}); see {probe_dir}/probe.log")
    out = []
    for c in src:
        p = c.get("_place")
        if not p:
            out.append(c)
            continue
        m = common.load_json(os.path.join(probe_dir, c["name"] + ".json"))
        r = m["resolved"]
        g = r["eye_geodetic"]["drawn_ground_y"]
        if g is None:
            raise common.Refused(f"{c['name']}: the probe found no drawn ground under the eye")
        h = p.get("height_m", 1.6)
        eye = [round(r["eye"][0], 2), round(g + h, 2), round(r["eye"][2], 2)]
        card = {k: v for k, v in c.items() if k not in ("eye", "yaw", "pitch", "look_at", "geo", "geo_eye", "fov")}
        card.update({"eye": eye, "yaw": p.get("heading", 0.0), "pitch": p.get("pitch", 0.0), "fov": p.get("fov", 50.0)})
        card["_place"] = {**p, "probe": {"drawn_ground_y": round(g, 3), "eye_height_m": h, "probe_commit": (m.get("build") or {}).get("commit"),
                                         "eye_lat": r["eye_geodetic"]["lat"], "eye_lon": r["eye_geodetic"]["lon"]}}
        out.append(card)
    common.save_json(a.write, out)
    log(f"wrote {a.write} ({sum(1 for c in src if c.get('_place'))} eyes placed; probe in {probe_dir})")
    return 0


NOISE_PREFIX = "noise"


def noise_sides(prefix, repeats, warmup=True):
    """(the warm-up side or None, the measured sides): noise-warmup, then noise-a, noise-b, ..."""
    if not 2 <= repeats <= 26:
        raise common.Refused(f"--repeats {repeats}: 2 to 26 captures (one pair at least)")
    return (f"{prefix}-warmup" if warmup else None), [f"{prefix}-{chr(ord('a') + i)}" for i in range(repeats)]


def cmd_noise(a):
    """The noise floor of a binary and switch set: a warm-up side (discarded), `--repeats` sides, then every pair compared."""
    warm, sides = noise_sides(a.prefix, a.repeats, not a.no_warmup)
    code = 0
    if not a.measure_only:
        for side in ([warm] if warm else []) + sides:
            b = argparse.Namespace(**vars(a))
            b.side = side
            code = cmd_capture(b) or code
    import metrics  # Pillow: only when measuring
    rd = common.round_dir(a.round, create=False)
    out = metrics.noise_round(rd, sides, a.max_edge)
    man = load_round(rd)
    man["noise"] = {"sides": sides, "warmup_side": warm,
                    "warmup": "captured and discarded: the first runs fill the file and shader caches (the V0 map's noise-floor step)" if warm else "none (--no-warmup)",
                    "file": os.path.join("metrics", "noise.json"), "made": out["made"]}
    common.save_json(os.path.join(rd, "round.json"), man)
    no_floor = [c for c, cs in out["cards"].items() if not cs.get("floor")]
    for c, cs in out["cards"].items():
        fl = (cs.get("floor") or {}).get("frame") or {}
        log(f"noise {c}: {len(cs['pairs'])} pairs, floor (frame) MAD {fl.get('mad.u8')} codes, EV p95 {fl.get('ev.p95_abs')}" + (f"; skipped {cs['skipped']}" if cs["skipped"] else ""))
    if no_floor:
        log(f"no floor (fewer than two valid captures): {no_floor}")
    return 1 if (code or no_floor) else 0


def cmd_show(a):
    man = load_round(common.round_dir(a.round, create=False))
    if not man:
        common.die("no round.json")
    for name, sides in man["captures"].items():
        for side, e in sides.items():
            print(f"{name:28s} {side:10s} {'ok ' if e['valid'] else 'BAD'} {e.get('seconds')} s {e.get('sha256', '')[:12]} {'; '.join(e['problems'])}")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("capture", "bench", "place-eyes", "noise", "show"):
        p = sub.add_parser(name)
        if name != "place-eyes":
            p.add_argument("--round", required=True)
        if name in ("capture", "bench"):
            p.add_argument("--side", required=True)
        if name in ("capture", "bench", "noise"):
            p.add_argument("--play-look", choices=["auto", "native", "explicit"], default="auto")
            p.add_argument("--switch", action="append", help="one more eo-app switch for this side (repeat; --switch=--no-x)")
        if name != "show":
            p.add_argument("--binary", default=DEFAULT_BINARY)
            p.add_argument("--checkout", help="the native/ folder eo-app runs in (default: the one the binary sits in); a prebuilt binary runs in the checkout it was built in")
            p.add_argument("--wait-lock", type=float, default=3600.0)
            p.add_argument("--quiet", type=float, default=60.0, help="seconds with no other eo-app before each run (0: no wait)")
            p.add_argument("--queue-limit", type=float, default=QUEUE_LIMIT_S, help="seconds a run may wait for the shared runner's turn (its own limit, %d s, starts with eo-app)" % PROCESS_TIMEOUT_S)
        if name in ("capture", "noise"):
            p.add_argument("--cards", default=DEFAULT_CARDS)
            p.add_argument("--only")
            p.add_argument("--width", type=int, default=1920)
            p.add_argument("--height", type=int, default=1080)
            p.add_argument("--allow-dirty", action="store_true")
            p.add_argument("--retries", type=int, default=2, help="captures again when the only problem was another eo-app overlapping")
            p.add_argument("--accept-overlap", action="store_true", help="keep a still another eo-app overlapped (recorded as overlap_accepted; never for timing)")
        if name == "noise":
            p.add_argument("--repeats", type=int, default=3, help="captures of each card after the warm-up (3: three pairs)")
            p.add_argument("--no-warmup", action="store_true", help="no warm-up side")
            p.add_argument("--measure-only", action="store_true", help="measure the sides already captured")
            p.add_argument("--prefix", default=NOISE_PREFIX, help="side names: PREFIX-warmup, PREFIX-a, PREFIX-b, ...")
            p.add_argument("--max-edge", type=int, default=960, help="the working size the regions are found at (metrics.py)")
        if name == "bench":
            p.add_argument("--segments")
        if name == "place-eyes":
            p.add_argument("--cards", required=True)
            p.add_argument("--write", required=True)
    a = ap.parse_args(argv)
    fn = {"capture": cmd_capture, "bench": cmd_bench, "place-eyes": cmd_place_eyes, "noise": cmd_noise, "show": cmd_show}[a.cmd]
    try:
        return fn(a)
    except (common.Refused, gpu_lock.Busy) as e:
        common.die(str(e))


if __name__ == "__main__":
    sys.exit(main())
