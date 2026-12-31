#!/usr/bin/env python3
"""Stage 2 Photorealistic Cycles Orchestrator (1920x1080, 30fps, 60s, 1 render at a time).

Renders ONLY the 6 places that passed Stage 1 (+ 1 identical-look Stage 2 broken canary),
strictly reusing Stage 1 untouched `street.glb` + `camera_path.json`, enforcing Section (d)
Shared GPU Pre-Flight before every Metal render (`engine10/quiet`, `eo-guard.py --status` ==
`state ok`, zero other active Blender GPU / `eo-app` processes), enforcing 4K <= 2m / 2K
elsewhere, and packaging the two-track cryptographically blinded Stage 2 critic inbox.

Supports V2 `draw_log.json`, main `builder/keys/drawn_places_<exam>.json`, and direct slot
directory discovery inside `builder/exports/<stage1_exam>/`.

Usage:
  python3 run_stage2_exam.py --stage1-exam stage1_exam_4 --exam stage2_exam_1 [--stills-only]
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
LOOK_ROOT = HERE.parent
ROOT = LOOK_ROOT.parent
BLENDER_BIN = os.environ.get("BLENDER_BIN", "/Applications/Blender.app/Contents/MacOS/Blender")
ENGINE10_QUIET = pathlib.Path(os.environ.get("EO_STREET_QUIET", str(os.path.join(os.path.dirname(os.environ["EO_REPO_ROOT"]), "engine10", "quiet"))))
EO_GUARD = pathlib.Path(os.environ.get("EO_STREET_GUARD", str(os.path.join(os.path.dirname(os.environ["EO_REPO_ROOT"]), "eo-critic", "tools", "eo-guard.py"))))


def find_active_gpu_processes() -> list[dict]:
    """Section (d) pre-flight: detect any OTHER live Blender GPU render or live `eo-app` binary."""
    ignore = {os.getpid(), os.getppid()}
    active: list[dict] = []
    out = subprocess.check_output(["ps", "-ewwo", "pid,pcpu,rss,args"], text=True, timeout=10)
    for line in out.splitlines()[1:]:
        parts = line.strip().split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        if pid in ignore:
            continue
        pcpu, rss, cmd = parts[1], parts[2], parts[3]
        low = cmd.lower()
        if "blender-mcp" in low or "grep " in low:
            continue
        is_blender_bin = ("/contents/macos/blender" in low) or bool(
            re.match(r"^(?:nice\s+-n\s+\d+\s+)?(?:\S*/)?blender(?:\s|$)", low)
        )
        if is_blender_bin:
            is_cpu_only = ("--device cpu" in low) or ("--cycles-device cpu" in low) or ("--mode assemble" in low)
            if not is_cpu_only:
                active.append({"pid": pid, "pcpu": pcpu, "rss_kb": rss, "kind": "blender_gpu", "args": cmd[:200]})
            continue
        if "build_treads.py" in low or "bake_treads.py" in low:
            active.append({"pid": pid, "pcpu": pcpu, "rss_kb": rss, "kind": "build_treads", "args": cmd[:200]})
            continue
        if re.search(r"(?:^|/)eo-app(?:\s|$)", cmd) and "-p eo-app" not in low and "cargo" not in low:
            active.append({"pid": pid, "pcpu": pcpu, "rss_kb": rss, "kind": "eo-app", "args": cmd[:200]})
    return active


def wait_for_shared_gpu_clear(poll_s: float = 25.0, max_wait_s: float = 0.0) -> dict:
    """Wait politely until `engine10/quiet` is absent, `eo-guard` is `state ok` + `eo-app: 0 running`,
    and zero other GPU renders run. `max_wait_s == 0` waits indefinitely until clear. Never kills another process."""
    t0 = time.time()
    logged = False
    while True:
        quiet_active = ENGINE10_QUIET.exists()
        guard_txt = ""
        guard_ok = True
        if EO_GUARD.is_file():
            try:
                guard_txt = subprocess.check_output(["python3", str(EO_GUARD), "--status"], text=True, timeout=10).strip()
                low_g = guard_txt.lower()
                if ("state ok" not in low_g) or ("eo-app: 0 running" not in low_g):
                    guard_ok = False
            except Exception as e:
                guard_txt = f"eo-guard error: {e}"
                guard_ok = False
        try:
            procs = find_active_gpu_processes()
        except (OSError, subprocess.TimeoutExpired):
            # An inconclusive device check is busy. Keep the same deadline
            # and retry on the normal shared preflight cadence.
            procs = [{"kind": "device status unavailable"}]
        if not quiet_active and guard_ok and not procs:
            return {"gpu_safe": True, "waited_s": round(time.time() - t0, 1), "guard_status": guard_txt}
        if max_wait_s > 0 and (time.time() - t0) >= max_wait_s:
            raise RuntimeError(
                f"Shared GPU still busy after {max_wait_s}s: quiet={quiet_active}, guard_ok={guard_ok}, procs={procs}"
            )
        if not logged or int(time.time() - t0) % 120 < poll_s:
            print(
                f"[gpu-preflight] Waiting cleanly ({int(time.time() - t0)}s): "
                f"quiet={quiet_active} guard_ok={guard_ok} active_gpu_procs={len(procs)}",
                flush=True,
            )
            logged = True
        time.sleep(poll_s)


def discover_stage1_places(stage1_exam: str) -> tuple[pathlib.Path, list[dict]]:
    """Load Stage 1 slots from V2 `draw_log.json`, main `drawn_places_<exam>.json`, or direct directory scan."""
    s1_dir = ROOT / "builder" / "exports" / stage1_exam
    if not s1_dir.is_dir():
        raise FileNotFoundError(f"Stage 1 exports directory not found: {s1_dir}")

    # 1. V2 draw_log.json
    draw_log_p = s1_dir / "draw_log.json"
    if draw_log_p.is_file():
        data = json.loads(draw_log_p.read_text())
        if isinstance(data, dict) and data.get("places"):
            return s1_dir, data["places"]

    # 2. Main builder/keys/drawn_places_<stage1_exam>.json (non-secret drawn-places metadata if present)
    drawn_p = ROOT / "builder" / "keys" / f"drawn_places_{stage1_exam}.json"
    if drawn_p.is_file():
        data = json.loads(drawn_p.read_text())
        raw_list = data.get("places") if isinstance(data, dict) else data
        if isinstance(raw_list, list) and raw_list:
            places = []
            for item in raw_list:
                slot = item.get("slot") or item.get("slot_id") or item.get("id")
                if slot and (s1_dir / slot / "street.glb").is_file():
                    meta_p = s1_dir / slot / "metadata.json"
                    meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
                    is_canary = bool(item.get("is_canary", bool(meta.get("canary_defect")) or str(slot).startswith("canary")))
                    places.append(
                        {
                            "slot": slot,
                            "is_canary": is_canary,
                            "data_mode": item.get("data_mode") or meta.get("data_mode") or "unknown",
                            "archetype": item.get("archetype") or item.get("place_category") or meta.get("archetype") or meta.get("place_category") or ("canary_broken" if is_canary else "general"),
                        }
                    )
            if places:
                return s1_dir, places

    # 3. Direct slot discovery inside builder/exports/<stage1_exam>/
    places = []
    for sub in sorted(s1_dir.iterdir()):
        if not sub.is_dir() or not (sub / "street.glb").is_file():
            continue
        meta_p = sub / "metadata.json"
        meta = json.loads(meta_p.read_text()) if meta_p.is_file() else {}
        is_canary = bool(meta.get("canary_defect")) or sub.name.startswith("canary")
        places.append(
            {
                "slot": sub.name,
                "is_canary": is_canary,
                "data_mode": meta.get("data_mode", "unknown"),
                "archetype": meta.get("archetype") or meta.get("place_category") or ("canary_broken" if is_canary else "general"),
            }
        )
    if not places:
        raise RuntimeError(f"No valid Stage 1 slots (with street.glb) found under {s1_dir}")
    # Order place_* first, canary_* last for clean logs
    places.sort(key=lambda x: (1 if x["is_canary"] else 0, x["slot"]))
    return s1_dir, places


def run_blender(cmd_args: list[str], require_gpu_clear: bool = True):
    if require_gpu_clear:
        wait_for_shared_gpu_clear()
    cmd = ["nice", "-n", "10", BLENDER_BIN, "--background", "--factory-startup", "--python-exit-code", "1"] + cmd_args
    subprocess.run(cmd, check=True)


def _packager_cmd(extra_args: list[str]) -> list[str]:
    if importlib.util.find_spec("PIL") is not None:
        return [sys.executable, str(HERE / "package_stage2_exam.py")] + extra_args
    return ["uv", "run", "--with", "pillow", "python3", str(HERE / "package_stage2_exam.py")] + extra_args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage1-exam", default="stage1_exam_6")
    ap.add_argument("--exam", default="stage2_exam_1")
    ap.add_argument("--still-samples", type=int, default=64)
    ap.add_argument("--walk-samples", type=int, default=16)
    ap.add_argument("--walk-threshold", type=float, default=0.055)
    ap.add_argument("--stills-only", action="store_true")
    ap.add_argument("--device", choices=("METAL", "CPU"), default="METAL")
    args = ap.parse_args()

    s1_dir, places = discover_stage1_places(args.stage1_exam)
    print(f"[stage2] Discovered {len(places)} slots under {s1_dir}: {[p['slot'] for p in places]}", flush=True)

    work_dir = LOOK_ROOT / "work" / args.exam
    renders_dir = LOOK_ROOT / "renders" / args.exam
    work_dir.mkdir(parents=True, exist_ok=True)
    renders_dir.mkdir(parents=True, exist_ok=True)

    assemble_sc = str(HERE / "assemble_and_render.py")
    still_frames = "1,300,520,860,1180,1580"
    manifest_entries = []
    need_gpu_guard = args.device == "METAL"

    for p in places:
        slot = p["slot"]
        exp_dir = s1_dir / slot
        out_dir = renders_dir / slot
        blend_path = work_dir / f"{slot}.blend"
        out_dir.mkdir(parents=True, exist_ok=True)

        # 1. Assemble & render 6 crisp 1920x1080 stills (64 samples)
        expected_stills = [out_dir / f"still_f{int(f):04d}.png" for f in still_frames.split(",")]
        if not (blend_path.is_file() and all(s.is_file() and s.stat().st_size > 20_000 for s in expected_stills)):
            print(f"\n=== [Stage 2] Assemble + 6 Stills (1920x1080 @ {args.still_samples}spp): {slot} ===", flush=True)
            t0 = time.time()
            run_blender(
                [
                    "--python", assemble_sc, "--",
                    "--export-dir", str(exp_dir),
                    "--out-dir", str(out_dir),
                    "--mode", "stills",
                    "--frames", still_frames,
                    "--samples", str(args.still_samples),
                    "--adaptive-threshold", "0.025",
                    "--device", args.device,
                    "--save-blend", str(blend_path),
                ],
                require_gpu_clear=need_gpu_guard,
            )
            print(f"=== [Stage 2] {slot} stills done in {time.time() - t0:.1f}s ===", flush=True)
        else:
            print(f"=== [Stage 2] Skipping already-rendered stills for {slot} ===", flush=True)

        # 2. Full unbroken 60 s (1800 frames @ 30fps, 1920x1080) Cycles walk!
        mp4_path = out_dir / "walk_60s_1080p.mp4"
        if not args.stills_only:
            if not (mp4_path.is_file() and mp4_path.stat().st_size > 1_000_000):
                print(f"\n=== [Stage 2] Rendering 60s 1920x1080 Cycles Walk ({args.walk_samples}spp): {slot} ===", flush=True)
                t1 = time.time()
                run_blender(
                    [
                        "--python", assemble_sc, "--",
                        "--blend", str(blend_path),
                        "--out-dir", str(out_dir),
                        "--mode", "walk",
                        "--samples", str(args.walk_samples),
                        "--adaptive-threshold", str(args.walk_threshold),
                        "--device", args.device,
                    ],
                    require_gpu_clear=need_gpu_guard,
                )
                print(f"=== [Stage 2] {slot} 60s walk done in {time.time() - t1:.1f}s ===", flush=True)
            else:
                print(f"=== [Stage 2] Skipping already-rendered 60s walk for {slot} ===", flush=True)

        manifest_entries.append(
            {
                "slot_id": slot,
                "is_canary": bool(p["is_canary"]),
                "data_mode": p["data_mode"],
                "archetype": p["archetype"],
                "mp4": str(mp4_path),
                "stills": [str(s) for s in expected_stills],
            }
        )

    man_path = renders_dir / "renders_manifest.json"
    man_path.write_text(json.dumps(manifest_entries, indent=2))

    if not args.stills_only:
        inbox_exam = ROOT / "critic" / "inbox" / args.exam
        if not inbox_exam.exists():
            print(f"\n=== [Stage 2] Packaging Two-Track Blinded Inbox: {args.exam} ===", flush=True)
            subprocess.run(
                _packager_cmd(
                    [
                        "--exam-id", args.exam,
                        "--renders-manifest", str(man_path),
                        "--blind-photos-dir", str(LOOK_ROOT / "refs" / "blind_pool"),
                        "--inbox-root", str(ROOT / "critic" / "inbox"),
                        "--keys-root", str(LOOK_ROOT / "keys"),
                    ]
                ),
                check=True,
            )
    print("STAGE2_EXAM_COMPLETE")


if __name__ == "__main__":
    main()
