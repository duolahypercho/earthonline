#!/usr/bin/env python3
"""CA2 first slice: the still-camera stability number per shot, read from what every
capture already records (eo-app bench/shots.rs: the TAA convergence trace).

Each still shot is drawn with the camera held still; the capture compares frames one
jitter cycle (8 frames) apart until the difference stops falling. What is left at the
end is what still changes with a still camera: shimmer, crawl, sparkle, noise, plus
anything that really moves (people, cars, water, leaves). Reported per shot:
  rms_8bit   RMS difference (8-bit levels) between the last two compared frames
  share_8    share of channels more than 8 levels apart (visible flicker)
The two cannot yet tell shimmer from real motion; a motion mask (CA3 vectors) is next.

usage: still_stability.py CAPTURE_DIR [BEFORE_DIR]   (capture.sh output folders)
"""
import json, sys, pathlib


def read(d):
    out = {}
    for p in sorted(pathlib.Path(d).glob("*/*.json")):
        try:
            j = json.loads(p.read_text())
        except Exception:
            continue
        if isinstance(j, dict) and isinstance(j.get("taa"), dict):
            j = j["taa"]
        if not isinstance(j, dict) or "rms_8bit" not in j:
            continue
        out[f"{p.parent.name}/{p.stem}"] = (j["rms_8bit"], j["share_over_8_levels"], j.get("frames"), j.get("converged"))
    return out


a = read(sys.argv[1])
b = read(sys.argv[2]) if len(sys.argv) > 2 else {}
print(f"{'shot':40s} {'rms_8bit':>8s} {'share_8':>8s}" + (f" {'before rms':>10s} {'before sh':>9s}" if b else ""))
for k, (r, s, f, c) in a.items():
    line = f"{k:40s} {r:8.3f} {s:8.4f}"
    if k in b:
        line += f" {b[k][0]:10.3f} {b[k][1]:9.4f}"
    print(line + ("" if c else "  NOT CONVERGED"))
if a:
    rs = sorted(v[0] for v in a.values())
    print(f"median rms_8bit {rs[len(rs)//2]:.3f} over {len(rs)} shots; worst {max(a, key=lambda k: a[k][0])} {rs[-1]:.3f}")
