#!/usr/bin/env python3
"""look-check.py : three faults a picture can have that no unit test sees, measured on the engine's own captures.

  night  DIR|PNG ...            too bright at night: white, hot, median and bright parts of the picture against
                                the brightest of the real night photographs of the city measured the same way
  flash  CLIPDIR[=LIMIT] ...    flashing: what is outside both neighbour frames once the camera's move is taken out
  dark   LIT.pfm DARK.pfm ...   shining by itself: the share of its light a pixel keeps with every source at zero
                                (lab value lights_out 1, --true-sources, --scene-light-capture)

Places for each: look-check/night.json, moves.json (a clip's `keys`), dark.json. Run all three for a change to a
lamp, an emission, exposure, fog, water, the temporal resolve or an environment picture. Exit code 1 if anything is over.
Needs numpy and Pillow: uv run --no-project --with numpy --with pillow python scripts/verify/look-check.py night DIR
"""
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Highest of the real photographs: Sansome and Sutter (p50 .11, p90 .36, hot 0.3 %), Stockton Tunnel (.16, .55, 3.0 %),
# night traffic (.20, .54, 4.2 %), Market Street from Twin Peaks (.12, .42, 1.9 %), Twin Peaks at dusk (.15, .28, 0.8 %).
NIGHT = {"white": 1.7, "hot": 4.3, "p50": 0.22, "p90": 0.56}  # per cent, per cent, display, display
# Per cent of the picture that flashes, frames 60 to 83 of the clips in moves.json: the best build of 2026-12-28 plus a fifth.
FLASH = {"18-air": 0.8, "29-city": 1.35, "28-reveal": 2.4, "30-overlook": 0.3, "21-train": 0.66, "32-bridge": 0.7}
DARK = 1.0  # per cent of the picture that may keep over a tenth of its light


def night(paths):
    bad = 0
    for a in map(Path, paths):
        for f in sorted(a.glob("*.png")) if a.is_dir() else [a]:
            im = Image.open(f).convert("RGB")
            im.thumbnail((1280, 1280))
            p = np.asarray(im, np.float32) / 255
            y = p @ np.float32([0.2126, 0.7152, 0.0722])
            m = {"white": 100 * float((p.min(2) > 0.94).mean()), "hot": 100 * float((y > 0.80).mean()),
                 "p50": float(np.percentile(y, 50)), "p90": float(np.percentile(y, 90))}
            over = [k for k, v in NIGHT.items() if m[k] > v]
            bad += bool(over)
            print(f"{f.stem:28s} white {m['white']:5.2f} % hot {m['hot']:5.2f} % p50 {m['p50']:.2f} p90 {m['p90']:.2f}", "TOO BRIGHT: " + " ".join(over) if over else "ok")
    return bad


def moved(src, ref, block=16, reach=6):
    """`src` moved onto `ref` by the best whole-pixel shift of each block."""
    h, w = ref.shape[:2]
    pad = np.pad(src, ((reach, reach), (reach, reach), (0, 0)), mode="edge")
    grey, want = pad.mean(2), ref.mean(2)
    rows, cols = np.arange(0, h, block), np.arange(0, w, block)
    best = np.full((len(rows), len(cols)), 1e9)
    pick = np.zeros((*best.shape, 2), int)
    for dy in range(2 * reach + 1):
        for dx in range(2 * reach + 1):
            e = np.add.reduceat(np.add.reduceat(np.abs(grey[dy:dy + h, dx:dx + w] - want), rows, 0), cols, 1)
            m = e < best - 1e-6
            best[m], pick[m] = e[m], (dy, dx)
    out = np.empty_like(ref)
    for i, y in enumerate(rows):
        for j, x in enumerate(cols):
            dy, dx = pick[i, j]
            out[y:y + block, x:x + block] = pad[dy + y:dy + min(y + block, h), dx + x:dx + min(x + block, w)]
    return out


def flash(args):
    bad = 0
    for a in args:
        d, _, limit = a.partition("=")
        name = Path(d).name
        limit = float(limit) if limit else FLASH.get(name, 1.0)
        files = sorted(Path(d).glob("*.png"))
        files = files[60:84] if len(files) >= 84 else files
        if len(files) < 3:
            print(f"{name:14s} NOT ENOUGH PICTURES in {d}")
            bad += 1
            continue
        f = [np.asarray(Image.open(p).convert("RGB").resize((960, 402)), np.float32) / 255 for p in files]
        share = []
        for t in range(1, len(f) - 1):
            p, n = moved(f[t - 1], f[t]), moved(f[t + 1], f[t])
            e = np.maximum(np.maximum(np.minimum(p, n) - f[t], f[t] - np.maximum(p, n)), 0).max(2)
            share.append(100 * float((e > 0.06).mean()))
        v = float(np.mean(share))
        bad += v > limit
        print(f"{name:14s} flashing {v:.2f} % worst frame {max(share):.1f} % limit {limit:.2f} %", "OVER" if v > limit else "ok")
    return bad


def pfm(path):
    b = Path(path).read_bytes()
    head = re.match(rb"PF\s+(\d+)\s+(\d+)\s+(-?[\d.]+)\s", b)
    w, h = int(head[1]), int(head[2])
    a = np.frombuffer(b, "<f4" if float(head[3]) < 0 else ">f4", w * h * 3, head.end()).reshape(h, w, 3)
    return np.nan_to_num(a[::-1]) @ np.array([0.2126, 0.7152, 0.0722])


def dark(paths):
    bad = 0
    for lit, out in zip(paths[::2], paths[1::2]):
        a, b = pfm(lit), pfm(out)
        # (a pixel with next to no light of its own cannot tell: a thousandth of the picture's median)
        seen = a > max(float(np.median(a)) * 1e-3, 1e-9)
        kept = np.where(seen, b / np.maximum(a, 1e-12), 0)
        s = [100 * float((kept > k).mean()) for k in (0.01, 0.1, 0.5)]
        bad += s[1] > DARK
        print(f"{Path(lit).name.split('.')[0]:28s} keeps over 1 % of its light: {s[0]:5.1f} % of the picture, over a tenth: {s[1]:5.1f} %, over half: {s[2]:5.1f} %", "SHINES BY ITSELF" if s[1] > DARK else "ok")
    return bad


if __name__ == "__main__":
    checks = {"night": night, "flash": flash, "dark": dark}
    if len(sys.argv) < 3 or sys.argv[1] not in checks:
        sys.exit(__doc__)
    n = checks[sys.argv[1]](sys.argv[2:])
    print("FAILED" if n else "PASSED", f"({n} over)" if n else "")
    sys.exit(bool(n))
