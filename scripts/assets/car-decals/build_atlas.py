#!/usr/bin/env python3
"""Rasterise the car stickers into one 4096 x 4096 atlas (Docs/CAR-MATERIALS-PLAN.md, step CM9).

make_art.py writes each sticker's SVG (art/) at its real size; this script draws
them, with its own exact-coverage rasteriser (signed distances, no SVG library),
into two 4096 x 4096 RGBA PNGs:

  car-decals-albedo.png  sRGB albedo (the photographed colours times the film
                         record's albedo_scale; tinted cells are white, the shader
                         multiplies them by the car's tint) and coverage in A;
  car-decals-aux.png     linear: R ink (1 on printed or cut ink, 0 on the ground),
                         G edge band (0 on the sticker's outline, 1 at 3 mm in or
                         more: where a lifting edge starts), B fade class (life of
                         colours over the ink's life, / 4), A coverage.

Each cell sits on a 16-texel grid with a 16-texel gutter: every mip level down to
16 x 16 texels samples one cell only; the gutter carries the cell's edge colours
(coverage 0), so filtering never pulls in black or a neighbour.

The atlas is not in the repository. It lives in the folder EO_CAR_DECALS_ROOT names,
else external/car-decals/, and in the asset store EO_ASSET_REMOTE names at
sha256/<sha256>; native/eo-agents/data/car-decals-atlas.json pins it (bytes,
SHA-256, every cell's rectangle) beside a provenance record.

    <Blender 4.5.3 python> scripts/assets/car-decals/build_atlas.py --build   # numpy
    python3 scripts/assets/car-decals/build_atlas.py --check
    EO_ASSET_REMOTE=<store> python3 scripts/assets/car-decals/build_atlas.py --push
    EO_ASSET_REMOTE=<store> python3 scripts/assets/car-decals/build_atlas.py --fetch
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import struct
import subprocess
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ART = HERE / "art"
RECORDS = REPO / "native/eo-agents/data/car-decals.json"
PIN = REPO / "native/eo-agents/data/car-decals-atlas.json"
PROV = REPO / "native/eo-agents/data/car-decals-atlas.provenance.json"
ROOT_ENV = "EO_CAR_DECALS_ROOT"
ROOT_DEFAULT = "external/car-decals"
SIZE = 4096
GRID = 16
GUTTER = 16
EDGE_MM = 3.0
FILES = {"albedo": "car-decals-albedo.png", "aux": "car-decals-aux.png"}
STORE = ("Not in the repository. Get the atlas from the asset store that EO_ASSET_REMOTE names (a local folder or an rclone remote; "
         "Docs/ASSET-STORE.md), where each file is kept by its SHA-256 at sha256/<sha256>: `EO_ASSET_REMOTE=<store> python3 "
         "scripts/assets/car-decals/build_atlas.py --fetch` copies and checks it into EO_CAR_DECALS_ROOT (else external/car-decals). "
         "Or draw it again with `<Blender 4.5.3 python> scripts/assets/car-decals/build_atlas.py --build`. Without it no sticker is drawn")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def root() -> Path:
    env = os.environ.get(ROOT_ENV)
    return Path(env) if env else REPO / ROOT_DEFAULT


def rel(p: Path) -> str:
    return str(p.relative_to(REPO))


# ---------------------------------------------------------------- SVG subset
ELEMENT = re.compile(r"<(\w+)\s([^>]*?)/>")
ATTR = re.compile(r'([\w-]+)="([^"]*)"')
KNOWN = {"rect", "circle", "polygon", "path"}


def parse_svg(text: str) -> tuple[float, float, list[dict]]:
    m = re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', text)
    if not m:
        raise SystemExit("an SVG without a 0-based viewBox")
    shapes = []
    for tag, attrs in ELEMENT.findall(text):
        if tag not in KNOWN:
            raise SystemExit(f"an SVG element outside the subset: {tag}")
        shapes.append({"tag": tag, **dict(ATTR.findall(attrs))})
    return float(m.group(1)), float(m.group(2)), shapes


def hex_lin(h: str):
    import numpy as np
    c = np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def lin_srgb8(c):
    import numpy as np
    c = np.clip(c, 0.0, 1.0)
    s = np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055)
    return np.round(s * 255.0).astype(np.uint8)


def coverage(shape: dict, w: int, h: int, dens: float):
    """The shape's coverage of each texel (texel centres at (i + 0.5) / dens mm): 0.5 minus the
    signed distance in texels, clamped; returns (coverage over the box, y0, y1, x0, x1)."""
    import numpy as np
    tag = shape["tag"]
    if tag == "rect":
        x, y, rw, rh = (float(shape[k]) for k in ("x", "y", "width", "height"))
        r = min(float(shape.get("rx", 0)), rw / 2, rh / 2)
        lo, hi = (x, y), (x + rw, y + rh)
    elif tag == "circle":
        cx, cy, r = (float(shape[k]) for k in ("cx", "cy", "r"))
        lo, hi = (cx - r, cy - r), (cx + r, cy + r)
    elif tag == "polygon":
        pts = np.array([[float(v) for v in p.split(",")] for p in shape["points"].split()])
        lo, hi = pts.min(0), pts.max(0)
    else:
        sw = float(shape["stroke-width"])
        nums = [float(v) for v in re.findall(r"-?[\d.]+", shape["d"])]
        if not re.fullmatch(r"M[-\d. ]+( L[-\d. ]+)*", shape["d"]):
            raise SystemExit(f"a path outside the subset (M and L only): {shape['d'][:40]}")
        pts = np.array(nums).reshape(-1, 2)
        lo, hi = pts.min(0) - sw / 2, pts.max(0) + sw / 2
    x0, y0 = max(int(np.floor(lo[0] * dens)) - 1, 0), max(int(np.floor(lo[1] * dens)) - 1, 0)
    x1, y1 = min(int(np.ceil(hi[0] * dens)) + 2, w), min(int(np.ceil(hi[1] * dens)) + 2, h)
    if x1 <= x0 or y1 <= y0:
        return None
    px = (np.arange(x0, x1) + 0.5) / dens
    py = (np.arange(y0, y1) + 0.5) / dens
    X, Y = np.meshgrid(px, py)
    if tag == "rect":
        c = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2])
        half = np.array([(hi[0] - lo[0]) / 2, (hi[1] - lo[1]) / 2]) - r
        qx, qy = np.abs(X - c[0]) - half[0], np.abs(Y - c[1]) - half[1]
        d = np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    elif tag == "circle":
        d = np.hypot(X - cx, Y - cy) - r
    else:
        d = np.full(X.shape, np.inf)
        segs = list(zip(pts[:-1], pts[1:])) + ([(pts[-1], pts[0])] if tag == "polygon" else [])
        inside = np.zeros(X.shape, dtype=bool)
        for a, b in segs:
            ab = b - a
            L = float(ab @ ab)
            t = np.clip(((X - a[0]) * ab[0] + (Y - a[1]) * ab[1]) / L, 0, 1) if L > 0 else np.zeros(X.shape)
            d = np.minimum(d, np.hypot(X - a[0] - t * ab[0], Y - a[1] - t * ab[1]))
            if tag == "polygon" and a[1] != b[1]:
                cross = ((a[1] > Y) != (b[1] > Y)) & (X < a[0] + (Y - a[1]) * ab[0] / ab[1])
                inside ^= cross
        d = np.where(inside, -d, d) if tag == "polygon" else d - sw / 2
    return np.clip(0.5 - d * dens, 0.0, 1.0), y0, y1, x0, x1


def draw_cell(svg_text: str, dens: float, albedo_scale: float, tint: bool, life_ratio_fast: float):
    """(albedo RGB linear, alpha, ink, fade class) of one cell."""
    import numpy as np
    wmm, hmm, shapes = parse_svg(svg_text)
    w, h = int(np.ceil(wmm * dens)), int(np.ceil(hmm * dens))
    col = np.zeros((h, w, 3))
    alpha = np.zeros((h, w))
    ink = np.zeros((h, w))
    fade = np.zeros((h, w))
    for s in shapes:
        got = coverage(s, w, h, dens)
        if got is None:
            continue
        a, y0, y1, x0, x1 = got
        colour = s.get("fill") if s["tag"] != "path" else s.get("stroke")
        c = hex_lin(colour) * (1.0 if tint else albedo_scale)
        cls = s.get("class", "").split()
        sl = (slice(y0, y1), slice(x0, x1))
        col[sl] = c * a[..., None] + col[sl] * (1 - a[..., None])
        ink[sl] = (1.0 if "ink" in cls else 0.0) * a + ink[sl] * (1 - a)
        fade[sl] = (life_ratio_fast if "fast" in cls else 1.0) * a + fade[sl] * (1 - a)
        alpha[sl] = a + alpha[sl] * (1 - a)
    with np.errstate(invalid="ignore", divide="ignore"):
        straight = np.where(alpha[..., None] > 0, col / alpha[..., None], 0.0)
        ink = np.where(alpha > 0, ink / alpha, 0.0)
        fade = np.where(alpha > 0, fade / alpha, 1.0)
    return straight, alpha, ink, fade


def edge_band(alpha, dens: float):
    """Distance in from the outline (alpha < 0.5), in units of EDGE_MM, clamped to 1."""
    import numpy as np
    steps = int(np.ceil(EDGE_MM * dens))
    inside = alpha >= 0.5
    d = np.where(inside, steps, 0).astype(np.float64)
    pad = np.pad(d, 1)
    for _ in range(steps):
        pad = np.pad(d, 1)
        nb = np.minimum.reduce([pad[:-2, 1:-1], pad[2:, 1:-1], pad[1:-1, :-2], pad[1:-1, 2:]])
        d = np.where(inside, np.minimum(d, nb + 1), 0)
    return np.clip(d / steps, 0, 1)


def bleed(rgb, alpha, rounds: int):
    """Fill texels with no coverage from their covered neighbours (mip-safe gutters)."""
    import numpy as np
    have = alpha > 0
    rgb = rgb.copy()
    for _ in range(rounds):
        if have.all():
            break
        acc = np.zeros_like(rgb)
        n = np.zeros(have.shape)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)):
            sh_h = np.roll(np.roll(have, dy, 0), dx, 1)
            sh_c = np.roll(np.roll(rgb, dy, 0), dx, 1)
            acc += sh_c * sh_h[..., None]
            n += sh_h
        new = (~have) & (n > 0)
        rgb[new] = acc[new] / n[new][..., None]
        have = have | new
    if not have.all():
        rgb[~have] = rgb[have].mean(0) if have.any() else 0
    return rgb


def pack(sizes: dict[str, tuple[int, int]]) -> dict[str, tuple[int, int]]:
    """Tallest first, each cell's padded box as high up as the ones above it allow, on the 16-texel grid."""
    n = SIZE // GRID
    top = [0] * n  # the first free row of each grid column
    at: dict[str, tuple[int, int]] = {}
    for k in sorted(sizes, key=lambda k: (-sizes[k][1], -sizes[k][0], k)):
        w, h = ((v + 2 * GUTTER + GRID - 1) // GRID for v in sizes[k])
        y, x = min(((max(top[i:i + w]), i) for i in range(n - w + 1)), default=(n, 0))
        if y + h > n:
            raise SystemExit(f"the cells do not fit a {SIZE} atlas at {k}")
        top[x:x + w] = [y + h] * w
        at[k] = (x * GRID + GUTTER, y * GRID + GUTTER)
    return at


def write_png(path: Path, rgba) -> None:
    import numpy as np
    h, w, _ = rgba.shape
    raw = np.zeros((h, w * 4 + 1), dtype=np.uint8)
    rows = rgba.reshape(h, w * 4).astype(np.int16)
    # filter 1 (Sub) on every row: deterministic and small for the mostly empty atlas
    sub = rows.copy()
    sub[:, 4:] = (rows[:, 4:] - rows[:, :-4]) % 256
    raw[:, 0] = 1
    raw[:, 1:] = sub.astype(np.uint8)

    def chunk(t: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + t + data + struct.pack(">I", zlib.crc32(t + data) & 0xFFFFFFFF)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(raw.tobytes(), 9)) + chunk(b"IEND", b"")
    path.write_bytes(png)


def build() -> int:
    import numpy as np
    recs = {r["id"]: r for r in json.loads(RECORDS.read_text())["records"]}
    film = recs["car/decal/film"]
    scale = film["params"]["albedo_scale"]["value"]
    life = film["age"]["life_colour"]["value"]
    fast = life / film["age"]["life_blue"]["value"]
    listing = json.loads((ART / "cells.json").read_text())["cells"]
    drawn, sizes = {}, {}
    for c in listing:
        svg = (ART / c["svg"]).read_text()
        rgb, a, ink, fade = draw_cell(svg, c["density"], scale, c["tint"], fast)
        drawn[c["cell"]] = (rgb, a, ink, fade, edge_band(a, c["density"]))
        sizes[c["cell"]] = (a.shape[1], a.shape[0])
        print(f"  {c['cell']:28s} {a.shape[1]:5d} x {a.shape[0]:4d} at {c['density']} texels/mm", flush=True)
    at = pack(sizes)
    albedo = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    aux = np.zeros((SIZE, SIZE, 4), dtype=np.uint8)
    cells = []
    for c in listing:
        k = c["cell"]
        rgb, a, ink, fade, edge = drawn[k]
        x, y = at[k]
        w, h = sizes[k]
        g = GUTTER
        box = (slice(y - g, y + h + g), slice(x - g, x + w + g))
        pa = np.pad(a, g)
        prgb = bleed(np.pad(rgb, ((g, g), (g, g), (0, 0))), pa, g + 2)
        paux = bleed(np.stack([np.pad(ink, g), np.pad(edge, g), np.pad(fade / 4.0, g)], -1), pa, g + 2)
        albedo[box] = np.concatenate([lin_srgb8(prgb), np.round(pa * 255).astype(np.uint8)[..., None]], -1)
        aux[box] = np.concatenate([np.round(np.clip(paux, 0, 1) * 255).astype(np.uint8), np.round(pa * 255).astype(np.uint8)[..., None]], -1)
        entry = {"cell": k, "record": c["record"], "rect": [x, y, w, h], "size_mm": c["size_mm"], "density": c["density"], "tint": c["tint"]}
        for extra in ("glyph_pitch_mm", "first_glyph_mm"):
            if extra in c:
                entry[extra] = c[extra]
        cells.append(entry)
    out = root()
    out.mkdir(parents=True, exist_ok=True)
    write_png(out / FILES["albedo"], albedo)
    write_png(out / FILES["aux"], aux)
    files = {k: {"path": v, "sha256": sha(out / v), "bytes": (out / v).stat().st_size} for k, v in FILES.items()}
    pin = {
        "generated_by": "scripts/assets/car-decals/build_atlas.py",
        "root": ROOT_DEFAULT,
        "root_env": ROOT_ENV,
        "store": STORE,
        "size": SIZE,
        "grid": GRID,
        "gutter": GUTTER,
        "packing": {
            "albedo": "car-decals-albedo.png: RGBA 8 bits, RGB sRGB albedo (photographed colours times car/decal/film albedo_scale; tinted cells white), A coverage; rows top to bottom",
            "aux": f"car-decals-aux.png: RGBA 8 bits linear: R ink (1 printed or cut ink, 0 ground), G edge band (0 on the outline, 1 at {EDGE_MM:g} mm in or more), B fade class (car/decal/film life_colour over the ink's life, / 4), A coverage",
            "rect": "x, y, width, height in texels from the top left; the cell's 16-texel gutter around it carries its edge colours with coverage 0",
            "size_mm": "the sticker's real width and height; the cell spans it exactly",
        },
        "files": files,
        "cells": cells,
    }
    PIN.write_text(json.dumps(pin, indent=1) + "\n")
    prov = {
        "step": "CM9 (Docs/CAR-MATERIALS-PLAN.md)",
        "date": datetime.date.today().isoformat(),
        "generator": "none: every texel is rasterised by build_atlas.py from the SVGs in scripts/assets/car-decals/art, which make_art.py and parcel_brands.py draw from car-decals.json with the stroke fonts in glyphs.py and parcel_letters.py; no image generator, font file, photograph or tracing",
        "licence": "Earth Online's own artwork, under the repository's licence",
        "tools": {"python": platform.python_version(), "numpy": np.__version__},
        "inputs": {rel(p): sha(p) for p in [RECORDS, *(HERE / f"{n}.py" for n in ("make_art", "glyphs", "parcel_brands", "parcel_letters", "parcel_geom", "build_atlas")), ART / "cells.json"] + sorted(ART.glob("*.svg"))},
        "outputs": {v: files[k]["sha256"] for k, v in FILES.items()},
    }
    PROV.write_text(json.dumps(prov, indent=1) + "\n")
    used = sum((w + 2 * GUTTER) * (h + 2 * GUTTER) for w, h in sizes.values())
    print(f"wrote {out}: {len(cells)} cells, {used / SIZE / SIZE:.0%} of the atlas; {rel(PIN)}, {rel(PROV)}")
    return 0


def check() -> int:
    """The pin's inputs are the art and records as they are; the atlas, where present, is the pinned one."""
    pin = json.loads(PIN.read_text())
    prov = json.loads(PROV.read_text())
    errors = []
    for p, want in prov["inputs"].items():
        f = REPO / p
        if not f.exists() or sha(f) != want:
            errors.append(f"{p} changed since the atlas was drawn: run make_art.py, then build_atlas.py --build")
    svgs = {rel(p) for p in ART.glob("*.svg")}
    for p in sorted(svgs - set(prov["inputs"])):
        errors.append(f"{p} is not in the atlas")
    out = root()
    present = 0
    for k, f in pin["files"].items():
        p = out / f["path"]
        if not p.exists():
            continue
        present += 1
        if p.stat().st_size != f["bytes"] or sha(p) != f["sha256"]:
            errors.append(f"{p} is not the pinned {k} atlas")
    for e in errors:
        print(e, file=sys.stderr)
    if not errors:
        print(f"car decals: inputs match the pin; {present} of {len(pin['files'])} atlas files present and pinned")
    return 1 if errors else 0


def rclone_bin() -> str:
    found = shutil.which("rclone")
    if found:
        return found
    user = Path.home() / ".local" / "bin" / "rclone"
    if user.exists():
        return str(user)
    raise SystemExit("rclone not found: install it (https://rclone.org; Docs/ASSET-STORE.md)")


def asset_remote() -> str:
    remote = os.environ.get("EO_ASSET_REMOTE", "").rstrip("/")
    if not remote:
        raise SystemExit("EO_ASSET_REMOTE is unset: set it to the asset store, a local folder or an rclone remote (Docs/ASSET-STORE.md)")
    return remote


def push() -> int:
    remote, rclone, out = asset_remote(), rclone_bin(), root()
    pin = json.loads(PIN.read_text())
    for f in pin["files"].values():
        p = out / f["path"]
        if not p.exists() or sha(p) != f["sha256"]:
            raise SystemExit(f"{p} is missing or not the pinned file: build or fetch it first")
        if subprocess.run([rclone, "copyto", str(p), f"{remote}/sha256/{f['sha256']}"]).returncode != 0:
            raise SystemExit(f"rclone copyto failed for {f['path']}")
        print(f"up  {f['path']} -> sha256/{f['sha256'][:16]}...", flush=True)
    return 0


def fetch() -> int:
    remote, rclone, out = asset_remote(), rclone_bin(), root()
    pin = json.loads(PIN.read_text())
    out.mkdir(parents=True, exist_ok=True)
    for f in pin["files"].values():
        p = out / f["path"]
        if p.exists() and sha(p) == f["sha256"]:
            print(f"ok  {f['path']}")
            continue
        tmp = p.with_suffix(".part")
        if subprocess.run([rclone, "copyto", f"{remote}/sha256/{f['sha256']}", str(tmp)]).returncode != 0:
            raise SystemExit(f"rclone copyto failed for {f['path']} (sha256/{f['sha256']})")
        if tmp.stat().st_size != f["bytes"] or sha(tmp) != f["sha256"]:
            tmp.unlink()
            raise SystemExit(f"{f['path']}: the store's copy is not the pinned file")
        tmp.replace(p)
        print(f"got {f['path']}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--build", action="store_true", help="draw the atlas and write the pin and provenance (needs numpy)")
    g.add_argument("--check", action="store_true", help="the pin matches the art; present files match the pin")
    g.add_argument("--push", action="store_true", help="upload the pinned files to the asset store (EO_ASSET_REMOTE)")
    g.add_argument("--fetch", action="store_true", help="download the pinned files from the asset store, checked")
    a = ap.parse_args(argv)
    return build() if a.build else check() if a.check else push() if a.push else fetch()


if __name__ == "__main__":
    sys.exit(main())
