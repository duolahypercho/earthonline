#!/usr/bin/env python3
"""Shade factor of the survey crowns: how much of its outline a crown fills.

    cd <repo>/native
    EO_LEAVES_DUMP=DIR cargo test --release -p eo-props --lib -- measured_leaves
    blender -b --factory-startup --python ../scripts/vegetation/measure-shade-factor.py -- DIR [row ...]

The measure is McPherson et al. 2018 (Urban Forestry & Urban Greening 31:
204-211), who photographed 11,024 US street trees from the side: foliage and
wood pixels over the pixels of the crown's outline, the outline joining tips
under 50 cm apart. Their means: light class 0.76, medium 0.83, dense 0.88, all
0.83. Here: two side views 90 degrees apart, at the instance's size, leaves cut
by their spray tile's alpha or their canvas (the port in
build-measured-leaves.py). No lighting, no filtering and no perspective, so it
is the geometry's own fill, not a rendered frame's.

DIR holds <row>-<0 off | 1 on>.bin: the close, near and middle meshes, each
[vertices, indices, wood triangles] u32, then 8 f32 a vertex (position, colour,
uv), then the indices. Run with Blender's Python (NumPy and the PNG reader).
"""
import importlib.util
import struct
import sys
from pathlib import Path

import bpy
import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("leaves", Path(__file__).with_name("build-measured-leaves.py"))
leaves = importlib.util.module_from_spec(spec)
spec.loader.exec_module(leaves)

PX = 0.02  # metres a pixel
JOIN = 0.25  # the outline closes gaps under twice this
LEVELS = ("close", "near", "middle")

image = bpy.data.images.load(str(ROOT / "public/assets/vegetation/survey-sprays-v1.png"))
image.alpha_mode = "CHANNEL_PACKED"
flat = np.empty(image.size[0] * image.size[1] * 4, np.float32)
image.pixels.foreach_get(flat)
SPRAY = flat.reshape(image.size[1], image.size[0], 4)[..., 3]
KINDS = leaves.shapes()
canvases = {}


def canvas(kind, seed):
    """One cell of tile 15 as the renderer cuts it, 64 x 64."""
    if (kind, seed) not in canvases:
        k = KINDS[kind]
        drawn = leaves.leaves(k, float(seed))
        asp = k["aspect"]
        mask = np.zeros((64, 64), bool)
        for py in range(64):
            for px in range(64):
                x = ((px + .5) / 64 - .04) / .92
                y = ((py + .5) / 64 - .5) / .46 * asp
                mask[py, px] = abs(y) <= asp * leaves.half_width(x) and any(leaves.inside(k, f, x, y) for f in drawn)
        canvases[kind, seed] = mask
    return canvases[kind, seed]


def opaque(uv):
    out = np.zeros(len(uv), bool)
    blade = (uv[:, 0] >= .75) & (uv[:, 1] <= .25)
    h, w = SPRAY.shape
    s = uv[~blade]
    out[~blade] = SPRAY[np.clip((s[:, 1] * h).astype(int), 0, h - 1), np.clip((s[:, 0] * w).astype(int), 0, w - 1)] > .5
    b = uv[blade]
    cx, cy = (b[:, 0] - .75) * 64, (.25 - b[:, 1]) * 64
    seed, kind = np.clip(cx.astype(int), 0, 15), np.clip(cy.astype(int), 0, 14)
    cut = np.zeros(len(b), bool)
    for key in np.unique(kind * 16 + seed):
        sel = kind * 16 + seed == key
        mask = canvas(int(key // 16), int(key % 16))
        cut[sel] = mask[np.clip(((1 - (cy[sel] % 1)) * 64).astype(int), 0, 63),
                        np.clip(((cx[sel] % 1) * 64).astype(int), 0, 63)]
    out[blade] = cut
    return out


def dilate(mask, radius):
    n = int(np.ceil(radius))
    y, x = np.mgrid[-n:n + 1, -n:n + 1]
    kernel = np.zeros(mask.shape)
    kernel[:2 * n + 1, :2 * n + 1] = x * x + y * y <= radius * radius
    kernel = np.roll(kernel, (-n, -n), (0, 1))
    return np.fft.irfft2(np.fft.rfft2(mask) * np.fft.rfft2(kernel), mask.shape) > .5


def filled(mask):
    """`mask` with its holes: all the empty border cannot reach."""
    h, w = mask.shape
    free = bytearray(np.pad(~mask, 1, constant_values=True).astype(np.uint8).tobytes())
    stride = w + 2
    wall = bytearray(free)
    stack = [0]
    wall[0] = 0
    size = stride * (h + 2)
    while stack:
        i = stack.pop()
        for j in (i - 1, i + 1, i - stride, i + stride):
            if 0 <= j < size and wall[j]:
                wall[j] = 0
                stack.append(j)
    outside = (np.frombuffer(bytes(free), np.uint8) == 1) & (np.frombuffer(bytes(wall), np.uint8) == 0)
    return ~outside.reshape(h + 2, w + 2)[1:-1, 1:-1]


def shade(mesh, sx, sz, axis, rng):
    position, uvs, index, wood = mesh
    q = np.stack((position[:, axis] * sx, position[:, 1] * sz), 1)
    base = position[np.unique(index[wood:]), 1].min() * sz
    t = q[index]
    area = .5 * abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                    - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]))
    n = np.ceil(area / PX ** 2 * 7).astype(int) + 2
    f = np.repeat(np.arange(len(index)), n)
    u, v = rng.random(len(f)), rng.random(len(f))
    over = u + v > 1
    u[over], v[over] = 1 - u[over], 1 - v[over]
    weight = np.stack((1 - u - v, u, v), 1)
    p = (t[f] * weight[..., None]).sum(1)
    uv = (uvs[index[f]] * weight[..., None]).sum(1)
    keep = f < wood
    keep[~keep] = opaque(uv[~keep])
    p = p[keep & (p[:, 1] >= base)]
    lo = p.min(0) - .8
    g = ((p - lo) / PX).astype(int)
    mask = np.zeros(g.max(0) + int(.8 / PX) + 1, bool)
    mask[g[:, 0], g[:, 1]] = True
    outline = filled(~dilate(~dilate(mask, JOIN / PX), JOIN / PX) | mask)
    return mask.sum() / outline.sum()


def meshes(path):
    data = path.read_bytes()
    at = 0
    while at < len(data):
        n, ni, wood = struct.unpack_from("<III", data, at)
        at += 12
        vertices = np.frombuffer(data, "<f4", n * 8, at).reshape(n, 8)
        at += n * 32
        index = np.frombuffer(data, "<u4", ni, at).reshape(-1, 3)
        at += ni * 4
        yield vertices[:, :3], vertices[:, 6:8], index, wood


def main():
    args = sys.argv[sys.argv.index("--") + 1:]
    folder = Path(args[0])
    sources = leaves.Sources()
    found = {}
    for path in folder.glob("*-[01].bin"):
        row, on = map(int, path.stem.split("-"))
        if len(args) == 1 or str(row) in args[1:]:
            found[row, on] = path
    print("species\tswitch\t" + "\t".join(LEVELS) + "\tspread", flush=True)
    means = {0: [], 1: []}
    for row, on in sorted(found):
        _, crown, height, _ = sources.size(row)
        rng = np.random.default_rng(1)
        fill = [float(np.mean([shade(m, crown / 6, height / 10, axis, rng) for axis in (0, 2)]))
                for m in meshes(found[row, on])]
        means[on].append(fill)
        print(f"{sources.species[row]['key']}\t{'on' if on else 'off'}\t" + "\t".join(f"{v:.3f}" for v in fill)
              + f"\t{max(fill) - min(fill):.3f}", flush=True)
    for on, rows in means.items():
        if rows:
            print(f"MEAN of {len(rows)}\t{'on' if on else 'off'}\t"
                  + "\t".join(f"{v:.3f}" for v in np.mean(rows, 0))
                  + f"\t{max(max(r) - min(r) for r in rows):.3f} (largest)")
    print("published (McPherson et al. 2018): light 0.76, medium 0.83, dense 0.88, all 0.83")


main()
