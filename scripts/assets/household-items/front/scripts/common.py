"""Finishes and wear shared by the items. Colours are chosen, not measured, unless a note says so."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

S = {
    'door':   Surf('paint', 0.6, srgb8(188, 188, 185), contrast=1.0, rough=0.50, bump=0.9),
    'ply':    Surf('wood', 1.0, srgb8(188, 188, 185), contrast=0.10, rough=0.54, bump=0.75),
    'cream':  Surf('steel', 2.5, srgb8(196, 195, 190), contrast=0.10, rough=0.45, bump=0.6),
    'pane':   Surf('paint', 0.6, srgb8(52, 56, 58), contrast=0.1, rough=0.07, bump=0.1),
    'frost':  Surf('paint', 0.6, srgb8(214, 212, 200), contrast=0.2, rough=0.35, bump=0.4),
    'tile':   Surf('paint', 0.6, srgb8(214, 213, 206), contrast=0.15, rough=0.16, bump=0.25),
    'cap':    Surf('stucco', 1.8, srgb8(194, 193, 188), contrast=0.22, rough=0.84, bump=0.55),
    'sheetzinc': Surf('galv', 0.5, srgb8(158, 162, 162), contrast=0.7, rough=0.42, bump=0.35, metal=0.9),
    'trim':   Surf('wood', 1.0, srgb8(194, 190, 176), contrast=0.22, rough=0.55, bump=0.55),
    'iron':   Surf('steel', 2.5, srgb8(44, 44, 46), contrast=0.08, rough=0.40, bump=0.55),
    'paintmetal': Surf('steel', 2.5, srgb8(138, 143, 142), contrast=0.3, rough=0.46, bump=0.8),
    'pipe':   Surf('galv', 0.5, srgb8(158, 160, 154), contrast=0.35, rough=0.5, bump=0.45),
    'zinc':   Surf('galv', 0.5, srgb8(150, 152, 150), contrast=0.9, rough=0.45, bump=0.8, metal=0.85),
    'brass':  Surf('bare', 0.5, srgb8(146, 122, 76), contrast=0.8, rough=0.45, bump=0.8, metal=1.0),
    'steelbare': Surf('bare', 0.5, srgb8(160, 158, 152), contrast=0.7, rough=0.34, bump=0.6, metal=1.0),
    'seal':   Surf('paint', 0.6, srgb8(40, 39, 37), contrast=0.5, rough=0.75, bump=0.6),
    'dark':   Surf('paint', 0.6, srgb8(34, 31, 28), contrast=0.5, rough=0.85),
    'stucco': Surf('stucco', 1.8, srgb8(180, 175, 162), contrast=0.18, rough=0.80, bump=0.30),
    'vent':   Surf('paint', 0.6, srgb8(184, 182, 170), contrast=0.8, rough=0.48, bump=0.35),
    'face':   Surf('paint', 0.6, srgb8(212, 210, 200), contrast=0.3, rough=0.35, bump=0.2),
    'bulb':   Surf('paint', 0.6, srgb8(226, 220, 204), contrast=0.1, rough=0.22, bump=0.0),
    'glass':  Surf('paint', 0.6, srgb8(196, 200, 196), contrast=0.2, rough=0.08, bump=0.15),
}

DIRT, DUST = srgb8(94, 87, 76), srgb8(134, 128, 116)
OLD, PRIMER = srgb8(178, 166, 132), srgb8(112, 70, 52)
BARE = srgb8(128, 124, 116)


def xyz(c):
    return c.P[..., 0], c.P[..., 1], c.P[..., 2]


def dust(c, amount=0.55):
    c.mix(sstep(0.45, 0.92, c.N[..., 2]) * amount * (0.15 + 1.1 * sstep(0.3, 0.75, c.noise(0.05, 71))), DUST, rough=0.78)


def grime(c, amount=1.0, top=0.28, floor=0.0):
    """splash and street dirt from the ground up, ragged."""
    z = c.P[..., 2] - floor
    h = top * (0.35 + 1.3 * c.noise(0.09, 41))
    c.mix((1 - sstep(0.0, np.maximum(h, 0.02), z)) * 0.55 * amount, DIRT, rough=0.8)
    spatter = sstep(0.70, 0.80, c.noise(0.006, 42, 2)) * (1 - sstep(top * 0.5, top * 1.6, z))
    c.mix(spatter * 0.22 * amount, DIRT, rough=0.75)


def streak(c, x, z, width, length, seed=9, across=None):
    """a run of water down from (x, z): narrow, ragged, fading."""
    px = c.P[..., 0] if across is None else across
    d = z - c.P[..., 2]
    wob = (c.noise(0.03, seed) - 0.5) * width * 1.6
    w = width * (1 - 0.5 * np.clip(d / length, 0, 1)) * (0.4 + 1.2 * c.noise(0.012, seed + 1, 2, (1, 1, 0.12)))
    return (1 - sstep(w * 0.3, np.maximum(w, 1e-4), np.abs(px - x + wob))) * sstep(-0.004, 0.012, d) * (1 - sstep(length * 0.3, length, d))


def chips(c, where, old=OLD, size=0.007, seed=23, deep=True):
    """paint knocked off where `where` allows: old coat, then primer / bare metal in the middle."""
    n = c.noise(size, seed, 3) + 0.22 * (c.noise(size * 6, seed + 1) - 0.5)
    edge = sstep(0.665, 0.685, n) * np.clip(where, 0, 1)
    c.mix(edge, old, rough=0.6)
    c.h -= (edge * 0.00018).astype(np.float32)
    if deep:
        core = sstep(0.715, 0.735, n) * np.clip(where, 0, 1)
        c.mix(core, PRIMER, rough=0.55)
        c.h -= (core * 0.00012).astype(np.float32)


def rustbloom(c, where, size=0.02, seed=61, tone=1.0):
    """rust breaking through where `where` allows: a brown stain, then the scanned scale."""
    w = np.clip(where, 0, 1)
    if not (w > 0.01).any():
        return
    n = c.noise(size * 2.2, seed, 3) * 0.8 + c.noise(size * 0.3, seed + 1, 2) * 0.2
    c.mix(sstep(0.34, 0.72, n) * w * 0.50, srgb8(146, 104, 66), rough=0.6)
    c.mix(sstep(0.48, 0.70, n) * w * 0.55, srgb8(128, 74, 40), rough=0.62)
    c.rust(sstep(0.615, 0.66, n) * w, tone=tone, lift=0.00018)


def fade(c, amount=0.12, size=0.35, seed=81):
    """uneven chalking and soiling of an old coat."""
    n = c.noise(size, seed, 3)
    c.alb *= (1 + (n - 0.5) * 2 * amount)[..., None].astype(np.float32)
    c.rough += ((c.noise(size * 0.4, seed + 1) - 0.5) * 0.16).astype(np.float32)


def brushed_coat(c, chalk=1.0):
    """years of repainting: chalked and glossy patches, runs, the odd lighter touch-up."""
    n = c.noise(0.11, 91, 3, (1, 1, 0.45))
    c.mix(sstep(0.50, 0.72, n) * 0.22 * chalk, srgb8(84, 82, 80), rough=0.62)
    c.mix(sstep(0.56, 0.585, c.noise(0.07, 92, 3)) * 0.55, srgb8(30, 30, 31), rough=0.26)      # newer dabs, glossier
    run = sstep(0.63, 0.70, c.noise(0.006, 93, 2, (1, 1, 0.08)))
    c.h += (run * 0.00018).astype(np.float32)


def sunchalk(c, top=1.2):
    """the face the sun reaches chalks to a dull grey, most near the top."""
    face = sstep(0.35, 0.9, -c.N[..., 1])
    h = sstep(0.1, top, c.P[..., 2])
    c.mix(face * (0.10 + 0.22 * h) * sstep(0.35, 0.65, c.noise(0.17, 95)), srgb8(112, 110, 108), rough=0.72)


def dome(m, name, at, r, mat, axis=(0, -1, 0), detail=2, node='body', segs=8):
    """a screw or rivet head."""
    m.lathe(name, at, axis, [(r, 0.0), (r * 0.92, r * 0.28), (r * 0.6, r * 0.5), (0.0, r * 0.6)], mat, segs=segs,
            node=node, detail=detail, collide=False, smooth=55.0)


def spec(item, make, paint, collision, note, sizes, bend, script, anchor, parts=(), extra=None, scans=()):
    return dict(item=item, make=make, paint=paint, collision=collision, note=note, sizes=sizes, bend=bend, script=script,
                anchor=anchor, parts=list(parts), extra=extra or {}, scans=list(scans))


def run(set_name, specs, res=2048):
    lib.export(set_name, specs, S, res)
