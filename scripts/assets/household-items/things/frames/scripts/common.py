"""Finishes and wear shared by the items. Colours are chosen, not measured, unless a note says so."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

S = {
    'door':   Surf('paint', 0.6, srgb8(188, 188, 185), contrast=0.28, rough=0.50, bump=0.8),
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


# ---------------------------------------------------------------- an old painted door
SPLASH, SCUFF, PALE, CREASE = srgb8(108, 96, 78), srgb8(58, 55, 52), srgb8(214, 213, 207), srgb8(96, 86, 68)
GAINS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gain.json')


def gain(c, item):
    """one factor a door (linear), so the mean colour stays what a house paint was chosen against."""
    if os.path.exists(GAINS):
        import json
        c.alb *= np.float32(json.load(open(GAINS)).get(item, 1.0))


def weather(c, x, zr, front, rects, seed, bev, handle, joints=()):
    """dirt where it collects and wear where things touch. x, zr: the door at rest and unbent.
    rects: the recessed fields (x0, x1, z0, z1); every one gets its own amounts from `seed`."""
    rng = np.random.default_rng(seed)
    fine = c.noise(0.006, seed + 1, 2)
    mid = c.noise(0.035, seed + 2, 3)
    broad = c.noise(0.16, seed + 3, 2)
    speck = c.noise(0.0045, seed + 4, 2)
    for i, (x0, x1, z0, z1) in enumerate(rects):
        low, lc, rc, side, wide = rng.uniform(0.35, 1.0), rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.0), rng.uniform(0.1, 0.55), rng.uniform(0.7, 1.5)
        drip = (rng.random(), rng.uniform(x0 + 0.03, x1 - 0.03), rng.uniform(0.006, 0.014), rng.uniform(0.05, 0.13), rng.uniform(0.2, 0.4))
        # only charts that reach this field (the noise below is the slow part)
        if x.max() < x0 - 0.04 or x.min() > x1 + 0.04 or zr.max() < z0 - 0.16 or zr.min() > z1 + 0.04:
            continue
        own = c.noise(0.045, seed + 40 + i, 3)
        inx = sstep(x0 - 0.001, x0 + 0.002, x) * (1 - sstep(x1 - 0.002, x1 + 0.001, x))
        inz = sstep(z0 - 0.001, z0 + 0.002, zr) * (1 - sstep(z1 - 0.002, z1 + 0.001, zr))
        dl, dr, db = x - x0 - bev, x1 - bev - x, zr - z0 - bev
        corner = lc * np.exp(-np.maximum(dl, 0) / 0.055) + rc * np.exp(-np.maximum(dr, 0) / 0.055)
        # the thin dark line along the bottom inside edge, thick in the corners, broken along its length
        w = (0.0012 + 0.0080 * sstep(0.42, 0.78, own)) * wide * (1 + 2.2 * corner * np.exp(-np.maximum(db, 0) / 0.03))
        line = (1 - sstep(w * 0.35, w, np.maximum(db, 0) + (fine - 0.5) * 0.006)) * inx * inz
        c.mix(line * low * (0.08 + 0.92 * sstep(0.36, 0.68, c.noise(0.07, seed + 55 + i))) * 0.72 * front, CREASE, rough=0.78)
        for d, k in ((dl, lc), (dr, rc)):                 # and faintly up the two sides, from the bottom
            up = np.exp(-np.maximum(db, 0) / (0.08 + 0.35 * k))
            c.mix((1 - sstep(0.0012, 0.0055, np.maximum(d, 0) + (fine - 0.5) * 0.004)) * inx * inz * up * side * front, CREASE, rough=0.76)
        # paint rubbed pale and thin on the raised arris round the field, in stretches
        ox = np.maximum(np.maximum(x0 - x, x - x1), 0); oz = np.maximum(np.maximum(z0 - zr, zr - z1), 0)
        out = np.hypot(ox, oz)
        rim = sstep(0.0004, 0.0012, out) * (1 - sstep(0.0035, 0.0065, out))
        worn = rim * sstep(0.50, 0.66, c.noise(0.07, seed + 70 + i, 3)) * (1.0 if zr.mean() < 1.0 else 0.5)
        c.mix(worn * 0.55 * front, PALE, rough=0.40)
        if drip[0] < 0.3:                                  # a run of dirty water off the edge below, now and then
            c.mix(streak(c, drip[1], z0, drip[2], drip[3], seed + 90 + i, across=x) * drip[4] * front, DIRT)
    for j, zj in enumerate(joints):
        d = np.abs(zr - zj) + (fine - 0.5) * 0.004
        a = c.noise(0.11, seed + 110 + j, 3, (1, 1, 0.1))
        c.mix((1 - sstep(0.0012, 0.003 + 0.009 * sstep(0.45, 0.78, a), d)) * (0.10 + 0.55 * sstep(0.38, 0.68, a)) * front, CREASE, rough=0.8)
    # whatever faces up catches dust; corners the air does not reach stay dirty
    c.mix(sstep(0.45, 0.85, c.N[..., 2]) * (0.25 + 0.55 * sstep(0.3, 0.7, mid)) * front, DIRT, rough=0.8)
    c.mix(np.clip((0.72 - c.ao) * 1.3, 0, 1) * sstep(0.45, 0.75, mid) * 0.35 * front, CREASE, rough=0.8)
    # splash off the drive: thrown drops, so the top breaks into specks instead of fading like a cloud
    grain = c.noise(0.013, seed + 8, 3)
    h = 0.17 + (c.noise(0.24, seed + 5, 3) - 0.5) * 0.26 + (mid - 0.5) * 0.10 + (grain - 0.5) * 0.16
    band = (1 - sstep(h * 0.75, h + 0.006, zr)) * front
    c.mix(band * (0.20 + 0.32 * sstep(0.38, 0.68, broad)) * (0.35 + 1.3 * sstep(0.3, 0.7, grain)), SPLASH, rough=0.82)
    c.mix((1 - sstep(0.012, 0.05, zr + (grain - 0.5) * 0.06)) * 0.40 * front, SPLASH * 0.75, rough=0.85)
    c.mix(sstep(0.66, 0.76, speck) * (1 - sstep(h * 0.9, h * 1.9, zr)) * 0.55 * front, CREASE * 0.8, rough=0.8)
    # bumpers: three rubs about half a metre up, each a few thin, broken, slightly bent lines side by side
    for k in range(3):
        sx = rng.uniform(-0.95, 0.95); sz = rng.uniform(0.40, 0.62); ang = rng.uniform(-0.16, 0.16)
        half, bend, a = rng.uniform(0.09, 0.19), rng.uniform(-0.8, 0.8), rng.uniform(0.45, 0.75)
        u = (x - sx) * math.cos(ang) + (zr - sz) * math.sin(ang)
        v = -(x - sx) * math.sin(ang) + (zr - sz) * math.cos(ang) - bend * u * u
        for n in range(4):
            off, wid = (n - 1.5) * rng.uniform(0.006, 0.011), rng.uniform(0.0022, 0.0048)
            shift, part = rng.uniform(-0.5, 0.5) * half, rng.uniform(0.35, 1.0)
            along = 1 - sstep(half * part * 0.3, half * part, np.abs(u - shift))
            line = (1 - sstep(wid * 0.3, wid, np.abs(v - off + (fine - 0.5) * 0.004))) * along
            gaps = sstep(0.34, 0.66, c.noise(0.012, seed + 6 + 4 * k + n, 2, (0.15, 1, 1)))
            c.mix(line * a * gaps * front, SCUFF, rough=0.6)
        c.mix((1 - sstep(0.004, 0.028, np.abs(v))) * (1 - sstep(half * 0.3, half, np.abs(u))) * a * 0.14 * sstep(0.35, 0.7, grain) * front, SCUFF, rough=0.6)
    # hands: grime about the handle, the paint under the fingers rubbed pale
    hx, hz = handle
    dist = np.hypot((x - hx) / 1.5, zr - hz)
    c.mix((1 - sstep(0.02, 0.11, dist + (mid - 0.5) * 0.09 + (fine - 0.5) * 0.03)) * 0.24 * sstep(0.3, 0.65, c.noise(0.016, seed + 9, 3)) * front, srgb8(96, 86, 70), rough=0.34)
    c.mix((1 - sstep(0.012, 0.045, np.hypot((x - hx) / 2.2, zr - hz + 0.028) + (fine - 0.5) * 0.02)) * 0.55 * front, PALE, rough=0.30)
    # the foot that pushes the door the last few inches
    fx = hx + rng.uniform(0.18, 0.42) * (1 if rng.random() < 0.5 else -1)
    foot = 1 - sstep(0.45, 1.0, np.hypot((x - fx) / 0.14, (zr - 0.075) / 0.05) + (mid - 0.5) * 0.9)
    c.mix(foot * sstep(0.52, 0.70, c.noise(0.009, seed + 7, 3, (0.35, 1, 1))) * 0.38 * front, PALE, rough=0.45)
    c.mix(foot * sstep(0.54, 0.70, c.noise(0.007, seed + 10, 2, (0.2, 1, 1))) * 0.4 * front, SCUFF, rough=0.65)
