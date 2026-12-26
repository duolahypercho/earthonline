"""Sectional garage door with its jamb and header trim. blender -b ... --python door.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

W, H, N = 2.44, 2.13, 4
SH = H / N
M_DOOR, M_TRIM, M_SEAL, M_STEEL, M_DARK, M_ZINC = ('door:painted-metal', 'trim:wood', 'seal:rubber', 'steelbare:metal',
                                                   'dark:painted-metal', 'zinc:metal')
# four panels across: end stiles 90 mm, inner stiles 75 mm, rails 62 mm
PW = (W - 2 * 0.09 - 3 * 0.075) / 4
PANELS = [(-W / 2 + 0.09 + i * (PW + 0.075), -W / 2 + 0.09 + i * (PW + 0.075) + PW) for i in range(4)]
RAIL = 0.062
DENT = (0.34, 0.80)
SAG, LIFT = 0.007, 0.009


def ramp(v, a, b, bev=0.011):
    return np.clip(np.minimum(v - a, b - v) / bev, 0, 1)


def depth(X, Z):
    y = np.zeros_like(X)
    k = np.clip((Z // SH).astype(int), 0, N - 1)
    z0 = k * SH
    zl = Z - z0
    inz = ramp(zl, RAIL, SH - RAIL)
    for a, b in PANELS:
        y = np.maximum(y, 0.011 * np.minimum(ramp(X, a, b), inz))
    # each section edge rolls back into the joint
    y += 0.006 * (1 - np.clip(np.minimum(zl, SH - zl) / 0.006, 0, 1))
    # thin sheet: a slow wave, and one dented panel with a crease
    y += 0.0016 * np.sin(X * 5.1 + k * 2.3) * np.sin(Z * 7.3 + 1.0)
    d2 = ((X - DENT[0]) / 0.17) ** 2 + ((Z - DENT[1]) / 0.11) ** 2
    y += 0.020 * np.exp(-d2 * 1.6)
    u = (X - DENT[0]) * 0.82 + (Z - DENT[1]) * 0.57
    v = -(X - DENT[0]) * 0.57 + (Z - DENT[1]) * 0.82
    y += 0.006 * np.exp(-(v / 0.012) ** 2) * np.exp(-(u / 0.10) ** 2)
    return y


def sag(P):
    Q = np.array(P, float)
    x, z = Q[..., 0], Q[..., 2]
    Q[..., 2] = z + LIFT - SAG * np.clip(1 - (x / (W / 2)) ** 2, 0, 1) + 0.0016 * x
    return Q


PANE_W = (PW - 0.075) / 2
PANE_Z = (3 * SH + 0.135, 3 * SH + 0.400)
PANES = [(a + 0.022 + i * (PANE_W + 0.031), a + 0.022 + i * (PANE_W + 0.031) + PANE_W) for a, b in PANELS for i in range(2)]


def depth_glazed(X, Z):
    """as depth(), but the top section is flat with eight small openings."""
    top = Z > 3 * SH
    y = depth(X, np.where(top, 3 * SH + np.clip(Z - 3 * SH, 0, RAIL * 0.5), Z))
    flat = 0.006 * (1 - np.clip(np.minimum(Z - 3 * SH, H - Z) / 0.006, 0, 1))
    hole = np.zeros_like(X)
    for a, b in PANES:
        hole = np.maximum(hole, np.minimum(ramp(X, a, b, 0.004), ramp(Z, *PANE_Z, 0.004)))
    return np.where(top, flat + 0.014 * hole, y)


def make(m, glazed=False):
    f = depth_glazed if glazed else depth
    m.node('door', (0, 0, 0))
    xs = [-W / 2, -W / 2 + 0.006]
    for a, b in PANELS:
        xs += [a, a + 0.011, a + PW * 0.25, a + PW * 0.5, a + PW * 0.75, b - 0.011, b]
    xs += list(DENT[0] + np.array([-0.13, -0.08, -0.05, -0.025, 0.0, 0.025, 0.05, 0.08, 0.13]))
    xs += [W / 2 - 0.006, W / 2]
    xs = np.unique(np.round(xs, 4))
    for k in range(N):
        z0, z1 = k * SH + 0.0015, (k + 1) * SH - 0.0015
        zs = [z0, z0 + 0.006, k * SH + RAIL, k * SH + RAIL + 0.011, k * SH + SH * 0.35, k * SH + SH * 0.5, k * SH + SH * 0.65,
              (k + 1) * SH - RAIL - 0.011, (k + 1) * SH - RAIL, z1 - 0.006, z1]
        if k == 1:
            zs += list(DENT[1] + np.array([-0.07, -0.035, -0.012, 0.012, 0.035, 0.07]))
        if glazed and k == 3:
            zs += [PANE_Z[0], PANE_Z[0] + 0.004, PANE_Z[1] - 0.004, PANE_Z[1]]
        zs = np.unique(np.round(zs, 4))
        xk = xs
        if glazed and k == 3:       # flat but for the panes: only their lines
            lines = [-W / 2, -W / 2 + 0.006, W / 2 - 0.006, W / 2] + [v for a, b in PANES for v in (a, a + 0.004, b - 0.004, b)]
            xk = np.unique(np.round(lines, 4))
        m.sheet(f'section{k}', xk, zs, f, M_DOOR, node='door')
        back = np.linspace(-W / 2, W / 2, 7)
        m.sheet(f'back{k}', back, [z0, z1], lambda X, Z: np.full_like(X, 0.043), M_DOOR, node='door', back=True, k=0.25, detail=0)
        for side in (-1, 1):
            m.bar(f'end{k}', [(side * (W / 2 - 0.004), 0.025, z0), (side * (W / 2 - 0.004), 0.025, z1)], 0.038, 0.008, M_DOOR,
                  node='door', collide=False, k=0.5, detail=1)
    # black weather seal behind the joints and under the bottom edge
    for k in range(1, N):
        m.bar(f'jointseal{k}', [(-W / 2 + 0.01, 0.016, k * SH), (W / 2 - 0.01, 0.016, k * SH)], 0.008, 0.012, M_SEAL,
              node='door', steps=6, collide=False, detail=1)
    m.bar('bottomseal', [(-W / 2, 0.022, -0.004), (W / 2, 0.022, -0.004)], 0.032, 0.012, M_SEAL, r=0.005, node='door', steps=8, collide=False)
    # rivets on the inner stiles and end stiles, a little off their lines
    rng = np.random.default_rng(5)
    stiles = [-W / 2 + 0.045] + [PANELS[i][1] + 0.0375 for i in range(3)] + [W / 2 - 0.045]
    for x in stiles:
        for k in range(N):
            for z in (k * SH + 0.030, (k + 1) * SH - 0.030):
                p = (x + rng.uniform(-0.004, 0.004), 0.0, z + rng.uniform(-0.004, 0.004))
                dome(m, 'rivet', (p[0], float(depth(np.array(p[0]), np.array(p[2]))), p[2]), 0.0075, M_DOOR, node='door', segs=6)
    if glazed:
        for i, (a, b) in enumerate(PANES):
            z0, z1 = PANE_Z
            m.box(f'pane{i}', (a + 0.002, 0.0085, z0 + 0.002), (b - 0.002, 0.0100, z1 - 0.002), 'pane:glass', bevel=0, node='door', collide=False)
            for lo, hi in (((a - 0.012, z1), (b + 0.012, z1 + 0.014)), ((a - 0.012, z0 - 0.016), (b + 0.012, z0)),
                           ((a - 0.012, z0), (a, z1)), ((b, z0), (b + 0.012, z1))):
                m.box(f'bead{i}', (lo[0], -0.0045, lo[1]), (hi[0], 0.004, hi[1]), M_DOOR, bevel=0.0022 if hi[0] - lo[0] > 0.05 else 0.0, node='door', detail=1, collide=False)
    # fixing plates of the section hinges
    for k in (1, 2, 3):
        for x in (-W / 2 + 0.15, 0.012, W / 2 - 0.15):
            z = k * SH
            m.box('hingeplate', (x - 0.024, -0.0032, z - 0.044), (x + 0.024, 0.0025, z + 0.044), M_DOOR, bevel=0.0015, node='door', detail=1)
            for dz in (-0.03, 0.03):
                dome(m, 'hingescrew', (x, -0.003, z + dz), 0.0065, M_STEEL, node='door')
    # lift handle on two feet
    hz = 0.335
    for x in (-0.075, 0.075):
        m.lathe('handlefoot', (x, 0.012, hz), (0, -1, 0), [(0.016, 0.0), (0.016, 0.013), (0.010, 0.017), (0.008, 0.038), (0, 0.040)],
                M_STEEL, segs=12, node='door', collide=False)
    m.tube('handlebar', [(-0.098, -0.022, hz - 0.004), (-0.075, -0.027, hz), (-0.03, -0.030, hz), (0.03, -0.030, hz - 0.001), (0.075, -0.027, hz), (0.098, -0.022, hz - 0.003)],
           0.0085, M_STEEL, node='door', collide=False)
    # key lock: escutcheon, cylinder, slot
    lz = 0.965
    m.lathe('rose', (0.012 - 0.012, 0.0, lz), (0, -1, 0), [(0.030, 0.0), (0.029, 0.005), (0.022, 0.008), (0.0, 0.008)], M_STEEL, segs=18, node='door', collide=False)
    m.lathe('cylinder', (0.0, -0.007, lz), (0, -1, 0), [(0.013, 0.0), (0.0125, 0.008), (0.010, 0.010), (0.0, 0.010)], M_ZINC, segs=14, node='door', collide=False)
    m.box('keyslot', (-0.0012, -0.0178, lz - 0.0065), (0.0012, -0.0165, lz + 0.0055), M_DARK, bevel=0.0002, node='door', detail=2, collide=False)
    # two vents in the bottom section: a frame, three dark openings, slanted slats
    for i, (a, b) in enumerate((PANELS[0], PANELS[3])):
        cx, cz = (a + b) / 2 + (0.006 if i else -0.004), 0.205 + 0.004 * i
        vw, vh, f = 0.30, 0.092, 0.012
        ya, yb = -0.002, 0.012
        m.box(f'vtop{i}', (cx - vw / 2, ya, cz + vh / 2 - f), (cx + vw / 2, yb, cz + vh / 2), M_DOOR, bevel=0.0018, node='door')
        m.box(f'vbot{i}', (cx - vw / 2, ya, cz - vh / 2), (cx + vw / 2, yb, cz - vh / 2 + f), M_DOOR, bevel=0.0018, node='door')
        for j in range(4):
            x = cx - vw / 2 + f / 2 + j * (vw - f) / 3
            m.box(f'vside{i}', (x - f / 2, ya + 0.0003, cz - vh / 2 + f - 0.001), (x + f / 2, yb, cz + vh / 2 - f + 0.001), M_DOOR, bevel=0.0015, node='door', detail=1)
        m.box(f'vback{i}', (cx - vw / 2 + 0.004, 0.0100, cz - vh / 2 + 0.004), (cx + vw / 2 - 0.004, 0.0112, cz + vh / 2 - 0.004), M_DARK, bevel=0, node='door', collide=False)
        for j in range(4):
            z = cz - 0.028 + j * 0.018
            s = m.box(f'slat{i}', (cx - vw / 2 + f, 0.002, z), (cx + vw / 2 - f, 0.0085, z + 0.005), M_DOOR, bevel=0.0012, node='door', detail=1, collide=False)
    m.warp(sag, [s for s in m.solids])
    trim(m)


def trim(m):
    # trim (does not move): two jambs, header, a sloped drip cap
    for side, seed in ((-1, 0.0035), (1, -0.0025)):
        x = side * (W / 2 + 0.040)
        m.bar('jamb', [(x, -0.025, 0.004), (x + 0.003 * side, -0.025, 1.06), (x - 0.001, -0.025, H + 0.012)], 0.038, 0.100, M_TRIM,
              r=0.006, steps=5, bend=seed, bend_dir=(1, 0, 0))
        m.bar('stop', [(side * (W / 2 - 0.004), -0.013, 0.012), (side * (W / 2 - 0.004), -0.013, H + 0.012)], 0.012, 0.016, M_TRIM,
              r=0.004, steps=6, bend=0.002 * side, bend_dir=(1, 0, 0), collide=False)
    hz = H + 0.012 + 0.056
    m.bar('header', [(-W / 2 - 0.092, -0.026, hz), (W / 2 + 0.092, -0.026, hz - 0.002)], 0.040, 0.112, M_TRIM, r=0.006, steps=10,
          bend=0.004, bend_dir=(0, 0, -1))
    m.bar('dripcap', [(-W / 2 - 0.105, -0.036, hz + 0.066), (W / 2 + 0.105, -0.036, hz + 0.064)], 0.068, 0.018, M_TRIM, r=0.006, steps=10,
          bend=0.0045, bend_dir=(0, 0, -1))


HINGE = [(x, k * SH) for k in (1, 2, 3) for x in (-W / 2 + 0.15, 0.012, W / 2 - 0.15)]


def paint(c):
    x, y, z = xyz(c)
    door = c.of('section', 'back', 'end', 'rivet', 'hingeplate', 'vtop', 'vbot', 'vside', 'slat', 'bead')
    if c.of('keyslot', 'vback'):
        return
    if c.of('pane'):
        c.mix(np.clip((1 - sstep(PANE_Z[0], PANE_Z[0] + 0.07, z)) * 0.6 + sstep(0.6, 0.8, c.noise(0.02, 2)) * 0.15, 0, 1), DUST, rough=0.55)
        return
    if c.mat.startswith('seal'):
        c.mix(np.full(x.shape, 0.35), DUST * 0.5, rough=0.85)
        return
    if c.mat.startswith(('steelbare', 'zinc')):
        c.mix(sstep(0.45, 0.75, c.noise(0.012, 3)) * 0.6, srgb8(96, 86, 72), rough=0.6, metal=0.3)
        rustbloom(c, 0.55 * sstep(0.45, 0.7, c.noise(0.03, 4)), size=0.008)
        if c.of('handlebar'):   # hands keep the middle of the bar bright
            c.mix((1 - sstep(0.04, 0.085, np.abs(x))) * 0.8, srgb8(178, 174, 164), rough=0.24, metal=1.0)
        return
    fade(c, 0.04, 0.6)
    if door:
        # the last coat was rolled: passes of slightly different load, over older paint with broken edges
        lap = c.noise(0.20, 11, 2, (0.22, 1, 1.9)) - 0.5
        c.alb *= (1 + lap * 0.035)[..., None].astype(np.float32)
        c.rough += (lap * 0.12).astype(np.float32)
        c.h += (sstep(0.485, 0.50, c.noise(0.095, 12, 3)) * 0.00028).astype(np.float32)
        c.h += (sstep(0.56, 0.566, c.noise(0.024, 13, 3)) * 0.00016).astype(np.float32)
        c.h += (c.noise(0.0035, 14, 2) * 0.00012 * sstep(0.4, 0.7, c.noise(0.2, 15))).astype(np.float32)
        # two touch-up rectangles that do not quite match
        for (ax, az, wx, hz_, col) in ((-0.78, 1.36, 0.17, 0.085, srgb8(196, 194, 184)),):
            d = np.maximum(np.abs(x - ax) - wx, np.abs(z - az) - hz_) + (c.noise(0.02, 16) - 0.5) * 0.025
            c.mix((1 - sstep(-0.004, 0.004, d)) * 0.75 * (y < 0.03), col, rough=0.46)
        # dirt held on the panel ledges, in the joints and round the rivets
        front = y < 0.03
        k = np.clip((z // SH).astype(int), 0, N - 1)
        zl = z - LIFT - k * SH + SAG * np.clip(1 - (x / (W / 2)) ** 2, 0, 1)
        inpanel = sum(((x > a) & (x < b)).astype(np.float32) for a, b in PANELS)
        ledge = np.exp(-((zl - RAIL - 0.008) / 0.011) ** 2) * inpanel
        c.mix(ledge * (0.55 * (k == 0) + 0.12) * (0.4 + c.noise(0.05, 17)) * front, DIRT, rough=0.75)
        joint = np.exp(-(np.minimum(zl, SH - zl) / 0.010) ** 2)
        c.mix(joint * 0.6 * front, DIRT * 0.7, rough=0.8)
        # water off each section rail carries dirt a short way down
        under = np.exp(-np.maximum(SH - zl, 0) / 0.045) * sstep(0.45, 0.75, c.noise(0.04, 38, 3, (1, 1, 0.15))) * (zl > SH * 0.6)
        c.mix(under * 0.35 * front, DIRT, rough=0.7)
        for a, b in PANELS:
            for sx in (a + 0.015, b - 0.02):
                for kk in (0, 1, 2, 3):
                    c.mix(streak(c, sx, kk * SH + RAIL, 0.012, 0.055, 18) * (0.28 if kk == 0 else 0.07) * front, DIRT)
        grime(c, 1.0, 0.34)
        # hands: round the handle and the lock, and the leading edge
        hand = c.near((0.02, 0.0, 0.34), 0.17, 0.7, 19) + c.near((0.02, 0.0, 0.98), 0.075, 0.7, 20)
        c.mix(hand * 0.38 * front, srgb8(96, 88, 76), rough=0.34)
        # scuffs from feet and bins low down
        for k_, (sx, sz, ang) in enumerate(((-0.95, 0.19, 0.12), (-0.62, 0.11, -0.3), (0.52, 0.15, 0.06), (0.66, 0.24, -0.12), (-0.2, 0.07, 0.04))):
            u = (x - sx) * math.cos(ang) + (z - sz) * math.sin(ang)
            v = -(x - sx) * math.sin(ang) + (z - sz) * math.cos(ang)
            line = (1 - sstep(0.001, 0.0045, np.abs(v + (c.noise(0.03, 26 + k_) - 0.5) * 0.008))) * (1 - sstep(0.04, 0.12, np.abs(u)))
            c.mix(line * 0.5 * front, srgb8(70, 66, 60), rough=0.6)
        # paint knocked off along the bottom and by the dent
        low = 1 - sstep(0.02, 0.17, z)
        dent = c.near((DENT[0] + 0.03, 0.02, DENT[1] + 0.01), 0.10, 0.6, 22)
        chips(c, (low * sstep(0.46, 0.62, c.noise(0.13, 24)) + dent * 0.9) * front, size=0.022, old=srgb8(150, 142, 122))
        c.mix(dent * 0.18, DIRT)
        # rust: bottom edge, and under each hinge plate. Nowhere else.
        edge = (1 - sstep(0.012, 0.075 + 0.07 * c.noise(0.11, 30), z)) * sstep(0.40, 0.62, c.noise(0.16, 31))
        rustbloom(c, edge * front, size=0.030)
        c.mix(np.exp(-((z - 0.014) / 0.016) ** 2) * sstep(0.35, 0.6, c.noise(0.07, 37)) * 0.55 * front, srgb8(112, 72, 46), rough=0.65)
        c.mix(streak(c, -0.92, 0.012, 0.02, 0.02) * 0.0, DIRT)
        for i, (hx, hz_) in enumerate(HINGE):
            strength = (0.95, 0.35, 0.75, 0.5, 0.2, 0.9, 0.55, 0.3, 0.65)[i]
            near = c.near((hx, 0.0, hz_ - 0.035), 0.055, 0.7, 32 + i)
            rustbloom(c, near * strength * front, size=0.011, seed=62)
            run = streak(c, hx - 0.008 + 0.016 * (i % 2), hz_ - 0.04, 0.020, 0.10 + 0.16 * strength, 40 + i)
            c.mix(run * 0.55 * strength * front, srgb8(146, 90, 46), rough=0.62)
        bleed = c.near((1.06, 0.0, 0.93), 0.17, 0.8, 55, (1.3, 1, 0.8)) * front * (z < 2 * SH + LIFT)
        c.mix(bleed * 0.45 * (0.5 + c.noise(0.06, 56)), srgb8(148, 112, 76), rough=0.6)
        for i, sx in enumerate((-1.175, -0.585, 0.01, 0.6, 1.17)):
            for kk in (1, 2, 3):
                c.mix(streak(c, sx + 0.003 * kk, kk * SH - 0.03, 0.006, 0.05 + 0.03 * ((i + kk) % 3), 57 + i) * 0.45 * front, srgb8(112, 90, 68))
        if c.of('slat', 'vtop', 'vbot', 'vside'):
            c.mix(sstep(0.3, 0.8, c.noise(0.01, 50)) * 0.45, DIRT, rough=0.75)
    else:   # trim boards
        dust(c, 0.75)
        grime(c, 1.25, 0.36)
        c.h += (sstep(0.55, 0.565, c.noise(0.03, 51, 3, (3, 3, 0.4))) * 0.0002).astype(np.float32)
        foot = 1 - sstep(0.03, 0.30, z)
        chips(c, foot, size=0.012, old=srgb8(132, 122, 102))
        chips(c, c.near((-1.27, -0.04, 1.0), 0.09, 0.6, 52) + c.near((1.27, -0.04, 0.55), 0.06, 0.6, 53), size=0.009)
        for sx in (-0.95, -0.2, 0.55, 1.18):
            c.mix(streak(c, sx, H + 0.13, 0.016, 0.11, 54) * 0.45, DIRT)


parts = [dict(id='door', motion=dict(type='slide', offset=[0, 0.062, 2.10]), nodes=['door'], handle=[0.0, -0.030, 0.335],
              prompt='Lift garage door', seconds=4.0, collider=True, drives=[], opened_by='hand', locked=False)]
box = [((-1.262 - 0.05, -0.045, 0.0), (-W / 2, -0.004, 2.25)), ((W / 2, -0.045, 0.0), (1.312, -0.004, 2.25)),
       ((-1.325, -0.07, 2.14), (1.325, -0.004, 2.27)), ((-W / 2, 0.0, 0.0), (W / 2, 0.045, H + LIFT))]

if __name__ == '__main__':
  run('garage_door', [spec('garage_door', make, paint, box,
    'modelled from scratch: four pressed sections with four panels each, one dented panel with a crease, sagging middle; grey coat over older paint',
    dict(leaf='2.44 x 2.13 m, refs/REFS.md [E]', panels='4 across, 4 high; widths of stiles and rails chosen, not found', thickness='0.045 m, not found', trim='0.10 m jambs, 0.112 m header, not found',
         vents='0.30 x 0.09 m, read by eye against a licensed photo (refs c_details crop1659)'),
    dict(sag_mm=7, skew_mm_over_width=4, jamb_bow_mm=[3.5, 2.5], header_sag_mm=4, sheet_wave_mm=1.6, dent_mm=20, crease_mm=6),
    'door.py', 'floor centre; the face of the leaf is at z = 0 in GLB, trim stands 45 mm proud (+Z)', parts=parts,
    extra=dict(motion_note='one rigid part that slides up and 62 mm back; the curved track of a real sectional door is not modelled'), scans=['rust'])])
