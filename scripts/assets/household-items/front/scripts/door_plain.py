"""One-piece tilt-up garage door: framed plywood, tall panels. blender -b ... --python door_plain.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *
import door as D

W, H = D.W, D.H
PLY, FR, STEEL, DARK, ZINC, SEAL = 'ply:wood', 'door:painted-metal', 'steelbare:metal', 'dark:painted-metal', 'zinc:metal', 'seal:rubber'
XS = [-W / 2 + 0.055, -0.605, 0.004, 0.612, W / 2 - 0.055]     # stile centres
ZMID = 1.555


def make(m):
    m.node('door', (0, 0, 0))
    bow = lambda X, Z: 0.012 + 0.0022 * np.sin(X * 3.1 + 0.4) * np.sin(Z * 2.3) + 0.0007 * np.sin(Z * 31 + X * 3)
    m.sheet('ply', np.linspace(-W / 2, W / 2, 41), np.linspace(0.004, H, 33), bow, PLY, node='door', smooth=60.0)
    m.sheet('back', np.linspace(-W / 2, W / 2, 5), [0.004, H], lambda X, Z: np.full_like(X, 0.043), FR, node='door', back=True, k=0.2)
    for side in (-1, 1):
        m.bar('end', [(side * (W / 2 - 0.004), 0.027, 0.004), (side * (W / 2 - 0.004), 0.027, H)], 0.034, 0.008, FR, node='door', collide=False, k=0.4, detail=1)
    for i, x in enumerate(XS):
        w = 0.11 if i in (0, 4) else 0.088
        m.bar('stile', [(x, 0.004, 0.006), (x + (0.002 if i == 1 else -0.001), 0.004, H - 0.002)], 0.017, w, FR, r=0.003, steps=8,
              bend=(0.0024, -0.0012, 0.0016, -0.002, 0.001)[i], bend_dir=(1, 0, 0), node='door')
    for i in range(4):
        a = XS[i] + (0.055 if i == 0 else 0.044) - 0.001
        b = XS[i + 1] - (0.055 if i == 3 else 0.044) + 0.001
        for z, h in ((0.075, 0.138), (ZMID, 0.088), (H - 0.058, 0.108)):
            m.bar('rail', [(a, 0.0042, z + 0.001 * (i - 1.5)), (b, 0.0042, z - 0.001 * (i - 1.5))], 0.0166, h, FR, r=0.003, steps=4, node='door')
    rng = np.random.default_rng(8)
    for x in XS:
        for z in (0.04, 0.12, 0.6, 1.05, ZMID, 1.9, H - 0.04):
            dome(m, 'nail', (x + rng.uniform(-0.012, 0.012), -0.0044, z + rng.uniform(-0.01, 0.01)), 0.0055, FR, node='door', segs=6)
    hz = 0.33
    for x in (-0.23, -0.09):
        m.lathe('handlefoot', (x, 0.012, hz), (0, -1, 0), [(0.015, 0), (0.009, 0.012), (0.008, 0.038), (0, 0.040)], STEEL, segs=12, node='door', collide=False)
    m.tube('handlebar', [(-0.25, -0.022, hz), (-0.23, -0.027, hz), (-0.16, -0.030, hz), (-0.09, -0.027, hz), (-0.07, -0.022, hz)], 0.0085, STEEL, node='door', collide=False)
    lz = 0.98
    m.lathe('rose', (0.004, -0.004, lz), (0, -1, 0), [(0.030, 0), (0.029, 0.005), (0.022, 0.008), (0, 0.008)], STEEL, segs=18, node='door', collide=False)
    m.lathe('cylinder', (0.004, -0.011, lz), (0, -1, 0), [(0.013, 0), (0.0125, 0.008), (0.01, 0.01), (0, 0.01)], ZINC, segs=14, node='door', collide=False)
    m.box('keyslot', (0.0028, -0.0218, lz - 0.0065), (0.0052, -0.0205, lz + 0.0055), DARK, bevel=0.0002, node='door', detail=2, collide=False)
    for i, cx in enumerate((-0.915, 0.918)):
        cz, vw, vh = 0.27 + 0.006 * i, 0.26, 0.095
        m.box(f'vback{i}', (cx - vw / 2 + 0.008, 0.0062, cz - vh / 2 + 0.008), (cx + vw / 2 - 0.008, 0.0085, cz + vh / 2 - 0.008), DARK, bevel=0, node='door', collide=False)
        for nm, lo, hi in (('vtop', (-vw / 2, vh / 2 - 0.012), (vw / 2, vh / 2)), ('vbot', (-vw / 2, -vh / 2), (vw / 2, -vh / 2 + 0.012)),
                           ('vside', (-vw / 2, -vh / 2 + 0.011), (-vw / 2 + 0.012, vh / 2 - 0.011)), ('vsider', (vw / 2 - 0.012, -vh / 2 + 0.011), (vw / 2, vh / 2 - 0.011))):
            m.box(f'{nm}{i}', (cx + lo[0], -0.002, cz + lo[1]), (cx + hi[0], 0.012, cz + hi[1]), FR, bevel=0.0018, node='door')
        for j in range(4):
            z = cz - 0.028 + j * 0.018
            m.box(f'slat{i}', (cx - vw / 2 + 0.012, 0.0, z), (cx + vw / 2 - 0.012, 0.0065, z + 0.005), FR, bevel=0.0012, node='door', detail=1, collide=False)
    m.bar('bottomseal', [(-W / 2, 0.022, -0.002), (W / 2, 0.022, -0.002)], 0.032, 0.012, SEAL, r=0.005, node='door', steps=8, collide=False)
    m.warp(D.sag, [s for s in m.solids])
    D.trim(m)


def paint(c):
    x, y, z = xyz(c)
    if c.of('keyslot', 'vback'):
        return
    if c.of('jamb', 'stop', 'header', 'dripcap') or c.mat.startswith(('seal', 'steelbare', 'zinc')):
        D.paint(c)
        return
    front = y < 0.03
    fade(c, 0.035, 0.6)
    lap = c.noise(0.2, 11, 2, (1.8, 1, 0.22)) - 0.5        # brush passes run with the grain
    c.alb *= (1 + lap * 0.04)[..., None].astype(np.float32)
    c.rough += (lap * 0.12).astype(np.float32)
    zl = z - D.LIFT + D.SAG * np.clip(1 - (x / (W / 2)) ** 2, 0, 1)
    if c.of('ply'):
        crack = (1 - sstep(0.003, 0.009, np.abs(c.noise(0.09, 3, 3, (2.5, 1, 0.12)) - 0.5))) * sstep(0.55, 0.66, c.noise(0.2, 4))     # weather checks in the grain
        c.h -= (crack * 0.0004).astype(np.float32)
        c.mix(crack * 0.35 * front, DIRT)
        for edge in (0.144, ZMID + 0.044):                  # water sits on the rails
            c.mix(np.exp(-((zl - edge - 0.006) / 0.012) ** 2) * (0.55 if edge < 1 else 0.2) * front, DIRT, rough=0.75)
        for i, sx in enumerate((-0.9, -0.33, 0.29, 0.84)):
            c.mix(streak(c, sx, ZMID - 0.044, 0.03, 0.13 + 0.03 * i, 21 + i) * 0.20 * front, DIRT)
    grime(c, 1.0, 0.30)
    hand = c.near((-0.16, 0.0, 0.325), 0.11, 0.9, 19, (1, 1, 2.2)) * sstep(0.35, 0.65, c.noise(0.012, 27)) + c.near((0.004, 0.0, 0.98), 0.075, 0.7, 20)
    c.mix(hand * 0.40 * front, srgb8(98, 90, 78), rough=0.34)
    low = 1 - sstep(0.02, 0.18, z)
    chips(c, low * sstep(0.44, 0.6, c.noise(0.13, 24)) * front, size=0.022, old=srgb8(150, 142, 122))
    rustbloom(c, (1 - sstep(0.012, 0.06 + 0.05 * c.noise(0.11, 30), z)) * sstep(0.46, 0.66, c.noise(0.16, 33)) * front, size=0.025)
    if c.of('nail'):
        rustbloom(c, sstep(0.55, 0.62, c.noise(0.3, 40)) * np.ones_like(x), size=0.004)
    for i, (nx, nz) in enumerate(((XS[1], 0.6), (XS[3], 0.12), (XS[0], 1.05))):
        c.mix(streak(c, nx, nz, 0.008, 0.11, 50 + i) * 0.4 * front, srgb8(140, 92, 54))


box = [D.box[0], D.box[1], D.box[2], ((-W / 2, -0.004, 0.0), (W / 2, 0.045, H + D.LIFT))]
if __name__ == '__main__':
    run('garage_door_plain', [spec('garage_door_plain', make, paint, box,
        'modelled from scratch: one-piece tilt-up door, plywood with applied stiles and rails giving tall flat panels, two vents, neutral pale paint',
        dict(leaf='2.44 x 2.13 m (8 x 7 ft), refs/REFS.md [E] https://www.homedepot.com/c/ab/what-are-the-standard-garage-door-sizes/9ba683603be9fa5395fab901c8f64dae',
             boards='stile and rail widths chosen; layout follows the tall flat panels of refs a_fronts l78671729 (there a hinged pair, look only)'),
        dict(sag_mm=7, stile_bow_mm=[2.4, -1.2, 1.6, -2, 1], ply_wave_mm=2.2),
        'door_plain.py', 'floor centre; the face of the leaf is at z = 0 in GLB, trim stands 45 mm proud (+Z)', parts=D.parts,
        extra=dict(motion_note='one rigid part that slides up and back, same as garage_door; the tilting arc is not modelled', tint='paint is neutral pale; multiply by the house colour'), scans=['rust'])])
