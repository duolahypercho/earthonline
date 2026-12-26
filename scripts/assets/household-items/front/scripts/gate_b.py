"""Second entry gate: pale paint, upright bars and pairs of scrolls, no kick plate. Same leaf, hinge and lock
positions as entry_gate. blender -b ... --python gate_b.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *
import gate as G

M, B, S_, K = 'cream:painted-metal', 'brass:metal', 'steelbare:metal', 'dark:painted-metal'
LW, Z0, Z1, HX, LOCK = G.LW, G.Z0, G.Z1, G.HX, G.LOCK
inner = LW / 2 - 0.036
BAR_X = [-inner + 0.075, -0.185, 0.0, 0.185, inner - 0.075]


def scroll(m, x, z, sx, sz, r, name):
    """a forged C: from the centre bar out and curled back on itself."""
    pts = [(x + sx * 0.008, 0, z)]
    cx, cz = x + sx * r * 1.05, z + sz * r * 1.5
    pts += [(x + sx * r * 0.5, 0, z + sz * r * 0.45), (x + sx * r * 1.55, 0, z + sz * r * 0.85)]
    for i, t in enumerate(np.linspace(0, 1.55 * 2 * math.pi, 26)):
        rr = r * (1 - 0.66 * t / (1.55 * 2 * math.pi))
        pts.append((cx + sx * rr * math.cos(t), 0, cz + sz * rr * math.sin(t)))
    m.tube(name, pts, 0.0060, M, segs=6, node='leaf', collide=False, caps=False, detail=0)


def make(m):
    rng = np.random.default_rng(31)
    m.node('leaf', (HX, 0.026, 0.0))
    for side in (-1, 1):
        x = side * 0.487
        m.bar('post', [(x, 0, 0.004), (x - 0.0012 * side, 0, 2.31)], 0.040, 0.040, M, r=0.004, steps=5, bend=0.0018, bend_dir=(1, 0, 0))
        m.box('footplate', (x - 0.034, -0.034, 0.0), (x + 0.034, 0.034, 0.008), M, bevel=0.0015)
        for z in (0.55, 1.65):
            m.box('walltab', (x + 0.019 * side, -0.014, z - 0.025), (x + 0.040 * side, 0.014, z + 0.025), M, bevel=0.0012, detail=1)
    m.bar('head', [(-0.467, 0, 2.289), (0.467, 0, 2.2885)], 0.040, 0.040, M, r=0.004, steps=4)
    for x in (-LW / 2 + 0.019, LW / 2 - 0.019):
        m.bar('stile', [(x, 0, Z0), (x, 0, Z1)], 0.032, 0.038, M, r=0.0035, steps=8, bend=0.0014, bend_dir=(1, 0, 0), node='leaf')
    for z, h in ((0.045, 0.045), (0.200, 0.022), (1.055, 0.022), (2.085, 0.022), (2.222, 0.046)):
        m.bar('rail', [(-inner, 0, z), (inner, 0, z + 0.0006)], 0.030, h, M, r=0.0032, steps=6, bend=0.0012, bend_dir=(0, 0, -1), node='leaf')
    for i, x in enumerate(BAR_X):
        m.bar(f'bar{i}', [(x + rng.uniform(-0.002, 0.002), 0, 0.062), (x + rng.uniform(-0.002, 0.002), 0, 2.205)], 0.0125, 0.0125, M, r=0.0022, n=1,
              steps=10, bend=0.009 if i == 1 else rng.uniform(-0.0016, 0.0016), bend_dir=(1, 0.2, 0), node='leaf', caps=False)
    # pairs of scrolls on the middle and outer bars, mirrored about each height
    for bx, zs, r in ((0.0, (0.47, 0.79, 1.36, 1.72), 0.052), (-0.185, (0.63, 1.54), 0.036), (0.185, (0.63, 1.54), 0.036)):
        for j, z in enumerate(zs):
            for sx in (-1, 1):
                if abs(z - LOCK[1]) < 0.2 and bx:
                    continue
                if sx > 0:
                    m.box('tie', (bx - 0.014, -0.010, z - 0.012), (bx + 0.014, 0.010, z + 0.012), M, bevel=0.003, node='leaf', detail=1, collide=False)
                scroll(m, bx, z + rng.uniform(-0.004, 0.004), sx, -1 if j % 2 else 1, r * rng.uniform(0.95, 1.05), 'scroll')
    for x in BAR_X:
        for z in (0.2, 1.055, 2.085):
            m.box('collar', (x - 0.011, -0.011, z - 0.016), (x + 0.011, 0.011, z + 0.016), M, bevel=0.003, node='leaf', detail=1, collide=False)
    lx, lz = LOCK
    m.box('lockbox', (lx - 0.062, -0.030, lz - 0.072), (lx + 0.070, 0.030, lz + 0.072), M, bevel=0.004, node='leaf')
    m.lathe('cylinder', (lx + 0.022, -0.030, lz + 0.032), (0, -1, 0), [(0.018, 0), (0.016, 0.008), (0.010, 0.010), (0, 0.011)], B, segs=16, node='leaf', collide=False)
    m.box('keyway', (lx + 0.021, -0.0418, lz + 0.026), (lx + 0.023, -0.0408, lz + 0.038), K, bevel=0.0002, node='leaf', detail=2, collide=False)
    m.lathe('knobstem', (lx - 0.015, -0.030, lz - 0.030), (0, -1, 0), [(0.014, 0), (0.008, 0.006), (0.008, 0.024), (0, 0.024)], S_, segs=12, node='leaf', collide=False)
    m.lathe('knob', (lx - 0.015, -0.052, lz - 0.030), (0, -1, 0), [(0.008, 0), (0.023, 0.008), (0.027, 0.020), (0.022, 0.031), (0, 0.034)], B, segs=18, node='leaf', collide=False)
    for z in (0.26, 1.18, 2.05):
        m.lathe('pin', (HX, 0.026, z - 0.052), (0, 0, 1), [(0, 0), (0.0095, 0.002), (0.0095, 0.104), (0.0055, 0.108), (0.006, 0.116), (0, 0.118)], M, segs=10, collide=False)
        m.box('fstrap', (HX - 0.0135, 0.014, z - 0.040), (HX - 0.0095, 0.030, z), M, bevel=0.001, collide=False)
        m.box('lstrap', (HX + 0.010, 0.017, z + 0.004), (HX + 0.040, 0.024, z + 0.044), M, bevel=0.0012, node='leaf', collide=False)


def paint(c):
    x, y, z = xyz(c)
    if c.of('keyway'):
        return
    if c.mat.startswith(('brass', 'steelbare')):
        G.paint(c)
        return
    fade(c, 0.05, 0.3)
    c.h += ((c.noise(0.004, 6, 2, (4, 4, 0.25)) - 0.5) * 0.00012).astype(np.float32)
    c.h += (sstep(0.62, 0.66, c.noise(0.008, 7, 3, (1.4, 1.4, 0.4))) * 0.00024).astype(np.float32)
    dust(c, 0.6)
    grime(c, 0.8, 0.24)
    c.mix(sstep(0.3, 0.9, -c.N[..., 2]) * 0.3, DIRT)                       # soot under rails and curls
    hand = c.near((LOCK[0] - 0.02, -0.04, LOCK[1] - 0.03), 0.14, 0.7, 8) + c.near((0.39, -0.02, 1.28), 0.11, 0.8, 9)
    c.mix(hand * 0.45, srgb8(120, 110, 94), rough=0.28)
    chips(c, c.near((LOCK[0] + 0.01, -0.035, LOCK[1] + 0.02), 0.085, 0.8, 10), old=srgb8(70, 66, 62), size=0.005, deep=False)
    foot = (1 - sstep(0.0, 0.13, z)) * (0.3 + 0.7 * sstep(0.35, 0.65, c.noise(0.05, 13)))
    trap = (np.exp(-((z - 0.072) / 0.012) ** 2) + 0.6 * np.exp(-((z - 0.215) / 0.008) ** 2)) * sstep(0.45, 0.68, c.noise(0.06, 14))
    joints = sum(c.near((bx, 0, bz), 0.022, 0.6, 15) * (((i * 7 + j * 3) % 5) < 2) for i, bx in enumerate(BAR_X) for j, bz in enumerate((0.2, 1.055, 2.085)))
    rustbloom(c, foot + trap + joints * 0.8, size=0.010)
    for i, bx in enumerate(BAR_X):
        c.mix(streak(c, bx, 0.188, 0.008, 0.09, 30 + i) * 0.45, srgb8(140, 96, 60), rough=0.6)


parts = G.parts
if __name__ == '__main__':
    run('entry_gate_b', [spec('entry_gate_b', make, paint, G.box,
        'modelled from scratch: pale painted gate, five upright bars with forged scroll pairs, no kick plate, small lock box, three hinges',
        dict(leaf_width='0.91 m, same as entry_gate (36 in exterior door, refs/REFS.md [C])', height='2.31 m overall, same frame as entry_gate',
             pattern='scroll gate after refs a_fronts c66732937 and lR2 (look only); manufacturer size for gate sections not found'),
        dict(post_bow_mm=1.8, rail_sag_mm=1.2, bent_bar_mm=9),
        'gate_b.py', 'floor centre; leaf hinge line at x = %.3f, z = -0.026 (GLB), it swings inward' % HX, parts=parts,
        extra=dict(tint='paint is neutral pale; multiply by the house colour'), scans=['rust'])])
