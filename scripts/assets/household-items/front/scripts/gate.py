"""Steel entry gate: frame (body) and leaf (hinged). blender -b ... --python gate.py"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import *

M, B, S_, K = 'iron:painted-metal', 'brass:metal', 'steelbare:metal', 'dark:painted-metal'
LW, Z0, Z1 = 0.91, 0.022, 2.245                    # leaf width (given), bottom and top
HX = -LW / 2 - 0.009                               # hinge line
LOCK = (0.335, 1.055)
NB = 11


def make(m):
    m.node('leaf', (HX, 0.0, 0.0))
    rng = np.random.default_rng(12)
    # fixed frame: two posts, a head rail, foot plates with bolts
    for side in (-1, 1):
        x = side * 0.487
        m.bar('post', [(x, 0, 0.004), (x + 0.0015 * side, 0, 2.31)], 0.040, 0.040, M, r=0.004, steps=6, bend=0.0022 * side, bend_dir=(1, 0, 0))
        m.box('footplate', (x - 0.034, -0.034, 0.0), (x + 0.034, 0.034, 0.008), M, bevel=0.0015)
        for dy in (-0.022, 0.022):
            dome(m, 'anchor', (x + 0.022 * side, dy, 0.008), 0.0085, M, axis=(0, 0, 1), detail=1, segs=6)
        for z in (0.55, 1.65):
            m.box('walltab', (x + 0.019 * side, -0.014, z - 0.025), (x + 0.040 * side, 0.014, z + 0.025), M, bevel=0.0012, detail=1)
    m.bar('head', [(-0.467, 0, 2.289), (0.467, 0, 2.288)], 0.040, 0.040, M, r=0.004, steps=6, bend=0.0015, bend_dir=(0, 0, -1))
    m.box('stop', (0.458, 0.016, 0.95), (0.470, 0.030, 1.20), M, bevel=0.0012)
    # leaf frame
    for x in (-LW / 2 + 0.019, LW / 2 - 0.019):
        m.bar('stile', [(x, 0, Z0), (x, 0, Z1)], 0.032, 0.038, M, r=0.0035, steps=8, bend=0.0016, bend_dir=(1, 0, 0), node='leaf')
    inner = LW / 2 - 0.036
    for z, h in ((0.045, 0.045), (0.445, 0.038), (0.965, 0.030), (1.150, 0.030), (1.985, 0.028), (2.222, 0.046)):
        m.bar('rail', [(-inner, 0, z), (inner, 0, z - 0.0008)], 0.030, h, M, r=0.0032, steps=6, bend=0.0014, bend_dir=(0, 0, -1), node='leaf')
    # upright bars, above the kick plate; each a little out of true, one knocked
    for i in range(NB):
        x = -inner + (i + 1) * 2 * inner / (NB + 1)
        jit = rng.uniform(-0.0022, 0.0022)
        by = rng.uniform(-0.0025, 0.0025)
        kn = 0.012 if i == 7 else -0.0075 if i == 2 else rng.uniform(-0.0018, 0.0018)
        for k, (a, b) in enumerate(((0.462, 0.952), (1.163, 1.973), (1.997, 2.202))):
            m.bar(f'bar{i}', [(x + jit, by * 0.3, a), (x - jit, by * 0.3, b)], 0.0125, 0.0125, M, r=0.0022, n=1,
                  steps=6 if k < 2 else 1, bend=kn if k < 2 else 0.0, bend_dir=(1, 0.3, 0), node='leaf', collide=k == 1, caps=False)
    # rings in the top band
    for i in range(NB + 1):
        x = -inner + (i + 0.5) * 2 * inner / (NB + 1)
        a = np.linspace(0, 2 * math.pi, 15)
        m.tube('ring', [(x + 0.022 * math.cos(t), 0, 2.093 + 0.094 * 0.5 * math.sin(t) * 1.8) for t in a], 0.0045, M, segs=6, node='leaf', collide=False, detail=1, caps=False)
    # kick plate, both faces, dented low down
    def dents(X, Z):
        y = 0.006 * np.exp(-(((X + 0.12) / 0.10) ** 2 + ((Z - 0.19) / 0.07) ** 2))
        y += 0.0035 * np.exp(-(((X - 0.22) / 0.05) ** 2 + ((Z - 0.12) / 0.04) ** 2))
        y += 0.0014 * np.sin(X * 9 + 1) * np.sin(Z * 11)
        return y
    xs, zs = np.linspace(-inner - 0.004, inner + 0.004, 25), np.linspace(0.062, 0.430, 13)
    m.sheet('kick', xs, zs, lambda X, Z: -0.006 + dents(X, Z), M, node='leaf', collide=True)
    m.sheet('kickback', xs[::4], zs[::4], lambda X, Z: np.full_like(X, 0.009), M, node='leaf', back=True, k=0.4)
    m.bar('kickbead', [(-inner, -0.011, 0.245), (inner, -0.011, 0.244)], 0.006, 0.014, M, r=0.002, node='leaf', steps=6, bend=0.001, collide=False, detail=1)
    # mail band: plate across the middle with a hooded slot (USPS minimum opening 38 x 178 mm)
    m.box('mailband', (-inner, -0.009, 0.978), (inner, 0.009, 1.137), M, bevel=0.002, node='leaf')
    mx, mz = -0.085, 1.062
    for nm, lo, hi in (('slot_top', (-0.125, mz + 0.021), (0.125, mz + 0.033)), ('slot_bot', (-0.125, mz - 0.033), (0.125, mz - 0.021)),
                       ('slot_l', (-0.125, mz - 0.022), (-0.102, mz + 0.022)), ('slot_r', (0.102, mz - 0.022), (0.125, mz + 0.022))):
        m.box(nm, (mx + lo[0], -0.017, lo[1]), (mx + hi[0], -0.008, hi[1]), M, bevel=0.0022, node='leaf', collide=False)
    m.box('slothole', (mx - 0.102, -0.0098, mz - 0.021), (mx + 0.102, -0.0086, mz + 0.021), K, bevel=0, node='leaf', collide=False)
    flap = m.box('flap', (mx - 0.100, -0.0155, mz - 0.019), (mx + 0.100, -0.0130, mz + 0.021), M, bevel=0.0009, node='leaf', collide=False)
    m.turn(flap, (1, 0, 0), -7.0, (mx, -0.014, mz + 0.021))
    for dx in (-0.115, 0.115):
        dome(m, 'slotscrew', (mx + dx, -0.017, mz), 0.0055, S_, node='leaf')
    # lock box with keyed cylinder, knob and a guard lip
    lx, lz = LOCK
    m.box('lockbox', (lx - 0.075, -0.034, lz - 0.090), (lx + 0.075, 0.034, lz + 0.088), M, bevel=0.0045, node='leaf')
    m.box('guard', (lx + 0.068, -0.030, lz - 0.115), (lx + 0.083, -0.012, lz + 0.115), M, bevel=0.003, node='leaf', collide=False)
    m.lathe('collar', (lx + 0.022, -0.034, lz + 0.040), (0, -1, 0), [(0.022, 0), (0.021, 0.006), (0.016, 0.009), (0, 0.009)], S_, segs=18, node='leaf', collide=False)
    m.lathe('cylinder', (lx + 0.022, -0.042, lz + 0.040), (0, -1, 0), [(0.011, 0), (0.0105, 0.006), (0, 0.007)], B, segs=14, node='leaf', collide=False)
    m.box('keyway', (lx + 0.021, -0.0497, lz + 0.034), (lx + 0.023, -0.0486, lz + 0.046), K, bevel=0.0002, node='leaf', detail=2, collide=False)
    m.lathe('knobstem', (lx - 0.015, -0.034, lz - 0.040), (0, -1, 0), [(0.016, 0), (0.008, 0.006), (0.008, 0.026), (0, 0.026)], S_, segs=12, node='leaf', collide=False)
    m.lathe('knob', (lx - 0.015, -0.058, lz - 0.040), (0, -1, 0), [(0.008, 0), (0.024, 0.008), (0.029, 0.022), (0.024, 0.033), (0, 0.036)], B, segs=18, node='leaf', collide=False)
    for dx in (-0.055, 0.055):
        for dz in (-0.066, 0.066):
            dome(m, 'boxscrew', (lx + dx, -0.034, lz + dz), 0.0055, M, node='leaf')
    # three hinges: the pin and the frame strap are fixed, the leaf strap turns
    for z in (0.26, 1.18, 2.05):
        m.lathe('pin', (HX, 0.026, z - 0.052), (0, 0, 1), [(0, 0), (0.0095, 0.002), (0.0095, 0.104), (0.0055, 0.108), (0.006, 0.116), (0, 0.118)], M, segs=12, collide=False)
        m.box('fstrap', (HX - 0.0135, 0.014, z - 0.040), (HX - 0.0095, 0.030, z + 0.000), M, bevel=0.001, collide=False)
        m.box('lstrap', (HX + 0.0100, 0.017, z + 0.004), (HX + 0.040, 0.024, z + 0.044), M, bevel=0.0012, node='leaf', collide=False)
    # weld beads where the low rails meet the stiles
    for x in (-inner, inner):
        for z in (0.045, 0.445, 0.965, 1.150, 2.222):
            m.tube('weld', [(x, -0.016, z - 0.017), (x + 0.001, -0.017, z), (x, -0.016, z + 0.017)], 0.0035, M, segs=5, node='leaf', detail=2, collide=False, caps=False)


def paint(c):
    x, y, z = xyz(c)
    if c.of('keyway', 'slothole'):
        return
    if c.mat.startswith('brass'):
        worn = sstep(0.35, 0.7, c.noise(0.012, 2))
        c.mix((1 - worn) * 0.75, srgb8(82, 68, 46), rough=0.6, metal=0.6)
        c.mix(c.near((LOCK[0] - 0.015, -0.094, LOCK[1] - 0.040), 0.03, 0.4, 3) * 0.8, srgb8(186, 158, 100), rough=0.22)
        return
    if c.mat.startswith('steelbare'):
        c.mix(sstep(0.4, 0.75, c.noise(0.01, 4)) * 0.6, srgb8(92, 82, 68), rough=0.6, metal=0.4)
        return
    fade(c, 0.22, 0.28)
    brushed_coat(c)
    sunchalk(c, 2.2)
    if c.of('bar4'):     # one bar painted again later: fresh, glossy, a shade off
        c.alb[:] = srgb8(26, 34, 32)
        c.rough[:] = 0.22
    c.alb += (sstep(0.55, 0.75, c.noise(0.05, 5)) * 0.012 * sstep(0.2, 0.9, c.N[..., 1] * -1))[..., None]      # chalking on the street face
    # brush marks and drips from repainting
    c.h += ((c.noise(0.004, 6, 2, (4, 4, 0.25)) - 0.5) * 0.00012).astype(np.float32)
    c.h += (sstep(0.62, 0.66, c.noise(0.008, 7, 3, (1.4, 1.4, 0.4))) * 0.00022).astype(np.float32)
    dust(c, 0.6)
    grime(c, 0.9, 0.22)
    hand = c.near((LOCK[0] - 0.02, -0.04, LOCK[1] - 0.03), 0.14, 0.7, 8) + c.near((0.39, -0.02, 1.28), 0.11, 0.8, 9)
    c.mix(hand * 0.30, srgb8(88, 82, 72), rough=0.24)
    # polished to steel where the hand grabs and keys scrape
    chips(c, c.near((LOCK[0] + 0.01, -0.035, LOCK[1] + 0.02), 0.085, 0.8, 10) + c.near((0.437, -0.02, 1.30), 0.10, 0.8, 11),
          old=BARE, size=0.004, deep=False)
    low = 1 - sstep(0.03, 0.20, z)
    chips(c, low + 0.5 * c.near((-0.12, -0.01, 0.19), 0.1, 0.5, 12), old=srgb8(84, 80, 74), size=0.008)
    # rust: feet, the bottom of the kick plate, the trapped water on the low rails
    foot = (1 - sstep(0.0, 0.085, z)) * (0.3 + 0.7 * sstep(0.35, 0.65, c.noise(0.05, 13)))
    trap = np.exp(-((z - 0.072) / 0.012) ** 2) * sstep(0.42, 0.66, c.noise(0.06, 14))
    weld = sum(c.near((sx, -0.016, sz), 0.028, 0.6, 15 + i) for i, (sx, sz) in enumerate(((-0.42, 0.045), (0.42, 0.045), (-0.42, 0.445), (0.42, 0.445))))
    rustbloom(c, foot + trap * 0.8 + weld * 0.7, size=0.012)
    for i, sx in enumerate((-0.36, -0.14, 0.19, 0.33)):
        c.mix(streak(c, sx, 0.43, 0.016, 0.12 + 0.05 * i, 30 + i) * 0.22 * (np.abs(y + 0.006) < 0.012), srgb8(104, 78, 58), rough=0.62)


parts = [dict(id='leaf', motion=dict(type='hinge', pivot=[HX, 0.026, 0.0], axis=[0, 0, 1], open_deg=96.0), nodes=['leaf'],
              handle=[LOCK[0] - 0.015, -0.085, LOCK[1] - 0.04], prompt='Open gate', seconds=1.6, collider=True, drives=[], opened_by='hand', locked=False)]
box = [((-0.51, -0.035, 0.0), (-0.467, 0.035, 2.31)), ((0.467, -0.035, 0.0), (0.51, 0.035, 2.31)),
       ((-0.51, -0.02, 2.268), (0.51, 0.02, 2.31)), ((-LW / 2, -0.035, Z0), (LW / 2, 0.035, Z1))]


def make_at_hinge(m):
    make(m)
    m.nodes['leaf'] = V(HX, 0.026, 0.0)


if __name__ == '__main__':
  run('entry_gate', [spec('entry_gate', make_at_hinge, paint, box,
    'modelled from scratch: square-tube frame and leaf, upright bars each slightly out of true with one knocked, dented kick plate, mail slot, lock box, three hinges; black paint over old paint',
    dict(leaf_width='0.91 m, task brief (36 in exterior door, refs/REFS.md [C])', height='2.31 m overall, about 2.35 m measured on refs a_fronts lR2 against its 2.13 m garage door',
         mail_slot='0.04 x 0.20 m, over the USPS minimum, refs/REFS.md [G]', bar_spacing='0.07 m, under the 0.102 m guard limit, refs/REFS.md [B]', sections='frame 40 mm, bars 12.5 mm: not found'),
    dict(post_bow_mm=2.2, rail_sag_mm=1.4, bar_bow_mm=1.8, knocked_bar_mm=11, kick_dents_mm=[6, 3.5]),
    'gate.py', 'floor centre; leaf hinge line at x = %.3f, z = -0.026 (GLB), it swings inward' % HX, parts=parts, scans=['rust'])])
