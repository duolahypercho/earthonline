"""Drop-in double-bowl enamel sink with a one-lever tap. run.sh sink.py
Frame: x right, y back, z up. Modelled from the counter surface, exported with its origin on the floor at the
centre of the cabinet below, so sink, sink_base and counter_sink take one and the same position.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

# 33 x 22 in (0.838 x 0.559 m) double bowl: not found in the refs; the common size, recalled. Bowl depth 0.19: chosen.
W, D = 0.838, 0.559
DECK_Z = 0.006
BOWLS = [(-0.2040, -0.0525, 0.370, 0.405), (0.2040, -0.0525, 0.370, 0.405)]
DEEP = 0.190
TAP_Y = 0.212

SURFS = {
    'enamel': Surf('Porcelain002', 0.60, srgb8(220, 211, 186), contrast=0.06, rough=0.20, rough_var=0.12, bump=0.04),
    'under': Surf('Porcelain002', 0.60, srgb8(96, 90, 80), contrast=0.3, rough=0.75, bump=0.4),
    'steel': Surf('Metal049A', 0.30, srgb8(176, 174, 168), contrast=0.2, rough=0.34, rough_var=0.2, bump=0.08, metal=1.0),
    'chrome': Surf('Metal049A', 0.40, srgb8(214, 214, 212), contrast=0.05, rough=0.09, rough_var=0.1, bump=0.02, metal=1.0),
    'dark': Surf('Porcelain002', 0.30, srgb8(34, 32, 28), contrast=0.5, rough=0.5, bump=0.3),
}
M = dict(enamel='enamel:painted-metal:interior', under='under:metal:interior', steel='steel:stainless:interior',
         chrome='chrome:chrome:interior', dark='dark:interior')


def make(m):
    rr = lambda cx, cy, w, h, r, z: m.rrect(cx, cy, w, h, r, z, 6)
    # trim ring round the whole sink
    ring = lambda inset, z, r: rr(0, 0, W - 2 * inset, D - 2 * inset, r, z)
    m.loft('trim', [ring(0.0, 0.0, 0.040), ring(0.0015, 0.0055, 0.039), ring(0.007, 0.0085, 0.034), ring(0.0125, 0.0075, 0.030),
                    ring(0.015, DECK_Z, 0.028)], M['steel'], smooth=60.0)
    outer = [(p[0], p[1]) for p in ring(0.015, 0, 0.028)]
    holes = [[(p[0], p[1]) for p in rr(cx, cy, w, h, 0.055, 0)] for cx, cy, w, h in BOWLS]
    m.planar('deck', outer, M['enamel'], (0, 0, DECK_Z), (1, 0, 0), (0, 1, 0), holes=holes, grain='s')
    for i, (cx, cy, w, h) in enumerate(BOWLS):
        def b(inset, z, r, off=0.0):
            return rr(cx, cy, w - 2 * inset + 2 * off, h - 2 * inset + 2 * off, r + off, z - off)
        prof = [(0.0, DECK_Z, 0.055), (0.004, 0.0035, 0.052), (0.009, -0.006, 0.050), (0.012, -0.022, 0.049), (0.018, -DEEP + 0.045, 0.046),
                (0.024, -DEEP + 0.020, 0.048), (0.036, -DEEP + 0.007, 0.052), (0.056, -DEEP + 0.002, 0.050)]
        drain = lambda z: rr(cx, cy + 0.035, 0.092, 0.092, 0.046, z)
        m.loft(f'bowl_{i}', [b(*p) for p in prof] + [drain(-DEEP - 0.004)], M['enamel'], smooth=60.0)
        m.loft(f'shell_{i}', [b(*p, off=0.004) for p in prof[1:]] + [rr(cx, cy + 0.035, 0.092, 0.092, 0.046, -DEEP - 0.008)],
               M['under'], flip=True, cap=(0, 0, -1), smooth=60.0, detail=1)
        o = (cx, cy + 0.035, -DEEP - 0.004)
        m.lathe(f'drain_{i}', o, (0, 0, 1), [(0.046, 0.0), (0.0445, 0.0030), (0.037, 0.0032), (0.031, -0.0015), (0.027, -0.022)],
                M['chrome'], segs=44, collide=False, smooth=50.0)
        m.lathe(f'strain_{i}', o, (0, 0, 1), [(0.027, -0.022), (0.014, -0.019), (0.006, -0.014), (0.0, -0.013)],
                M['steel'], segs=28, collide=False, smooth=50.0)
    # tap: plate, column, swinging spout, tilting lever
    plate = lambda w, h, z: m.rrect(0, TAP_Y, w, h, h / 2 - 0.0005, z, 6)
    m.loft('tap_plate', [plate(0.262, 0.058, DECK_Z), plate(0.260, 0.056, DECK_Z + 0.005), plate(0.252, 0.048, DECK_Z + 0.008)],
           M['chrome'], cap=(0, 0, 1), smooth=50.0)
    base = (0.0, TAP_Y, DECK_Z + 0.008)
    m.lathe('column', base, (0, 0, 1), [(0.027, 0.0), (0.026, 0.008), (0.0225, 0.018), (0.0215, 0.105), (0.0235, 0.110), (0.0235, 0.140),
                                         (0.020, 0.150), (0.010, 0.156), (0.0, 0.157)], M['chrome'], segs=44, collide=False, smooth=50.0)
    node = m.node('spout', (0.0, TAP_Y, 0.070))
    m.lathe('collar', (0.0, TAP_Y, 0.058), (0, 0, 1), [(0.0220, 0.0), (0.0252, 0.002), (0.0252, 0.030), (0.0220, 0.032)], M['chrome'],
            segs=44, node=node, collide=False, smooth=45.0)
    path = [V(0, TAP_Y - 0.020, 0.074), V(0, TAP_Y - 0.048, 0.098), V(0, TAP_Y - 0.084, 0.119), V(0, TAP_Y - 0.125, 0.130),
            V(0, TAP_Y - 0.162, 0.130), V(0, TAP_Y - 0.190, 0.119), V(0, TAP_Y - 0.205, 0.100), V(0, TAP_Y - 0.209, 0.082)]
    n = m.segs(36)
    sec = [(0.0135 * math.cos(2 * math.pi * k / n), 0.0135 * math.sin(2 * math.pi * k / n)) for k in range(n)]
    per = 6 if m.lod == 0 else 2
    widths = [1.12, 1.02, 1.0, 1.0, 1.04, 1.18, 1.32, 1.32]
    fine = lib.spline(path, per)
    m.sweep('spout', fine, sec, M['chrome'], node=node, scale=list(np.interp(np.linspace(0, 7, len(fine)), range(8), widths)), smooth=50.0)
    m.lathe('aerator', (0, TAP_Y - 0.209, 0.082), (0, 0, -1), [(0.0150, 0.0), (0.0150, 0.008), (0.012, 0.009)], M['steel'], segs=20,
            node=node, collide=False)
    lv = m.node('lever', (0.0, TAP_Y, 0.160))
    grip = [V(0.004, TAP_Y, 0.162), V(0.020, TAP_Y - 0.004, 0.176), V(0.045, TAP_Y - 0.012, 0.186), V(0.075, TAP_Y - 0.022, 0.189),
            V(0.100, TAP_Y - 0.030, 0.188)]
    n = m.segs(28)
    flat = [(0.013 * math.cos(2 * math.pi * k / n), 0.0055 * math.sin(2 * math.pi * k / n)) for k in range(n)]
    fine = lib.spline(grip, per)
    widths = [1.0, 0.82, 0.80, 0.90, 0.55]
    m.sweep('lever', fine, flat, M['chrome'], node=lv, scale=list(np.interp(np.linspace(0, 4, len(fine)), range(5), widths)), smooth=50.0, collide=False)
    # air gap beside the tap
    m.lathe('air_gap', (0.176, TAP_Y, DECK_Z), (0, 0, 1), [(0.024, 0.0), (0.023, 0.004), (0.019, 0.006), (0.0185, 0.052), (0.015, 0.060), (0.0, 0.061)],
            M['chrome'], segs=36)


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    up = sstep(0.5, 0.95, c.N[..., 2])
    if c.mat.startswith('enamel'):
        c.alb *= (1 + (c.noise(0.15, 3, 2)[..., None] - 0.5) * 0.06)
        low = sstep(-0.10, -DEEP, z)
        # grey wear and food staining pooled in the bottom, round the drains
        c.mix(low * sstep(0.3, 0.75, c.noise(0.07, 5)) * 0.5, srgb8(166, 148, 112), rough=0.38)
        for i, (cx, cy, w, h) in enumerate(BOWLS):
            r = np.hypot(x - cx, y - cy - 0.035)
            c.mix(np.exp(-((r - 0.056 - (c.noise(0.012, 7 + i) - 0.5) * 0.02) / 0.010) ** 2) * low * 0.55, srgb8(120, 92, 56), rough=0.35)
        # fine grey marks from pans
        marks = sstep(0.68, 0.76, c.noise(0.010, 9, 3, (0.15, 1, 1))) * sstep(0.45, 0.65, c.noise(0.09, 10))
        c.mix(marks * low * 0.14, srgb8(140, 136, 126), rough=0.45)
        # water spots and a few drops
        c.mix(sstep(0.70, 0.74, c.noise(0.0055, 11, 2)) * up * 0.35, srgb8(204, 198, 180), rough=0.06)
        # chips down to the black ground coat: a few, mostly on the divider and near the drains
        for px, py, pz, r in ((-0.008, -0.085, DECK_Z, 0.0062), (-0.016, -0.190, -0.03, 0.0048), (0.262, -0.012, -DEEP, 0.0042),
                              (-0.128, -0.055, -DEEP, 0.0030), (0.117, -0.175, -DEEP + 0.03, 0.0024)):
            d = np.linalg.norm(c.P - np.array((px, py, pz), np.float32), axis=-1) + (c.noise(0.004, 13) - 0.5) * 0.005
            chip = 1 - sstep(r * 0.75, r, d)
            rim = (1 - sstep(r, r * 1.7, d)) * (1 - chip)
            c.mix(rim * 0.55, srgb8(132, 96, 58))
            c.mix(chip, srgb8(30, 28, 28), rough=0.42, metal=0.0)
            c.h -= (chip * 0.0006).astype(np.float32)
        # scale and grime where the deck meets metal
        if c.of('deck'):
            d = np.minimum(W / 2 - 0.015 - np.abs(x), D / 2 - 0.015 - np.abs(y))
            c.mix((1 - sstep(0.0, 0.008, d + (c.noise(0.012, 15) - 0.5) * 0.006)) * 0.7, srgb8(116, 100, 74), rough=0.55)
            tap = np.hypot(np.maximum(np.abs(x) - 0.105, 0), y - TAP_Y)
            c.mix(np.exp(-((tap - 0.034) / 0.010) ** 2) * sstep(0.35, 0.7, c.noise(0.010, 17)) * 0.75, srgb8(176, 166, 140), rough=0.6)
    if c.mat.startswith(('steel', 'chrome')):
        spots = sstep(0.62, 0.70, c.noise(0.004, 21, 2))
        c.mix(spots * 0.12, srgb8(190, 188, 176), rough=0.3, metal=0.8)
        c.mix(sstep(0.45, 0.8, c.noise(0.05, 23)) * 0.25, srgb8(140, 130, 110), rough=0.35)
        foot = (1 - sstep(DECK_Z + 0.004, DECK_Z + 0.022, z)) * sstep(0.4, 0.65, c.noise(0.008, 25))
        c.mix(foot * 0.6, srgb8(184, 176, 150), rough=0.65, metal=0.1)
        if c.of('trim'):
            c.mix(sstep(0.55, 0.8, c.noise(0.03, 27)) * (1 - sstep(0.001, 0.006, z)) * 0.8, srgb8(84, 70, 48), rough=0.6, metal=0.2)
        if c.of('strain', 'drain'):
            c.mix(sstep(0.4, 0.7, c.noise(0.008, 29)) * 0.55 * (1 - sstep(-DEEP - 0.006, -DEEP, z)), srgb8(62, 50, 34), rough=0.55, metal=0.3)
    if c.mat.startswith('under'):
        c.mix(sstep(0.45, 0.75, c.noise(0.08, 31)) * 0.5, srgb8(72, 50, 30), rough=0.85)


if __name__ == '__main__':
    parts = [dict(id='lever', motion=dict(type='hinge', pivot=[0, TAP_Y, 0.160], axis=[0, 1, 0], open_deg=-24.0), nodes=['lever'],
                  handle=[0.090, lib.r4([TAP_Y - 0.028])[0], 0.190], prompt='Run tap', seconds=0.3, collider=False,
                  drives=['effect:tap_water'], opened_by='hand', locked=False),
             dict(id='spout', motion=dict(type='turn', pivot=[0, TAP_Y, 0.070], axis=[0, 0, 1], open_deg=55.0), nodes=['spout'],
                  handle=[0.0, lib.r4([TAP_Y - 0.19])[0], 0.120], prompt='Swing spout', seconds=0.5, collider=False, drives=[],
                  opened_by='hand', locked=False)]
    boxes = [((-W / 2, -D / 2, 0), (W / 2, D / 2, 0.009)), ((-0.131, TAP_Y - 0.03, DECK_Z), (0.131, TAP_Y + 0.03, 0.175))]
    sizes = {
        'overall': '0.838 x 0.559 m (33 x 22 in): not found in refs, common size recalled',
        'bowls': '0.370 x 0.405 x 0.190 m: not found, chosen to fill the deck as in refs/photos/g_kitchen/l141614100.jpg',
        'tap': 'spout reach 0.21 m, lever top 0.195 m: not found, after the same photo',
    }
    note = ('modelled from scratch after the cream enamel double sink in refs/photos/g_kitchen/l141614100.jpg; scanned porcelain and metal; '
            'painted chips to the black ground coat, drain stains, pan marks, water spots, scale round the tap')
    lib.export('sink', make, SURFS, paint, 4096, parts, boxes, note, sizes, 'sink.py', shift=(0, -0.008, 0.914),
               anchor='floor centre of the footprint of the cabinet below; same position as sink_base and counter_sink; front +Z')
