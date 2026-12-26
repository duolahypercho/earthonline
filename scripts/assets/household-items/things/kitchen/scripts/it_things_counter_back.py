"""bottles, salt, jar of spoons, three tins and an onion at the back of a counter.
Follows refs/photos/g_kitchen/l141614110 (oil bottle, small jars beside it, against the wall) and c25480823
(counter things crowded and unlined)."""
import math
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm
from klib import lin
from common import Frame, spoon, label_text

OIL = (-0.178, 0.040); VIN = (-0.112, 0.066); SALT = (-0.020, 0.034); JAR = (0.066, 0.054)


def make(m):
    # oil bottle, 0.29 high
    common.lathe(m, 'oil_glass', (*OIL, 0), [(0.0315, 0.0), (0.0340, 0.004), (0.0340, 0.168), (0.0332, 0.180),
            (0.0285, 0.197), (0.0200, 0.213), (0.0142, 0.228), (0.0128, 0.245), (0.0131, 0.261), (0.0150, 0.264), (0.0128, 0.266)], 'glass_green', back=12, smooth=50)
    m.lathe('oil_cap', (*OIL, 0.262), (0, 0, 1), [(0.0142, 0.0), (0.0156, 0.002), (0.0156, 0.022), (0.0148, 0.0245), (0.0120, 0.0252), (0.0, 0.0255)], 'alu', segs=20)
    # vinegar bottle, 0.235 high
    common.lathe(m, 'vin_glass', (*VIN, 0), [(0.0285, 0.0), (0.0305, 0.004), (0.0305, 0.125), (0.0296, 0.135), (0.0235, 0.155),
            (0.0150, 0.176), (0.0125, 0.192), (0.0123, 0.214), (0.0140, 0.217), (0.0123, 0.219)], 'glass_brown', back=12, smooth=50)
    m.lathe('vin_cap', (*VIN, 0.215), (0, 0, 1), [(0.0138, 0.0), (0.0146, 0.0015), (0.0146, 0.017), (0.0136, 0.0192), (0.0, 0.0195)], 'plastic_red', segs=20)
    # salt canister: card body, raised rims, a tin pouring tab
    common.lathe(m, 'salt_body', (*SALT, 0), [(0.0405, 0.0), (0.0418, 0.0012), (0.0418, 0.006), (0.0408, 0.0075), (0.0408, 0.127),
            (0.0419, 0.1285), (0.0419, 0.1335), (0.0408, 0.135), (0.0385, 0.1346), (0.0, 0.1326)], 'card', back=12, smooth=35)
    m.box('salt_tab', (SALT[0] - 0.009, SALT[1] - 0.030, 0.1322), (SALT[0] + 0.008, SALT[1] - 0.013, 0.1340), 'alu', bevel=0.0006, skip='-z')
    # stoneware jar with spoons
    common.lathe(m, 'jar_body', (*JAR, 0), [(0.036, 0.0), (0.040, 0.004), (0.0435, 0.03), (0.0432, 0.075), (0.040, 0.098), (0.0405, 0.106),
            (0.043, 0.111), (0.0418, 0.1145), (0.038, 0.1135), (0.036, 0.105), (0.039, 0.050), (0.0, 0.011)], 'stone', back=12, smooth=45)
    # spoons stand on the jar's floor and lean on its rim: (yaw of the lean, degrees of lean, up is bowl?)
    for i, (yaw, lean, bowl_up, length) in enumerate(((38, 17, True, 0.178), (118, 22, False, 0.186), (228, 14, True, 0.158), (292, 24, False, 0.172))):
        d = np.array((math.sin(math.radians(yaw)), -math.cos(math.radians(yaw)), 0))
        foot = np.array((*JAR, 0.0115)) - d * 0.012
        axis = d * math.sin(math.radians(lean)) + V(0, 0, math.cos(math.radians(lean)))
        # the frame's +z runs along the spoon, from the bowl to the handle's end
        if bowl_up:
            top = foot + axis * length
            zdir = -axis; origin = top - axis * 0.024
        else:
            zdir = axis; origin = foot + axis * 0.024
        _place(m, f'spoon{i}', origin, zdir, yaw + 25 * (i - 1.5), length - 0.022)
    tin(m, 'beans', (0.178, 0.055), -28)
    tin(m, 'tomatoes', (0.123, -0.040), 17)
    klib.scan(m, 'tin_sardines', 'tin_sardines', at=(-0.138, -0.044, 0), turn=-13, level=1)
    klib.scan(m, 'onion', 'onion_yellow', at=(-0.052, -0.050, 0), turn=65, tilt=('x', 4), level=2)


TINS = {}


def tin(m, what, at, turn):
    """a can with rolled seams and a flat pressed lid; the label is taken from the checked scan item."""
    item = 'tin_' + what
    g, _, _ = klib.check.read_glb(f'{klib.ITEMS}/{item}/{item}.glb')
    R = klib.rot(turn)
    conv = lambda q: np.stack([q[..., 0], -q[..., 2], q[..., 1]], -1) @ R.T
    P = conv(g['P']); U = g['U'] - np.floor(g['U'].mean(1))[:, None, :]
    P = P + (at[0], at[1], -P[..., 2].min())
    H = float(P[..., 2].max())
    rad = np.hypot(P[..., 0] - at[0], P[..., 1] - at[1])
    mid = (P[..., 2] > 0.2 * H) & (P[..., 2] < 0.8 * H)
    fnz = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); fnz = np.abs(lib.norm(fnz)[:, 2])
    r = float(np.median(rad[fnz < 0.3]))
    fn = lib.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]))
    wall = (np.abs(fn[:, 2]) < 0.4) & (np.abs(rad.mean(1) - r) < 0.004)
    TINS[item] = dict(P=P[wall], U=U[wall], tex=klib.glb_images(f'{klib.ITEMS}/{item}/{item}.glb', item), c=at, r=r, H=H)
    common.lathe(m, item, (at[0], at[1], 0), [(r - 0.0004, 0.0), (r + 0.0009, 0.0038), (r, 0.0056), (r, H - 0.0056),
                 (r + 0.0009, H - 0.0042), (r + 0.0011, H - 0.0012), (r - 0.0004, H), (r - 0.0022, H - 0.0006), (r - 0.0027, H - 0.0024)], 'steel', back=32, smooth=55)
    common.lathe(m, 'tinlid_' + what, (at[0], at[1], 0), [(r - 0.0027, H - 0.0024), (0.0, H - 0.0022)], 'steel', back=32, smooth=55)
    m.scans = getattr(m, 'scans', []) + [item]


def wrap_scan(c, item):
    """colour the texels of a turned can from the nearest point of the scan's wall."""
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree
    from mathutils.interpolate import poly_3d_calc
    d = TINS[item]
    if 'bvh' not in d:
        d['bvh'] = BVHTree.FromPolygons([tuple(v) for v in d['P'].reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(d['P']))])
        d['tri'] = [[Vector(v) for v in t] for t in d['P']]
    flat = c.P.reshape(-1, 3).astype(float)
    uv = np.zeros((len(flat), 2))
    zlim = (0.007, d['H'] - 0.007)
    for i, p in enumerate(flat):
        hit = d['bvh'].find_nearest(Vector((p[0], p[1], min(max(p[2], zlim[0]), zlim[1]))))
        t = hit[2]
        w = poly_3d_calc(d['tri'][t], hit[0])
        uv[i] = w[0] * d['U'][t][0] + w[1] * d['U'][t][1] + w[2] * d['U'][t][2]
    uv = uv.reshape(c.P.shape[:2] + (2,))
    out = [klib.sample_px(a, uv[..., 0] * a.shape[1], uv[..., 1] * a.shape[0]) for a in d['tex']]
    return klib.build.lin(out[0]).astype(np.float32), out[2].astype(np.float32)


def paint_tin(c):
    z = c.P[..., 2]
    what = c.name.split('_')[1].split('.')[0]
    d = TINS['tin_' + what]
    H, r = d['H'], d['r']
    rr = np.hypot(c.P[..., 0] - d['c'][0], c.P[..., 1] - d['c'][1])
    if c.name.startswith('tinlid'):
        for k in (0.82, 0.70, 0.36):                  # fine pressed rings
            c.h += (np.exp(-((rr - r * k) / 0.0008) ** 2) * 0.00038).astype(np.float32)
        c.alb *= (0.90 + 0.16 * fbm(c.P, 0.03, 141, 3))[..., None]
        c.rough += 0.16 * sstep(0.4, 0.7, fbm(c.P, 0.02, 142, 4)).astype(np.float32)
        klib.dust(c, 0.9)
        return
    alb, orm = wrap_scan(c, 'tin_' + what)
    label = ((z > 0.0075) & (z < H - 0.0075)).astype(np.float32)
    grey = (alb @ np.float32((0.2126, 0.7152, 0.0722)))[..., None] * np.float32((1.08, 1.0, 0.86))
    alb = alb + (grey - alb) * 0.26
    c.alb = (c.alb + (alb - c.alb) * label[..., None]).astype(np.float32)
    c.rough = np.where(label > 0.5, np.clip(orm[..., 1], 0.34, 0.9), c.rough).astype(np.float32)
    c.metal = np.where(label > 0.5, np.minimum(orm[..., 2], 0.2), c.metal).astype(np.float32)
    c.rough += 0.16 * sstep(0.45, 0.7, fbm(c.P, 0.018, 71, 4)).astype(np.float32)
    scuff = sstep(0.68, 0.76, fbm(c.P, 0.0035, 72, 3, (1, 1, 3.0))) * label
    c.mix(scuff * 0.35, lin(0.42, 0.39, 0.32), 0.7, 0.0)
    klib.dust(c, 1.2, 0.02)
    klib.grime_foot(c, 0.0, 0.5)


def _place(m, name, origin, zdir, roll, length):
    """a spoon whose handle axis (frame +z) points along zdir."""
    z = lib.norm(zdir)
    x = lib.norm(np.cross(V(0, 1, 0), z)); y = np.cross(z, x)
    a = math.radians(roll)
    x, y = x * math.cos(a) + y * math.sin(a), y * math.cos(a) - x * math.sin(a)
    f = lambda p: origin + x * p[0] + y * p[1] + z * p[2]
    spoon(m, name, f, length=length, bowl=(0.0142, 0.0215), deep=0.0062, handle_w=0.0045, seg=5, bseg=16)


_cv = {}


def cv(name):
    if name not in _cv:
        S, H = 'LibreFranklin.ttf', 'EBGaramond.ttf'
        _cv[name] = {
            'oil': klib.canvas(0.124, 0.100, [(H, 'Olive Oil', 0.062, 0.064, 0.025, 0.104), (S, 'EXTRA VIRGIN', 0.062, 0.048, 0.0098, 0.096),
                               (S, 'first cold pressing', 0.062, 0.030, 0.0080, 0.096), (S, '750 ml', 0.062, 0.012, 0.0068, 0.08), (H, 'HILL GROVE', 0.062, 0.087, 0.0108, 0.09)]),
            'vin': klib.canvas(0.100, 0.070, [(S, 'CIDER', 0.050, 0.047, 0.0145, 0.08), (S, 'VINEGAR', 0.050, 0.031, 0.0145, 0.085),
                               (S, '5% acidity', 0.050, 0.019, 0.0058, 0.08), (S, '500 ml', 0.050, 0.007, 0.0058, 0.08)]),
            'salt': klib.canvas(0.160, 0.096, [(S, 'IODIZED', 0.080, 0.070, 0.0095, 0.1), (H, 'Table Salt', 0.080, 0.044, 0.023, 0.13),
                                (S, 'supplies iodide, a needed nutrient', 0.080, 0.028, 0.0050, 0.12), (S, 'NET WT 26 OZ', 0.080, 0.010, 0.0058, 0.1)]),
        }[name]
    return _cv[name]


def glass(c, centre, shoulder):
    z = c.P[..., 2]
    finger = sstep(0.55, 0.75, fbm(c.P, 0.014, 41, 4)) * sstep(0.07, 0.1, z) * sstep(0.22, 0.17, z)
    c.rough += 0.14 * finger.astype(np.float32)
    n = fbm(c.P, 0.02, 7, 4)
    k = sstep(shoulder - 0.025, shoulder, z) * sstep(0.15, 0.55, c.N[..., 2]) * np.clip((n - 0.2) * 2.0, 0, 1)
    c.mix(k * 0.6, lin(0.16, 0.13, 0.08), 0.52)
    speck = sstep(0.74, 0.82, fbm(c.P, 0.0018, 9, 2)) * sstep(shoulder - 0.05, shoulder, z)
    c.mix(speck * 0.45, lin(0.2, 0.17, 0.11), 0.6)
    klib.grime_foot(c, 0.0, 0.8)


def paint(c):
    z = c.P[..., 2]
    if c.name.startswith('oil_glass'):
        glass(c, OIL, 0.20)
        inside, ink, d = label_text(c, OIL, 19, 0.0343, 0.055, 0.124, 0.100, cv('oil'))
        stain = sstep(0.45, 0.68, fbm(c.P, 0.02, 3, 3, (1, 1, 0.25))) * sstep(0.075, 0.16, z)     # oil that ran down
        paper = lin(0.55, 0.49, 0.32) * (1 - 0.45 * stain[..., None]) * (0.93 + 0.12 * fbm(c.P, 0.03, 4, 3)[..., None])
        c.alb = np.where(inside[..., None] > 0.5, paper, c.alb).astype(np.float32)
        c.rough = np.where(inside > 0.5, 0.72 - 0.34 * stain, c.rough).astype(np.float32)
        border = inside * (sstep(0.0035, 0.004, d) - sstep(0.0048, 0.0053, d))
        c.mix(np.maximum(ink, border.astype(np.float32)), lin(0.035, 0.06, 0.03), None)
        c.h += inside * 0.00012
    elif c.name.startswith('vin_glass'):
        glass(c, VIN, 0.15)
        inside, ink, d = label_text(c, VIN, -7, 0.0305, 0.038, 0.100, 0.070, cv('vin'))
        paper = lin(0.60, 0.55, 0.42) * (0.9 + 0.18 * fbm(c.P, 0.025, 14, 3)[..., None])
        c.alb = np.where(inside[..., None] > 0.5, paper, c.alb).astype(np.float32)
        c.rough = np.where(inside > 0.5, 0.75, c.rough).astype(np.float32)
        band = inside * sstep(0.0585, 0.059, z - 0.038 + 0.0)
        c.mix(band.astype(np.float32), lin(0.28, 0.05, 0.03), None)
        c.mix(ink, lin(0.12, 0.03, 0.022), None)
        c.h += inside * 0.00012
    elif c.name.startswith('salt_body'):
        inside, ink, d = label_text(c, SALT, 6, 0.0408, 0.018, 0.256, 0.096, cv_wide())
        base = lin(0.045, 0.085, 0.17) * (0.9 + 0.25 * fbm(c.P, 0.02, 31, 4)[..., None])
        wrap = (z > 0.009) & (z < 0.126)
        c.alb = np.where(wrap[..., None], base, c.alb).astype(np.float32)
        c.rough = np.where(wrap, 0.62, c.rough).astype(np.float32)
        c.mix((wrap & (z > 0.092) & (z < 0.1145)).astype(np.float32) * 0, lin(0.5, 0.5, 0.45))
        c.mix(ink, lin(0.62, 0.6, 0.52))
        rubbed = sstep(0.56, 0.72, fbm(c.P, 0.008, 33, 4)) * (sstep(0.02, 0.006, z) + sstep(0.11, 0.127, z))
        c.mix(np.clip(rubbed, 0, 1) * 0.8, lin(0.45, 0.38, 0.26), 0.85)
        top = sstep(0.129, 0.1315, z)
        c.mix(top, lin(0.5, 0.47, 0.38), 0.8)
        klib.dust(c, 1.2, 0.1)
        klib.grime_foot(c, 0.0, 1.0)
    elif c.name.startswith('salt_tab'):
        klib.dust(c, 0.8)
    elif c.name.startswith('jar_body'):
        rad = np.hypot(c.P[..., 0] - JAR[0], c.P[..., 1] - JAR[1])
        speck = sstep(0.72, 0.8, fbm(c.P, 0.0022, 51, 2))
        c.mix(speck * 0.8, lin(0.07, 0.05, 0.03))
        c.alb *= (0.85 + 0.3 * fbm(c.P, 0.05, 52, 3))[..., None]
        dip = sstep(0.028, 0.033, z + 0.006 * fbm(c.P, 0.025, 53, 3))
        c.mix(1 - dip, lin(0.25, 0.14, 0.07), 0.82)                                    # unglazed foot
        band = (sstep(0.078, 0.080, z) - sstep(0.089, 0.091, z)) * (rad > 0.0385)
        c.mix(band.astype(np.float32) * 0.85, lin(0.04, 0.06, 0.11))
        chip = (1 - sstep(0.0035, 0.006, np.linalg.norm(c.P - np.float32((JAR[0] - 0.024, JAR[1] - 0.036, 0.1135)), axis=-1) + 0.002 * fbm(c.P, 0.003, 54)))
        c.mix(chip, lin(0.3, 0.22, 0.14), 0.85)
        inner = (rad < 0.0392) & (z < 0.108)
        c.mix(inner * sstep(0.08, 0.02, z) * 0.6, lin(0.08, 0.06, 0.035), 0.6)
    elif c.name.startswith('spoon'):
        c.rough += 0.18 * sstep(0.5, 0.75, fbm(c.P, 0.012, 61, 4)).astype(np.float32)
        c.mix(sstep(0.66, 0.78, fbm(c.P, 0.004, 62, 3)) * 0.35, lin(0.2, 0.17, 0.12), 0.55, 0.3)
    elif c.name.startswith(('oil_cap', 'vin_cap')):
        klib.dust(c, 1.0)
        c.mix(sstep(0.55, 0.75, fbm(c.P, 0.008, 63, 3)) * 0.3, lin(0.17, 0.13, 0.08), 0.5, 0.2)
    elif c.name.startswith(('tin_beans', 'tin_tomatoes', 'tinlid_')):
        paint_tin(c)
    elif c.name.startswith('tin_'):
        grey = (c.alb @ np.float32((0.2126, 0.7152, 0.0722)))[..., None] * np.float32((1.08, 1.0, 0.86))
        c.alb += (grey - c.alb) * (0.26 * (1 - c.metal))[..., None]                 # ink faded by light and handling
        c.rough += 0.16 * sstep(0.45, 0.7, fbm(c.P, 0.018, 71, 4)).astype(np.float32)
        scuff = sstep(0.68, 0.76, fbm(c.P, 0.0035, 72, 3, (1, 1, 3.0)))
        c.mix(scuff * 0.35, lin(0.42, 0.39, 0.32), 0.7, 0.0)
        klib.dust(c, 1.5 if c.name != 'tin_sardines' else 1.8, 0.02)
        klib.grime_foot(c, 0.0, 0.5)


def cv_wide():
    if 'saltw' not in _cv:
        S, H = 'LibreFranklin.ttf', 'EBGaramond.ttf'
        items = []
        for x in (0.128,):
            items += [(S, 'IODIZED', x, 0.070, 0.0095, 0.08), (H, 'Table Salt', x, 0.042, 0.022, 0.095),
                      (S, 'this salt supplies iodide', x, 0.027, 0.0050, 0.085), (S, 'NET WT 26 OZ', x, 0.009, 0.0058, 0.08)]
        items += [(S, 'Nutrition: serving 1/4 tsp', 0.048, 0.060, 0.0050, 0.06), (S, 'sodium 590 mg', 0.048, 0.050, 0.0050, 0.06),
                  (S, 'keep dry', 0.214, 0.050, 0.0066, 0.06)]
        _cv['saltw'] = klib.canvas(0.256, 0.096, items)
    return _cv['saltw']


SPEC = dict(make=make, surfs=common.SURFS, paint=paint, res=2048, limit=6000, box=(0.46, 0.20, None), seed=11,
            fonts=('librefranklin', 'ebgaramond'),
            notes='oil and cider vinegar bottles, salt canister, stoneware jar with four spoons (modelled); two tins, a sardine tin and an onion (checked scan items, rebaked into the one atlas); invented labels',
            sizes='oil bottle 0.287 m, vinegar 0.235 m, salt canister 0.084 x 0.135 m, jar 0.087 x 0.115 m: chosen as common retail sizes (not measured); tins and onion at scan size')
