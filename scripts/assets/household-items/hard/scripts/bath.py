"""Bathroom items and the yard grill. run.sh bath.py [item ...]
Frame: x right, y back, z up; front -y (+Z in the GLB). Floor items: origin at the floor centre of the
footprint. Wall items: origin in the middle of the back, on the wall. All built new: the repository's bath
pieces are faceted single meshes without hinges (only their layout numbers were kept: tub 1.52 m).
No normal or height detail is generated: relief comes from the scanned sets and the geometry.
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

IN = 0.0254


def circle(r, n):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def export(item, make, surfs, paint, res, parts, box, note, sizes, **kw):
    lib.export(item, make, surfs, paint, res, parts, box, note, sizes, 'bath.py', seed=sum(map(ord, item)), **kw)


def hinge(pid, node, pivot, axis, deg, handle, prompt, seconds=0.6, drives=(), collider=True):
    return dict(id=pid, motion=dict(type='hinge', pivot=lib.r4(pivot), axis=list(axis), open_deg=float(deg)), nodes=[node],
                handle=lib.r4(handle), prompt=prompt, seconds=seconds, collider=collider, drives=list(drives), opened_by='hand', locked=False)


def turn(pid, node, pivot, axis, deg, handle, prompt, seconds=0.5, drives=()):
    p = hinge(pid, node, pivot, axis, deg, handle, prompt, seconds, drives, False)
    p['motion']['type'] = 'turn'
    return p


def china(color=(228, 226, 216), rough=0.09):
    return Surf('Porcelain002', 0.45, srgb8(*color), contrast=0.05, rough=rough, rough_var=0.12, bump=0.03)


def chrome():
    return Surf('Metal049A', 0.35, srgb8(208, 208, 204), contrast=0.08, rough=0.11, rough_var=0.2, bump=0.03, metal=1.0)


CH = 'chrome:chrome:interior'


def scale_marks(c, amount=1.0):
    """limescale and water spots on plated metal."""
    spots = sstep(0.60, 0.70, c.noise(0.0045, 71, 2))
    c.mix(spots * 0.35 * amount, srgb8(196, 192, 176), rough=0.5, metal=0.4)
    c.mix(sstep(0.5, 0.8, c.noise(0.035, 73)) * 0.22 * amount, srgb8(150, 140, 116), rough=0.35)


def cross_handle(m, name, at, axis, node, mat=CH):
    o, a = V(*at), lib.norm(V(*axis))
    e1 = lib.norm(np.cross(V(0, 0, 1) if abs(a[2]) < 0.9 else V(1, 0, 0), a))
    e2 = np.cross(a, e1)
    m.lathe(f'{name}_hub', o, a, [(0.008, 0.0), (0.0075, 0.016), (0.014, 0.022), (0.015, 0.032), (0.009, 0.038), (0.0, 0.039)], mat, segs=28, node=node, smooth=50.0, collide=False)
    for k, e in enumerate((e1, e2, -e1, -e2)):
        p = o + a * 0.028
        m.sweep(f'{name}_arm{k}', [p + e * 0.010, p + e * 0.026, p + e * 0.034], circle(0.0048, m.segs(14)), mat, node=node, scale=[1.0, 1.15, 0.7], smooth=60.0, collide=False, detail=1)


# ------------------------------------------------------------ alcove tub
# 60 x 30 x 14 in enamelled alcove tub: American Standard 1391202 listings (ferguson.com, lowes.com).
def bathtub():
    W, D, H = 60 * IN, 30 * IN, 14 * IN
    cy = 0.015
    surfs = {'enamel': china((230, 228, 219), 0.10), 'chrome': chrome()}
    E = 'enamel:painted-metal:interior'
    xr = W / 2

    def make(m):
        r = lambda cx, c_y, w, h, rad, z: m.rrect(cx, c_y, w, h, rad, z, 7)
        rings = [r(0, 0, W - 0.024, D - 0.024, 0.020, 0.0), r(0, 0, W - 0.024, D - 0.024, 0.020, H - 0.050), r(0, 0, W, D, 0.028, H - 0.022),
                 r(0, 0, W, D, 0.028, H - 0.007), r(0, 0, W - 0.014, D - 0.014, 0.024, H),
                 r(0.0, cy, W - 0.180, D - 0.130, 0.220, H), r(0.0, cy, W - 0.196, D - 0.146, 0.212, H - 0.006), r(0.004, cy, W - 0.215, D - 0.160, 0.205, H - 0.028),
                 r(0.025, cy, 1.270, 0.585, 0.190, 0.230), r(0.043, cy, 1.190, 0.560, 0.180, 0.135), r(0.055, cy, 1.130, 0.530, 0.170, 0.092),
                 r(0.062, cy, 1.040, 0.470, 0.150, 0.072), r(0.075, cy, 0.940, 0.390, 0.120, 0.067), r(0.520, cy, 0.084, 0.084, 0.042, 0.064)]
        m.loft('shell', rings, E, cap=(0, 0, 1), smooth=50.0)
        m.lathe('drain', (0.52, cy, 0.064), (0, 0, 1), [(0.043, 0.0), (0.041, 0.004), (0.030, 0.0042), (0.026, 0.0012), (0.0, 0.0016)], CH, segs=36, collide=False)
        m.lathe('overflow', (0.660, cy, 0.245), (-1, 0, 0), [(0.038, 0.0), (0.036, 0.008), (0.022, 0.012), (0.0, 0.013)], CH, segs=36, collide=False)
        # spout and two valves on the end wall above the drain
        m.lathe('spout_plate', (xr, cy, 0.505), (-1, 0, 0), [(0.034, 0.0), (0.031, 0.007), (0.022, 0.011)], CH, segs=32, collide=False)
        spout = lib.spline([V(xr - 0.008, cy, 0.505), V(xr - 0.055, cy, 0.512), V(xr - 0.100, cy, 0.505), V(xr - 0.125, cy, 0.482)], 8 if m.lod == 0 else 2)
        m.sweep('spout', spout, circle(0.020, m.segs(28)), CH, scale=list(np.linspace(1.0, 0.86, len(spout))), smooth=60.0, collide=False)
        for name, y in (('valve_hot', cy + 0.102), ('valve_cold', cy - 0.102)):
            m.lathe(f'{name}_plate', (xr, y, 0.665), (-1, 0, 0), [(0.036, 0.0), (0.032, 0.008), (0.012, 0.014)], CH, segs=32, collide=False)
            node = m.node(name, (xr - 0.014, y, 0.665))
            cross_handle(m, name, (xr - 0.014, y, 0.665), (-1, 0, 0), node)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('chrome'):
            scale_marks(c)
            return
        inside = (np.abs(x) < W / 2 - 0.07) & (np.abs(y - cy) < D / 2 - 0.05) & (z < H - 0.004)
        low = inside * (1 - sstep(0.07, 0.12, z))
        # the floor of the tub has lost its gloss; a grey-brown wash collects toward the drain
        c.mix(low * sstep(0.3, 0.7, c.noise(0.10, 3)) * 0.35, srgb8(182, 172, 146), rough=0.34)
        r = np.hypot(x - 0.52, y - cy)
        c.mix(np.exp(-((r - 0.056) / 0.018) ** 2) * low * 0.75, srgb8(132, 106, 70), rough=0.4)
        c.mix((1 - sstep(0.046, 0.10, r + (c.noise(0.01, 5) - 0.5) * 0.04)) * low * 0.45, srgb8(150, 128, 92), rough=0.35)
        c.mix(sstep(0.78, 0.83, c.noise(0.005, 7, 2)) * (r < 0.09) * low * 0.9, srgb8(46, 38, 32), rough=0.45)      # worn to the ground coat
        # an old tide line
        c.mix(inside * np.exp(-((z - 0.200 - (c.noise(0.30, 9) - 0.5) * 0.010) / 0.011) ** 2) * (0.6 + 0.4 * c.noise(0.05, 11)) * 0.24, srgb8(174, 160, 124), rough=0.3)
        # the drip from the spout, down the end wall to the drain
        end = inside * (x > 0.52)
        streak = np.exp(-((y - cy - 0.006 * np.sin(z * 55)) / (0.009 + 0.012 * sstep(0.22, 0.07, z))) ** 2)
        c.mix(streak * end * sstep(0.45, 0.75, c.noise(0.02, 13, 3, (1, 1, 0.2)) + 0.2) * 0.62, srgb8(150, 116, 66), rough=0.3)
        c.mix(sstep(0.6, 0.95, c.N[..., 2]) * (z > H - 0.004) * sstep(0.5, 0.8, c.noise(0.04, 15)) * 0.25, srgb8(178, 168, 140), rough=0.35)
        # scum and kicks low on the skirt
        front = (~inside) * (y < -D / 2 + 0.03)
        c.mix(front * (1 - sstep(0.02, 0.12, z + (c.noise(0.04, 17) - 0.5) * 0.05)) * 0.55, srgb8(150, 134, 100), rough=0.45)
        chip = sstep(0.86, 0.9, c.noise(0.008, 19, 2)) * front * (z > H - 0.06)
        c.mix(chip * 0.9, srgb8(58, 48, 40), rough=0.5)
    parts = [turn('valve_hot', 'valve_hot', (xr - 0.014, cy + 0.102, 0.665), (-1, 0, 0), 180, (xr - 0.052, cy + 0.102, 0.665), 'Hot tap', drives=['effect:tub_water']),
             turn('valve_cold', 'valve_cold', (xr - 0.014, cy - 0.102, 0.665), (-1, 0, 0), 180, (xr - 0.052, cy - 0.102, 0.665), 'Cold tap', drives=['effect:tub_water'])]
    y0, y1 = cy - (D - 0.146) / 2, cy + (D - 0.146) / 2
    boxes = [((-W / 2, -D / 2, 0), (W / 2, y0, H)), ((-W / 2, y1, 0), (W / 2, D / 2, H)), ((-W / 2, y0, 0), (-0.62, y1, H)),
             ((0.66, y0, 0), (W / 2, y1, H)), ((-0.62, y0, 0), (0.66, y1, 0.066))]
    export('bathtub_alcove', make, surfs, paint, 4096, parts, boxes,
           'enamelled alcove tub with a plain skirt, spout and two cross valves on the end wall, modelled from scratch; worn drain, tide line, drip stain',
           {'tub': '1.524 x 0.762 x 0.356 m: American Standard 1391202 listings', 'ends': 'drain and tap at +x; end wall at x = +0.762, back wall at y = +0.381',
            'not_found': 'bowl section, spout height 0.505, valves 0.665 and 0.204 apart: chosen'})


# ------------------------------------------------------------ rod and liner (same origin as the tub)
# 60 in x 1 in rod (ferguson.com listing), 70 x 72 in liner (retailer listings). Rod height not found: 1.95 m chosen.
def shower():
    W_ROD, R_ROD, Z_ROD, Y_ROD = 60 * IN, 0.5 * IN, 1.95, -0.232
    CW, CH_ = 70 * IN, 72 * IN
    top, x0, x1 = Z_ROD - 0.045, -0.515, -0.150
    bot = top - CH_
    folds = 8
    surfs = {'liner': Surf('Plastic010', 0.45, srgb8(214, 216, 206), contrast=0.25, rough=0.28, rough_var=0.5, bump=0.5),
             'chrome': chrome()}
    L = 'liner:plastic:interior'

    def cloth(u, v, off):
        """u across the liner 0..1, v up it 0..1."""
        limp = 1.0 - v
        warp = u + 0.055 * math.sin(2 * math.pi * 1.3 * u + 0.5) + 0.028 * math.sin(2 * math.pi * 3.7 * u + 2.0)
        ph = 2 * math.pi * folds * warp + 0.8 * limp * math.sin(u * 13 + 1)
        amp = 0.028 * (1 + 0.45 * math.sin(2 * math.pi * 2.2 * u + 1.1)) * (0.85 + 0.35 * limp)
        x = x0 + (x1 - x0) * (warp + 0.020 * math.sin(2 * ph) * (0.3 + limp)) - 0.015 * limp * limp * (1 - u) + 0.018 * math.sin(v * 3.1 + u * 4) * limp
        y = -0.212 + amp * (math.sin(ph) + 0.28 * math.sin(2 * ph + 1.4)) + 0.007 * math.sin(v * 11 + u * 31) * limp
        y = max(-0.262, min(-0.160, y))
        y = Y_ROD + (y - Y_ROD) * min(1.0, (1 - v) * 7 + 0.35)          # drawn up to the rings
        z = bot + (top - bot) * v - 0.016 * (0.5 - 0.5 * math.cos(ph)) * sstep(0.9, 1.0, v) - 0.010 * math.sin(u * 37) * limp ** 6
        p = V(x, y, z)
        return p + V(0, off, 0)

    def make(m):
        nu, nv = (130, 24) if m.lod == 0 else (40, 6)
        rows = [[cloth(i / nu, j / nv, -0.0002) for i in range(nu + 1)] for j in range(nv + 1)]
        back = [[cloth(i / nu, j / nv, 0.0002) for i in range(nu + 1)] for j in range(nv + 1)]
        m.patch('liner_front', rows, L)
        m.patch('liner_back', back, L, flip=True, detail=1)
        m.rod('rod', (-W_ROD / 2, Y_ROD, Z_ROD), (W_ROD / 2, Y_ROD, Z_ROD), R_ROD, CH, segs=28, smooth=50.0, collide=False)
        for k, sx in enumerate((-1, 1)):
            m.lathe(f'flange_{k}', (sx * W_ROD / 2, Y_ROD, Z_ROD), (-sx, 0, 0), [(0.034, 0.0), (0.031, 0.006), (0.019, 0.010), (0.017, 0.022)], CH, segs=32, collide=False)
        for k in range(12):
            u = k / 11
            x = x0 + 0.004 + (x1 - x0 - 0.008) * u + 0.006 * math.sin(k * 2.3)
            ring = [V(x + 0.003 * math.sin(t + k), Y_ROD + 0.020 * math.sin(t), Z_ROD - 0.008 + 0.021 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, m.segs(24) + 1)]
            m.tube(f'ring_{k}', ring, 0.0019, CH, segs=8, caps=False, detail=1, collide=False)
            m.rod(f'hook_{k}', (x, Y_ROD, Z_ROD - 0.029), (x, Y_ROD, top - 0.006), 0.0014, CH, segs=6, detail=1, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('chrome'):
            scale_marks(c, 0.8)
            c.mix(sstep(0.72, 0.8, c.noise(0.006, 75, 2)) * 0.5, srgb8(132, 88, 48), rough=0.6, metal=0.2)
            return
        c.alb *= (1 + (c.noise(0.3, 3, 2)[..., None] - 0.5) * 0.08)
        hem = 1 - sstep(bot + 0.03, bot + 0.26, z + (c.noise(0.03, 5) - 0.5) * 0.09)
        c.mix(hem * 0.55, srgb8(188, 164, 118), rough=0.5)
        c.mix(hem * sstep(0.62, 0.72, c.noise(0.008, 7, 3)) * 0.65, srgb8(150, 116, 96), rough=0.6)      # soap scum and pink mould specks
        c.mix((z < bot + 0.012) * 0.45, srgb8(172, 156, 120))
        c.mix(sstep(0.74, 0.80, c.noise(0.005, 9, 2)) * (z < 1.1) * 0.25, srgb8(236, 236, 228), rough=0.15)
    export('shower_rail_curtain', make, surfs, paint, 2048, [], [((x0 - 0.03, -0.27, bot), (x1 + 0.02, -0.165, Z_ROD))],
           'chrome rod across the alcove with a vinyl liner pushed to one end in limp folds, twelve rings, scum at the hem; modelled from scratch',
           {'rod': '1.524 m x 25 mm: 60 in rod listings', 'liner': '1.78 x 1.83 m: 70 x 72 in liner listings', 'place': 'same position as bathtub_alcove',
            'not_found': 'rod height 1.95 m and fold depth: chosen'}, anchor='same origin as bathtub_alcove: floor centre of the tub footprint')


# ------------------------------------------------------------ two-piece toilet
# 17-1/4 w x 28-1/4 d x 28-7/8 h in, rim 15 in: American Standard Cadet 3 round front (build.com, ferguson.com listings).
def toilet():
    W, D, H, RIM = 17.25 * IN, 28.25 * IN, 28.875 * IN, 15 * IN
    back = D / 2
    surfs = {'china': china((229, 227, 217), 0.08), 'seat': Surf('Plastic010', 0.35, srgb8(224, 221, 208), contrast=0.12, rough=0.22, rough_var=0.3, bump=0.1),
             'chrome': chrome(), 'water': Surf('Porcelain002', 0.30, srgb8(152, 160, 148), contrast=0.0, rough=0.05, rough_var=0.0, bump=0.0)}
    C, S, WA = 'china:ceramic:interior', 'seat:plastic:interior', 'water:interior'
    PY, PZ = 0.128, 0.404

    def make(m):
        n = 56 if m.lod == 0 else 16
        ell = lambda a, b, cy, z: [V(a * math.cos(2 * math.pi * k / n), cy + b * math.sin(2 * math.pi * k / n), z) for k in range(n)]
        rings = [ell(0.116, 0.190, -0.015, 0.0), ell(0.112, 0.184, -0.015, 0.028), ell(0.088, 0.142, -0.030, 0.115), ell(0.108, 0.170, -0.062, 0.215),
                 ell(0.162, 0.232, -0.092, 0.310), ell(0.180, 0.250, -0.100, RIM - 0.022), ell(0.180, 0.250, -0.100, RIM - 0.006), ell(0.170, 0.240, -0.100, RIM),
                 ell(0.130, 0.188, -0.112, RIM - 0.002), ell(0.119, 0.172, -0.112, RIM - 0.020), ell(0.098, 0.138, -0.102, 0.285), ell(0.058, 0.078, -0.062, 0.220)]
        m.loft('bowl', rings, C, cap=(0, 0, 1), smooth=50.0)
        m.loft('water', [ell(0.0815, 0.112, -0.090, 0.262), ell(0.0810, 0.1115, -0.090, 0.2621)], WA, cap=(0, 0, 1), smooth=30.0)
        m.box('trap', (-0.082, 0.095, 0.0), (0.082, 0.262, RIM - 0.006), C, bevel=0.060, collide=False)
        m.box('tank', (-W / 2 + 0.006, 0.170, RIM + 0.004), (W / 2 - 0.006, back - 0.004, H - 0.038), C, bevel=0.028, collide=False)
        m.box('tank_lid', (-W / 2, 0.162, H - 0.040), (W / 2, back, H), C, bevel=0.012, grain='x', collide=False)
        m.box('tank_neck', (-0.135, 0.150, RIM - 0.008), (0.135, 0.300, RIM + 0.006), C, bevel=0.004, collide=False)
        for k, sx in enumerate((-1, 1)):
            m.lathe(f'bolt_cap_{k}', (sx * 0.100, 0.045, 0.0), (0, 0, 1), [(0.016, 0.0), (0.015, 0.016), (0.007, 0.024), (0.0, 0.025)], C, segs=20, detail=1, collide=False)
            m.lathe(f'post_{k}', (sx * 0.072, PY + 0.006, RIM - 0.002), (0, 0, 1), [(0.012, 0.0), (0.012, 0.014), (0.009, 0.019), (0.0, 0.020)], S, segs=20, detail=1, collide=False)
        m.rod('supply', (-0.150, back, 0.170), (-0.150, 0.250, 0.170), 0.008, CH, segs=14, collide=False)
        m.tube('riser', lib.spline([V(-0.150, 0.250, 0.170), V(-0.158, 0.245, 0.270), V(-0.146, 0.250, RIM + 0.006)], 8), 0.0055, CH, segs=10, collide=False)
        m.lathe('stop_knob', (-0.150, 0.250, 0.170), (0, -1, 0), [(0.008, 0.0), (0.016, 0.014), (0.016, 0.022), (0.0, 0.024)], CH, segs=14, detail=1, collide=False)
        seat = m.node('seat', (0.0, PY, 0.398))
        so, si = lambda z, k=0.0: ell(0.182 - k, 0.232 - k, -0.112, z), lambda z, k=0.0: ell(0.122 + k, 0.162 + k, -0.122, z)
        m.loft('seat', [si(0.388, 0.004), so(0.388, 0.006), so(0.393), so(0.400), so(0.404, 0.006), si(0.404, 0.008), si(0.400), si(0.392), si(0.388, 0.004)], S, node=seat, smooth=50.0,
               boxes=[((-0.180, -0.343, 0.389), (0.180, 0.115, 0.403))])
        lid = m.node('lid', (0.0, PY, PZ + 0.002))
        lo = lambda z, k=0.0: ell(0.183 - k, 0.232 - k, -0.112, z)
        dot = lambda z: ell(0.004, 0.005, -0.112, z)
        m.loft('lid', [dot(0.4075), lo(0.4065, 0.012), lo(0.410, 0.001), lo(0.415), lo(0.421, 0.010), lo(0.426, 0.050), lo(0.428, 0.11), dot(0.429)], S, node=lid, smooth=50.0,
               boxes=[((-0.180, -0.343, 0.4075), (0.180, 0.115, 0.427))])
        for sol in m.solids:
            if sol.name == 'lid':
                sol.boxes, keep = [], sol.boxes
                m._cap(sol, 'under', dot(0.4075), (0, 0, -1))
                m._cap(sol, 'crown', dot(0.429), (0, 0, 1))
                sol.boxes = keep
                sol.normal_mode = 50.0
                m._done(sol)
        lv = m.node('lever', (-0.150, 0.168, 0.645))
        m.lathe('lever_boss', (-0.150, 0.170, 0.645), (0, -1, 0), [(0.019, 0.0), (0.017, 0.008), (0.010, 0.012), (0.0, 0.013)], CH, segs=28, collide=False)
        m.sweep('lever', [V(-0.150, 0.152, 0.645), V(-0.120, 0.146, 0.644), V(-0.085, 0.146, 0.641), V(-0.062, 0.146, 0.638)], circle(0.0075, m.segs(18)), CH, node=lv,
                scale=[1.0, 0.75, 0.9, 1.15], smooth=60.0, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('chrome'):
            scale_marks(c)
        elif c.mat.startswith('china'):
            inner = (np.hypot(x / 0.135, (y + 0.11) / 0.19) < 1.0) & (z > 0.21) & (z < RIM - 0.004)
            ring = np.exp(-((z - 0.264 - (c.noise(0.05, 3) - 0.5) * 0.008) / 0.0055) ** 2) * inner
            c.mix(ring * 0.65, srgb8(146, 112, 66), rough=0.35)
            c.mix(inner * sstep(0.55, 0.8, c.noise(0.012, 5, 3, (1, 1, 0.1))) * 0.25, srgb8(178, 156, 108), rough=0.2)
            c.mix((1 - sstep(0.008, 0.09, z + (c.noise(0.03, 7) - 0.5) * 0.05)) * 0.6, srgb8(160, 138, 96), rough=0.45)   # floor grime at the foot
            c.mix(sstep(0.6, 0.95, c.N[..., 2]) * (z > H - 0.02) * 0.3, srgb8(172, 164, 144), rough=0.45)
        elif c.mat.startswith('seat'):
            c.mix(sstep(0.35, 0.8, c.noise(0.20, 9)) * 0.3, srgb8(216, 200, 154))
            c.mix(c.near((0.0, -0.33, 0.40), 0.10, 0.6, 11) * 0.3, srgb8(150, 134, 102), rough=0.35)
    parts = [hinge('seat', 'seat', (0.0, PY, 0.398), (1, 0, 0), -90, (0.0, -0.340, 0.400), 'Lift seat', drives=['lid']),
             hinge('lid', 'lid', (0.0, PY, PZ + 0.002), (1, 0, 0), -92, (0.0, -0.343, 0.418), 'Lift lid'),
             turn('lever', 'lever', (-0.150, 0.168, 0.645), (0, -1, 0), -32, (-0.064, 0.138, 0.638), 'Flush', 0.3, drives=['effect:flush'])]
    boxes = [((-0.182, -0.352, 0.0), (0.182, 0.150, RIM)), ((-W / 2, 0.162, RIM), (W / 2, back, H)), ((-0.112, 0.128, 0.0), (0.112, 0.285, RIM))]
    export('toilet_two_piece', make, surfs, paint, 4096, parts, boxes,
           'two-piece toilet with hinged seat and lid, turning flush lever, water, supply pipe, modelled from scratch; water ring, foot grime',
           {'overall': '0.438 x 0.718 x 0.733 m, rim 0.381: American Standard Cadet 3 round front listings', 'place': 'back of the footprint against the wall',
            'not_found': 'bowl section, water level 0.262, lever position: chosen'})


# ------------------------------------------------------------ pedestal basin
# 22 x 17-1/2 x 34-1/4 in oval pedestal basin, bowl 18-1/4 x 11 x 6 in: American Standard Evolution listings.
def basin():
    W, D, H = 22 * IN, 17.5 * IN, 34.25 * IN
    back = D / 2
    surfs = {'china': china((229, 227, 217), 0.08), 'chrome': chrome(), 'cup': Surf('Porcelain002', 0.20, srgb8(122, 150, 140), contrast=0.08, rough=0.14, rough_var=0.15, bump=0.05),
             'brush': Surf('Plastic010', 0.10, srgb8(70, 112, 164), contrast=0.2, rough=0.25, bump=0.1), 'bristle': Surf('Plastic013B', 0.08, srgb8(226, 224, 210), contrast=0.9, rough=0.6, bump=0.9),
             'soap': Surf('Plastic013B', 0.20, srgb8(218, 196, 140), contrast=0.25, rough=0.35, bump=0.3)}
    C = 'china:ceramic:interior'
    taps = (('tap_hot', -0.102), ('tap_cold', 0.102))
    TY = 0.152

    def make(m):
        r = lambda cy, w, h, rad, z: m.rrect(0, cy, w, h, rad, z, 8)
        rings = [r(0.070, 0.200, 0.170, 0.080, H - 0.170), r(0.030, 0.370, 0.300, 0.130, H - 0.120), r(0.004, 0.525, 0.418, 0.130, H - 0.070), r(0.0, W, D, 0.110, H - 0.038),
                 r(0.0, W, D, 0.110, H - 0.008), r(0.0, W - 0.016, D - 0.016, 0.104, H),
                 r(-0.040, 0.466, 0.282, 0.140, H), r(-0.040, 0.450, 0.268, 0.133, H - 0.006), r(-0.040, 0.425, 0.250, 0.122, H - 0.028), r(-0.038, 0.385, 0.225, 0.110, H - 0.085),
                 r(-0.025, 0.280, 0.165, 0.080, H - 0.138), r(-0.012, 0.070, 0.070, 0.035, H - 0.150)]
        m.loft('basin', rings, C, cap=(0, 0, 1), smooth=50.0)
        ped = lambda w, h, z, cy=0.072: m.rrect(0, cy, w, h, min(w, h) * 0.42, z, 8)
        m.loft('pedestal', [ped(0.230, 0.200, 0.0), ped(0.224, 0.195, 0.025), ped(0.165, 0.150, 0.075), ped(0.132, 0.124, 0.30), ped(0.130, 0.122, 0.48), ped(0.150, 0.138, 0.62), ped(0.198, 0.169, H - 0.168)],
               C, smooth=50.0)
        m.lathe('drain', (0, -0.012, H - 0.150), (0, 0, 1), [(0.032, 0.0), (0.030, 0.0035), (0.019, 0.0038), (0.016, 0.0012), (0.0, 0.0016)], CH, segs=32, collide=False)
        m.lathe('spout_base', (0, TY, H), (0, 0, 1), [(0.027, 0.0), (0.024, 0.008), (0.015, 0.020)], CH, segs=32, collide=False)
        spout = lib.spline([V(0, TY, H + 0.010), V(0, TY, H + 0.058), V(0, TY - 0.022, H + 0.082), V(0, TY - 0.070, H + 0.080), V(0, TY - 0.092, H + 0.058)], 8 if m.lod == 0 else 2)
        m.sweep('spout', spout, circle(0.0115, m.segs(24)), CH, up=(1, 0, 0), smooth=60.0, collide=False)
        for name, x in taps:
            m.lathe(f'{name}_base', (x, TY, H), (0, 0, 1), [(0.026, 0.0), (0.022, 0.010), (0.012, 0.022)], CH, segs=32, collide=False)
            node = m.node(name, (x, TY, H + 0.020))
            cross_handle(m, name, (x, TY, H + 0.020), (0, 0, 1), node)
        # small things on the deck, each its own mesh
        cup = m.node('glass', (0.212, 0.108, H))
        m.lathe('glass', (0.212, 0.108, H), (0, 0, 1), [(0.0, 0.0), (0.028, 0.0), (0.030, 0.004), (0.035, 0.094), (0.0345, 0.096), (0.032, 0.094), (0.027, 0.008), (0.0, 0.007)], 'cup:interior',
                node=cup, segs=40, smooth=50.0, collide=False)
        br = m.node('toothbrush', (0.205, 0.100, H + 0.010))
        stick = [V(0.198, 0.096, H + 0.010), V(0.222, 0.108, H + 0.080), V(0.245, 0.120, H + 0.146), V(0.252, 0.123, H + 0.172)]
        m.sweep('toothbrush', lib.spline(stick, 6), circle(0.0046, m.segs(12)), 'brush:plastic:interior', node=br, smooth=60.0, collide=False)
        m.box('bristles', (0.2435, 0.1085, H + 0.150), (0.2555, 0.1185, H + 0.172), 'bristle:plastic:interior', bevel=0.0015, node=br, detail=1, collide=False)
        soap = m.node('soap', (-0.215, 0.100, H))
        dish = lambda w, h, z: m.rrect(-0.213, 0.100, w, h, min(w, h) * 0.45, z, 6)
        m.loft('soap_dish', [dish(0.084, 0.058, H), dish(0.096, 0.068, H + 0.009), dish(0.102, 0.072, H + 0.014), dish(0.092, 0.063, H + 0.013), dish(0.076, 0.050, H + 0.006)], C, node=soap, cap=(0, 0, 1), smooth=50.0)
        bar = m.box('soap_bar', (-0.244, 0.078, H + 0.0065), (-0.184, 0.121, H + 0.027), 'soap:plastic:interior', bevel=0.009, node=soap, grain='x', collide=False)
        m.turn(bar, (0, 0, 1), 11.0, (-0.214, 0.100, H))

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        base = np.minimum(np.hypot(np.abs(x) - 0.102, y - TY), np.hypot(x, y - TY))
        if c.mat.startswith('chrome'):
            scale_marks(c, 1.3)
            c.mix((1 - sstep(H + 0.004, H + 0.018, z)) * (z > H - 0.02) * 0.7, srgb8(188, 178, 148), rough=0.65, metal=0.1)
        elif c.mat.startswith('china'):
            top = (z > H - 0.004) & (c.name == 'basin')
            c.mix(np.exp(-((base - 0.031) / 0.008) ** 2) * top * sstep(0.3, 0.7, c.noise(0.008, 3)) * 0.85, srgb8(188, 170, 128), rough=0.55)
            inner = (np.hypot(x / 0.23, (y + 0.04) / 0.14) < 0.98) & (z < H - 0.01) & (z > H - 0.155)
            r = np.hypot(x, y + 0.012)
            c.mix(np.exp(-((r - 0.043) / 0.012) ** 2) * inner * 0.55, srgb8(140, 116, 76), rough=0.35)
            streak = np.exp(-((x - 0.005 * np.sin(y * 90)) / 0.007) ** 2) * (y > 0.0) * inner
            c.mix(streak * sstep(0.4, 0.7, c.noise(0.015, 5)) * 0.5, srgb8(160, 130, 82), rough=0.3)
            c.mix(sstep(0.82, 0.86, c.noise(0.004, 7, 2)) * inner * 0.35, srgb8(90, 108, 120), rough=0.2)        # dried toothpaste flecks
            c.mix((1 - sstep(0.01, 0.10, z)) * 0.55, srgb8(160, 140, 100), rough=0.5)
        elif c.mat.startswith('soap'):
            c.mix(sstep(0.45, 0.75, c.noise(0.008, 9)) * 0.35, srgb8(236, 226, 190), rough=0.55)
        elif c.mat.startswith('cup'):
            c.mix((1 - sstep(H + 0.004, H + 0.03, z)) * 0.4, srgb8(188, 182, 164), rough=0.4)
    parts = [turn('tap_hot', 'tap_hot', (-0.102, TY, H + 0.020), (0, 0, 1), 200, (-0.102, TY, H + 0.058), 'Hot tap', drives=['effect:basin_water']),
             turn('tap_cold', 'tap_cold', (0.102, TY, H + 0.020), (0, 0, 1), 200, (0.102, TY, H + 0.058), 'Cold tap', drives=['effect:basin_water'])]
    export('basin_wall_or_pedestal', make, surfs, paint, 4096, parts, [((-W / 2, -D / 2, H - 0.12), (W / 2, D / 2, H)), ((-0.115, -0.028, 0), (0.115, 0.172, H - 0.12))],
           'pedestal basin with two turning cross taps, spout, drain, tumbler with toothbrush and a soap dish, modelled from scratch; limescale, drain stain',
           {'basin': '0.559 x 0.444 x 0.870 m, bowl 0.46 x 0.28 x 0.15: American Standard Evolution listings', 'place': 'back of the footprint against the wall',
            'not_found': 'pedestal section, tap spacing 0.204: chosen', 'glass': 'an opaque ceramic tumbler, not clear glass'})


# ------------------------------------------------------------ medicine cabinet
# 16 x 26 x 4-1/2 in surface cabinet: Zenith / Zenna Home MM1027 listings.
def cabinet():
    W, H, D = 16 * IN, 26 * IN, 4.5 * IN
    hw, hh = W / 2, H / 2
    door_t = 0.018
    yb = -(D - door_t)          # front of the box
    surfs = {'steel': Surf('Paint001', 0.35, srgb8(226, 223, 212), contrast=0.08, rough=0.3, rough_var=0.3, bump=0.2),
             'mirror': Surf('Metal049A', 1.0, srgb8(228, 230, 228), contrast=0.0, rough=0.05, rough_var=0.0, bump=0.0, metal=1.0),
             'chrome': chrome()}
    S, MI = 'steel:painted-metal:interior', 'mirror:chrome'

    def make(m):
        t = 0.008
        kw = dict(bevel=0.0015)
        m.box('side_L', (-hw + 0.004, yb + 0.001, -hh + 0.004), (-hw + 0.004 + t, 0.0, hh - 0.004), S, skip='+y', **kw)
        m.box('side_R', (hw - 0.004 - t, yb + 0.001, -hh + 0.004), (hw - 0.004, 0.0, hh - 0.004), S, skip='+y', **kw)
        xi = hw - 0.004 - t
        m.box('floor', (-xi, yb + 0.001, -hh + 0.004), (xi, 0.0, -hh + 0.012), S, skip='+y -x +x', grain='x', **kw)
        m.box('roof', (-xi, yb + 0.001, hh - 0.012), (xi, 0.0, hh - 0.004), S, skip='+y -x +x', grain='x', **kw)
        m.box('back', (-xi, -0.006, -hh + 0.012), (xi, 0.0, hh - 0.012), S, bevel=0.0, skip='+y -x +x -z +z')
        for k, z in enumerate((-0.105, 0.098)):
            m.box(f'shelf_{k}', (-xi, yb + 0.010, z), (xi, -0.006, z + 0.006), S, bevel=0.0012, skip='-x +x +y', grain='x')
        node = m.node('mirror_door', (-hw - 0.001, yb - 0.001, 0.0))
        y0, y1 = -D, yb - 0.002
        b = 0.009
        m.box('door', (-hw, y0 + 0.002, -hh), (hw, y1, hh), S, bevel=0.0018, node=node, skip='-y', collide=False)
        for tag, lo, hi in (('t', (-hw, hh - b), (hw, hh)), ('b', (-hw, -hh), (hw, -hh + b)), ('l', (-hw, -hh + b), (-hw + b, hh - b)), ('r', (hw - b, -hh + b), (hw, hh - b))):
            m.box(f'rim_{tag}', (lo[0], y0, lo[1]), (hi[0], y0 + 0.002, hi[1]), CH, bevel=0.0007, node=node, skip='+y', grain='x' if tag in 'tb' else 'z', collide=False)
        outline = [(-hw + b, -hh + b), (hw - b, -hh + b), (hw - b, hh - b), (-hw + b, hh - b)]
        m.planar('mirror', outline, MI, (0, y0 + 0.0006, 0), (1, 0, 0), (0, 0, 1), node=node)
        door = [s for s in m.solids if s.name == 'door']
        for s in door:
            s.boxes = [(V(-hw, -D, -hh), V(hw, y1, hh))]
        for k, z in enumerate((-hh + 0.08, hh - 0.08)):
            m.rod(f'hinge_{k}', (-hw - 0.001, yb - 0.001, z - 0.025), (-hw - 0.001, yb - 0.001, z + 0.025), 0.0030, CH, segs=14, detail=1, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('mirror'):
            # silvering gone at the edges, thickest along the bottom where the water sits
            d = np.minimum(hw - 0.009 - np.abs(c.local[..., 0]), hh - 0.009 - np.abs(c.local[..., 2]))
            low = 0.5 + 1.0 * sstep(0.0, -hh, c.local[..., 2])
            creep = 1 - sstep(0.0, 0.006, d / low + (c.noise(0.010, 3, 3) - 0.42) * 0.022)
            c.mix(creep * 0.85, srgb8(104, 92, 72), rough=0.45, metal=0.3)
            spot = sstep(0.80, 0.84, c.noise(0.005, 5, 2)) * (1 - sstep(0.015, 0.060, d))
            c.mix(spot * 0.6, srgb8(60, 52, 42), rough=0.4, metal=0.2)
            c.mix(sstep(0.86, 0.9, c.noise(0.0025, 7, 2)) * sstep(0.0, -hh, c.local[..., 2]) * 0.3, srgb8(214, 214, 206), rough=0.3, metal=0.5)   # splashes
        elif c.mat.startswith('chrome'):
            scale_marks(c)
        else:
            c.mix(sstep(0.4, 0.8, c.noise(0.15, 9)) * 0.2, srgb8(212, 196, 152))
            up = sstep(0.8, 0.95, c.N[..., 2])
            c.mix(up * sstep(0.66, 0.7, c.noise(0.03, 11, 2)) * (1 - sstep(0.70, 0.74, c.noise(0.03, 11, 2))) * 0.45, srgb8(128, 84, 46), rough=0.5)   # rust rings
            c.mix(sstep(0.82, 0.86, c.noise(0.006, 13, 2)) * (1 - sstep(0.002, 0.02, c.edge())) * 0.8, srgb8(122, 80, 48), rough=0.6)
    parts = [hinge('mirror_door', 'mirror_door', (-hw - 0.001, yb - 0.001, 0.0), (0, 0, 1), -100, (hw - 0.02, -D - 0.004, -0.02), 'Open cabinet')]
    export('medicine_cabinet', make, surfs, paint, 2048, parts, [((-hw, -D, -hh), (hw, 0, hh))],
           'surface-mounted steel cabinet with a flat mirror door and two shelves, modelled from scratch; edge spotting, rust rings',
           {'overall': '0.406 x 0.660 x 0.114 m: Zenith MM1027 listings', 'mount': 'centre about 1.45 m above the floor: chosen', 'mirror': 'flat, metal 1, roughness 0.05, no normal detail'},
           anchor='middle of the back, on the wall; front +Z in the GLB')


# ------------------------------------------------------------ towel on a bar
# 24 in bar, 4-1/4 in projection: 24 in towel bar listings (Symmons on ferguson.com). Towel size chosen.
def towel():
    L, PROJ = 24 * IN, 4.25 * IN
    yb, rb = -(PROJ - 0.011), 0.010
    TW, FRONT, BACK = 0.44, 0.40, 0.31
    surfs = {'towel': Surf('Fabric030', 0.12, srgb8(112, 136, 148), contrast=0.7, rough=0.96, bump=1.6), 'chrome': chrome()}
    T = 'towel:fabric:interior'
    R = rb + 0.0085
    arc = math.pi * R
    total = FRONT + arc + BACK

    def point(u, s, off):
        """u across 0..1, s along the cloth from the front hem; off = out from the middle of the thickness."""
        x = -TW / 2 + TW * u
        if s < FRONT:
            y, z, n = yb - R, -(FRONT - s), V(0, -1, 0)
            drop = -z
        elif s < FRONT + arc:
            a = (s - FRONT) / R
            y, z, n = yb - R * math.cos(a), R * math.sin(a), V(0, -math.cos(a), math.sin(a))
            drop = 0.0
        else:
            y, z, n = yb + R, -(s - FRONT - arc), V(0, 1, 0)
            drop = -z
        k = min(1.0, drop / 0.10)
        wave = (0.010 * math.sin(u * 9.5 + 0.7) + 0.005 * math.sin(u * 23 + 2)) * k * (1.0 if s < FRONT else 0.45)
        x += 0.008 * math.sin(u * 6 + 1) * k - (u - 0.5) * 0.022 * k
        z += 0.010 * math.sin(u * 3.4) * min(1.0, drop / 0.3)
        return V(x, y - wave, z) + n * off

    def make(m):
        nu, ns = (40, 60) if m.lod == 0 else (10, 16)
        ss = [total * j / ns for j in range(ns + 1)]
        for name, off, flip in (('towel_out', 0.0062, False), ('towel_in', -0.0062, True)):
            m.patch(name, [[point(i / nu, s, off) for i in range(nu + 1)] for s in ss], T, flip=flip, k=1.0)
        for tag, u, flip in (('left', 0.0, True), ('right', 1.0, False)):
            m.patch(f'edge_{tag}', [[point(u, s, 0.0062 if u == 1.0 else -0.0062), point(u, s, 0.0) + V(0.0025 if u else -0.0025, 0, 0), point(u, s, -0.0062 if u == 1.0 else 0.0062)] for s in ss], T, detail=1)
        for tag, s, flip in (('hem_f', 0.0, False), ('hem_b', total, True)):
            m.patch(f'{tag}', [[point(i / nu, s, -0.0062 if s == 0.0 else 0.0062) for i in range(nu + 1)],
                               [point(i / nu, s, 0.0) - V(0, 0, 0.004) for i in range(nu + 1)],
                               [point(i / nu, s, 0.0062 if s == 0.0 else -0.0062) for i in range(nu + 1)]], T, detail=1, flip=True)
        m.rod('bar', (-L / 2, yb, 0.0), (L / 2, yb, 0.0), rb, CH, segs=28, smooth=50.0, collide=False)
        for k, sx in enumerate((-1, 1)):
            x = sx * (L / 2 + 0.008)
            m.lathe(f'flange_{k}', (x, 0.0, 0.0), (0, -1, 0), [(0.027, 0.0), (0.025, 0.007), (0.014, 0.012), (0.011, -yb - 0.012), (0.015, -yb - 0.004), (0.015, -yb + 0.008), (0.0, -yb + 0.011)], CH, segs=32, smooth=45.0, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('chrome'):
            scale_marks(c, 0.7)
            return
        c.alb *= (1 + (c.noise(0.16, 3, 2)[..., None] - 0.5) * 0.16)
        c.mix(sstep(-FRONT + 0.16, -FRONT, z) * 0.3, srgb8(120, 118, 104))
        for zz in (-FRONT + 0.075, -FRONT + 0.105):       # the woven border
            c.mix((np.abs(z - zz) < 0.006).astype(np.float32) * 0.6, srgb8(186, 184, 168))
        c.mix(np.exp(-(z / 0.03) ** 2) * 0.25, srgb8(156, 164, 160))
    lo = -FRONT - 0.012
    hi = R + 0.012
    export('towel_on_bar', make, surfs, paint, 2048, [], [((-L / 2 - 0.035, -PROJ, lo), (L / 2 + 0.035, 0, hi))],
           'a used bath towel folded over a chrome bar, modelled from scratch; faded, woven border',
           {'bar': '0.610 m, 0.108 m projection: 24 in towel bar listings', 'mount': 'bar about 1.2 m above the floor: chosen', 'not_found': 'towel 0.44 wide, drops 0.40 and 0.31: chosen'},
           shift=(0, 0, -(lo + hi) / 2), anchor='middle of the back, on the wall; front +Z in the GLB')


# ------------------------------------------------------------ bath mat
# 17 x 24 in: retailer listings for cotton bath mats.
def mat():
    W, D, T = 24 * IN, 17 * IN, 0.012
    surfs = {'mat': Surf('Fabric030', 0.42, srgb8(176, 164, 138), contrast=0.35, rough=0.97, bump=1.3)}
    M = 'mat:fabric:interior'

    def lift(x, y):
        d = math.hypot(x - W / 2, y + D / 2)
        return 0.020 * max(0.0, 1 - d / 0.13) ** 2 + 0.0035 * max(0.0, math.sin(x * 19 + y * 7)) * max(0.0, math.sin(y * 13 - 1))

    def make(m):
        nx, ny = (48, 34) if m.lod == 0 else (8, 6)

        def pt(i, j, z):
            u, v = -1 + 2 * i / nx, -1 + 2 * j / ny
            x, y = W / 2 * u, D / 2 * v
            k = 0.018
            x *= 1 - k * abs(v) ** 6 / W * 2
            y *= 1 - k * abs(u) ** 6 / D * 2
            return V(x + 0.004 * math.sin(v * 4), y + 0.003 * math.sin(u * 5), lift(x, y) + z)
        m.patch('top', [[pt(i, j, T * (0.45 if i in (0, nx) or j in (0, ny) else 1.0)) for i in range(nx + 1)] for j in range(ny + 1)], M)
        loop = [(i, 0) for i in range(nx + 1)] + [(nx, j) for j in range(1, ny + 1)] + [(i, ny) for i in range(nx - 1, -1, -1)] + [(0, j) for j in range(ny - 1, -1, -1)]
        m.patch('edge', [[pt(i, j, 0.0) for i, j in loop], [pt(i, j, T * 0.45) for i, j in loop]], M)

    def paint(c):
        x, y = c.P[..., 0], c.P[..., 1]
        c.alb *= (1 + (c.noise(0.006, 3, 3)[..., None] - 0.5) * 0.45 + (c.noise(0.035, 4, 2)[..., None] - 0.5) * 0.18)
        c.mix(np.exp(-((x + 0.03) / 0.11) ** 2 - ((y - 0.02) / 0.09) ** 2) * 0.5, srgb8(132, 118, 92))       # trodden flat and grey
        border = ((np.abs(x) > W / 2 - 0.055) | (np.abs(y) > D / 2 - 0.055)) & ((np.abs(x) < W / 2 - 0.035) | (np.abs(y) < D / 2 - 0.035))
        c.mix(border * 0.35, srgb8(122, 130, 124))
        c.mix(sstep(0.6, 0.85, c.noise(0.08, 5)) * 0.25, srgb8(148, 128, 92))
    export('bath_mat', make, surfs, paint, 2048, [], [((-W / 2, -D / 2, 0), (W / 2, D / 2, T))],
           'a cotton bath mat with one corner turned up, modelled from scratch; trodden middle, woven band',
           {'mat': '0.610 x 0.432 m: 17 x 24 in listings', 'not_found': 'pile height 12 mm: chosen'})


# ------------------------------------------------------------ toilet roll holder
def roll():
    wpx, rr = 0.102, 0.052
    yc = -0.072
    surfs = {'chrome': chrome(), 'paper': Surf('Paper001', 0.12, srgb8(232, 230, 222), contrast=0.5, rough=0.93, bump=1.0),
             'card': Surf('Paper001', 0.10, srgb8(160, 126, 88), contrast=0.7, rough=0.9, bump=0.6)}
    P, CA = 'paper:interior', 'card:interior'
    hx = wpx / 2 + 0.014

    def make(m):
        for k, sx in enumerate((-1, 1)):
            m.lathe(f'plate_{k}', (sx * hx, 0.0, 0.0), (0, -1, 0), [(0.024, 0.0), (0.022, 0.007), (0.010, 0.012)], CH, segs=28, collide=False)
            m.tube(f'arm_{k}', lib.spline([V(sx * hx, -0.008, 0.0), V(sx * hx, -0.050, 0.0), V(sx * hx, yc, 0.0)], 4), 0.0065, CH, segs=16, smooth=60.0, collide=False)
            m.lathe(f'knob_{k}', (sx * hx, yc, 0.0), (sx, 0, 0), [(0.010, -0.006), (0.010, 0.004), (0.006, 0.009), (0.0, 0.010)], CH, segs=20, detail=1, collide=False)
        m.rod('spindle', (-hx, yc, 0.0), (hx, yc, 0.0), 0.0075, CH, segs=18, collide=False)
        zc = -0.012         # the roll hangs on its core from the top of the spindle
        m.lathe('roll', (-wpx / 2, yc, zc), (1, 0, 0), [(0.0215, 0.0), (rr - 0.002, 0.0), (rr, 0.002), (rr, wpx - 0.002), (rr - 0.002, wpx), (0.0215, wpx)], P, segs=56, smooth=40.0, collide=False)
        m.lathe('core', (-wpx / 2, yc, zc), (1, 0, 0), [(0.0215, wpx), (0.020, wpx + 0.0004), (0.020, -0.0004), (0.0215, 0.0)], CA, segs=56, smooth=40.0, collide=False)
        rows = []
        for j in range(9):       # the loose end, off the front of the roll
            t = j / 8
            z = zc - 0.105 * (1 - t)
            y = yc - rr - 0.0006 - 0.006 * (1 - t) ** 2 + (0.0 if t < 1 else 0.0)
            rows.append([V(-wpx / 2 + wpx * i / 6, y - 0.002 * math.sin(i * 1.4) * (1 - t), z + (0.004 if i in (2, 3) and j == 0 else 0.0)) for i in range(7)])
        m.patch('sheet', rows, P)
        m.patch('sheet_back', [[p + V(0, 0.0003, 0) for p in r] for r in rows], P, flip=True, detail=1)

    def paint(c):
        x, z = c.P[..., 0], c.P[..., 2]
        if c.mat.startswith('chrome'):
            scale_marks(c, 0.8)
        elif c.mat.startswith('paper'):
            c.mix(((np.abs(z + 0.012 + 0.098) < 0.0006) & (c.name != 'roll')).astype(np.float32) * 0.4, srgb8(170, 168, 160))
            c.mix(((np.abs(x % 0.006 - 0.003) < 0.0006) & (np.abs(z + 0.012 + 0.098) < 0.0012)).astype(np.float32) * 0.6, srgb8(130, 128, 122))
    lo, hi = -0.012 - 0.105, -0.012 + rr
    export('toilet_roll_holder', make, surfs, paint, 2048, [], [((-hx - 0.024, yc - rr - 0.008, lo), (hx + 0.024, 0, hi))],
           'chrome post-and-spindle holder with a part-used roll and its loose sheet, modelled from scratch',
           {'mount': 'spindle about 0.66 m above the floor: chosen', 'not_found': 'roll 0.102 wide x 0.104 across and holder: recalled common sizes'},
           shift=(0, 0, -(lo + hi) / 2), anchor='middle of the back, on the wall; front +Z in the GLB')


# ------------------------------------------------------------ kettle grill
# 18-1/2 w x 23 d x 36 h in: Weber Original Kettle 18 in listings.
def grill():
    R, H = 18.5 * IN / 2, 36 * IN
    zr = 0.662
    surfs = {'enamel': Surf('Paint001', 0.35, srgb8(70, 68, 66), contrast=0.15, rough=0.34, rough_var=0.5, bump=0.3),
             'leg': Surf('Metal049A', 0.30, srgb8(132, 128, 120), contrast=0.6, rough=0.48, rough_var=0.6, bump=0.6, metal=1.0),
             'iron': Surf('Rust004', 0.30, srgb8(112, 70, 46), contrast=0.9, rough=0.75, bump=1.0, metal=0.3),
             'wood': Surf('fine_grained_wood', 0.60, srgb8(120, 96, 72), contrast=1.2, rough=0.7, bump=1.0),
             'tyre': Surf('Rubber004', 0.40, srgb8(38, 36, 34), contrast=0.6, rough=0.8, bump=0.7),
             'ash': Surf('Ground054', 0.25, srgb8(132, 128, 120), contrast=0.7, rough=0.98, bump=1.0),
             'char': Surf('Ground054', 0.10, srgb8(44, 40, 38), contrast=0.9, rough=0.85, bump=1.0)}
    E, LG, I, WD, TY, AS, CR = 'enamel:painted-metal:rusty', 'leg:aluminum:weathered', 'iron:rusted-metal', 'wood:wood:aged', 'tyre:rubber:aged', 'ash:soil', 'char:soil'

    def make(m):
        bowl = [(0.0, 0.502), (0.085, 0.507), (0.158, 0.528), (0.208, 0.566), (0.230, 0.610), (R - 0.002, 0.645), (R, zr - 0.004), (R - 0.006, zr - 0.001), (R - 0.010, zr - 0.006),
                (0.220, 0.615), (0.150, 0.541), (0.0, 0.516)]
        round_ = lambda pts: [tuple(p) for p in lib.spline(pts, 4 if m.lod == 0 else 1)]
        bowl = round_(bowl[:6]) + bowl[6:9] + round_(bowl[9:])
        m.lathe('bowl', (0, 0, 0), (0, 0, 1), bowl, E, segs=72, smooth=45.0, collide=False)
        lid = m.node('lid', (0.0, 0.0, zr))
        dome = [(R - 0.010, zr + 0.001), (R - 0.002, zr), (R + 0.001, zr + 0.012), (R - 0.004, zr + 0.042), (0.206, zr + 0.090), (0.150, zr + 0.132), (0.075, zr + 0.160), (0.0, zr + 0.170),
                (0.0, zr + 0.163), (0.075, zr + 0.153), (0.147, zr + 0.126), (0.200, zr + 0.086), (0.222, zr + 0.040), (R - 0.010, zr + 0.001)]
        dome = dome[:3] + round_(dome[3:8]) + round_(dome[8:13]) + dome[13:]
        m.lathe('lid', (0, 0, 0), (0, 0, 1), dome, E, segs=72, node=lid, smooth=45.0, collide=False)
        m.lathe('vent', (0.075, 0.0, zr + 0.156), (0.20, 0, 1), [(0.046, 0.0), (0.044, 0.006), (0.010, 0.008), (0.008, 0.017), (0.0, 0.018)], LG, segs=36, node=lid, detail=1, collide=False)
        for k, x in enumerate((-0.070, 0.070)):
            m.rod(f'stem_{k}', (x, -0.060, zr + 0.145), (x, -0.060, H - 0.026), 0.0075, LG, segs=14, node=lid, detail=1, collide=False)
        m.sweep('lid_grip', [V(-0.092, -0.060, H - 0.017), V(0.092, -0.060, H - 0.017)], circle(0.017, m.segs(24)), WD, node=lid, smooth=60.0, collide=False)
        for sol in m.solids:
            if sol.name == 'lid':
                sol.boxes = [(V(-R, -R, zr + 0.001), V(R, R, H))]       # one box for the whole lid in the motion check
        for k, (sx, sy) in enumerate(((0, -1), (-0.87, 0.5), (0.87, 0.5))):
            top = V(sx * 0.150, sy * 0.150, 0.540)
            foot = V(sx * 0.232, sy * 0.262, 0.075 if sy > 0 else 0.010)
            m.rod(f'leg_{k}', top, foot, 0.0125, LG, segs=16, collide=False)
            if sy < 0:
                m.lathe('boot', foot - V(0, 0, 0.010), (0, 0, 1), [(0.0, 0.0), (0.016, 0.0), (0.016, 0.022), (0.012, 0.026)], TY, segs=16, detail=1, collide=False)
            else:
                o = foot + V(math.copysign(0.014, sx), 0, 0)
                m.lathe(f'tyre_{k}', o, (math.copysign(1, sx), 0, 0), [(0.030, 0.0), (0.068, 0.002), (0.075, 0.012), (0.075, 0.026), (0.068, 0.036), (0.030, 0.038)], TY, segs=36, smooth=45.0, collide=False)
                m.lathe(f'hub_{k}', o, (math.copysign(1, sx), 0, 0), [(0.0, -0.002), (0.031, 0.001), (0.028, 0.039), (0.008, 0.041), (0.007, 0.050), (0.0, 0.051)], LG, segs=28, detail=1, collide=False)
        ws = [V(x * 0.206, y * 0.228, 0.190) for x, y in ((0, -1), (-0.87, 0.5), (0.87, 0.5))]
        for k in range(3):
            m.rod(f'brace_{k}', ws[k], ws[(k + 1) % 3], 0.0055, LG, segs=10, detail=1, collide=False)
        m.lathe('ash_pan', (0, 0, 0.300), (0, 0, 1), [(0.0, 0.0), (0.105, 0.003), (0.125, 0.030), (0.121, 0.031), (0.102, 0.009), (0.0, 0.007)], LG, segs=48, smooth=40.0, collide=False)
        for k, a in enumerate((90, 210, 330)):
            a = math.radians(a)
            m.rod(f'pan_arm_{k}', (0.122 * math.cos(a), 0.122 * math.sin(a), 0.325), (0.20 * math.cos(a), 0.20 * math.sin(a), 0.330), 0.0035, LG, segs=8, detail=1, collide=False)
        for name, z, rad, pitch, r in (('grate', zr - 0.020, R - 0.016, 0.026, 0.0026), ('coal_grate', 0.570, 0.192, 0.040, 0.0045)):
            ring = [V(rad * math.cos(t), rad * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, m.segs(48) + 1)]
            m.tube(f'{name}_ring', ring, 0.0042, I, segs=8, caps=False, collide=False)
            k = -int((rad - 0.02) / pitch)
            while k * pitch < rad - 0.015:
                y = k * pitch
                e = math.sqrt(rad * rad - y * y)
                m.rod(f'{name}_{k}', (-e, y, z + 0.002), (e, y, z + 0.002), r, I, segs=8, detail=1, collide=False)
                k += 1
        rng = np.random.default_rng(9)
        for i in range(26):
            x, y = rng.uniform(-0.11, 0.11), rng.uniform(-0.11, 0.11)
            rad = float(rng.uniform(0.012, 0.026))
            m.lathe(f'coal_{i}', (x, y, 0.573), (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 1), [(0.0, 0.0), (rad, rad * 0.35), (rad * 0.7, rad * 0.95), (0.0, rad * 1.1)],
                    CR if i % 3 else AS, segs=int(rng.integers(5, 8)), smooth=20.0, detail=1, collide=False)
        m.lathe('ash_bed', (0, 0, 0.5165), (0, 0, 1), [(0.150, 0.026), (0.07, 0.014), (0.0, 0.012)], AS, segs=40, collide=False)

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        if c.mat.startswith('enamel'):
            # the gloss has gone ashen on the crown; rust breaks out round the rim and where it sits wet
            up = sstep(0.2, 0.95, c.N[..., 2])
            c.mix(sstep(0.35, 0.75, c.noise(0.16, 3, 3)) * (0.35 + 0.4 * up), srgb8(136, 132, 124), rough=0.7)
            rim = np.exp(-((z - zr) / 0.022) ** 2) + 0.7 * sstep(0.56, 0.50, z) + 0.5 * up * sstep(zr + 0.13, zr + 0.17, z)
            rust = sstep(0.60, 0.68, c.noise(0.075, 5, 5) + 0.14 * (c.noise(0.008, 6, 3) - 0.5) + 0.26 * (np.clip(rim, 0, 1) - 0.5))
            c.mix(rust, srgb8(120, 66, 34), rough=0.82, metal=0.15)
            c.mix(sstep(0.62, 0.72, c.noise(0.006, 7, 3)) * rust, srgb8(66, 36, 22))
            run = sstep(0.62, 0.74, c.noise(0.009, 9, 3, (1, 1, 0.06))) * (z < zr) * (z > 0.53)
            c.mix(run * 0.45, srgb8(118, 74, 42), rough=0.6)
        elif c.mat.startswith('leg'):
            c.mix(sstep(0.45, 0.75, c.noise(0.05, 11)) * 0.5, srgb8(120, 108, 90), rough=0.7, metal=0.5)
            c.mix((1 - sstep(0.05, 0.3, z)) * sstep(0.5, 0.7, c.noise(0.012, 13)) * 0.7, srgb8(116, 70, 38), rough=0.8, metal=0.2)
        elif c.mat.startswith('tyre'):
            c.mix(sstep(0.4, 0.8, c.noise(0.02, 15)) * 0.5, srgb8(96, 86, 68), rough=0.9)
        elif c.mat.startswith('wood'):
            c.mix(sstep(0.4, 0.8, c.noise(0.03, 17)) * 0.45, srgb8(150, 140, 122), rough=0.85)
    parts = [dict(id='lid', motion=dict(type='slide', offset=[0, 0, 0.26]), nodes=['lid'], handle=[0.0, -0.06, lib.r4([H - 0.017])[0]], prompt='Lift lid', seconds=0.8,
                  collider=True, drives=[], opened_by='hand', locked=False)]
    export('grill', make, surfs, paint, 2048, parts, [((-R, -R, 0.49), (R, R, zr)), ((-0.23, -0.29, 0), (0.23, 0.22, 0.49)), ((-R, -R, zr), (R, R, H))],
           'small old kettle charcoal grill: ash-grey rusting enamel, lifting lid with wooden grip, grates, cold charcoal and ash, tripod with two wheels; modelled from scratch',
           {'overall': '0.470 x 0.584 x 0.914 m: Weber Original Kettle 18 in listings (size only, no maker marks)', 'not_found': 'bowl depth, leg splay, wheel 0.15, lid lift 0.26: chosen'})


ITEMS = dict(bathtub_alcove=bathtub, shower_rail_curtain=shower, toilet_two_piece=toilet, basin_wall_or_pedestal=basin, medicine_cabinet=cabinet,
             towel_on_bar=towel, bath_mat=mat, toilet_roll_holder=roll, grill=grill)
if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    for item in args or ITEMS:
        ITEMS[item]()
