"""Base cabinet, sink base, drawer base, wall cabinet and laminate counters.

run.sh cabinets.py [item ...]
Frame: x right, y back, z up; front -y. Origin of every module: centre of its footprint on the floor
(wall cabinet: at its own bottom; counters: on the floor, with the slab at 0.876 m, so a counter takes
the same position as the cabinets under it).
"""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep

# sizes. refs/REFS.md [K] (bobvila.com, search summary): counter 36 in, base 34.5 in x 24 in deep,
# counter 25 in deep, wall units 12 in deep, 18 in above the counter.
BASE_H, BASE_D, TOP_Z, COUNTER_OVER = 0.876, 0.610, 0.914, 0.025
WALL_D, WALL_GAP = 0.305, 0.457
# not found in the references; values recalled from common cabinet practice and labelled so
TOE_H, TOE_IN, WALL_H, SPLASH_H, DOOR_T, STILE, SIDE_T = 0.102, 0.076, 0.762, 0.102, 0.019, 0.038, 0.016
OVERLAY, DGAP = 0.010, 0.0015

CONTRAST = 1.0      # the scan's own grain: p90/p10 1.63 at 1.5 mm; photographed doors have about 1.5
SURFS = {
    # stained oak in the scan's own hue (r/g 1.71, g/b 2.15), not a photograph's colour: a camera's contrast is in that
    'oak': Surf('oak_veneer_01', 1.83, srgb8(124, 96, 66), contrast=CONTRAST, rough=0.46, rough_var=0.5, bump=0.35, hue_var=0.08),
    'frame': Surf('oak_veneer_01', 1.83, srgb8(112, 87, 59), contrast=CONTRAST, rough=0.50, rough_var=0.5, bump=0.35),
    'inner': Surf('oak_veneer_01', 1.83, srgb8(176, 143, 104), contrast=0.55, rough=0.62, rough_var=0.6, bump=0.3),
    'lam': Surf('Plastic013B', 0.50, srgb8(226, 222, 211), contrast=0.25, rough=0.34, rough_var=0.5, bump=0.18),
    'chip': Surf('Chipboard004', 0.35, srgb8(150, 118, 80), contrast=1.0, rough=0.82, bump=0.8),
    'brass': Surf('Metal049A', 0.30, srgb8(150, 128, 86), contrast=0.5, rough=0.38, rough_var=0.8, bump=0.4, metal=1.0),
    'hinge': Surf('Metal032', 0.20, srgb8(104, 88, 64), contrast=0.6, rough=0.45, bump=0.5, metal=1.0),
}
OAK, FRAME, INNER = 'door:wood:interior', 'frame:wood:interior', 'inner:wood:interior'
MATS = {'oak': OAK, 'frame': FRAME, 'inner': INNER, 'lam': 'lam:plastic:interior', 'chip': 'chip:wood:interior',
        'brass': 'brass:brass:interior', 'hinge': 'hinge:metal:interior'}
# materials are looked up by the part before ':'
SURFS = {'door': SURFS['oak'], 'frame': SURFS['frame'], 'inner': SURFS['inner'], 'lam': SURFS['lam'], 'chip': SURFS['chip'],
         'brass': SURFS['brass'], 'hinge': SURFS['hinge']}


class Cab:
    def __init__(self, item, w, d, h):
        self.item, self.w, self.d, self.h = item, w, d, h
        self.y0 = -d / 2
        self.yf = self.y0 + DOOR_T          # front plane of the face frame
        self.parts, self.pulls, self.chips = [], [], []


def pull(m, cab, name, x, z, node, vertical):
    yf = cab.y0
    half = 0.048
    ax = V(0, 0, 1) if vertical else V(1, 0, 0)
    c = V(x, yf, z)
    for k, s in enumerate((-1, 1)):
        a = c + ax * s * half
        m.lathe(f'pull_{name}_post{k}', a, (0, -1, 0), [(0.0062, 0.0), (0.0058, 0.0015), (0.0040, 0.0035), (0.0040, 0.021)],
                MATS['brass'], segs=10, node=node, detail=1, collide=False)
    p = c + V(0, -0.0245, 0)
    path = [p - ax * (half + 0.009), p - ax * (half + 0.006), p, p + ax * (half + 0.006), p + ax * (half + 0.009)]
    r = 0.0048
    m.sweep(f'pull_{name}_bar', path, [(r * math.cos(a), r * math.sin(a)) for a in np.linspace(0, 2 * math.pi, m.segs(10), endpoint=False)],
            MATS['brass'], node=node, detail=1, scale=[0.45, 0.9, 1.0, 0.9, 0.45], up=(0, 1, 0))


def door(m, cab, name, x0, x1, z0, z1, hinge_left, sag_deg, out_mm, pull_at, open_deg=95.0):
    node = m.node(f'door_{name}', (x0 - 0.004 if hinge_left else x1 + 0.004, cab.yf - 0.005, z0))
    s = m.box(f'door_{name}', (x0, cab.y0 - out_mm, z0), (x1, cab.yf - DGAP - out_mm, z1), MATS['oak'], bevel=0.0018, grain='z', node=node)
    # hung a hair out of true about its own front axis
    m.turn(s, (0, 1, 0), sag_deg, (x0 if hinge_left else x1, cab.y0, z1))
    hx = x0 - 0.004 if hinge_left else x1 + 0.004
    sgn = 1 if hinge_left else -1
    for k, z in enumerate((z0 + 0.075, z1 - 0.075)):
        m.rod(f'hinge_{name}{k}', (hx, cab.yf - 0.005, z - 0.0275), (hx, cab.yf - 0.005, z + 0.0275), 0.0036, MATS['hinge'], segs=10, detail=1, collide=False)
        m.box(f'leaf_{name}{k}', (hx - sgn * 0.013, cab.yf - 0.0016, z - 0.026), (hx - sgn * 0.0005, cab.yf, z + 0.026), MATS['hinge'],
              bevel=0.0004, skip='+y', detail=1, collide=False)
    px, pz = pull_at
    pull(m, cab, name, px, pz, node, True)
    cab.pulls.append((px, cab.y0, pz))
    cab.parts.append(dict(id=f'door_{name}', motion=dict(type='hinge', pivot=lib.r4((hx, cab.yf - 0.005, z0)), axis=[0, 0, 1],
                                                         open_deg=-open_deg if hinge_left else open_deg),
                          nodes=[node], handle=lib.r4((px, cab.y0 - 0.03, pz)), prompt='Open cupboard', seconds=0.6,
                          collider=True, drives=[], opened_by='hand', locked=False))


def drawer(m, cab, name, ox0, ox1, oz0, oz1, skew_deg=0.0, travel=0.38):
    """opening of the face frame ox0..ox1, oz0..oz1; front overlays it."""
    x0, x1, z0, z1 = ox0 - OVERLAY, ox1 + OVERLAY, oz0 - OVERLAY, oz1 + OVERLAY
    node = m.node(f'drawer_{name}', ((x0 + x1) / 2, cab.y0, z0))
    f = m.box(f'drawer_{name}', (x0, cab.y0, z0), (x1, cab.yf - DGAP, z1), MATS['oak'], bevel=0.0018, grain='x', node=node)
    if skew_deg:
        m.turn(f, (0, 1, 0), skew_deg, ((x0 + x1) / 2, cab.y0, (z0 + z1) / 2))
    bx0, bx1, bz0 = ox0 + 0.013, ox1 - 0.013, oz0 + 0.012
    bz1 = min(oz1 - 0.012, bz0 + 0.11)
    yb0, yb1 = cab.yf - DGAP, cab.yf + min(0.47, cab.d - 0.09)
    t = 0.012
    kw = dict(bevel=0.0012, node=node, grain='y', detail=1)
    m.box(f'box_{name}_L', (bx0, yb0, bz0), (bx0 + t, yb1, bz1), MATS['inner'], skip='-y', **kw)
    m.box(f'box_{name}_R', (bx1 - t, yb0, bz0), (bx1, yb1, bz1), MATS['inner'], skip='-y', **kw)
    m.box(f'box_{name}_B', (bx0 + t, yb1 - t, bz0 + 0.006), (bx1 - t, yb1, bz1 - 0.012), MATS['inner'], skip='-x +x', bevel=0.0012, node=node, grain='x', detail=1)
    m.box(f'box_{name}_bot', (bx0 + t, yb0, bz0), (bx1 - t, yb1, bz0 + 0.006), MATS['inner'], skip='-y -x +x', bevel=0.0, node=node, grain='x', detail=1)
    pz = (z0 + z1) / 2
    pull(m, cab, name, (x0 + x1) / 2, pz, node, False)
    cab.pulls.append(((x0 + x1) / 2, cab.y0, pz))
    cab.parts.append(dict(id=f'drawer_{name}', motion=dict(type='slide', offset=[0, -travel, 0]), nodes=[node],
                          handle=lib.r4(((x0 + x1) / 2, cab.y0 - 0.03, pz)), prompt='Open drawer', seconds=0.55,
                          collider=True, drives=[], opened_by='hand', locked=False))


def carcass(m, cab, toe=True):
    w, d, h = cab.w, cab.d, cab.h
    x = w / 2
    xi = x - SIDE_T
    ys = cab.yf + DOOR_T
    yb = d / 2 - 0.006
    zb = TOE_H if toe else 0.0
    for sx, tag in ((-1, 'L'), (1, 'R')):
        a, b = sorted((sx * xi, sx * x))
        inner = '+x' if sx < 0 else '-x'
        m.box(f'side_{tag}', (a, ys, zb), (b, d / 2, h), MATS['frame'], skip='-y +y' + (' -z' if not toe else ''), grain='z', fmat={inner: MATS['inner']})
        if toe:
            m.box(f'sidefoot_{tag}', (a, cab.y0 + TOE_IN + DOOR_T, 0), (b, d / 2, TOE_H), MATS['frame'], skip='+y -z +z', grain='y', bevel=0.0006)
    m.box('back', (-xi, yb, zb), (xi, d / 2, h), MATS['inner'], skip='+y -x +x', bevel=0.0, grain='z')
    if toe:
        ty = cab.y0 + TOE_IN + DOOR_T
        m.box('toe', (-xi, ty, 0), (xi, ty + 0.012, TOE_H), MATS['frame'], skip='-x +x -z +y', grain='x', bevel=0.0008)


def rail(m, name, cab, x0, x1, z0, z1, horizontal):
    skip = '+y ' + ('-x +x' if horizontal else '')
    m.box(name, (x0, cab.yf, z0), (x1, cab.yf + DOOR_T, z1), MATS['frame'], bevel=0.0007, grain='x' if horizontal else 'z', skip=skip)


def base(m, cab, sink=False):
    w, h = cab.w, cab.h
    x = w / 2
    xi = x - SIDE_T
    xs = x - STILE
    carcass(m, cab)
    zm = h - STILE - 0.127 - STILE       # rail between drawers and doors
    zdr0, zdr1 = zm + STILE, h - STILE
    zd0, zd1 = TOE_H + 0.025, zm
    rail(m, 'stile_L', cab, -x, -xs, TOE_H, h, False)
    rail(m, 'stile_R', cab, xs, x, TOE_H, h, False)
    rail(m, 'rail_top', cab, -xs, xs, zdr1, h, True)
    rail(m, 'rail_mid', cab, -xs, xs, zm, zdr0, True)
    rail(m, 'rail_bot', cab, -xs, xs, TOE_H, zd0, True)
    cs = 0.025
    rail(m, 'mullion_lo', cab, -cs, cs, zd0, zd1, False)
    rail(m, 'mullion_hi', cab, -cs, cs, zdr0, zdr1, False)
    ys = cab.yf + DOOR_T
    m.box('floor_panel', (-xi, ys, TOE_H), (xi, cab.d / 2 - 0.006, TOE_H + 0.016), MATS['inner'], skip='-x +x +y', bevel=0.0008, grain='x')
    if not sink:
        m.box('shelf', (-xi, ys + 0.09, 0.425), (xi, cab.d / 2 - 0.006, 0.441), MATS['inner'], skip='-x +x +y', bevel=0.0012, grain='x')
    door(m, cab, 'L', -xs - OVERLAY, -cs + OVERLAY, zd0 - OVERLAY, zd1 + OVERLAY, True, 0.28, 0.0, (-cs - 0.028, zd1 - 0.085))
    door(m, cab, 'R', cs - OVERLAY, xs + OVERLAY, zd0 - OVERLAY, zd1 + OVERLAY, False, 0.12, 0.0009, (cs + 0.034, zd1 - 0.092))
    if sink:      # false fronts: fixed panels in front of the bowls
        for tag, a, b in (('L', -xs, -cs), ('R', cs, xs)):
            f = m.box(f'false_{tag}', (a - OVERLAY, cab.y0, zdr0 - OVERLAY), (b + OVERLAY, cab.yf, zdr1 + OVERLAY), MATS['oak'], bevel=0.0018, skip='+y', grain='x')
            m.turn(f, (0, 1, 0), 0.22 if tag == 'L' else -0.1, ((a + b) / 2, cab.y0, (zdr0 + zdr1) / 2))
    else:
        drawer(m, cab, 'L', -xs, -cs, zdr0, zdr1, 0.25)
        drawer(m, cab, 'R', cs, xs, zdr0, zdr1, -0.15)


def drawer_stack(m, cab):
    w, h = cab.w, cab.h
    x = w / 2
    xs = x - STILE
    carcass(m, cab)
    z_bot = TOE_H + 0.025
    top_open = 0.110
    rest = (h - STILE - z_bot - top_open - 3 * STILE) / 3
    opens = []
    z = h - STILE
    for k in range(4):
        height = top_open if k == 0 else rest
        opens.append((z - height, z))
        z -= height + STILE
    rail(m, 'stile_L', cab, -x, -xs, TOE_H, h, False)
    rail(m, 'stile_R', cab, xs, x, TOE_H, h, False)
    rail(m, 'rail_top', cab, -xs, xs, h - STILE, h, True)
    for k in range(3):
        rail(m, f'rail_{k}', cab, -xs, xs, opens[k][0] - STILE, opens[k][0], True)
    rail(m, 'rail_bot', cab, -xs, xs, TOE_H, z_bot, True)
    m.box('floor_panel', (-x + SIDE_T, cab.yf + DOOR_T, TOE_H), (x - SIDE_T, cab.d / 2 - 0.006, TOE_H + 0.016), MATS['inner'], skip='-x +x +y', bevel=0.0008, grain='x')
    for k, (a, b) in enumerate(opens):
        drawer(m, cab, str(k + 1), -xs, xs, a, b, (0.3, -0.12, 0.08, -0.34)[k])


def wall(m, cab):
    w, h = cab.w, cab.h
    x = w / 2
    xi = x - SIDE_T
    xs = x - STILE
    ys = cab.yf + DOOR_T
    yb = cab.d / 2 - 0.006
    for sx, tag in ((-1, 'L'), (1, 'R')):
        a, b = sorted((sx * xi, sx * x))
        m.box(f'side_{tag}', (a, ys, 0), (b, cab.d / 2, h), MATS['frame'], skip='-y +y', grain='z', fmat={'+x' if sx < 0 else '-x': MATS['inner']})
    m.box('back', (-xi, yb, 0), (xi, cab.d / 2, h), MATS['inner'], skip='+y -x +x', bevel=0.0, grain='z')
    m.box('bottom', (-xi, ys, 0.012), (xi, yb, 0.028), MATS['inner'], skip='-x +x +y', bevel=0.0006, grain='x', fmat={'-z': MATS['frame']})
    m.box('top', (-xi, ys, h - 0.016), (xi, yb, h), MATS['inner'], skip='-x +x +y', bevel=0.0006, grain='x', fmat={'+z': MATS['frame']})
    for k, z in enumerate((0.268, 0.508)):
        m.box(f'shelf_{k}', (-xi, ys + 0.008, z), (xi, yb, z + 0.016), MATS['inner'], skip='-x +x +y', bevel=0.0012, grain='x')
    rail(m, 'stile_L', cab, -x, -xs, 0, h, False)
    rail(m, 'stile_R', cab, xs, x, 0, h, False)
    rail(m, 'rail_top', cab, -xs, xs, h - STILE, h, True)
    rail(m, 'rail_bot', cab, -xs, xs, 0, STILE, True)
    cs = 0.025
    rail(m, 'mullion', cab, -cs, cs, STILE, h - STILE, False)
    door(m, cab, 'L', -xs - OVERLAY, -cs + OVERLAY, STILE - OVERLAY, h - STILE + OVERLAY, True, -0.1, 0.0007, (-cs - 0.031, STILE + 0.085), 100.0)
    door(m, cab, 'R', cs - OVERLAY, xs + OVERLAY, STILE - OVERLAY, h - STILE + OVERLAY, False, -0.34, 0.0, (cs + 0.027, STILE + 0.078), 100.0)


def segments(c, x, z, lines):
    """thin scratches in two coordinates: [(x, z, angle, length)]."""
    out = 0
    for x0, z0, a, L in lines:
        u = (x - x0) * math.cos(a) + (z - z0) * math.sin(a)
        v = -(x - x0) * math.sin(a) + (z - z0) * math.cos(a)
        out = np.maximum(out, (1 - sstep(0.00025, 0.0007, np.abs(v + 0.6 * u * u))) * (1 - sstep(L * 0.3, L * 0.5, np.abs(u))))
    return out


# how hard each pull is used, in the order the pulls are made. Drawer stacks: top drawer most, lowest hardly at all.
# The sink is taken to stand to the right of a base or wall cabinet; under the sink both doors get heavy use.
USE = {'base_cabinet': (0.40, 0.90, 0.60, 1.00), 'sink_base': (1.00, 0.72), 'drawer_base': (1.00, 0.62, 0.34, 0.06), 'wall_cabinet': (0.30, 0.75)}


def hand_wear(c, cab, k, px, pz, light):
    """grease and rubbing round one pull: its own blots, never the same twice."""
    use = USE[cab.item][k]
    rng = np.random.default_rng(sum(map(ord, cab.item)) * 31 + k * 977)
    tall = 1.5 if c.name.startswith('door') else 0.7
    x, z = c.P[..., 0], c.P[..., 2]
    warp = (c.noise(0.035, 51 + k) - 0.5) * 0.9
    def blot(cx, cz, ra, rb, ang):
        u = (x - cx) * math.cos(ang) + (z - cz) * math.sin(ang)
        v = -(x - cx) * math.sin(ang) + (z - cz) * math.cos(ang)
        return 1 - sstep(0.0, 1.45, np.sqrt((u / ra) ** 2 + (v / rb) ** 2) + warp * 0.6)
    dark = 0
    for _ in range(int(rng.integers(3, 6))):
        r = rng.uniform(0.030, 0.070)
        dark = 1 - (1 - dark) * (1 - blot(px + rng.uniform(-0.04, 0.04), pz + rng.uniform(-0.06, 0.03) * tall, r, r * rng.uniform(0.45, 0.8) * tall,
                                          rng.uniform(-0.7, 0.7)) * rng.uniform(0.5, 1.0))
    near_face = np.abs(c.P[..., 1] - cab.y0) < 0.004
    c.mix(dark * near_face * (0.55 + 0.3 * c.noise(0.006, 57 + k)) * 0.72 * use, srgb8(64, 44, 22), rough=0.24)
    worn = 0
    for _ in range(int(rng.integers(1, 4))):
        worn = np.maximum(worn, blot(px + rng.uniform(-0.035, 0.035), pz + rng.uniform(-0.035, 0.012), rng.uniform(0.008, 0.018),
                                     rng.uniform(0.004, 0.010), rng.uniform(-1.2, 1.2)))
    c.mix(worn * near_face * sstep(0.35, 0.75, c.noise(0.004, 55 + k, 3, (1, 1, 0.3))) * 0.7 * use ** 1.5, light, rough=0.5)


def wood_painter(cab, kind):
    rng = np.random.default_rng(sum(map(ord, cab.item)))
    scratch = [(rng.uniform(-cab.w / 2, cab.w / 2), rng.uniform(0.05, cab.h), rng.uniform(-0.5, 0.5) + (1.57 if rng.random() < 0.3 else 0),
                rng.uniform(0.008, 0.05)) for _ in range(26)]
    light = srgb8(172, 136, 96)
    chips = {'filler': ('', 'br'), 'base': ('door_R', 'br'), 'sink': ('door_L', 'br'), 'drawer': ('drawer_3', 'br'), 'wall': ('door_R', 'bl')}

    def paint(c):
        x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        front = c.face == '-y'
        finish = c.mat.startswith(('door', 'frame'))
        if c.mat.startswith(('brass', 'hinge')):
            c.mix(sstep(0.4, 0.7, c.noise(0.008, 3)) * 0.55, srgb8(72, 56, 34), rough=0.55, metal=0.7)
            c.mix(sstep(0.6, 0.8, c.noise(0.0015, 4)) * 0.3, srgb8(60, 72, 56), rough=0.7, metal=0.3)
            return
        if finish:
            # each board its own tone; broad fading; fine dust in the pores
            c.alb *= (1 + (c.noise(0.6, 41, 2)[..., None] - 0.5) * 0.08)
            c.rough += ((c.noise(0.07, 43) - 0.5) * 0.14).astype(np.float32)
            for k, (px, py, pz) in enumerate(cab.pulls):
                hand_wear(c, cab, k, px, pz, light)
            if front:
                sc = segments(c, x, z, scratch)
                c.mix(sc * 0.34, light, rough=0.6)
                c.h -= (sc * 0.00006).astype(np.float32)
        # arrises rubbed through the finish
        if finish and c.of('door', 'drawer', 'stile', 'mullion', 'rail', 'false'):
            rub = (1 - sstep(0.0008, 0.0040, c.edge())) * sstep(0.45, 0.72, c.noise(0.035, 61))
            c.mix(rub * 0.75, light, rough=0.6)
        name, corner = chips[kind]
        if c.name == name and finish:
            cx = c.hi[0] if corner[1] == 'r' else c.lo[0]
            cz = c.lo[2] if corner[0] == 'b' else c.hi[2]
            jag = (c.noise(0.006, 71) - 0.5) * 0.014 + (c.noise(0.0017, 72) - 0.5) * 0.004
            dist = np.abs(c.local[..., 0] - cx) * 0.8 + np.abs(c.local[..., 2] - cz) * 0.55 + jag
            chip = 1 - sstep(0.0128, 0.0140, dist)
            col, _, _, _, mean, _ = lib.scan('Chipboard004')
            sub = lib.bilinear(col, x / 0.35, z / 0.35) / mean * srgb8(166, 132, 92)
            c.alb += (sub - c.alb) * chip[..., None]
            c.rough += (0.85 - c.rough) * chip
            c.h -= (chip * 0.0007).astype(np.float32)
        if c.of('toe', 'sidefoot', 'rail_bot') or (finish and kind != 'wall' and c.name.startswith('stile')):
            low = 1 - sstep(0.03, 0.16, z)
            scuff = sstep(0.62, 0.74, c.noise(0.008, 91, 3, (0.12, 1, 1))) * low
            c.mix(scuff * 0.7, srgb8(128, 116, 100), rough=0.75)
            c.mix((1 - sstep(0.0, 0.05, z + (c.noise(0.03, 92) - 0.5) * 0.04)) * 0.7, srgb8(58, 49, 38), rough=0.8)
        # dust lying on tops and in the back of shelves
        up = sstep(0.8, 0.95, c.N[..., 2])
        if kind == 'wall' and c.face == '+z' and c.name.startswith(('top', 'side')) and z.mean() > cab.h - 0.01:
            c.mix(up * (0.55 + 0.35 * c.noise(0.06, 95)), srgb8(134, 122, 104), rough=0.9)
        if c.mat.startswith('inner'):
            c.mix(up * sstep(cab.d / 2 - 0.14, cab.d / 2, y) * 0.35, srgb8(150, 136, 112), rough=0.85)
            c.mix(sstep(0.55, 0.8, c.noise(0.06, 97)) * 0.28, srgb8(118, 90, 58))
            c.mix(sstep(0.72, 0.8, c.noise(0.004, 98, 2)) * 0.4, srgb8(84, 66, 46))
            if c.face == '+z':
                for k in range(3):     # rings left by jars and tins
                    cx = (-0.3 + 0.27 * k) * cab.w + 0.02; cy = 0.01 + 0.05 * ((k * 7) % 3 - 1)
                    r = np.hypot(x - cx, y - cy)
                    ring = (1 - sstep(0.001, 0.004, np.abs(r - (0.036 + 0.007 * k)))) * sstep(0.35, 0.6, c.noise(0.02, 99 + k))
                    c.mix(ring * 0.45, srgb8(100, 74, 46), rough=0.45)
    return paint


def filler(m, cab):
    """a closing strip between a cabinet and a wall or appliance, in the face-frame plane, with its toe board."""
    x = cab.w / 2
    m.box('strip', (-x, cab.yf, TOE_H), (x, cab.yf + DOOR_T, cab.h), MATS['frame'], bevel=0.0012, grain='z')
    ty = cab.y0 + TOE_IN + DOOR_T
    m.box('toe', (-x, ty, 0), (x, ty + 0.012, TOE_H), MATS['frame'], skip='+y -z', grain='x', bevel=0.0008)
    for k, z in enumerate((0.24, 0.72)):
        m.box(f'cleat_{k}', (-x + 0.01, cab.yf + DOOR_T, z), (x - 0.01, cab.yf + DOOR_T + 0.018, z + 0.045), MATS['inner'], skip='-y', grain='x', detail=1)


MODULES = {
    'cabinet_filler': ('filler', 0.153, BASE_D, BASE_H, filler),
    'base_cabinet': ('base', 0.762, BASE_D, BASE_H, lambda m, c: base(m, c)),
    'sink_base': ('sink', 0.914, BASE_D, BASE_H, lambda m, c: base(m, c, True)),
    'drawer_base': ('drawer', 0.457, BASE_D, BASE_H, drawer_stack),
    'wall_cabinet': ('wall', 0.762, WALL_D, WALL_H, wall),
}


def collision(item, cab):
    x, y = cab.w / 2, cab.d / 2
    if item == 'cabinet_filler':
        return [((-x, -y + 0.019, TOE_H), (x, -y + 0.038, cab.h))]
    if item == 'wall_cabinet':
        return [((-x, -y, 0), (x, y, cab.h))]
    return [((-x, -y + 0.019, TOE_H), (x, y, cab.h)), ((-x, -y + 0.095, 0), (x, y, TOE_H))]


def build_module(item):
    kind, w, d, h, fn = MODULES[item]
    holder = {}

    def make(m):
        cab = Cab(item, w, d, h)
        fn(m, cab)
        holder.setdefault('cab', cab)
    probe = lib.Model(0)
    make(probe)
    cab = holder['cab']
    sizes = {
        'width': f'{w} m module (chosen; common 18, 30 and 36 in cabinet widths, recalled)',
        'depth_height': f'{d} x {h} m; base 34.5 x 24 in, wall 12 in deep: refs/REFS.md [K], search summary',
        'wall_mount': f'bottom at {TOP_Z + WALL_GAP:.3f} m above the floor (18 in over the counter, [K])',
        'not_found': 'toe kick 0.102 x 0.076, wall unit height 0.762, frame and door stock 0.019/0.038: not found in refs, recalled practice',
    }
    note = ('face-frame cabinet modelled from scratch after the flat wood-grain doors in refs/photos/g_kitchen; oak veneer scan '
            'recoloured; painted rubbed finish at pulls and edges, chipped corner, kick scuffs, dust, jar rings')
    lib.export(item, make, SURFS, wood_painter(cab, kind), 4096, cab.parts, collision(item, cab), note, sizes, 'cabinets.py',
               seed=sum(map(ord, item)))


# ------------------------------------------------------------ counters
SINK_W, SINK_D, SINK_Y = 0.838, 0.559, -0.008    # 33 x 22 in double sink: recalled, not found in refs


def counter(item, length, sink=False, chip=True):
    y0, y1 = -BASE_D / 2 - COUNTER_OVER, BASE_D / 2
    x = length / 2
    z0, z1 = BASE_H, TOP_Z
    b = 0.0015
    hole = (SINK_W / 2 - 0.013, SINK_Y - SINK_D / 2 + 0.013, SINK_Y + SINK_D / 2 - 0.013)

    def make(m):
        bb = 0 if m.lod else b
        m.box('edge', (-x, y0, z0), (x, y1, z1), MATS['lam'], bevel=b, skip='+z +y -z', grain='x', collide=False)
        outer = [(-x + bb, y0 + bb), (x - bb, y0 + bb), (x - bb, y1), (-x + bb, y1)]
        holes, under = [], []
        if sink:
            hx, ha, hb = hole
            holes = [[(-hx, ha), (hx, ha), (hx, hb), (-hx, hb)]]
            under = [[(a, -bb_) for a, bb_ in holes[0]]]
            ring = lambda z: [V(-hx, ha, z), V(-hx, hb, z), V(hx, hb, z), V(hx, ha, z)]
            m.loft('cut', [ring(z1), ring(z0)], MATS['chip'], smooth=30.0)
        m.planar('top', outer, MATS['lam'], (0, 0, z1), (1, 0, 0), (0, 1, 0), holes=holes, grain='s')
        flip = lambda loop: [(a, -v) for a, v in loop]
        m.planar('under', flip(outer), MATS['chip'], (0, 0, z0), (1, 0, 0), (0, -1, 0), holes=under, grain='s')
        m.box('splash', (-x, y1 - 0.019, z1), (x, y1, z1 + SPLASH_H), MATS['lam'], bevel=0.0022, skip='-z +y', grain='x')

    def paint(c):
        xx, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
        top = c.face == 'face' and c.name == 'top'
        if c.name == 'under':
            return
        if c.name == 'cut':
            c.mix(sstep(0.4, 0.7, c.noise(0.03, 3)) * 0.5, srgb8(70, 54, 36))
            return
        c.alb *= (1 + (c.noise(0.2, 5, 2)[..., None] - 0.5) * 0.07)
        c.mix(sstep(0.70, 0.82, c.noise(0.0016, 7, 2)) * 0.35, srgb8(150, 142, 126))        # print fleck
        c.mix(sstep(0.55, 0.85, c.noise(0.12, 9)) * 0.26, srgb8(198, 174, 122), rough=0.42)  # old staining
        if top or c.face == '+z':
            rng = np.random.default_rng(int(length * 1000))
            lines = [(rng.uniform(-x, x), rng.uniform(y0, y1 - 0.1), rng.uniform(0, 3.14), rng.uniform(0.02, 0.14)) for _ in range(70)]
            sc = segments(c, xx, y, lines)
            c.mix(sc * 0.4, srgb8(128, 122, 110), rough=0.55)
            c.h -= (sc * 0.00003).astype(np.float32)
            for cx, cy, r in ((-0.21 * length, -0.09, 0.041), (0.31 * length, 0.11, 0.035)):   # cup rings
                if sink:
                    break
                d = np.hypot(xx - cx, y - cy)
                c.mix((1 - sstep(0.0008, 0.003, np.abs(d - r))) * sstep(0.4, 0.62, c.noise(0.018, 11)) * 0.4, srgb8(150, 118, 72), rough=0.25)
            # the line of dirt where the splash meets the top
            c.mix((1 - sstep(0.001, 0.010, (y1 - 0.019) - y + (c.noise(0.02, 13) - 0.5) * 0.006)) * 0.75, srgb8(96, 82, 58), rough=0.55)
            if sink:
                hx, ha, hb = hole
                d = np.maximum(np.abs(xx) - hx, np.maximum(ha - y, y - hb))
                c.mix((1 - sstep(0.012, 0.045, d + (c.noise(0.025, 15) - 0.5) * 0.02)) * 0.4, srgb8(122, 108, 84), rough=0.3)
        if c.name in ('edge', 'top'):
            # the seam of the edge strip, dark with grease
            if c.face == '-y':
                c.mix((1 - sstep(0.0004, 0.0011, np.abs(z - (z1 - 0.0028)))) * 0.85, srgb8(92, 80, 62), rough=0.6)
                c.mix(sstep(z0 + 0.012, z0, z) * 0.45, srgb8(130, 112, 80))
            # the lower corner, knocked off: the board shows, grey with old dirt at its rim
            jag = (c.noise(0.008, 17) - 0.5) * 0.012 + (c.noise(0.002, 18) - 0.5) * 0.004
            along = (y - y0) * 1.6 if c.face == '+x' else (x - xx) * 0.8
            away = np.hypot(along, z - z0) + jag
            gone = (1 - sstep(0.0185, 0.0195, away)) * (1.0 if chip and c.face in ('-y', '+x') else 0.0)
            col, _, _, _, mean, _ = lib.scan('Chipboard004')
            sub = lib.bilinear(col, (xx + y) / 0.35, z / 0.35) / mean * srgb8(138, 112, 82)
            sub = sub * (1 - 0.45 * sstep(0.012, 0.019, away))[..., None]
            c.alb += (sub - c.alb) * gone[..., None]
            c.rough += (0.85 - c.rough) * gone
            c.h -= (gone * 0.0009).astype(np.float32)

    sizes = {
        'length': f'{length} m (chosen to sit over the modules; change the argument)',
        'height_depth': 'top at 0.914 m, 0.635 m deep: refs/REFS.md [K], search summary',
        'not_found': 'slab 0.038 m (36 in minus the 34.5 in box), splash 0.102 x 0.019 m and square edge: after the photo, sizes recalled',
    }
    if sink:
        sizes['sink_cut'] = f'{2 * hole[0]:.3f} x {hole[2] - hole[1]:.3f} m, centre y {(hole[1] + hole[2]) / 2:.3f}: for the 33 x 22 in sink (recalled)'
    boxes = [((-x, y0, z0), (x, y1, z1)), ((-x, y1 - 0.019, z1), (x, y1, z1 + SPLASH_H))]
    if sink:
        hx, ha, hb = hole
        boxes = [((-x, y0, z0), (x, ha, z1)), ((-x, hb, z0), (x, y1, z1)), ((-x, ha, z0), (-hx, hb, z1)), ((hx, ha, z0), (x, hb, z1)), boxes[1]]
    note = 'square-edge laminate counter with low splash, modelled from scratch; flecks, scratches, stains, seam dirt' + (', one corner chipped to the board' if chip else '')
    lib.export(item, make, SURFS, paint, 4096, [], boxes, note, sizes, 'cabinets.py')


if __name__ == '__main__':
    want = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    want = want or [*MODULES, 'counter_run', 'counter_sink', 'counter_short']
    for item in want:
        if item in MODULES:
            build_module(item)
        elif item == 'counter_run':
            counter('counter_run', 1.219, chip=False)
        elif item == 'counter_short':
            counter('counter_short', 0.457, chip=False)
        elif item == 'counter_sink':
            counter('counter_sink', 1.219, True)
