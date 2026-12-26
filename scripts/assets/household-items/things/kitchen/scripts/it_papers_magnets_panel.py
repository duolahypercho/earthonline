"""a refrigerator's steel side: calendar page, child's drawing, two snapshots, shopping list, take-out menu, six
unlike magnets.  Follows refs/photos/g_kitchen/c25480823 (a fridge covered in overlapping papers and odd magnets).
Snapshot pictures are projected from two CC0 panoramas (downloads/manifest.csv); everything else is drawn here."""
import math
import numpy as np
import klib, lib, common
from lib import V, sstep, fbm, spline
from klib import lin, rot, build
from common import Surf, ring

#        name: (w, h, centre x, centre z, tilt deg, stand-off m, curl of corners bl br tr tl)
PAPERS = dict(calendar=(0.268, 0.318, -0.076, 0.228, 1.6, 0.0006, (0.008, 0.003, 0.0, 0.0)),
              drawing=(0.279, 0.216, 0.070, -0.050, -4.2, 0.0009, (0.005, 0.010, 0.003, 0.0)),
              snap_a=(0.152, 0.102, 0.132, 0.150, 6.5, 0.0022, (0.004, 0.005, 0.0, 0.0)),
              snap_b=(0.102, 0.152, -0.178, -0.050, -3.1, 0.0009, (0.003, 0.004, 0.0, 0.0)),
              shop=(0.098, 0.208, -0.110, -0.268, 2.4, 0.0010, (0.009, 0.004, 0.0, 0.002)),
              menu=(0.142, 0.236, 0.092, -0.268, -1.9, 0.0007, (0.003, 0.007, 0.0, 0.0)))
SURFS = dict(common.SURFS,
             print_=Surf('Paper001', 0.2, lin(0.6, 0.58, 0.52), contrast=0.4, rough=0.33, bump=0.15),
             mred=Surf('Plastic010', 0.1, lin(0.29, 0.038, 0.028), rough=0.36, bump=0.4),
             myellow=Surf('Plastic010', 0.1, lin(0.58, 0.38, 0.025), rough=0.42, bump=0.4),
             mblack=Surf('Plastic010', 0.08, lin(0.033, 0.033, 0.034), rough=0.55, bump=0.6),
             mblue=Surf('Plastic010', 0.1, lin(0.04, 0.14, 0.30), rough=0.42, bump=0.4),
             mgreen=Surf('Plastic010', 0.1, lin(0.05, 0.17, 0.04), rough=0.44, bump=0.4),
             tile=Surf('Porcelain002', 0.15, lin(0.6, 0.57, 0.47), contrast=0.5, rough=0.27, bump=0.3))
CAPMETAL = Surf('Metal032', 0.1, lin(0.48, 0.40, 0.20), contrast=0.5, rough=0.38, metal=1.0, bump=0.3)
SURFS['cap'] = CAPMETAL


def paper_point(name, u, v):
    """point of a sheet at (u, v) metres from its lower left."""
    w, h, cx, cz, tilt, off, curl = PAPERS[name]
    a = math.radians(tilt)
    x, z = u - w / 2, v - h / 2
    lift = 0.0
    for k, (cu, cv_) in zip(curl, ((0, 0), (w, 0), (w, h), (0, h))):
        d = math.hypot(u - cu, v - cv_) / (0.42 * min(w, h))
        lift += k * max(0.0, 1 - d) ** 2
    lift += 0.0007 * max(0.0, math.sin(u * 47 + v * 13) * math.sin(v * 31 + 1.7))
    return V(cx + x * math.cos(a) - z * math.sin(a), -(off + lift), cz + x * math.sin(a) + z * math.cos(a))


def local(c, name):
    w, h, cx, cz, tilt, off, curl = PAPERS[name]
    a = math.radians(tilt)
    x, z = c.P[..., 0] - cx, c.P[..., 2] - cz
    return x * math.cos(a) + z * math.sin(a) + w / 2, -x * math.sin(a) + z * math.cos(a) + h / 2


def magnet_at(name, u, v):
    p = paper_point(name, u, v)
    return p


def disc(m, name, p, r, th, mat, segs=24):
    y = p[1]
    m.lathe(name, (p[0], y, p[2]), (0, -1, 0), [(r * 0.93, 0.0), (r, th * 0.15), (r * 0.98, th * 0.55), (r * 0.82, th * 0.86), (r * 0.45, th), (0.0, th * 1.02)], mat, segs=segs, smooth=55)


def make(m):
    for name, (w, h, *_rest) in PAPERS.items():
        nx, nz = max(5, int(w / 0.024)), max(5, int(h / 0.024))
        m.patch(name, [[paper_point(name, w * j / nx, h * i / nz) for j in range(nx + 1)] for i in range(nz + 1)],
                'print_' if name.startswith('snap') else 'paper')
    # 1 red dome button on the calendar
    p = magnet_at('calendar', 0.141, 0.303)
    disc(m, 'mag_button', p, 0.019, 0.009, 'mred')
    # 2 a child's plastic letter E on the drawing
    p = magnet_at('drawing', 0.022, 0.196)
    a = math.radians(-13)
    for k, (x0, z0, x1, z1) in enumerate(((-0.017, -0.023, -0.007, 0.023), (-0.0072, 0.013, 0.017, 0.023), (-0.0072, -0.005, 0.011, 0.005), (-0.0072, -0.023, 0.017, -0.013))):
        m.box(f'mag_letter{k}', (p[0] + x0, p[1] - 0.008 - (0.0001 if k else 0), p[2] + z0), (p[0] + x1, p[1], p[2] + z1), 'mblue', bevel=0.0018, skip='+y')
        m.turn(m.solids[-1], (0, 1, 0), 13, (p[0], p[1], p[2]))
    # 3 souvenir tile on the upright snapshot's neighbour
    p = magnet_at('snap_a', 0.098, 0.094)
    m.box('mag_tile', (p[0] - 0.029, p[1] - 0.0075, p[2] - 0.020), (p[0] + 0.029, p[1], p[2] + 0.020), 'tile', bevel=0.0024, skip='+y')
    m.turn(m.solids[-1], (0, 1, 0), 5, (p[0], p[1], p[2]))
    # 4 plain black ferrite disc
    p = magnet_at('snap_b', 0.047, 0.139)
    m.lathe('mag_disc', (p[0], p[1], p[2]), (0, -1, 0), [(0.0115, 0.0), (0.0118, 0.0008), (0.0118, 0.0052), (0.0108, 0.0062), (0.0, 0.0062)], 'mblack', segs=20)
    # 5 a lemon on the shopping list
    p = magnet_at('shop', 0.052, 0.196)

    def lemon(a_, b_, d, n=18):
        pts = []
        for i in range(n):
            t = 2 * math.pi * i / n
            tip = 1 + 0.16 * abs(math.cos(t)) ** 12
            x, z = a_ * math.cos(t) * tip, b_ * math.sin(t)
            pts.append(V(p[0] + x * 0.94 - z * 0.34, p[1] - d, p[2] + x * 0.34 + z * 0.94))
        return pts
    m.loft('mag_lemon', [lemon(0.0205, 0.0150, 0.0), lemon(0.0215, 0.0158, 0.003), lemon(0.0180, 0.0128, 0.0082), lemon(0.009, 0.0062, 0.0105)], 'myellow', cap=(0, -1, 0), smooth=55, flip=True)
    leaf = [V(p[0] + x, p[1] - 0.0045, p[2] + z) for x, z in ((0.014, 0.012), (0.024, 0.012), (0.031, 0.019), (0.028, 0.024), (0.018, 0.021))]
    m.loft('mag_leaf', [[q + V(0, 0.0045, 0) for q in leaf], leaf], 'mgreen', cap=(0, -1, 0), smooth=30, flip=True)
    # 6 a crimped bottle cap on the menu
    p = magnet_at('menu', 0.070, 0.222)

    def crown(r, d, teeth=0.0, n=42):
        return [V(p[0] + r * (1 + teeth * (i % 2)) * math.cos(2 * math.pi * i / n), p[1] - d, p[2] + r * (1 + teeth * (i % 2)) * math.sin(2 * math.pi * i / n)) for i in range(n)]
    m.loft('mag_cap', [crown(0.0150, 0.0, 0.085), crown(0.0148, 0.0025, 0.07), crown(0.0136, 0.0058), crown(0.0105, 0.0068)], 'cap', cap=(0, -1, 0), smooth=45, flip=True)


# ---------------------------------------------------------------- what is printed on them
_cv, _pano = {}, {}
CV = lambda *a: klib.canvas(*a, px=5000)


def pano(name):
    if name not in _pano:
        a = build.load_px(f'{klib.KIT}/downloads/hdri_views/{name}.jpg')[..., :3]
        h, w = a.shape[0] // 2, a.shape[1] // 2
        a = a[:h * 2, :w * 2].reshape(h, 2, w, 2, 3).mean((1, 3))
        _pano[name] = build.lin(a).astype(np.float32)
    return _pano[name]


def view(name, at_x, pitch, hfov, fx, fz, aspect):
    """a plain camera's picture cut out of a panorama.  at_x: share of the panorama's width to look at;
    fx, fz in 0..1 across and up the print."""
    img = pano(name)
    t = math.tan(math.radians(hfov) / 2)
    x = (fx - 0.5) * 2 * t; z = (fz - 0.5) * 2 * t / aspect
    p = math.radians(pitch)
    y = math.cos(p) - z * math.sin(p); zz = math.sin(p) + z * math.cos(p)
    lon = np.arctan2(x, y) + (at_x - 0.5) * 2 * math.pi
    lat = np.arctan2(zz, np.hypot(x, y))
    H, W = img.shape[:2]
    return klib.sample_px(img, ((lon / (2 * math.pi) + 0.5) % 1.0) * W, (0.5 - lat / math.pi) * H)


def old_print(col, c, seed):
    """a few years on a fridge: blacks lifted, warmer, a little flat."""
    col = col * np.float32((0.80, 0.76, 0.68)) + np.float32((0.055, 0.047, 0.040))
    col *= (0.94 + 0.12 * fbm(c.P, 0.05, seed, 3))[..., None]
    return np.clip(col, 0.04, 0.72).astype(np.float32)


def strokes(u, v, lines, width, c, seed):
    """crayon: distance to polylines, broken up by the paper's grain."""
    d = np.full(u.shape, 1.0, np.float32)
    for pts in lines:
        P = np.asarray(pts, np.float32)
        for a, b in zip(P[:-1], P[1:]):
            e = b - a
            t = np.clip(((u - a[0]) * e[0] + (v - a[1]) * e[1]) / max(float(e @ e), 1e-9), 0, 1)
            d = np.minimum(d, np.hypot(u - a[0] - t * e[0], v - a[1] - t * e[1]))
    wob = (fbm(c.P, 0.004, seed, 2) - 0.5) * width * 0.9
    grain = sstep(0.25, 0.55, fbm(c.P, 0.0009, seed + 1, 2))
    return (sstep(width * 0.62, width * 0.35, d + wob) * (0.45 + 0.55 * grain)).astype(np.float32)


def circle(cx, cz, r, n=14, rx=1.0, seed=0):
    rng = np.random.default_rng(seed)
    return [(cx + r * rx * math.cos(a) * rng.uniform(0.9, 1.1), cz + r * math.sin(a) * rng.uniform(0.9, 1.1)) for a in np.linspace(0, 6.6, n)]


def creases(c, u, v, w, h, fold=None):
    wear = sstep(0.55, 0.75, fbm(c.P, 0.04, 91, 4))
    c.mix((wear * 0.22).astype(np.float32), lin(0.42, 0.33, 0.18), 0.8)
    edge = np.minimum(np.minimum(u, w - u), np.minimum(v, h - v))
    c.mix((sstep(0.007, 0.0, edge) * 0.35).astype(np.float32), lin(0.40, 0.31, 0.18))
    if fold:
        d = v - fold
        c.h += (np.exp(-(d / 0.0016) ** 2) * 0.0004).astype(np.float32)
        c.mix((np.exp(-(d / 0.0009) ** 2) * 0.25).astype(np.float32), lin(0.36, 0.30, 0.2))


def spot(c, u, v, at, r, amount=0.5):
    d = np.hypot(u - at[0], v - at[1]) + r * 0.5 * (fbm(c.P, r, 95, 3) - 0.5)
    c.mix((sstep(r, r * 0.7, d) * amount).astype(np.float32), lin(0.34, 0.23, 0.08), 0.5)


def put_ink(c, cv, u, v, colour, mask=True):
    k = klib.stamp(cv, u, v)
    if mask is not True:
        k = k * mask
    c.mix(k * 0.92, colour)


def calendar(c):
    w, h = PAPERS['calendar'][:2]
    u, v = local(c, 'calendar')
    creases(c, u, v, w, h)
    pic = (u > 0.014) & (u < w - 0.014) & (v > 0.182) & (v < 0.306)
    col = view('lilienstein', 0.892, 6.0, 52, (u - 0.014) / (w - 0.028), (v - 0.182) / 0.124, (w - 0.028) / 0.124)
    c.alb = np.where(pic[..., None], old_print(col, c, 5), c.alb).astype(np.float32)
    c.rough = np.where(pic, 0.45, c.rough).astype(np.float32)
    if 'cal' not in _cv:
        S, H = 'LibreFranklin.ttf', 'EBGaramond.ttf'
        items = [(H, 'SEPTEMBER', w / 2, 0.160, 0.0215, 0.2)]
        for i, d in enumerate(('SUN', 'MON', 'TUE', 'WED', 'THU', 'FRI', 'SAT')):
            items.append(('Oswald.ttf', d, 0.014 + 0.0343 * (i + 0.5), 0.146, 0.0090, 0.03))
        for n in range(1, 31):
            col_, row = (n + 1) % 7, (n + 1) // 7
            items.append(('Oswald.ttf', str(n), 0.014 + 0.0343 * col_ + 0.009, 0.1300 - row * 0.027, 0.0112, 0.022))
        _cv['cal'] = CV(w, h, items)
        _cv['calpen'] = CV(w, h, [('Caveat.ttf', 'dentist 3:15', 0.150, 0.085, 0.0128, 0.042), ('Caveat.ttf', 'bins', 0.047, 0.106, 0.018, 0.034),
                                   ('Caveat.ttf', 'rent!', 0.047, 0.052, 0.018, 0.034), ('Caveat.ttf', 'M. home', 0.218, 0.027, 0.0145, 0.036),
                                   ('Caveat.ttf', 'gas bill', 0.116, 0.027, 0.0145, 0.036), ('Caveat.ttf', 'vet 10am', 0.184, 0.055, 0.0135, 0.036)])
    put_ink(c, _cv['cal'], u, v, lin(0.05, 0.045, 0.042))
    grid = np.zeros(u.shape, np.float32)
    for i in range(8):
        grid = np.maximum(grid, sstep(0.0006, 0.0002, np.abs(u - (0.014 + 0.0343 * i))) * (v < 0.142) * (v > 0.009))
    for j in range(6):
        grid = np.maximum(grid, sstep(0.0006, 0.0002, np.abs(v - (0.1425 - 0.027 * j))) * (u > 0.0137) * (u < 0.2543))
    c.mix(grid * 0.7, lin(0.16, 0.15, 0.13))
    put_ink(c, _cv['calpen'], u, v, lin(0.015, 0.03, 0.14))
    pen = strokes(u, v, [circle(0.150, 0.090, 0.0125, rx=1.45, seed=3)], 0.0016, c, 21)
    c.mix(pen * 0.85, lin(0.33, 0.03, 0.02))
    x_days = []
    for n in range(1, 12):
        cx_, row = 0.014 + 0.0343 * ((n + 1) % 7 + 0.5), (n + 1) // 7
        cz = 0.129 - row * 0.027
        x_days += [[(cx_ - 0.010, cz - 0.008), (cx_ + 0.011, cz + 0.009)]]
    c.mix(strokes(u, v, x_days, 0.0011, c, 22) * 0.7, lin(0.05, 0.05, 0.06))


def drawing(c):
    w, h = PAPERS['drawing'][:2]
    u, v = local(c, 'drawing')
    creases(c, u, v, w, h, fold=0.108)
    lay = lambda lines, wd, col, s: c.mix(strokes(u, v, lines, wd, c, s) * 0.94, col, 0.6)
    lay([[(0.085, 0.040), (0.088, 0.108), (0.176, 0.112), (0.172, 0.042), (0.085, 0.040)]], 0.0040, lin(0.06, 0.07, 0.30), 31)
    lay([[(0.078, 0.106), (0.128, 0.158), (0.186, 0.110), (0.080, 0.107)], [(0.160, 0.133), (0.161, 0.156), (0.173, 0.155), (0.172, 0.122)]], 0.0044, lin(0.40, 0.04, 0.03), 32)
    lay([[(0.118, 0.042), (0.119, 0.074), (0.140, 0.075), (0.141, 0.043)]], 0.0036, lin(0.16, 0.07, 0.025), 33)
    lay([[(0.094, 0.080), (0.110, 0.081), (0.109, 0.096), (0.095, 0.095), (0.094, 0.080)], [(0.150, 0.082), (0.166, 0.083), (0.165, 0.098), (0.151, 0.097), (0.150, 0.082)]], 0.0026, lin(0.03, 0.22, 0.34), 34)
    sun = [circle(0.238, 0.170, 0.019, seed=5), circle(0.238, 0.170, 0.011, seed=6)]
    sun += [[(0.238 + 0.025 * math.cos(a), 0.170 + 0.025 * math.sin(a)), (0.238 + 0.038 * math.cos(a), 0.170 + 0.036 * math.sin(a))] for a in np.arange(0, 6.2, 0.78)]
    lay(sun, 0.0046, lin(0.66, 0.40, 0.015), 35)
    lay([[(0.040, 0.040), (0.042, 0.092)], [(0.046, 0.041), (0.047, 0.090)]], 0.0055, lin(0.13, 0.06, 0.02), 36)
    lay([circle(0.043, 0.112, 0.026, 18, seed=7), circle(0.046, 0.110, 0.015, 14, seed=8), circle(0.040, 0.118, 0.008, 9, seed=9)], 0.0050, lin(0.035, 0.17, 0.03), 37)
    grass = [[(0.014 + 0.0085 * i, 0.028 + 0.004 * math.sin(i)), (0.017 + 0.0085 * i, 0.043 + 0.006 * math.sin(i * 2.3)), (0.021 + 0.0085 * i, 0.029)] for i in range(29)]
    lay(grass, 0.0030, lin(0.05, 0.22, 0.035), 38)
    cat = [circle(0.212, 0.058, 0.013, rx=1.5, seed=11), circle(0.229, 0.072, 0.0085, seed=12), [(0.224, 0.078), (0.225, 0.088), (0.230, 0.080), (0.236, 0.087), (0.235, 0.076)],
           [(0.193, 0.060), (0.184, 0.074), (0.188, 0.086)], [(0.205, 0.046), (0.204, 0.034)], [(0.221, 0.046), (0.222, 0.034)]]
    lay(cat, 0.0028, lin(0.05, 0.045, 0.045), 39)
    if 'draw' not in _cv:
        _cv['draw'] = CV(w, h, [('GochiHand-Regular.ttf', 'MY HOUSE', 0.092, 0.178, 0.026, 0.12), ('GochiHand-Regular.ttf', 'and Biscuit', 0.214, 0.012, 0.014, 0.08)])
    put_ink(c, _cv['draw'], u, v, lin(0.18, 0.03, 0.20))
    spot(c, u, v, (0.20, 0.135), 0.012, 0.4)


def snap(c, name, src, at_x, pitch, hfov, seed):
    w, h = PAPERS[name][:2]
    u, v = local(c, name)
    b = 0.0055
    pic = (u > b) & (u < w - b) & (v > b) & (v < h - b)
    col = view(src, at_x, pitch, hfov, (u - b) / (w - 2 * b), (v - b) / (h - 2 * b), (w - 2 * b) / (h - 2 * b))
    c.alb = np.where(pic[..., None], old_print(col, c, seed), lin(0.62, 0.59, 0.51)).astype(np.float32)
    c.rough[:] = 0.31
    c.rough += 0.2 * sstep(0.55, 0.72, fbm(c.P, 0.011, seed + 3, 4)).astype(np.float32)      # thumbed
    c.mix((sstep(0.004, 0.0, np.minimum(np.minimum(u, w - u), np.minimum(v, h - v))) * 0.4).astype(np.float32), lin(0.42, 0.34, 0.2))


def shop(c):
    w, h = PAPERS['shop'][:2]
    u, v = local(c, 'shop')
    creases(c, u, v, w, h, fold=0.092)
    rule = sstep(0.0005, 0.0002, np.abs(np.mod(v - 0.012, 0.0175) - 0.00875)) * (v < 0.18)
    c.mix((rule * 0.55).astype(np.float32), lin(0.18, 0.28, 0.45))
    if 'shop' not in _cv:
        F = 'ReenieBeanie.ttf'
        rows = ['milk', 'eggs', 'onions x3', 'coffee filters', 'dish soap', 'bananas', 'brown bread', 'foil', 'cat litter']
        items = [(F, t, w / 2 + (-0.004 if i % 2 else 0.003), 0.166 - i * 0.0175, 0.0185, 0.082) for i, t in enumerate(rows)]
        _cv['shop'] = CV(w, h, items)
    put_ink(c, _cv['shop'], u, v, lin(0.02, 0.028, 0.10))
    c.mix(strokes(u, v, [[(0.030, 0.171), (0.052, 0.173), (0.068, 0.170)], [(0.020, 0.100), (0.050, 0.102), (0.080, 0.101)]], 0.0012, c, 41) * 0.85, lin(0.02, 0.028, 0.10))


def menu(c):
    w, h = PAPERS['menu'][:2]
    u, v = local(c, 'menu')
    c.alb *= np.float32((1.0, 0.96, 0.84))
    creases(c, u, v, w, h, fold=0.118)
    head = (v > 0.176) & (v < 0.214) & (u > 0.009) & (u < w - 0.009)
    c.mix(head.astype(np.float32), lin(0.26, 0.035, 0.022), 0.6)
    if 'menu' not in _cv:
        S, H, O = 'LibreFranklin.ttf', 'EBGaramond.ttf', 'Oswald.ttf'
        _cv['menuw'] = CV(w, h, [(O, 'JADE LANTERN', w / 2, 0.195, 0.0185, 0.115), (S, 'noodle house  take out', w / 2, 0.182, 0.0072, 0.11)])
        items = []
        def block(title, rows, top):
            items.append((O, title, 0.034, top, 0.0088, 0.06))
            for i, (name, price) in enumerate(rows):
                items.append((H, name, 0.052, top - 0.0108 * (i + 1), 0.0078, 0.08))
                items.append((S, price, 0.122, top - 0.0108 * (i + 1), 0.0062, 0.02))
        block('SOUPS', (('hot and sour soup', '6.50'), ('wonton soup', '7.25'), ('egg drop soup', '5.75')), 0.162)
        block('NOODLES', (('beef chow fun', '13.95'), ('dan dan noodles', '11.50'), ('house lo mein', '12.25'), ('singapore rice noodle', '12.75')), 0.113)
        block('PLATES', (('mapo tofu', '11.95'), ('garlic green beans', '10.50'), ('orange chicken', '13.50')), 0.055)
        items.append((S, 'open every day but Tuesday', w / 2, 0.008, 0.0062, 0.12))
        _cv['menu'] = CV(w, h, items)
    put_ink(c, _cv['menu'], u, v, lin(0.055, 0.035, 0.028))
    put_ink(c, _cv['menuw'], u, v, lin(0.62, 0.52, 0.28))
    pen = strokes(u, v, [circle(0.052, 0.0925, 0.0062, rx=6.5, seed=13)], 0.0012, c, 42)
    c.mix(pen * 0.8, lin(0.02, 0.028, 0.14))
    spot(c, u, v, (0.11, 0.045), 0.017, 0.55)
    spot(c, u, v, (0.126, 0.062), 0.006, 0.5)


def paint(c):
    x, z = c.P[..., 0], c.P[..., 2]
    base = c.name.split('.')[0]
    if base == 'calendar':
        calendar(c)
    elif base == 'drawing':
        drawing(c)
    elif base == 'snap_a':
        snap(c, 'snap_a', 'spiaggia_di_mondello', 0.907, 3.0, 56, 51)
    elif base == 'snap_b':
        snap(c, 'snap_b', 'lilienstein', 0.175, 9.0, 40, 61)
    elif base == 'shop':
        shop(c)
    elif base == 'menu':
        menu(c)
    else:
        c.rough += 0.2 * sstep(0.5, 0.72, fbm(c.P, 0.008, 71, 4)).astype(np.float32)
        c.mix((sstep(0.62, 0.74, fbm(c.P, 0.004, 72, 4)) * 0.35).astype(np.float32), lin(0.19, 0.16, 0.11), 0.62)
        top = sstep(0.55, 0.95, c.N[..., 2])
        c.mix((top * 0.45).astype(np.float32), klib.DUST, 0.85, 0.0)
        if base == 'mag_tile':
            p = magnet_at('snap_a', 0.098, 0.094)
            a = math.radians(-5)
            dx, dz = x - p[0], z - p[2]
            lx = dx * math.cos(a) - dz * math.sin(a); lz = dx * math.sin(a) + dz * math.cos(a)
            inside = (np.abs(lx) < 0.0245) & (np.abs(lz) < 0.0155) & (c.N[..., 1] < -0.8)
            if 'tile' not in _cv:
                _cv['tile'] = CV(0.049, 0.031, [('Oswald.ttf', 'PINE LAKE', 0.0245, 0.0205, 0.0085, 0.044), ('Caveat.ttf', 'greetings', 0.0245, 0.0240, 0.0068, 0.03)])
            fx, fz = lx + 0.0245, lz + 0.0155
            hill = 0.0085 + 0.0045 * np.sin(fx * 150) * np.sin(fx * 61 + 1.3) + 0.0015 * fbm(c.P, 0.003, 81, 2)
            sky = lin(0.62, 0.34, 0.10) + (lin(0.66, 0.56, 0.30) - lin(0.62, 0.34, 0.10)) * sstep(0.008, 0.03, fz)[..., None]
            col = np.where((fz < hill)[..., None], lin(0.035, 0.085, 0.075), sky)
            col = np.where((fz < 0.0062)[..., None], lin(0.05, 0.13, 0.22), col)
            col = col + (lin(0.045, 0.035, 0.03) - col) * klib.stamp(_cv['tile'], fx, fz)[..., None]
            c.alb = np.where(inside[..., None], col, c.alb).astype(np.float32)
        if base == 'mag_cap':
            d = np.hypot(x - magnet_at('menu', 0.070, 0.222)[0], z - magnet_at('menu', 0.070, 0.222)[2])
            face = sstep(0.0112, 0.0104, d) * (c.N[..., 1] < -0.8)
            c.mix(face.astype(np.float32), lin(0.05, 0.11, 0.07), 0.4, 0.2)
            c.mix((face * sstep(0.0062, 0.0052, d)).astype(np.float32), lin(0.55, 0.5, 0.34), 0.45, 0.0)


SPEC = dict(make=make, surfs=SURFS, paint=paint, res=2048, limit=2500, box=(0.50, None, 0.85), seed=51, mount='wall', downloads=('spiaggia_di_mondello', 'lilienstein'),
            fonts=('librefranklin', 'ebgaramond', 'caveat', 'reeniebeanie', 'gochihand', 'oswald'),
            notes='calendar page, crayon drawing, two snapshots, shopping list, take-out menu and six unlike magnets; sheets curl at the corners; snapshot and calendar pictures projected from CC0 Poly Haven panoramas (spiaggia_di_mondello, lilienstein by Andreas Mischok); all texts invented',
            sizes='letter paper 0.279 x 0.216 m, 4x6 in prints 0.152 x 0.102 m; other sheet and magnet sizes chosen')
