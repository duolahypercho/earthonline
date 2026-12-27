"""Dish rack with things drying, version 3. sh blender.sh dish_rack.py
Same name, origin and outer size as version 1. Frame: x right, y back, z up; front -y (+Z in the GLB), origin at the
centre of the footprint on the underside. Plates stand in slots that run along the long side, so from the room one
sees their faces; version 1 stood them across it, edge-on to both game cameras.
No normal or height detail is generated here: relief comes from the scanned sets and the geometry.
"""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import lib
from lib import V, Surf, srgb8, sstep, norm

IN = 0.0254
W, D, H = 17.62 * IN, 13.81 * IN, 6.0 * IN      # the wire drainer, as version 1
HW, HD = W / 2, D / 2
TOP = 0.2871                                    # version 1's overall height, held by the back plate
FLOOR = 0.030
REST = FLOOR + 0.0022                           # top of the floor wires
WIRE, TRAY, PLATE, CUP = 'wire:stainless:interior', 'tray:plastic:interior', 'plate:interior', 'cup:interior'

# (radius, height) from the middle of the back to the middle of the face. Dinner 10.25 in across, salad 8.5 in,
# both 0.75 in deep (Corelle sizes as listed by Ace Hardware and Canadian Tire).
def plate_profile(R):
    return [(0.0, 0.0030), (R * 0.52, 0.0030), (R * 0.548, 0.0), (R * 0.60, 0.0), (R * 0.65, 0.0030), (R * 0.77, 0.0062),
            (R - 0.0025, 0.0163), (R, 0.0180), (R - 0.0015, 0.0192), (R - 0.006, 0.0190), (R * 0.75, 0.0122),
            (R * 0.66, 0.0084), (R * 0.40, 0.0077), (0.0, 0.0077)]

# 18 oz cereal bowl, 6.25 in across and 2 in high (Corelle product page). From the foot to the middle of the inside.
BOWL = [(0.0, 0.0040), (0.030, 0.0040), (0.033, 0.0), (0.040, 0.0), (0.043, 0.0050), (0.062, 0.0160), (0.0745, 0.0320),
        (0.0794, 0.0490), (0.0780, 0.0508), (0.0752, 0.0490), (0.0705, 0.0335), (0.059, 0.0195), (0.040, 0.0110), (0.0, 0.0090)]

MUG = [(0.0, 0.088), (0.024, 0.090), (0.030, 0.092), (0.034, 0.088), (0.0395, 0.010), (0.041, 0.0), (0.0435, 0.001),
       (0.044, 0.008), (0.039, 0.092), (0.035, 0.097), (0.0, 0.096)]          # version 1's mug
# the cutlery cup: a plastic beaker 95 mm across and 125 mm high (chosen), open at the top
HOLDER = [(0.0, 0.0), (0.040, 0.0), (0.044, 0.004), (0.0475, 0.122), (0.0468, 0.125), (0.0450, 0.125), (0.0444, 0.122),
          (0.0412, 0.008), (0.0, 0.006)]

CHIP_AT = math.radians(128.0)       # on the back plate's rim, clock position seen from the front (0 = right, 90 = up)


def basis(axis, up=(0, 0, 1)):
    a = norm(V(*axis))
    e1 = norm(np.cross(V(*up) if abs(a @ norm(V(*up))) < 0.95 else V(0, 1, 0), a))     # to the right seen from the front
    return e1, np.cross(a, e1), a


PLACED = {}     # solid name -> (origin, e1, e2, axis, profile): for the painter and the clearance check


BARS = [-HW + 0.045 + k * (W - 0.09) / 7 for k in range(8)]
CROSS = (0.128, 0.084, 0.056, -0.009)
SHIFT = {}      # piece -> how far it was raised or lowered to sit on the wires


def on_wires(g):
    """how far to lift the grid g (placed with its lowest point at REST) until it just touches the floor wires."""
    rw, gap = 0.0022, 0.0001
    nxt = np.roll(g, -1, 1)
    u = np.linspace(0, 1, 25)[:, None, None]
    best = -1e9
    for i in range(len(g) - 1):
        q = np.stack([g[i], nxt[i], g[i + 1], nxt[i + 1]])
        if q[..., 2].min() > REST + 0.012:
            continue
        a = (g[i][None] * (1 - u) + nxt[i][None] * u)
        b = (g[i + 1][None] * (1 - u) + nxt[i + 1][None] * u)
        v = np.linspace(0, 1, 25)[:, None, None, None]
        p = (a[None] * (1 - v) + b[None] * v).reshape(-1, 3)
        for axis, lines, lo, hi in ((0, BARS, -HD + 0.014, HD - 0.014), (1, CROSS, -HW + 0.016, 0.098)):
            for at in lines:
                d = p[:, axis] - at
                over = (np.abs(d) < rw) & (p[:, 1 - axis] > lo) & (p[:, 1 - axis] < hi)
                if over.any():
                    best = max(best, float((FLOOR + np.sqrt(rw * rw - d[over] ** 2) - p[over, 2]).max()))
    return best + gap


def turned(m, name, profile, axis, mat, segs, xy, z_low, smooth=50.0, chip=None, detail=0):
    """a solid of revolution stood so that its lowest point is at z_low and the middle of its profile is at xy."""
    e1, e2, a = basis(axis)
    n = m.segs(segs)
    R = max(r for r, _ in profile)
    grid = []
    for r, z in profile:
        ring = []
        for k in range(n):
            t = 2 * math.pi * k / n
            rr = max(r, 1e-5)
            if chip is not None and r > R - 0.0075:
                d = abs((t - chip + math.pi) % (2 * math.pi) - math.pi) * R
                if d < 0.011:
                    rr -= 0.0065 * (1 - (d / 0.011) ** 2) * (1.0 if d < 0.006 else 0.8)
            ring.append(a * z + (e1 * math.cos(t) + e2 * math.sin(t)) * rr)
        grid.append(ring)
    g = np.array(grid)
    mid = a * (max(z for _, z in profile) / 2)
    o = np.array((xy[0] - mid[0], xy[1] - mid[1], z_low - g[..., 2].min()))
    if z_low == REST:
        if m.lod == 0:
            SHIFT[name] = on_wires(g + o)
        o = o + (0, 0, SHIFT[name])
    s = m._solid(name, mat, 'body', detail)
    m._grid(s, 'side', g + o, smooth=smooth)
    if m.lod == 0:
        PLACED[s.name] = (o, e1, e2, a, profile)
    return m._done(s), (o, e1, e2, a)


def plate_axis(yaw, lean):
    y, l = math.radians(yaw), math.radians(lean)
    return (math.sin(y) * math.cos(l), -math.cos(y) * math.cos(l), math.sin(l))


# name, radius, x, y of the lowest part, turn toward the right (+) in degrees, lean back in degrees
PLATES = [('plate_back', 0.1302, -0.080, 0.105, 9.0, None),       # lean solved so its top is version 1's top
          ('plate_mid', 0.1302, 0.012, 0.067, -13.0, 18.0),
          ('plate_salad', 0.1080, -0.092, 0.031, -19.0, 14.0)]


def back_lean(base=REST):
    """lean of the back plate that puts its highest point at TOP (standing straighter is higher)."""
    _, R, x, y, yaw, _ = PLATES[0]
    prof = plate_profile(R)

    def top(lean):
        e1, e2, a = basis(plate_axis(yaw, lean))
        z = [a[2] * h + (e1[2] * math.cos(t) + e2[2] * math.sin(t)) * r
             for r, h in prof for t in np.arange(64) * 2 * math.pi / 64]
        return base + max(z) - min(z)
    lo, hi = 2.0, 40.0
    for _ in range(50):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if top(mid) > TOP else (lo, mid)
    return lo


def signed(poly, o, e1, e2, a, p):
    """distance of points p from the surface of a turned piece, negative inside its walls."""
    q = p - o
    rh = np.stack([np.hypot(q @ e1, q @ e2), q @ a], 1)
    x, y = rh[:, 0], rh[:, 1]
    hit = np.zeros(len(p), bool); dist = np.full(len(p), 1e9)
    for i in range(len(poly) - 1):
        u, v = np.array(poly[i]), np.array(poly[i + 1])
        cross = (u[1] > y) != (v[1] > y)
        with np.errstate(divide='ignore', invalid='ignore'):
            hit ^= cross & (x < u[0] + (y - u[1]) / (v[1] - u[1]) * (v[0] - u[0]))
        e = v - u
        t = np.clip(((rh - u) @ e) / max(e @ e, 1e-12), 0, 1)
        dist = np.minimum(dist, np.linalg.norm(rh - u - t[:, None] * e, axis=1))
    return np.where(hit, -dist, dist)


def touch_y(axis, x):
    """where the bowl stands, front to back, so that it touches the small plate without entering it."""
    o, e1, e2, a, prof = PLACED['plate_salad']
    b1, b2, b = basis(axis)
    t = np.arange(360) * 2 * math.pi / 360
    pts = []
    for (r0, h0), (r1, h1) in zip(BOWL[:9], BOWL[1:10]):           # its outside, finely
        for f in np.linspace(0, 1, 9):
            r, h = r0 + (r1 - r0) * f, h0 + (h1 - h0) * f
            pts.append(b * h + (np.cos(t)[:, None] * b1 + np.sin(t)[:, None] * b2) * r)
    ring = np.array([[b * h + (b1 * math.cos(k) + b2 * math.sin(k)) * max(r, 1e-5) for k in np.arange(44) * 2 * math.pi / 44] for r, h in BOWL])
    mid = b * (max(h for _, h in BOWL) / 2)
    pts = np.concatenate(pts)

    def gap(y):
        place = np.array((x - mid[0], y - mid[1], REST - ring[..., 2].min()))
        place[2] += on_wires(ring + place)
        return float(signed(prof, o, e1, e2, a, pts + place).min())
    lo, hi = -0.130, -0.040                                          # clear of the plate .. into it
    for _ in range(24):
        mid_ = (lo + hi) / 2
        lo, hi = (mid_, hi) if gap(mid_) > 0.00025 else (lo, mid_)
    return lo


def make(m):
    PLACED.clear() if m.lod == 0 else None
    r = 0.0032
    for tag, z, inset in (('rim', H - r, 0.0), ('base', FLOOR, 0.012)):
        ring = m.rrect(0, 0, W - 2 * inset - 2 * r, D - 2 * inset - 2 * r, 0.040, z, 6)
        m.tube(f'{tag}', ring + [ring[0]], r, WIRE, segs=10, caps=False, smooth=60.0, collide=False)
    for k, (x, y) in enumerate([(sx * (HW - 0.04), sy * (HD - r)) for sx in (-1, 0, 1) for sy in (-1, 1)] + [(sx * (HW - r), 0.0) for sx in (-1, 1)]):
        m.tube(f'post_{k}', [V(x * 0.975, y * 0.972, FLOOR), V(x, y, H - r)], 0.0026, WIRE, segs=8, detail=1, collide=False)
    for k in range(8):      # floor wires, front to back
        x = -HW + 0.045 + k * (W - 0.09) / 7
        m.tube(f'bar_{k}', [V(x, -HD + 0.014, FLOOR), V(x, HD - 0.014, FLOOR)], 0.0022, WIRE, segs=8, caps=False, detail=1, collide=False)
    # plate slots: cross wires with small loops, running along the long side
    for j, y in enumerate(CROSS):
        m.tube(f'cross_{j}', [V(-HW + 0.016, y, FLOOR), V(0.098, y, FLOOR)], 0.0022, WIRE, segs=6, caps=False, detail=1, collide=False)
        for i, x in enumerate((-0.176, 0.079)):
            path = [V(x - 0.012, y, FLOOR), V(x - 0.010, y, FLOOR + 0.052), V(x, y, FLOOR + 0.066), V(x + 0.010, y, FLOOR + 0.052), V(x + 0.012, y, FLOOR)]
            m.tube(f'loop_{i}_{j}', lib.spline(path, 4 if m.lod == 0 else 2), 0.0022, WIRE, segs=6, detail=1, caps=False, collide=False)
    # the drip tray: a pan 15 mm high with a 3 mm wall and a rolled lip, one closed shell flat on the counter; it stands
    # a little proud of the wire basket all round, so one looks down into it
    rr = lambda i, z: m.rrect(0, 0, W - 0.006 - 2 * i, D - 0.006 - 2 * i, 0.036, z, 6)
    wall = [(0.0022, 0.0), (0.0005, 0.0014), (0.0, 0.0040), (0.0, 0.0118), (0.0002, 0.0134), (0.0008, 0.0145), (0.0017, 0.0150),
            (0.0027, 0.0147), (0.0033, 0.0137), (0.0031, 0.0122), (0.0031, 0.0052), (0.0040, 0.0036), (0.0068, 0.0030)]
    s = m.loft('tray', [rr(i, z) for i, z in wall], TRAY, cap=(0, 0, 1), smooth=60.0)
    m._cap(s, 'under', rr(0.0022, 0.0), (0, 0, -1))
    m._done(s)
    for k, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        m.lathe(f'foot_{k}', (sx * (HW - 0.045), sy * (HD - 0.040), 0.0029), (0, 0, 1), [(0.008, 0.0), (0.0075, 0.006), (0.0035, FLOOR - 0.0035)],
                TRAY, segs=12, detail=1, collide=False)

    for name, R, x, y, yaw, lean in PLATES:
        if lean is None:                              # the back plate keeps the rack's height after settling on the wires
            if m.lod == 0:
                base = REST
                for _ in range(4):
                    lean = back_lean(base)
                    e1, e2, a = basis(plate_axis(yaw, lean))
                    ring = np.array([[a * h + (e1 * math.cos(t) + e2 * math.sin(t)) * max(r, 1e-5) for t in np.arange(64) * 2 * math.pi / 64]
                                     for r, h in plate_profile(R)])
                    mid = a * (max(h for _, h in plate_profile(R)) / 2)
                    o = np.array((x - mid[0], y - mid[1], REST - ring[..., 2].min()))
                    base = REST + on_wires(ring + o)
                SHIFT['lean'] = lean
            lean = SHIFT['lean']
        turned(m, name, plate_profile(R), plate_axis(yaw, lean), PLATE, 64, (x, y), REST, smooth=55.0,
               chip=CHIP_AT if name == 'plate_back' else None)

    # the bowl upside down: the front of its rim on two wires, its back a little high, leaning on the small plate
    axis = (0.0, 0.19, -1.0)
    if m.lod == 0:
        SHIFT['bowl_y'] = touch_y(axis, -0.102)
    turned(m, 'bowl', BOWL, axis, PLATE, 44, (-0.102, SHIFT['bowl_y']), REST)

    cx, cy = 0.160, -0.070
    mug, _ = turned(m, 'cup', MUG, (0, 0, 1), CUP, 40, (cx, cy), REST)
    a = math.radians(-62.0)                       # handle toward the front, a little right
    d = V(math.cos(a), math.sin(a), 0)
    loop = [V(cx, cy, REST) + d * u + V(0, 0, z) for u, z in ((0.040, 0.078), (0.060, 0.072), (0.069, 0.052), (0.062, 0.030), (0.042, 0.024))]
    m.tube('cup_handle', lib.spline(loop, 5 if m.lod == 0 else 2), 0.0052, CUP, segs=10, detail=1, smooth=60.0, collide=False)

    cutlery(m, V(0.160, 0.092, REST))


def table_knife(m, name, at):
    """one piece of steel: a handle 9 mm thick, a narrow neck, a thin blade with a ground edge and a rounded tip.
    9 x 0.875 in (Winco Peacock dinner knife, Imperial Dade listing)."""
    turn = [math.radians(v) for v in (180, 135, 60, 18, -18, -60, -135, -179)]
    rings = []

    def oval(u, a, b):
        rings.append([at(u, a * math.cos(t), b * math.sin(t)) for t in turn])

    def blade(u, a, b):                                        # the edge is at -a, the flat back at +a
        bev = min(0.0055, a * 0.9)
        rings.append([at(u, s, f) for s, f in ((-a, 0.00012), (-a + bev, b), (a - 0.0007, b), (a, b * 0.35), (a, -b * 0.35),
                                               (a - 0.0007, -b), (-a + bev, -b), (-a, -0.00012))])
    for u, a, b in ((0.0, 0.0050, 0.0024), (0.004, 0.0086, 0.0044), (0.018, 0.0096, 0.0045), (0.055, 0.0084, 0.0045),
                    (0.085, 0.0078, 0.0045), (0.096, 0.0068, 0.0040), (0.103, 0.0042, 0.0028), (0.113, 0.0040, 0.0021)):
        oval(u, a, b)
    for u, a, b in ((0.122, 0.0064, 0.0012), (0.134, 0.0090, 0.0010), (0.165, 0.0106, 0.0009), (0.195, 0.0111, 0.0009), (0.2166, 0.0108, 0.0008)):
        blade(u, a, b)
    for du in (0.004, 0.0075, 0.0100, 0.0115):                 # the round end
        blade(0.2166 + du, 0.0108 * math.sqrt(1 - (du / 0.012) ** 2), 0.0007)
    s = m._solid(name, WIRE, 'body', 1)
    m._grid(s, 'side', rings, smooth=38.0)
    m._cap(s, 'c0', rings[0], -norm(at(0.01) - at(0.0)))
    m._cap(s, 'c1', rings[-1], norm(at(0.01) - at(0.0)))
    m._done(s)


def cutlery(m, c):
    """a beaker with a fork, a table spoon, a knife and a teaspoon standing in it, handles down.
    Lengths: fork 7 3/8 in (Winco listing), teaspoon 6 in, knife and table spoon chosen."""
    turned(m, 'holder', HOLDER, (0, 0, 1), TRAY, 32, (c[0], c[1]), c[2], smooth=45.0)

    def piece(name, kind, foot, lean, length, grip, spin):
        p0 = c + V(foot[0], foot[1], 0.012)
        t = norm(V(lean[0], lean[1], 1.0))
        side = norm(np.cross(t, V(0, -1, 0)))             # the flat of the head faces the room
        face = np.cross(side, t)
        k = math.radians(spin)                            # turned about its own handle
        side, face = side * math.cos(k) + face * math.sin(k), face * math.cos(k) - side * math.sin(k)
        at = lambda u, s=0.0, f=0.0: p0 + t * u + side * s + face * f
        hl = {'fork': 0.058, 'spoon': 0.060, 'knife': 0.085, 'tea': 0.046}[kind]
        sec = lambda a, b, n: [(a * math.cos(2 * math.pi * k / n), b * math.sin(2 * math.pi * k / n)) for k in range(n)]
        n = m.segs(8)
        neck = length - hl
        if kind == 'knife':
            table_knife(m, name, at)
            return
        path = [at(u) for u in np.linspace(0, neck, 6)]
        sc = [1.0, 1.05, 0.95, 0.62, 0.42, 0.50] if grip == WIRE else [1.45, 1.5, 1.45, 1.3, 0.55, 0.45]
        m.sweep(f'{name}_handle', path, sec(0.0085, 0.0028, n), grip, up=tuple(face), scale=sc, smooth=60.0, detail=1, collide=False)
        if kind == 'fork':
            m.sweep(f'{name}_neck', [at(neck - 0.003), at(neck + 0.012), at(neck + 0.022)], sec(0.0042, 0.0012, n), WIRE,
                    up=tuple(face), scale=[1.0, 1.8, 2.9], smooth=60.0, detail=1, collide=False)
            for i, s in enumerate((-0.0096, -0.0032, 0.0032, 0.0096)):
                m.sweep(f'{name}_tine_{i}', [at(neck + 0.020, s), at(neck + 0.040, s, -0.0015), at(length, s * 0.96, 0.0015)],
                        sec(0.0017, 0.0010, m.segs(5)), WIRE, up=tuple(face), scale=[1.1, 1.0, 0.35], smooth=50.0, detail=1, collide=False)
        else:
            w = 0.0205 if kind == 'spoon' else 0.0155
            bowl = [(0.0, 0.0), (w * 0.62, 0.0004), (w * 0.92, 0.0022), (w, 0.0046), (w - 0.0008, 0.0054), (w * 0.88, 0.0038), (w * 0.55, 0.0018), (0.0, 0.0014)]
            k = m.segs(18)
            mid = neck + hl * 0.56
            rings = [[at(mid + math.sin(2 * math.pi * i / k) * max(rad, 1e-5) * (hl * 0.47 / w), math.cos(2 * math.pi * i / k) * max(rad, 1e-5), h - 0.003)
                      for i in range(k)] for rad, h in bowl]
            s = m._solid(f'{name}_bowl', WIRE, 'body', 1)
            m._grid(s, 'side', rings, smooth=50.0)
            m._done(s)
            m.sweep(f'{name}_neck', [at(neck - 0.003), at(neck + 0.008), at(neck + 0.016)], sec(0.0036, 0.0013, n), WIRE,
                    up=tuple(face), smooth=60.0, detail=1, collide=False)

    piece('fork', 'fork', (-0.012, -0.006), (-0.07, -0.13), 0.187, WIRE, 0.0)
    piece('spoon', 'spoon', (0.015, 0.012), (0.12, 0.00), 0.200, TRAY, -20.0)
    piece('knife', 'knife', (0.012, -0.012), (-0.02, -0.11), 0.2286, WIRE, 8.0)
    piece('tea', 'tea', (-0.014, 0.013), (-0.09, 0.05), 0.152, WIRE, 30.0)


def local(c, name):
    o, e1, e2, a, prof = PLACED[name]
    d = c.P - o.astype(np.float32)
    u, v, h = d @ e1.astype(np.float32), d @ e2.astype(np.float32), d @ a.astype(np.float32)
    return np.hypot(u, v), np.arctan2(v, u), h


def glaze(c, rgb, surf):
    """the painted colour, keeping the scan's small variation."""
    c.alb *= (srgb8(*rgb) / np.maximum(surf.color, 1e-4)).astype(np.float32)


SURFS = {'wire': Surf('Metal049A', 0.20, srgb8(186, 186, 184), contrast=0.3, rough=0.24, rough_var=0.3, bump=0.2, metal=1.0),
         'tray': Surf('Plastic013B', 0.30, srgb8(206, 204, 196), contrast=0.3, rough=0.4, bump=0.3),
         'plate': Surf('Porcelain002', 0.35, srgb8(226, 222, 210), contrast=0.08, rough=0.12, rough_var=0.15, bump=0.06),
         'cup': Surf('Porcelain002', 0.25, srgb8(74, 102, 128), contrast=0.1, rough=0.14, rough_var=0.15, bump=0.06)}


def on_piece(name, deg, h, r):
    o, e1, e2, a, _ = PLACED[name]
    t = math.radians(deg)
    return o + a * h + (e1 * math.cos(t) + e2 * math.sin(t)) * r


def water(c, piece):
    """slight tone changes in the glaze, and a few dried drops: a pale dull ring with a fainter middle."""
    c.alb *= (1 + (c.noise(0.045, 81, 3) - 0.5) * 0.11)[..., None].astype(np.float32)
    c.rough = np.clip(c.rough + (c.noise(0.018, 83, 2) - 0.5).astype(np.float32) * 0.09, 0.06, 0.9)
    prof = PLACED[piece][4]
    rng = np.random.default_rng(sum(map(ord, piece)))
    spots = []
    if piece.startswith('plate'):
        R = max(r for r, _ in prof)
        for _ in range(9):
            spots.append(on_piece(piece, rng.uniform(0, 360), 0.0078, R * math.sqrt(rng.uniform(0.02, 0.38))))
    else:
        outer = {'bowl': (0.016, 0.040, 0.062, 0.0770), 'cup': (0.020, 0.075, 0.0432, 0.0405),
                 'holder': (0.030, 0.105, 0.0451, 0.0471)}[piece]
        for _ in range(11):
            f = rng.uniform()
            spots.append(on_piece(piece, rng.uniform(0, 360), outer[0] + (outer[1] - outer[0]) * f, outer[2] + (outer[3] - outer[2]) * f))
    jag = (c.noise(0.004, 85, 3) - 0.5) * 0.0042
    for p in spots:
        size = rng.uniform(0.0015, 0.0042)
        d = np.linalg.norm(c.P - p.astype(np.float32), axis=-1) + jag
        mark = np.exp(-((d - size) / 0.0006) ** 2) * sstep(0.40, 0.62, c.noise(0.004, 87)) + 0.45 * (1 - sstep(size - 0.001, size, d))
        c.mix(mark * rng.uniform(0.20, 0.36), srgb8(196, 192, 180), rough=0.48)


def paint(c):
    x, y, z = c.P[..., 0], c.P[..., 1], c.P[..., 2]
    if c.mat.startswith('wire'):
        low = 1 - sstep(FLOOR, FLOOR + 0.05, z)
        c.mix(sstep(0.45, 0.75, c.noise(0.03, 3)) * low * 0.6, srgb8(176, 166, 138), rough=0.6, metal=0.2)
        c.mix(sstep(0.72, 0.80, c.noise(0.006, 5, 2)) * 0.5, srgb8(120, 84, 48), rough=0.6, metal=0.3)
    elif c.mat.startswith('tray'):
        if c.of('holder'):
            glaze(c, (150, 108, 90), SURFS['tray'])         # faded brick-red beaker
            c.mix(sstep(0.55, 0.8, c.noise(0.03, 17)) * 0.25, srgb8(186, 140, 116), rough=0.5)
            water(c, 'holder')
        elif c.of('spoon'):
            glaze(c, (206, 176, 92), SURFS['tray'])         # one odd spoon with a yellowed handle
        else:
            glaze(c, (128, 140, 130), SURFS['tray'])        # grey-green tray and feet, so its edge reads on a white counter
            c.mix(sstep(0.5, 0.8, c.noise(0.07, 7)) * 0.25, srgb8(150, 150, 128), rough=0.28)
            lime = sstep(0.55, 0.72, c.noise(0.012, 61, 3, (1, 1, 2.5))) * (1 - sstep(0.004, 0.009, z)) * sstep(0.0031, 0.0036, z)   # limescale up from the counter
            c.mix(lime * 0.45, srgb8(188, 186, 172), rough=0.65)
            c.mix(sstep(0.74, 0.79, c.noise(0.004, 63, 2, (0.25, 1, 1))) * 0.3, srgb8(176, 180, 170), rough=0.6)   # scuffs
            ring = np.exp(-((np.hypot(x - 0.035, y + 0.04) - 0.042) / 0.004) ** 2) * sstep(0.45, 0.6, c.noise(0.03, 8))
            c.mix(ring * (z < 0.0036) * 0.5, srgb8(168, 166, 146), rough=0.2)
    elif c.mat.startswith('plate'):
        name = c.name.split('.')[0]
        rad, ang, h = local(c, name)
        ring = lambda at, w: np.exp(-((rad - at) / w) ** 2)
        front = h > 0.0075
        if name == 'bowl':
            glaze(c, (146, 112, 82), SURFS['plate'])        # brown stoneware outside
            inside = (rad < 0.0750) & (h > 0.0088 + 0.0 * rad) & (h - 0.0 > np.interp(rad, [0, 0.040, 0.059, 0.0705, 0.0752], [0.0088, 0.0108, 0.0192, 0.0330, 0.0488]) - 0.001)
            c.mix(inside * 1.0, srgb8(196, 188, 166))
            c.mix(sstep(0.70, 0.76, c.noise(0.0035, 21, 2)) * 0.55, srgb8(94, 66, 42))
            c.mix(ring(0.0775, 0.0022) * (h > 0.047), srgb8(112, 74, 44))
            c.mix(((rad > 0.0315) & (rad < 0.0420) & (h < 0.0022)) * 1.0, srgb8(186, 164, 132), rough=0.7)    # unglazed foot
            water(c, 'bowl')
        else:
            R = dict((p[0], p[1]) for p in PLATES)[name]
            if name == 'plate_back':
                glaze(c, (224, 216, 194), SURFS['plate'])
                c.mix(ring(R * 0.865, 0.0036) * front, srgb8(72, 100, 138), rough=0.14)
                c.mix(ring(R * 0.945, 0.0012) * front, srgb8(72, 100, 138), rough=0.14)
                c.mix(ring(R * 0.69, 0.0012) * front, srgb8(72, 100, 138), rough=0.14)
            elif name == 'plate_mid':
                glaze(c, (168, 176, 160), SURFS['plate'])   # pale sage
                c.mix(ring(R - 0.0022, 0.0026), srgb8(98, 112, 98), rough=0.16)
                c.mix(ring(R * 0.69, 0.0016) * front, srgb8(122, 140, 124))
            else:
                glaze(c, (230, 226, 216), SURFS['plate'])
                # one painted band inside the rim, worn thin where the plates knock together
                thin = sum(k * np.exp(-((np.angle(np.exp(1j * (ang - a0)))) / w) ** 2) for a0, w, k in ((0.9, 0.22, 0.75), (2.5, 0.10, 0.6), (-1.9, 0.32, 0.55)))
                thin = np.clip(thin + sstep(0.62, 0.80, c.noise(0.008, 41, 3)) * 0.45, 0, 0.9)
                c.mix(ring(R - 0.0042, 0.0024) * (1 - thin), srgb8(146, 96, 60), rough=0.16)
            c.mix(((rad > R * 0.546) & (rad < R * 0.602) & (h < 0.0012)) * 1.0, srgb8(196, 182, 154), rough=0.65)     # unglazed foot ring
            water(c, name)
            scratch = sstep(0.70, 0.76, c.noise(0.004, 11 + len(name), 3, (1, 0.12, 1))) * (rad < R * 0.6) * front
            c.mix(scratch * 0.18, srgb8(150, 148, 140), rough=0.3)
            if name == 'plate_back':
                turn = np.angle(np.exp(1j * (ang - CHIP_AT))) * R
                d = np.abs(turn)
                jag = (c.noise(0.0025, 31) - 0.5) * 0.004
                chip = (1 - sstep(0.0085, 0.0100, d + jag)) * sstep(R - 0.0102, R - 0.0088, rad + jag)
                c.mix(chip, srgb8(150, 120, 90), rough=0.75)
                c.mix((1 - sstep(0.0004, 0.0009, np.abs(turn - 0.007 - (R - rad) * 0.30 + jag * 0.3))) * ((rad > R - 0.028) & front) * 0.6,
                      srgb8(128, 112, 90), rough=0.4)        # a hairline running from the chip
    elif c.mat.startswith('cup'):
        chip = 1 - sstep(0.0022, 0.0034, np.linalg.norm((c.P - np.array((0.160 - 0.01, -0.070 - 0.042, REST + 0.006), np.float32)) * np.float32((0.6, 1.0, 1.5)), axis=-1) + (c.noise(0.003, 71) - 0.5) * 0.005)
        water(c, 'cup')
        c.mix(chip, srgb8(204, 196, 178), rough=0.6)


if __name__ == '__main__':
    out = os.path.join(lib.OUT, 'dish_rack')
    lib.export('dish_rack', make, SURFS, paint, 2048, [], [((-HW, -HD, 0), (HW, HD, H)), ((-0.21, -0.02, H), (0.14, HD, TOP))],
               'wire drainer on a closed drip tray with two dinner plates (one chipped), a salad plate, a bowl, '
               'a mug and a beaker of cutlery, modelled from scratch; limescale, rust freckles, wear',
               {'rack': '0.448 x 0.351 x 0.152 m: retailer listings for a large wire drainer (version 1)',
                'plates': '0.260 and 0.216 across, 0.019 deep: Corelle dinner and salad plates as listed by Ace Hardware and Canadian Tire',
                'bowl': '0.159 across, 0.051 high: Corelle 18 oz cereal bowl product page',
                'cutlery': 'fork 0.187 (Winco 7 3/8 in listing), teaspoon 0.152 (6 in listings), table knife 0.229 long and 0.022 wide (Winco 9 x 0.875 in, Imperial Dade listing)',
                'not_found': 'mug 0.088 x 0.097, cutlery beaker 0.095 x 0.125, knife handle 0.009 thick, spoon 0.200, wire 6.4 mm: chosen'},
               'dish_rack.py', seed=sum(map(ord, 'dish_rack')))
    json.dump({k: dict(o=v[0].tolist(), e1=v[1].tolist(), e2=v[2].tolist(), a=v[3].tolist(), profile=v[4]) for k, v in PLACED.items()},
              open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work', 'placed.json'), 'w'))
    print('BACK LEAN', round(back_lean(), 2))
