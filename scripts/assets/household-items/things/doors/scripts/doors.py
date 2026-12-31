"""Two painted interior room doors (one builder, the size is a parameter). sh blender.sh doors.py [item ...]
Model frame (= plan frame of parts.json): origin at the middle of the leaf's width, x from the hinge edge (-W/2)
to the latch edge (+W/2), z up from the foot, the knuckle-side face at y = 0 and the leaf filling y -T .. 0.
In the GLB that is (x, z, -y): the leaf fills z 0 .. +T, the knuckles stand out toward -Z and the leaf swings that way.
Inside this file the shape and the paint are written with x = 0 at the hinge edge; the finished model is moved by -W/2."""
import math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
from common import S, spec, run, streak
from lib import V, Surf, srgb8, sstep

H, T = 2.015, 0.035
ITEMS = dict(room_door_32=dict(W=0.807, seed=3200, prompt='Door', tone=(0.668, 0.612, 0.455)),
             room_door_28=dict(W=0.705, seed=2800, prompt='Closet door', tone=(0.648, 0.604, 0.470)))
STILE, BOTTOM, TOP = 0.118, 0.216, 0.116
LOCK = (0.855, 1.045)                      # lock rail, centred on 0.95
KZ, KEYZ, BACKSET = 0.930, 0.858, 0.064    # knob height, keyhole height, knob centre from the latch edge
AXIS = (-0.002, 0.005)                     # hinge line (x from the hinge edge, y): the knuckles' centre
HINGE_Z = (0.262, 1.060, H - 0.195)
KR = 0.0047                                # knuckle radius
EDGE = 0.0036

P_, WOOD, BRASS, DARK = ('paint|paint:wood:interior', 'wood|paint:wood:interior',
                         'brass|hardware:brass:interior', 'dark|hardware:brass:interior')
# the paint's colour is made here; the scans give only relief and roughness (contrast 0)
S.update({
    'paint': Surf('wood', 1.0, np.float32((0.65, 0.62, 0.51)), contrast=0.0, rough=0.37, rough_var=0.35, bump=0.13),
    'wood':  Surf('oak', 0.6, srgb8(146, 116, 84), contrast=0.0, rough=0.66, bump=0.8),
    'brass': Surf('bare', 0.5, srgb8(148, 118, 68), contrast=0.0, rough=0.38, rough_var=0.8, bump=0.35, metal=1.0),
    'dark':  Surf('paint', 0.6, srgb8(30, 26, 22), contrast=0.0, rough=0.75, bump=0.3),
})

# moulded edge of a panel: (inset from the opening, depth below the face): proud bead, quirk, ovolo, foot
PROF = {0: [(0, 0), (0.0013, -0.0010), (0.0034, -0.0017), (0.0058, -0.0012), (0.0071, 0.0006), (0.0075, 0.0028), (0.0096, 0.0033),
            (0.0122, 0.0047), (0.0143, 0.0070), (0.0158, 0.0090), (0.0180, 0.0100), (0.0215, 0.0100)],
        1: [(0, 0), (0.0034, -0.0017), (0.0075, 0.0028), (0.0122, 0.0047), (0.0180, 0.0100), (0.0215, 0.0100)],
        2: [(0, 0), (0.0055, -0.0012), (0.0215, 0.0100)]}


def openings(W):
    return [(STILE, W - STILE, BOTTOM, LOCK[0]), (STILE, W - STILE, LOCK[1], H - TOP)]


def rails():
    return [(0.0, BOTTOM), LOCK, (H - TOP, H)]


def Y(sgn, depth=0.0):
    """y of a point `depth` below a face. sgn +1 the knuckle face, -1 the other."""
    return -T / 2 + sgn * (T / 2 - depth)


# ---------------------------------------------------------------- shape
def rect(m, name, sgn, x0, x1, z0, z1, mat, grain, depth=0.0):
    s = m._solid(name, mat, 'leaf', 0)
    y = Y(sgn, depth)
    w, h = x1 - x0, z1 - z0
    ax, d = (x0, 1.0) if sgn < 0 else (x1, -1.0)

    def fn(ss, tt):
        return np.stack([ax + d * ss, np.full(ss.shape, y), z0 + tt], -1), np.broadcast_to(V(0, sgn, 0), ss.shape + (3,))
    key = m._chart(s, 'f', w, h, fn, grain)
    q = [(0, 0), (w, 0), (w, h), (0, h)]
    for tri in ((q[0], q[1], q[2]), (q[0], q[2], q[3])):
        s.tri.append([V(ax + d * u, y, z0 + v) for u, v in tri])
        s.st.append(list(tri)); s.ch.append(key); s.mats.append(mat)
    s.normal_mode = 30.0
    return m._done(s)


def sides(x0, x1, z0, z1, u, v):
    return dict(b=(x0 + u + (x1 - x0 - 2 * u) * v, z0 + u), r=(x1 - u, z0 + u + (z1 - z0 - 2 * u) * v),
                t=(x1 - u - (x1 - x0 - 2 * u) * v, z1 - u), l=(x0 + u, z1 - u - (z1 - z0 - 2 * u) * v))


def frame(m, name, sgn, x0, x1, z0, z1):
    """four mitred lengths of moulding round one panel."""
    for side in 'brtl':
        length = (x1 - x0) if side in 'bt' else (z1 - z0)
        n = max(1, int(length / {0: 0.20, 1: 0.5, 2: 9}[m.lod]))
        rings = []
        for u, dep in PROF[m.lod]:
            row = []
            for j in range(n + 1):
                x, z = sides(x0, x1, z0, z1, u, j / n)[side]
                row.append((x, Y(sgn, dep), z))
            rings.append(row)
        s = m._solid(f'{name}_{side}', P_, 'leaf', 0)
        m._grid(s, 'p', rings, flip=sgn > 0, wrap=False, smooth=38.0)
        m._done(s)


def perimeter(m, W):
    """the four edges, their arrises rounded by years of paint and hands."""
    h, e = T / 2, EDGE
    prof = {0: [(e, -h), (0.45 * e, -h + 0.12 * e), (0.12 * e, -h + 0.45 * e), (0, -h + e), (0, h - e), (0.12 * e, h - 0.45 * e), (0.45 * e, h - 0.12 * e), (e, h)],
            1: [(e, -h), (0.29 * e, -h + 0.29 * e), (0, -h + e), (0, h - e), (0.29 * e, h - 0.29 * e), (e, h)],
            2: [(e, -h), (0, -h + e), (0, h - e), (e, h)]}[m.lod]
    for side in 'brtl':
        length = W if side in 'bt' else H
        n = max(1, int(length / {0: 0.17, 1: 0.5, 2: 9}[m.lod]))
        rings = [[(sides(0, W, 0, H, u, j / n)[side][0], y - h, sides(0, W, 0, H, u, j / n)[side][1]) for j in range(n + 1)] for u, y in prof]
        s = m._solid(f'edge_{side}', WOOD if side == 'b' else P_, 'leaf', 0)
        m._grid(s, 'p', rings, flip=True, wrap=False, smooth=55.0)
        m._done(s)


def lathe(m, name, at, axis, prof, mat, segs, node='leaf', detail=0, keep=None):
    if m.lod and keep:
        prof = [prof[i] for i in keep[m.lod]]
    return m.lathe(name, at, axis, prof, mat, segs=segs, node=node, detail=detail, smooth=42.0, collide=False)


ROSE = [(0.0290, 0.0), (0.0290, 0.0018), (0.0280, 0.0036), (0.0258, 0.0047), (0.0215, 0.0050), (0.0190, 0.0068), (0.0150, 0.0082), (0.0125, 0.0084), (0.0, 0.0084)]
ROSE_KEEP = {1: [0, 2, 4, 6, 8], 2: [0, 4, 8]}
KNOB = [(0.0118, 0.0), (0.0120, 0.0028), (0.0094, 0.0055), (0.0088, 0.0150), (0.0112, 0.0205), (0.0180, 0.0240), (0.0240, 0.0285), (0.0268, 0.0345),
        (0.0270, 0.0375), (0.0258, 0.0425), (0.0222, 0.0475), (0.0165, 0.0505), (0.0090, 0.0522), (0.0, 0.0527)]
KNOB_KEEP = {1: [0, 2, 3, 5, 7, 9, 11, 13], 2: [0, 3, 7, 10, 13]}
ESC = [(0.0158, 0.0), (0.0156, 0.0018), (0.0138, 0.0030), (0.0100, 0.0033), (0.0, 0.0033)]
ESC_KEEP = {1: [0, 2, 4], 2: [0, 2, 4]}


def hardware(m, W):
    kx = W - BACKSET
    for sgn, tag in ((1, 'k'), (-1, 'f')):
        lathe(m, f'rose_{tag}', (kx, Y(sgn), KZ), (0, sgn, 0), ROSE, BRASS, 28, keep=ROSE_KEEP)
        lathe(m, f'knob_{tag}', (kx, Y(sgn) + sgn * 0.0080, KZ), (0, sgn, 0), KNOB, BRASS, 28, keep=KNOB_KEEP)
        lathe(m, f'esc_{tag}', (kx, Y(sgn), KEYZ), (0, sgn, 0), ESC, BRASS, 20, detail=1, keep=ESC_KEEP)
        y = Y(sgn) + sgn * 0.0033
        lathe(m, f'hole_{tag}', (kx, y, KEYZ + 0.0022), (0, sgn, 0), [(0.0038, 0.0), (0.0034, 0.0003), (0.0, 0.0003)], DARK, 12, detail=1)
        m.box(f'slot_{tag}', (kx - 0.0019, min(y, y + sgn * 0.0003), KEYZ - 0.0078), (kx + 0.0019, max(y, y + sgn * 0.0003), KEYZ + 0.0010), DARK,
              bevel=0, node='leaf', detail=1, collide=False)
        for dz in (-1, 1):          # two small screws hold the keyhole plate
            lathe(m, f'escscrew_{tag}', (kx + 0.0004 * dz, y - sgn * 0.0004, KEYZ + 0.0112 * dz), (0, sgn, 0),
                  [(0.0022, 0.0), (0.0017, 0.0009), (0.0, 0.0012)], BRASS, 8, detail=2)
    # the mortise lock's face plate in the latch edge, with its latch and bolt
    y = -T / 2
    m.box('plate', (W - 0.0010, y - 0.0115, 0.836), (W + 0.0004, y + 0.0115, 0.988), BRASS, bevel=0.0005, node='leaf', detail=1, collide=False)
    m.box('latch', (W - 0.0002, y - 0.0068, KZ - 0.012), (W + 0.0012, y + 0.0068, KZ + 0.012), BRASS, bevel=0.0009, node='leaf', detail=1, collide=False)
    m.box('boltslot', (W + 0.0002, y - 0.0050, KEYZ - 0.011), (W + 0.0006, y + 0.0050, KEYZ + 0.011), DARK, bevel=0, node='leaf', detail=2, collide=False)
    for z in (0.848, 0.976):
        lathe(m, 'platescrew', (W + 0.0004, y, z), (1, 0, 0), [(0.0036, 0.0), (0.0028, 0.0006), (0.0, 0.0009)], BRASS, 10, detail=2)


def hinges(m):
    """three butt hinges, painted over with the door: the knuckles stand still (the fixed part, "body"), one flap lies in the leaf's edge."""
    for zc in HINGE_Z:
        r = KR
        prof = [(0.0, -0.0505), (0.0030, -0.0492), (0.0022, -0.0470), (r, -0.0448), (r, -0.0272), (r * 0.80, -0.0266), (r, -0.0260),
                (r, -0.0094), (r * 0.80, -0.0088), (r, -0.0082), (r, 0.0082), (r * 0.80, 0.0088), (r, 0.0094), (r, 0.0260),
                (r * 0.80, 0.0266), (r, 0.0272), (r, 0.0448), (0.0022, 0.0470), (0.0030, 0.0492), (0.0, 0.0505)]
        lathe(m, 'knuckle', (AXIS[0], AXIS[1], zc), (0, 0, 1), prof, P_, 14, node='body',
              keep={1: [0, 3, 8, 11, 16, 19], 2: [0, 3, 16, 19]})
        m.box('hflap', (-0.0008, -0.0300, zc - 0.0445), (0.0003, 0.0002, zc + 0.0445), P_, bevel=0.0002, node='leaf', detail=1, collide=False)
        m.box('hneck', (-0.0022, -0.0012, zc - 0.0445), (0.0002, 0.0030, zc + 0.0445), P_, bevel=0.0004, node='leaf', detail=1, collide=False)


def pivot(W):
    return (AXIS[0] - W / 2, AXIS[1], 0.0)


def make(W):
    def f(m):
        m.node('leaf', pivot(W))
        for sgn, tag in ((1, 'k'), (-1, 'f')):
            for nm, a, b in (('stileH', EDGE, STILE), ('stileL', W - STILE, W - EDGE)):
                rect(m, f'{nm}_{tag}', sgn, a, b, EDGE, H - EDGE, P_, 't')
            for i, (z0, z1) in enumerate(rails()):
                rect(m, f'rail{i}_{tag}', sgn, STILE, W - STILE, max(z0, EDGE), min(z1, H - EDGE), P_, 's')
            for i, (a, b, z0, z1) in enumerate(openings(W)):
                frame(m, f'mould{i}_{tag}', sgn, a, b, z0, z1)
                u, dep = PROF[m.lod][-1]
                rect(m, f'field{i}_{tag}', sgn, a + u, b - u, z0 + u, z1 - u, P_, 't', depth=dep)
        perimeter(m, W)
        hardware(m, W)
        hinges(m)
        m.warp(lambda P: P - np.array((W / 2, 0.0, 0.0)))      # the origin goes to the middle of the width
    return f


# ---------------------------------------------------------------- paint and wear
L = lambda *a: np.float32(a)
CREAM, GREEN, BAREWOOD = L(0.50, 0.39, 0.19), L(0.155, 0.235, 0.165), L(0.175, 0.098, 0.045)
FINGER, SCUFF, DUSTC, CRACK = L(0.200, 0.140, 0.075), L(0.070, 0.064, 0.056), L(0.300, 0.272, 0.222), L(0.185, 0.150, 0.095)
YELLOW, MOP = L(0.600, 0.490, 0.260), L(0.300, 0.230, 0.140)


def line(d, w):
    return 1 - sstep(w * 0.35, w, np.abs(d))


def painter(name, W, seed, tone):
    kx = W - BACKSET
    tone = np.float32(tone)

    def paint(c):
        x, y, z = c.P[..., 0] + W / 2, c.P[..., 1], c.P[..., 2]      # x from the hinge edge again
        nm = c.name
        kind = c.mat.split('|')[0]
        sgn = 1 if float(y.mean()) > -T / 2 else -1
        fs = seed + (0 if sgn > 0 else 411)        # every face its own history
        k_face = sgn > 0
        if kind == 'dark':
            return
        if kind == 'wood':                          # the foot of the leaf, never painted right
            c.mix(sstep(0.35, 0.7, c.noise(0.05, seed + 65, 3)) * 0.7, L(0.085, 0.058, 0.036), rough=0.82)
            c.mix(sstep(0.55, 0.72, c.noise(0.03, seed + 66, 3)) * 0.65, tone * 0.7, rough=0.5)
            return
        if kind == 'brass':
            r = np.hypot(x - kx, z - np.where(np.abs(z - KEYZ) < 0.022, KEYZ, KZ))
            out = np.abs(y + T / 2) - T / 2          # how far it stands off the face
            c.alb *= (1 + (c.noise(0.012, fs + 60, 3) - 0.5) * 0.35)[..., None].astype(np.float32)
            c.mix(sstep(0.40, 0.72, c.noise(0.030, fs + 61, 3)) * 0.75, L(0.085, 0.052, 0.022), rough=0.55, metal=0.85)    # old lacquer gone brown
            c.mix(sstep(0.62, 0.76, c.noise(0.006, fs + 62, 2)) * 0.5, L(0.045, 0.040, 0.022), rough=0.66, metal=0.6)
            if c.of('knob'):
                crown = sstep(0.030, 0.050, out) * sstep(0.30, 0.62, c.noise(0.022, fs + 63, 2))
                c.mix(crown * 0.85, L(0.46, 0.32, 0.13), rough=0.23, metal=1.0)
                neck = 1 - sstep(0.012, 0.024, out)
                c.mix(neck * 0.65, L(0.055, 0.040, 0.020), rough=0.6, metal=0.7)
                c.mix(sstep(0.66, 0.74, c.noise(0.0016, fs + 64, 2, (1, 1, 0.2))) * crown * 0.4, L(0.62, 0.47, 0.22), rough=0.18)
            if c.of('rose', 'esc'):
                rim = 0.0290 if c.of('rose') else 0.0158
                c.mix(line(r - rim * 0.80, 0.0030) * 0.6, L(0.055, 0.042, 0.022), rough=0.6, metal=0.7)      # polish never reaches the step
                # the last painter's brush ran onto the rim
                smear = sstep(rim - 0.0050, rim - 0.0005, r + (c.noise(0.012, fs + 67, 2) - 0.5) * 0.010) * sstep(0.46, 0.60, c.noise(0.026, fs + 68, 2))
                c.mix(smear, tone, rough=0.4, metal=0.0)
                c.h += (smear * 0.00012).astype(np.float32)
            if c.of('plate', 'latch'):
                c.mix(sstep(0.50, 0.66, c.noise(0.020, seed + 69, 3)) * sstep(0.0065, 0.0105, np.abs(y + T / 2)) * 0.9, tone * 0.93, rough=0.42, metal=0.0)
                if c.of('latch'):
                    c.mix(sstep(0.35, 0.65, c.noise(0.008, seed + 70, 2, (1, 1, 0.3))) * 0.6, L(0.48, 0.35, 0.16), rough=0.24, metal=1.0)
            return

        # ---- paint ----
        c.alb[...] = tone
        horiz = nm.startswith(('rail', 'edge_b', 'edge_t')) or (nm.startswith('mould') and nm.split('.')[0].endswith(('_b', '_t')))
        st = (0.04, 1, 1) if horiz else (1, 1, 0.04)
        # many coats, brushed: fine bristle ridges along the board, broader passes, soft sags
        fine = c.noise(0.0038, fs + 1, 2, st)
        mid = c.noise(0.0095, fs + 2, 2, st)
        lap = c.noise(0.042, fs + 3, 2, st)
        under = c.noise(0.020, seed + 40, 2)        # old chips painted over: soft dents
        c.h += ((fine - 0.5) * 0.00015 + (mid - 0.5) * 0.00012 + (lap - 0.5) * 0.00008 + (c.noise(0.0022, fs + 4, 2) - 0.5) * 0.00004).astype(np.float32)
        old = sstep(0.69, 0.71, c.noise(0.011, fs + 41, 2)) * sstep(0.45, 0.7, under)
        c.h -= (old * 0.00013).astype(np.float32)
        c.alb *= (1 + (mid - 0.5) * 0.035 + (lap - 0.5) * 0.050)[..., None].astype(np.float32)
        c.rough += ((fine - 0.5) * 0.10 + (c.noise(0.16, fs + 5, 3) - 0.5) * 0.22).astype(np.float32)
        # yellowing: uneven, deeper low down and where the coat lies thick
        c.mix(sstep(0.40, 0.75, c.noise(0.23, fs + 6, 3)) * (0.30 if k_face else 0.48), YELLOW)
        c.mix(sstep(0.56, 0.74, c.noise(0.070, fs + 7, 3, (1, 1, 0.5))) * 0.07, FINGER, rough=0.50)
        # specks and fly dirt
        c.mix(sstep(0.860, 0.885, c.noise(0.0036, fs + 8, 2)) * sstep(0.55, 0.7, c.noise(0.15, fs + 18)) * 0.45, CRACK, rough=0.6)

        xe = np.minimum(x, W - x)
        # ---- the joinery under the paint ----
        if nm.startswith(('rail', 'stile')):
            for xj in (STILE, W - STILE):
                for i, (z0, z1) in enumerate(rails()):
                    d = x - xj + (c.noise(0.02, fs + 9) - 0.5) * 0.0016
                    open_ = sstep(0.36, 0.62, c.noise(0.06, fs + 10 + i))
                    k = line(d, 0.0017) * ((z > z0 + 0.004) & (z < z1 - 0.004))
                    c.mix(k * (0.28 + 0.50 * open_), CRACK, rough=0.7)
                    c.h -= (line(d, 0.0035) * ((z > z0) & (z < z1)) * (0.00022 + 0.0002 * open_)).astype(np.float32)
        for i, (a, b, z0, z1) in enumerate(openings(W)):
            if x.max() < a - 0.05 or x.min() > b + 0.05 or z.max() < z0 - 0.2 or z.min() > z1 + 0.05:
                continue
            u = np.minimum(np.minimum(x - a, b - x), np.minimum(z - z0, z1 - z))       # inset into the opening
            own = c.noise(0.06, fs + 20 + i, 3)
            if nm.startswith('mould'):
                # mitres opened a little
                du = np.minimum(x - a, b - x); dv = np.minimum(z - z0, z1 - z)
                c.mix(line(du - dv, 0.0011) * sstep(0.35, 0.6, own) * 0.60, CRACK, rough=0.7)
                c.h -= (line(du - dv, 0.0025) * 0.00018).astype(np.float32)
                # the proud bead is rubbed down to the older coats in places
                bead = line(u - 0.0034, 0.0026) * sstep(0.56, 0.66, c.noise(0.045, fs + 22 + i, 3))
                c.mix(bead * 0.75, CREAM, rough=0.42)
                c.mix(bead * sstep(0.69, 0.76, c.noise(0.008, fs + 24, 2)) * 0.6, GREEN, rough=0.5)
                # thick old paint and dirt lying in the quirk and at the foot of the curve
                c.mix(line(u - 0.0076, 0.0016) * (0.25 + 0.5 * sstep(0.35, 0.65, own)), CRACK, rough=0.6)
                c.mix(line(u - 0.0180, 0.0036) * (0.25 + 0.4 * sstep(0.4, 0.7, own)), YELLOW * 0.88, rough=0.55)
            # the panel has shrunk: a thin line of the older coat shows down its sides
            side_in = np.minimum(x - a, b - x)
            gap = line(side_in - 0.0212 + (c.noise(0.01, fs + 25) - 0.5) * 0.0012, 0.0015) * (z > z0 + 0.02) * (z < z1 - 0.02)
            c.mix(gap * sstep(0.44, 0.60, c.noise(0.16, fs + 26 + i, 2, (1, 1, 0.25))) * 0.85, CREAM * 0.8, rough=0.55)
            # sags: a lip of paint along the bottom of the recess and across the head of the rail below
            sag = np.exp(-((z - (z0 + 0.026 + (c.noise(0.05, fs + 27) - 0.5) * 0.012)) / 0.0045) ** 2) * (x > a + 0.02) * (x < b - 0.02)
            c.h += (sag * sstep(0.45, 0.70, own) * 0.00035).astype(np.float32)
            # runs from the corners, each ending in a bead
            rng = np.random.default_rng(fs + 30 + i)
            for n in range(2):
                left = rng.random() < 0.5
                sx = (a + rng.uniform(0.024, 0.075)) if left else (b - rng.uniform(0.024, 0.075))
                top = z1 - 0.020          # only inside the recess, from the head of the panel
                ln = rng.uniform(0.035, 0.10)
                tear = streak(c, sx, top, 0.0052, ln, fs + 31 + n + 5 * i, across=x)
                drop = 1 - sstep(0.3, 1.0, np.hypot((x - sx) / 0.0052, (z - (top - ln * 0.62)) / 0.0090))
                c.h += (tear * 0.00032 + drop * 0.00045).astype(np.float32)
                c.mix(np.clip(tear + drop, 0, 1) * 0.30, YELLOW, rough=0.3)

        # ---- chips through the coats: latch edge, lower corners, a few knocks ----
        latch = np.exp(-np.maximum(W - x, 0) / 0.011) * sstep(0.10, 0.35, z) * (1 - sstep(1.45, 1.85, z)) * (0.55 + 0.45 * np.exp(-((z - 1.0) / 0.38) ** 2))
        corner = np.exp(-np.maximum(xe, 0) / 0.050) * np.exp(-z / 0.17) * (1.0 if float(x.mean()) > W / 2 else 0.8)
        foot = np.exp(-z / 0.030) * 0.75
        hinge_edge = np.exp(-np.maximum(x, 0) / 0.007) * 0.35
        where = np.clip(latch + 1.15 * corner + foot + hinge_edge, 0, 1)
        where = where * sstep(0.34, 0.60, c.noise(0.10, fs + 50, 2))
        if nm.startswith('edge_r'):
            where = np.clip(where + 0.35 * np.exp(-((z - 1.0) / 0.5) ** 2), 0, 1) * 0.9
        n = c.noise(0.0120, fs + 51, 2, (1, 1, 0.55)) + 0.24 * (c.noise(0.0034, fs + 52, 2) - 0.5)
        level = 0.86 - 0.34 * where
        gate = sstep(0.04, 0.2, where)
        first = sstep(level, level + 0.008, n) * gate
        c.h += (sstep(level - 0.030, level, n) * (1 - first) * gate * 0.00010).astype(np.float32)
        second = sstep(level + 0.040, level + 0.050, n) * gate
        third = sstep(level + 0.075, level + 0.085, n) * gate
        c.mix(first, CREAM, rough=0.48)
        c.mix(second, GREEN, rough=0.52)
        c.mix(third, BAREWOOD, rough=0.72)
        c.h -= (first * 0.00022 + second * 0.00014 + third * 0.00012).astype(np.float32)
        # knocks higher up: small nicks, lying along the board, down to the cream coat
        rng = np.random.default_rng(fs + 55)
        for n_ in range(6):
            sx, sz = rng.uniform(0.02, W - 0.02), rng.uniform(0.25, 1.05)
            rx, rz = rng.uniform(0.0012, 0.0022), rng.uniform(0.004, 0.011)
            d = np.hypot((x - sx) / rx, (z - sz) / rz) + (c.noise(0.003, fs + 56) - 0.5) * 1.8
            k = 1 - sstep(0.8, 1.05, d)
            c.mix(k * 0.8, CREAM, rough=0.5)
            c.h -= (k * 0.00022).astype(np.float32)
        # the latch arris itself: paint broken away in flakes, a ragged cream margin round the older coats
        arris = np.maximum(W - x, 0) + (c.noise(0.010, fs + 57, 3, (1, 1, 0.5)) - 0.5) * 0.016
        if nm.startswith('edge_r'):      # the edge itself keeps most of its paint; only its worst places go down to wood
            arris = arris + 0.0090 + 0.012 * c.noise(0.045, fs + 59, 2)
        run_ = sstep(0.45, 0.55, c.noise(0.055, fs + 58, 2, (1, 1, 0.7))) * sstep(0.12, 0.3, z) * (1 - sstep(1.35, 1.7, z)) * (x > W - 0.03)
        for width, colour, rough, depth in ((0.0095, CREAM, 0.48, 0.00020), (0.0065, GREEN, 0.52, 0.00012), (0.0031, BAREWOOD, 0.72, 0.00012)):
            k = (1 - sstep(width - 0.0006, width + 0.0006, arris)) * run_
            c.mix(k, colour, rough=rough)
            c.h -= (k * depth).astype(np.float32)

        # ---- hands: a soft warm smear, densest just above the knob, streaked the way fingers slide ----
        warp = (c.noise(0.050, fs + 70, 3) - 0.5) * 0.9
        smear = c.noise(0.014, fs + 71, 3, (0.8, 1, 0.3))
        d = np.hypot((x - kx - 0.012) / 0.066, (z - KZ - 0.030) / 0.125) + warp
        g = np.clip(1.40 - d, 0, 1) ** 1.2 * (0.85 + 0.65 * (smear - 0.5))
        c.mix(np.clip(g, 0, 1) * (0.72 if k_face else 0.56), FINGER, rough=0.25)
        edge_hand = np.exp(-np.maximum(W - x, 0) / 0.032) * np.exp(-((z - 1.14 - (0.0 if k_face else 0.09)) / 0.17) ** 2)
        c.mix(np.clip(edge_hand * (0.8 + 0.8 * (smear - 0.5) + 0.7 * warp), 0, 1) * 0.50, FINGER, rough=0.27)
        # a few single prints a little further off
        rng = np.random.default_rng(fs + 72)
        for n_ in range(6):
            sx, sz = kx + rng.uniform(-0.075, 0.035), KZ + rng.uniform(0.10, 0.34)
            d = np.hypot((x - sx) / 0.0065, (z - sz) / 0.0105) + (c.noise(0.0025, fs + 75, 2, (1, 1, 2.5)) - 0.5) * 1.3
            c.mix((1 - sstep(0.4, 1.1, d)) * rng.uniform(0.12, 0.30), FINGER, rough=0.22)
        # where keys miss: single short strokes, each at its own angle, most below the keyhole
        rng = np.random.default_rng(fs + 73)
        for n_ in range(16 if k_face else 9):
            ang = rng.uniform(0, 2 * math.pi)
            rad = rng.uniform(0.020, 0.048)
            sx, sz = kx + rad * math.cos(ang) * 0.9, KEYZ - 0.004 + rad * math.sin(ang) * 0.8
            a, half = rng.normal(1.2, 0.6), rng.uniform(0.003, 0.012)
            u = (x - sx) * math.cos(a) + (z - sz) * math.sin(a)
            v = -(x - sx) * math.sin(a) + (z - sz) * math.cos(a) - rng.uniform(-18, 18) * u * u
            k = np.clip(1 - (u / half) ** 2, 0, 1) * line(v, 0.0011)
            c.mix(k * rng.uniform(0.25, 0.7), CREAM * 0.6, rough=0.5)
            c.h -= (k * 0.00012).astype(np.float32)
        c.mix(line(np.hypot(x - kx, z - KZ) - 0.0305, 0.0032) * 0.45 * sstep(0.3, 0.7, c.noise(0.012, fs + 74)), FINGER, rough=0.4)

        # ---- the lowest quarter metre ----
        ragged = (c.noise(0.05, fs + 80, 3) - 0.5) * 0.05
        veil = (1 - sstep(0.0, 0.11, z + ragged)) * (0.45 + 0.55 * sstep(0.35, 0.65, c.noise(0.016, fs + 81, 3)))
        c.mix(veil * 0.62, MOP, rough=0.66)
        c.mix(line(z - 0.028 - ragged * 0.35, 0.006) * sstep(0.35, 0.65, c.noise(0.09, fs + 82)) * 0.45, MOP * 0.7, rough=0.7)     # where the mop stops
        # shoe and broom marks: a few, in bunches where a foot meets the door, each its own slant and weight
        rng = np.random.default_rng(fs + 85)
        bunches = [(W - rng.uniform(0.07, 0.16), rng.uniform(0.06, 0.15), 6 if k_face else 4),
                   (rng.uniform(0.10, W * 0.55), rng.uniform(0.04, 0.10), 3), (rng.uniform(0.05, W - 0.05), rng.uniform(0.12, 0.22), 2)]
        scrape = c.noise(0.0028, fs + 87, 2)
        wob = (c.noise(0.012, fs + 86) - 0.5) * 0.006
        for bx, bz, count in bunches:
            for n_ in range(count):
                sx, sz = bx + rng.normal(0, 0.030), abs(bz + rng.normal(0, 0.022))
                ang = rng.uniform(-0.75, 0.75)
                half, wid, bend = rng.uniform(0.007, 0.040), rng.uniform(0.0009, 0.0042), rng.uniform(-12, 12)
                u = (x - sx) * math.cos(ang) + (z - sz) * math.sin(ang)
                v = -(x - sx) * math.sin(ang) + (z - sz) * math.cos(ang) - bend * u * u
                taper = np.clip(1 - np.abs(u) / half, 0, 1) ** 0.6
                k = (1 - sstep(0.3, 1.0, np.abs(v + wob) / np.maximum(wid * taper, 1e-5))) * (taper > 0)
                k = k * (0.45 + 0.55 * sstep(0.30, 0.62, scrape))
                c.mix(k * rng.uniform(0.35, 0.92), SCUFF, rough=0.6)
                c.h -= (k * 0.00020).astype(np.float32)
            halo = 1 - sstep(0.3, 1.2, np.hypot((x - bx) / 0.085, (z - bz) / 0.045) + warp * 0.6)
            c.mix(halo * 0.20, FINGER, rough=0.55)

        # ---- the closet door once had a coat hook on its inner face ----
        if name == 'room_door_28' and not k_face:
            for sz in (1.655, 1.705):
                d = np.hypot(x - W / 2 - 0.004 * (sz - 1.68) / 0.025, z - sz)
                c.mix(1 - sstep(0.0024, 0.0034, d), CRACK, rough=0.75)
                c.mix(line(d - 0.0050, 0.0018) * 0.5, tone * 1.04, rough=0.6)
                c.h -= ((1 - sstep(0.002, 0.005, d)) * 0.0006).astype(np.float32)
            ghost = (1 - sstep(0.85, 1.05, np.hypot((x - W / 2) / 0.022, (z - 1.68) / 0.050) + (c.noise(0.006, fs + 90) - 0.5) * 0.25))
            c.mix(ghost * 0.6, tone * L(1.04, 1.05, 1.09), rough=0.45)

        # ---- dust lies on whatever faces up; the top edge is never wiped ----
        up = sstep(0.20, 0.75, c.N[..., 2])
        c.mix(up * (0.50 + 0.35 * sstep(0.3, 0.7, c.noise(0.05, fs + 95, 2))), DUSTC, rough=0.92)
        c.mix(up * sstep(0.66, 0.78, c.noise(0.004, fs + 96, 2)) * 0.5, CRACK, rough=0.9)
        if nm.startswith('edge_t'):
            c.mix(sstep(0.3, 0.7, c.noise(0.06, fs + 97, 3)) * 0.6, DUSTC * 0.6, rough=0.95)
        if c.of('knuckle', 'hflap', 'hneck'):     # paint bridged over the hinge, cracked where it turns
            for zc in HINGE_Z:
                for dz in (-0.0266, -0.0088, 0.0088, 0.0266):
                    c.mix(line(z - zc - dz, 0.0016) * 0.8, CRACK * 0.7, rough=0.5)
            c.mix(sstep(0.56, 0.68, c.noise(0.006, seed + 98, 3)) * 0.75, L(0.085, 0.060, 0.030), rough=0.5, metal=0.6)
            c.mix(sstep(0.50, 0.70, c.noise(0.012, seed + 99, 2)) * 0.35, FINGER, rough=0.4)
    return paint


# ---------------------------------------------------------------- the items
def part(W, prompt):
    return [dict(id='leaf', nodes=['leaf'], motion=dict(type='hinge', pivot=[round(v, 4) for v in pivot(W)], axis=[0, 0, 1], open_deg=92.0),
                 handle=[round(W / 2 - BACKSET, 4), -0.10, KZ], prompt=prompt, seconds=1.2, collider=True, drives=[], opened_by='hand')]


def anchor(W):
    p = pivot(W)
    return ('origin at the middle of the leaf width, the leaf foot, the knuckle-side face plane (GLB z 0); the leaf runs x %.4f (hinge edge) to '
            '+%.4f (latch edge) and fills GLB z 0 .. +%.3f; knuckles stand toward -Z; hinge axis GLB x %.4f, z %.3f (plan [%.4f, %.3f, 0], '
            'axis [0,0,1], +92 opens)') % (-W / 2, W / 2, T, p[0], -p[1], p[0], p[1])


def size_notes(W):
    return dict(leaf='%.3f x %.3f x %.3f m, set by the task' % (W, H, T),
                frame='stiles %.3f, bottom rail %.3f, lock rail %.3f..%.3f, top rail %.3f m: stile, bottom and lock centre from the task, lock height and top rail chosen' % (STILE, BOTTOM, *LOCK, TOP),
                panels='two flat panels 10 mm behind the frame face, 21.5 mm moulded edge with a 1.7 mm proud bead: depth from the task, profile chosen',
                knob='centre %.3f m high and %.3f m from the latch edge (task), 54 mm across (task), rose 58 mm, stands %.0f mm off the face: rose and reach chosen' % (KZ, BACKSET, (0.008 + 0.0527) * 1000),
                keyhole='at %.3f m, 32 mm round plate: chosen' % KEYZ,
                latch_plate='23 x 152 mm, 0.4 mm proud, latch 1.2 mm proud: chosen',
                hinges='three butt hinges 101 mm with tips, 89 mm knuckle stack, centres %.3f, %.3f, %.3f m, knuckle radius %.1f mm: chosen' % (*HINGE_Z, KR * 1000),
                knuckle_reach='axis at z -0.005 as given, so the knuckles reach z -%.4f (the brief said about -0.006, which a knuckle centred at -0.005 cannot)' % (0.005 + KR),
                colour='ivory and older coats chosen, not measured')


if __name__ == '__main__':
    names = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    for item in names or ITEMS:
        d = ITEMS[item]; W = d['W']
        p = pivot(W)
        extra = dict(hinge_axis_glb=dict(x=round(p[0], 4), z=-p[1], direction=[0, 1, 0]), hinge_axis_plan=[round(p[0], 4), p[1], 0], open_deg=92,
                     tint='paint:wood:interior carries its own ivory colour; no house colour is meant to be multiplied in',
                     swing='toward GLB -Z (the knuckle face); +92 deg about plan up',
                     mirrored_plans='items are never mirrored; the leaf is centred so it stays in its opening when a plan is')
        s = spec(item, make(W), painter(item, W, d['seed'], d['tone']), [((-W / 2, -T, 0.0), (W / 2, 0.0, H))],
                 'modelled from scratch: painted two-panel interior door with mitred moulded panels, brass knobs, keyholes, latch plate and three painted butt hinges',
                 size_notes(W), {}, 'doors.py', anchor(W), parts=part(W, d['prompt']), extra=extra)
        run(item, [s])
