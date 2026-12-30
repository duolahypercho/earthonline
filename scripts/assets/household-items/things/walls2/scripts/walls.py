"""The three picture items. blender.sh walls.py [frames] [white] [thin]
Glazed pictures are one smooth flat face (roughness 0.08-0.15 with smears and dust, flat normal): no see-through glass."""
import os, sys, math
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from common import lin, srgb, sm, noise, fbm, lib

ART = f'{C.WORK}/art'
OAK = f'{C.ROOT}/hard/surfaces/oak_veneer_01/oak_veneer_01_diff_4k.jpg'
OAK_SRC = dict(page='https://polyhaven.com/a/oak_veneer_01', author='Jenelle van Heerden', licence='CC0-1.0',
               url='https://dl.polyhaven.org/file/ph-assets/Textures/jpg/4k/oak_veneer_01/oak_veneer_01_diff_4k.jpg', use='wood grain of the mouldings, resampled and recoloured')

def luma(c): return c[..., 0] * 0.2126 + c[..., 1] * 0.7152 + c[..., 2] * 0.0722
def col(*c): return np.array(c, np.float32)
def mix(a, b, m): m = np.clip(m, 0, 1)[..., None] if np.ndim(m) else m; return a + (b - a) * m

# ------------------------------------------------------------------ pictures

_art = {}
def art_at(name, u, v, ppm_w):
    """linear rgb of work/art/name.png at u, v (0..1, v down), box filtered to about ppm_w pixels across first."""
    a = C.load(f'{ART}/{name}.png')
    w = max(64, min(a.shape[1], int(ppm_w)))
    a = lin(lib.resize(a, w, int(round(a.shape[0] * w / a.shape[1]))))
    h, w = a.shape[:2]
    x = np.clip(u * w - 0.5, 0, w - 1.001); y = np.clip(v * h - 0.5, 0, h - 1.001)
    i = x.astype(int); j = y.astype(int); fx = (x - i)[..., None]; fy = (y - j)[..., None]
    return ((a[j, i] * (1 - fx) + a[j, i + 1] * fx) * (1 - fy) + (a[j + 1, i] * (1 - fx) + a[j + 1, i + 1] * fx) * fy).astype(np.float32), a.shape[1] / a.shape[0]

def picture(x, y, p, ppm):
    """paint one framed picture's face at local points (x right, y up; metres, centred on the opening).
    p: dict art, open=(w,h), mat=(side, top, bottom), mat_col, glazed, oval, mono, sat, black, seed.
    Returns linear albedo, roughness, occlusion, height (metres)."""
    W, H = p['open']; side, top, bot = p.get('mat', (0, 0, 0)); seed = p['seed']
    q = np.stack([x, y], -1)
    wx, wy = W - 2 * side, H - top - bot; cy = (bot - top) / 2
    if p.get('oval'):
        r = np.sqrt((x / (wx / 2)) ** 2 + ((y - cy) / (wy / 2)) ** 2); inside = r < 1; lip = (r >= 1) & (r < 1 + 0.004 / (wx / 2))
        edge_d = (1 - np.sqrt((x / (W / 2)) ** 2 + (y / (H / 2)) ** 2)) * W / 2
    else:
        dx = np.abs(x) - wx / 2; dy = np.abs(y - cy) - wy / 2
        inside = (dx < 0) & (dy < 0); lip = (~inside) & (dx < 0.0028) & (dy < 0.0028)
        edge_d = np.minimum(W / 2 - np.abs(x), H / 2 - np.abs(y))
    u = (x + wx / 2) / wx; v = (wy / 2 - (y - cy)) / wy
    # cover-crop the art to the window's shape
    probe = C.load(f'{ART}/{p["art"]}.png'); aa = probe.shape[1] / probe.shape[0]; wa = wx / wy
    sx, sy = (wa / aa, 1.0) if wa < aa else (1.0, aa / wa)
    cx_, cy_ = p.get('focus', (0.5, 0.5))
    au = (cx_ - sx / 2 if 0 <= cx_ - sx / 2 and cx_ + sx / 2 <= 1 else (1 - sx) / 2) + u * sx
    av = (cy_ - sy / 2 if 0 <= cy_ - sy / 2 and cy_ + sy / 2 <= 1 else (1 - sy) / 2) + v * sy
    a, _ = art_at(p['art'], au, av, wx * ppm / sx)
    # the print ages: colour dulls, blacks lift, paper warms
    L = luma(a)[..., None]
    if p.get('mono'): a = L * col(1.09, 0.99, 0.84)
    else: a = L + (a - L) * p.get('sat', 0.75)
    black, white = p.get('black', 0.04), p.get('white', 0.66)
    a = black + a * (white - black)
    a = a * col(*p.get('tint', (1.0, 0.955, 0.855)))
    age = sm(fbm(q, 0.11, seed + 1), 0.45, 0.8)
    a = mix(a, a * col(0.98, 0.91, 0.76), age * p.get('yellow', 0.5))
    fox = sm(noise(q, 0.0035, seed + 2), 0.80, 0.93) * sm(fbm(q, 0.07, seed + 3), 0.52, 0.72)
    a = mix(a, col(0.23, 0.12, 0.05), fox * p.get('fox', 0.3))
    alb = a.astype(np.float32)
    if (side or top or bot) and not inside.all():
        m = np.ones(x.shape + (3,), np.float32) * col(*p['mat_col'])
        m *= (1 + (noise(q, 0.0009, seed + 4) - 0.5) * 0.10 + (fbm(q, 0.06, seed + 5) - 0.5) * 0.14)[..., None]
        m = mix(m, m * col(0.93, 0.82, 0.58), sm(fbm(q, 0.09, seed + 6), 0.42, 0.75) * 0.6)     # yellowed in patches
        m = mix(m, m * col(0.86, 0.76, 0.56), sm(-edge_d, -0.022, -0.002) * 0.7)                # and most along the edge
        m = mix(m, col(0.25, 0.14, 0.06), fox * 0.25)
        m[lip] = col(0.66, 0.62, 0.52)                                                             # the cut bevel of the mount
        alb = np.where(inside[..., None], alb, m)
    occ = 0.62 + 0.38 * sm(edge_d, 0.0, 0.012)
    height = np.zeros(x.shape, np.float32)
    if p['glazed']:
        # faint wiped arcs, a few finger marks, dust
        ang = np.arctan2(y + H * 0.9, x - W * 0.35); rad = np.hypot(x - W * 0.35, y + H * 0.9)
        wipe = noise(np.stack([rad / 0.012, ang / 0.20], -1), 1.0, seed + 7)
        rough = 0.088 + 0.045 * sm(wipe, 0.45, 0.85) * sm(fbm(q, 0.14, seed + 8), 0.35, 0.7) + 0.015 * (fbm(q, 0.02, seed + 9) - 0.5)
        for k in range(3):
            rng = np.random.default_rng(seed * 7 + k)
            px, py = (rng.uniform(-0.45, 0.45) * W, rng.uniform(-0.48, -0.15) * H)
            d = np.hypot((x - px) / 0.009, (y - py) / 0.013)
            rough = rough + 0.05 * (1 - sm(d, 0.6, 1.1)) * (0.6 + 0.4 * np.sin(d * 16))
        speck = sm(noise(q, 0.0014, seed + 10), 0.86, 0.95)
        low = sm(-(y + H / 2), -0.03, 0.0)                                                        # dust settles low
        rough = rough + speck * 0.22 + low * 0.07 * fbm(q, 0.006, seed + 11)
        alb = mix(alb, col(0.36, 0.33, 0.29), speck * 0.10)
        rough = np.clip(rough, 0.08, 0.4)
    else:
        rough = np.ones(x.shape, np.float32) * p.get('rough', 0.78) + 0.12 * (fbm(q, 0.02, seed + 12) - 0.5)
        L = luma(alb)
        if p['kind'] == 'oil':
            weave = np.sin(x * 2 * math.pi / 0.0016) * np.sin(y * 2 * math.pi / 0.0016)
            height = (L - L.mean()) * 0.0035 + 0.00005 * weave + 0.00035 * (noise(np.stack([x / 3.5, y], -1), 0.0028, seed + 13) - 0.5)
        else:                                                                                      # stitches stand off the linen
            linen = np.median(alb.reshape(-1, 3), 0)
            stitched = sm(np.linalg.norm(alb - linen, axis=-1), 0.04, 0.14)
            height = 0.0007 * stitched + 0.0006 * (L - L.mean()) * stitched + 0.00006 * (np.sin(x * 2 * math.pi / 0.0021) + np.sin(y * 2 * math.pi / 0.0021))
    return alb, rough.astype(np.float32), occ.astype(np.float32), height

def normals_from(height, px_m):
    n = np.zeros(height.shape + (3,), np.float32); n[..., 2] = 1
    dy, dx = np.gradient(height)
    n[..., 0] = -dx / px_m; n[..., 1] = dy / px_m
    return n / np.linalg.norm(n, axis=-1, keepdims=True)

# ------------------------------------------------------------------ the five frames

class Geo:
    def __init__(self): self.P, self.N, self.U, self.M = [], [], [], []
    def tri(self, p, n, uv, mat):
        p = np.array(p, float)
        if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 2e-10: return
        self.P.append(p); self.N.append(np.array(n, float)); self.U.append(np.array(uv, float)); self.M.append(mat)
    def quad(self, p, n, uv, mat):
        self.tri([p[0], p[1], p[2]], [n[0], n[1], n[2]], [uv[0], uv[1], uv[2]], mat)
        self.tri([p[0], p[2], p[3]], [n[0], n[2], n[3]], [uv[0], uv[2], uv[3]], mat)
    def out(self):
        return dict(P=np.array(self.P), N=np.array(self.N), U=np.array(self.U), M=np.array(self.M))

def pack(rects, size, pad):
    """rects {key: (w_m, h_m)} -> (px per metre, {key: (x, y, w, h)}); shelves, tallest first; the largest density that fits."""
    order = sorted(rects, key=lambda k: (-rects[k][1], -rects[k][0]))
    def lay(ppm):
        x = y = rowh = 0; out = {}
        for k in order:
            w, h = int(math.ceil(rects[k][0] * ppm)) + 2 * pad, int(math.ceil(rects[k][1] * ppm)) + 2 * pad
            if w > size: return None
            if x + w > size: x = 0; y += rowh; rowh = 0
            if y + h > size: return None
            out[k] = (x + pad, y + pad, w - 2 * pad, h - 2 * pad); x += w; rowh = max(rowh, h)
        return out
    lo, hi = 100.0, 6000.0
    for _ in range(30):
        m = (lo + hi) / 2
        if lay(m): lo = m
        else: hi = m
    return lo, lay(lo)

def profile_normals(prof):
    """prof [(inset, z)] outer to inner. Per point: (normal before, normal after) in (inward, z); smooth where the turn is small."""
    seg = []
    for (s0, z0), (s1, z1) in zip(prof, prof[1:]):
        n = np.array((-(z1 - z0), s1 - s0)); seg.append(n / np.linalg.norm(n))
    ends = []
    for i in range(len(seg)):
        a, b = seg[i], seg[i]
        if i > 0 and seg[i - 1] @ seg[i] > math.cos(math.radians(42)): a = (seg[i - 1] + seg[i]) / np.linalg.norm(seg[i - 1] + seg[i])
        if i < len(seg) - 1 and seg[i + 1] @ seg[i] > math.cos(math.radians(42)): b = (seg[i + 1] + seg[i]) / np.linalg.norm(seg[i + 1] + seg[i])
        ends.append((a, b))
    return ends

def arcs(prof):
    return np.concatenate([[0], np.cumsum([math.hypot(s1 - s0, z1 - z0) for (s0, z0), (s1, z1) in zip(prof, prof[1:])])])

def moulding(w, d, pic_z, style):
    """profiles: width w, depth d; from the wall up the outer side, across the face, down the rabbet under the picture face."""
    low = pic_z - 0.0012
    if style == 'gilt':
        return [(0.0, 0.0005), (0.0, d * 0.55), (w * 0.03, d * 0.70), (w * 0.10, d * 0.68), (w * 0.16, d * 0.93), (w * 0.27, d), (w * 0.38, d * 0.93),
                (w * 0.46, d * 0.66), (w * 0.62, d * 0.56), (w * 0.74, d * 0.66), (w * 0.80, d * 0.80), (w * 0.88, d * 0.74), (w * 0.93, d * 0.55), (w, low)]
    if style == 'flat':
        return [(0.0, 0.0005), (0.0, d - 0.0016), (0.0005, d - 0.0005), (0.0016, d), (w - 0.0030, d), (w - 0.0012, d - 0.0007), (w - 0.0002, d - 0.0026), (w, low)]
    if style == 'round':
        return [(0.0, 0.0005), (0.0, d * 0.62), (w * 0.06, d * 0.84), (w * 0.17, d * 0.97), (w * 0.32, d), (w * 0.52, d * 0.93), (w * 0.68, d * 0.76), (w * 0.76, d * 0.62),
                (w * 0.84, d * 0.70), (w * 0.93, d * 0.66), (w, low)]
    return [(0.0, 0.0005), (0.0, d * 0.82), (w * 0.08, d * 0.97), (w * 0.20, d), (w * 0.55, d * 0.80), (w * 0.66, d * 0.62), (w * 0.82, d * 0.68), (w * 0.92, d * 0.58), (w, low)]

FRAMES = [
    dict(name='painting', c=(-0.350, 0.185), tilt=0.25, size=(0.468, 0.316), mw=0.052, d=0.0275, style='gilt', paint='gilt',
         pic=dict(art='painting', glazed=False, kind='oil', rough=0.74, sat=0.88, black=0.03, white=0.80, tint=(1.0, 0.96, 0.86), yellow=0.3, fox=0.0, seed=3)),
    dict(name='family', c=(0.040, 0.178), tilt=-0.45, size=(0.246, 0.308), mw=0.034, d=0.024, style='round', paint='mahogany', oval=True,
         pic=dict(art='beach', glazed=True, oval=True, mat=(0.026, 0.034, 0.034), mat_col=(0.42, 0.35, 0.24), mono=True, black=0.042, white=0.62, fox=0.45, yellow=0.7, focus=(0.56, 0.6), seed=17)),
    dict(name='street', c=(0.424, 0.092), tilt=-0.30, size=(0.316, 0.426), mw=0.014, d=0.018, style='flat', paint='black',
         pic=dict(art='street', glazed=True, mat=(0.050, 0.055, 0.070), mat_col=(0.52, 0.43, 0.26), mono=True, black=0.042, white=0.62, fox=0.35, seed=29)),
    dict(name='crayon', c=(-0.038, -0.182), tilt=1.7, size=(0.346, 0.270), mw=0.022, d=0.017, style='flat', paint='pine',
         pic=dict(art='crayon', glazed=True, sat=1.0, black=0.04, white=0.70, tint=(1.0, 0.96, 0.87), yellow=0.45, fox=0.12, seed=41)),
    dict(name='stitch', c=(-0.428, -0.178), tilt=-0.55, size=(0.232, 0.250), mw=0.026, d=0.021, style='plain', paint='cherry', nail=True,
         pic=dict(art='stitch', glazed=False, kind='stitch', rough=0.9, sat=0.95, black=0.035, white=0.66, tint=(1.0, 0.95, 0.84), yellow=0.55, fox=0.2, seed=53)),
]
PIC_Z = 0.0070

def wood(paint, u, t, z_rel, seed, oak):
    """u metres along the rail, t metres across the profile from its outer foot, z_rel 0..1 height of that line.
    -> albedo, rough, metal, occ, height"""
    q = np.stack([u, t], -1)
    oh, ow = oak.shape
    g = oak[((u / 0.9 + seed * 0.29) % 1 * (oh - 1)).astype(int), ((t / 0.30 + seed * 0.137) % 1 * (ow - 1)).astype(int)]     # the veneer's grain runs down its picture
    fine = noise(np.stack([u / 14, t], -1), 0.0007, seed)
    height = (g - 1) * 0.00012 + (fine - 0.5) * 0.00006
    occ = 0.74 + 0.26 * sm(z_rel, 0.25, 0.85)
    wear = sm(z_rel, 0.9, 1.0) * sm(fbm(q, 0.011, seed + 3), 0.66, 0.84) * 0.7
    nick = sm(noise(np.stack([u / 2.2, t], -1), 0.003, seed + 4), 0.84, 0.94)
    dust = sm(fbm(q, 0.03, seed + 5), 0.35, 0.8)
    metal = np.zeros(u.shape, np.float32)
    if paint == 'gilt':
        alb = col(0.33, 0.215, 0.075) * (1 + (fbm(q, 0.02, seed) - 0.5) * 0.22)[..., None]
        tarn = sm(fbm(q, 0.022, seed + 6), 0.46, 0.8)
        grime = tarn * 0.5 + (1 - sm(z_rel, 0.45, 0.72)) * 0.6
        alb = mix(alb, col(0.085, 0.058, 0.028), grime * 0.75)
        metal[:] = 0.92 - grime * 0.45
        alb = mix(alb, col(0.16, 0.052, 0.030), wear + nick * 0.6); metal *= 1 - np.clip(wear + nick * 0.6, 0, 1) * 0.95
        rough = 0.44 + 0.2 * grime + 0.08 * (fbm(q, 0.008, seed + 7) - 0.5)
        bead = np.abs(z_rel - 1.0) < 0.05
        height = height * 0.4 + 0.00045 * np.abs(np.sin(u * math.pi / 0.0085)) * bead
    else:
        base = dict(mahogany=col(0.052, 0.018, 0.012), black=col(0.014, 0.012, 0.011), pine=col(0.34, 0.20, 0.085), cherry=col(0.135, 0.055, 0.028), walnut=col(0.07, 0.038, 0.020))[paint]
        k = dict(mahogany=0.8, black=0.2, pine=0.55, cherry=0.75, walnut=0.9)[paint]
        alb = base * np.clip(1 + (g - 1) * 1.5 * k, 0.45, 1.7)[..., None] * (1 + (fbm(q, 0.07, seed + 1) - 0.5) * 0.16)[..., None]
        bare = dict(mahogany=col(0.21, 0.11, 0.055), black=col(0.115, 0.066, 0.034), pine=col(0.46, 0.31, 0.15), cherry=col(0.30, 0.16, 0.08), walnut=col(0.2, 0.12, 0.06))[paint]
        alb = mix(alb, bare, (wear * 0.75 + nick * 0.5) * (0.45 if paint == 'black' else 1.0))
        rough = dict(mahogany=0.30, black=0.34, pine=0.52, cherry=0.38, walnut=0.45)[paint] + 0.14 * (fbm(q, 0.012, seed + 7) - 0.5) + wear * 0.2 + (1 - g) * 0.06
        if paint == 'pine':
            knot = np.hypot((u - 0.11) / 2.4, t - 0.014) / 0.0035
            alb = mix(alb, col(0.10, 0.045, 0.018), 1 - sm(knot, 0.6, 1.4))
    alb = mix(alb, col(0.27, 0.24, 0.19), dust * sm(z_rel, 0.3, 0.7) * 0.11)
    rough = rough + dust * 0.08
    # the mitre line: a hair of glue and dirt
    return alb.astype(np.float32), rough.astype(np.float32), metal, occ.astype(np.float32), height.astype(np.float32)

def frames():
    size, pad = 2048, 5
    oak = C.load(OAK); oak = lin(lib.resize(oak, 1024, 1024)); oak = luma(oak); oak = (oak / oak.mean()).astype(np.float32)
    wrects, prects, info = {}, {}, {}
    for f in FRAMES:
        W, H = f['size']; mw = f['mw']
        prof = moulding(mw, f['d'], PIC_Z, f['style']); A = arcs(prof)
        info[f['name']] = (prof, A)
        if f.get('oval'):
            a, b = (W - mw) / 2, (H - mw) / 2
            per = math.pi * (3 * (a + b) - math.sqrt((3 * a + b) * (a + 3 * b)))
            for h in (0, 1): wrects[(f['name'], h)] = (per / 2 * 1.06, A[-1])
        else:
            for k, L in enumerate((W, H, W, H)): wrects[(f['name'], k)] = (L, A[-1])
        ow, oh = W - 2 * mw + 0.002, H - 2 * mw + 0.002
        f['pic']['open'] = (ow, oh)
        prects[f['name']] = (ow, oh)
    wrects[('steel', 0)] = (0.02, 0.02)
    wppm, wpos = pack(wrects, size, pad)
    pppm, ppos = pack(prects, size, pad + 3)
    print('density: wood', round(wppm), 'px/m, pictures', round(pppm), 'px/m')
    def uvw(x, y): return (x / size, y / size)

    wa = np.zeros((size, size, 3), np.float32) + 0.05; wr = np.ones((size, size), np.float32) * 0.5; wm = np.zeros((size, size), np.float32)
    wo = np.ones((size, size), np.float32); wn = np.zeros((size, size, 3), np.float32); wn[..., 2] = 1
    pa = np.zeros((size, size, 3), np.float32) + 0.2; pr = np.ones((size, size), np.float32) * 0.1; po = np.ones((size, size), np.float32)
    pn = np.zeros((size, size, 3), np.float32); pn[..., 2] = 1

    geo = Geo()
    WOOD, PRINT = 'frames_wall_mixed_wood:wood:interior', 'frames_wall_mixed_print:interior'
    for fi, f in enumerate(FRAMES):
        W, H = f['size']; mw = f['mw']; prof, A = info[f['name']]; total = A[-1]; ends = profile_normals(prof)
        zs = np.array([p[1] for p in prof]); cx, cy = f['c']; th = math.radians(f['tilt'])
        R = np.array(((math.cos(th), -math.sin(th), 0), (math.sin(th), math.cos(th), 0), (0, 0, 1)))
        T = np.array((cx, cy, 0.0))
        P = lambda p, R=R, T=T: R @ np.array(p, float) + T
        def strip(key, length, rails_u0):
            x0, y0, w, h = wpos[key]
            jj, ii = np.mgrid[y0 - pad:y0 + h + pad, x0 - pad:x0 + w + pad]
            sel = (jj >= 0) & (ii >= 0) & (jj < size) & (ii < size)
            u = np.clip((ii - x0 + 0.5) / wppm, 0, length)
            t = np.clip(total - (jj - y0 + 0.5) / wppm, 0, total)              # row 0 of the strip is the inner edge
            z_rel = np.interp(t, A, zs) / f['d']
            alb, rough, metal, occ, height = wood(f['paint'], u + rails_u0, t, z_rel, f['pic']['seed'] + (key[1] if isinstance(key[1], int) else 0), oak)
            if not f.get('oval'):
                mitre = np.minimum(np.abs(u - np.interp(t, A, [p[0] for p in prof])), np.abs(length - u - np.interp(t, A, [p[0] for p in prof])))
                line = (1 - sm(mitre, 0.0002, 0.0009)) * (0.55 + 0.45 * fbm(np.stack([u, t], -1), 0.004, 5))
                alb = mix(alb, col(0.012, 0.008, 0.005), line * 0.7); height = height - line * 0.00025
            nn = normals_from(height, 1.0 / wppm)
            wa[jj[sel], ii[sel]] = alb[sel]; wr[jj[sel], ii[sel]] = rough[sel]; wm[jj[sel], ii[sel]] = metal[sel]
            wo[jj[sel], ii[sel]] = occ[sel]; wn[jj[sel], ii[sel]] = nn[sel]
            return x0, y0
        if f.get('oval'):
            n = 48
            a0, b0 = W / 2, H / 2
            def ring(k, s):
                t = 2 * math.pi * k / n - math.pi / 2
                return np.array(((a0 - s) * math.cos(t), (b0 - s) * math.sin(t)))
            def inward(k, s):
                t = 2 * math.pi * k / n - math.pi / 2
                v = -np.array((math.cos(t) / (a0 - s), math.sin(t) / (b0 - s))); return v / np.linalg.norm(v)
            mid = [ring(k, mw / 2) for k in range(n + 1)]
            arc = np.concatenate([[0], np.cumsum([np.linalg.norm(mid[k + 1] - mid[k]) for k in range(n)])])
            for half in (0, 1):
                key = (f['name'], half); base = arc[half * n // 2]; length = arc[(half + 1) * n // 2] - base
                x0, y0 = strip(key, wrects[key][0], base)
                for k in range(half * n // 2, (half + 1) * n // 2):
                    for i in range(len(prof) - 1):
                        (s0, z0), (s1, z1) = prof[i], prof[i + 1]
                        pts = [(*ring(k, s0), z0), (*ring(k + 1, s0), z0), (*ring(k + 1, s1), z1), (*ring(k, s1), z1)]
                        ks = [k, k + 1, k + 1, k]; ss = [s0, s0, s1, s1]; nsel = [ends[i][0], ends[i][0], ends[i][1], ends[i][1]]
                        nrm = [R @ np.array((*(inward(kk, s) * nn[0]), nn[1])) for kk, s, nn in zip(ks, ss, nsel)]
                        uvs = [uvw(x0 + (arc[kk] - base) * wppm, y0 + (total - A[ii]) * wppm) for kk, ii in zip(ks, (i, i, i + 1, i + 1))]
                        geo.quad([P(p) for p in pts], nrm, uvs, WOOD)
            outline = [ring(k, mw - 0.001) for k in range(n)]
        else:
            corners = [np.array((-W / 2, -H / 2)), np.array((W / 2, -H / 2)), np.array((W / 2, H / 2)), np.array((-W / 2, H / 2))]
            for k in range(4):
                Ac, Bc = corners[k], corners[(k + 1) % 4]; along = (Bc - Ac) / np.linalg.norm(Bc - Ac); inw = np.array((-along[1], along[0]))
                length = np.linalg.norm(Bc - Ac); key = (f['name'], k)
                x0, y0 = strip(key, length, k * 0.21)
                for i in range(len(prof) - 1):
                    (s0, z0), (s1, z1) = prof[i], prof[i + 1]
                    qa = lambda s, z: (*(Ac + inw * s + along * s), z)
                    qb = lambda s, z: (*(Bc + inw * s - along * s), z)
                    pts = [qa(s0, z0), qb(s0, z0), qb(s1, z1), qa(s1, z1)]
                    nrm = [R @ np.array((*(inw * nn[0]), nn[1])) for nn in (ends[i][0], ends[i][0], ends[i][1], ends[i][1])]
                    uvs = [uvw(x0 + u * wppm, y0 + (total - A[ii]) * wppm) for u, ii in ((s0, i), (length - s0, i), (length - s1, i + 1), (s1, i + 1))]
                    geo.quad([P(p) for p in pts], nrm, uvs, WOOD)
            ow, oh = f['pic']['open']
            outline = [np.array(p) for p in ((-ow / 2, -oh / 2), (ow / 2, -oh / 2), (ow / 2, oh / 2), (-ow / 2, oh / 2))]
        # the picture face
        x0, y0, w, h = ppos[f['name']]; ow, oh = f['pic']['open']
        p6 = pad + 3
        jj, ii = np.mgrid[y0 - p6:y0 + h + p6, x0 - p6:x0 + w + p6]
        sel = (jj >= 0) & (ii >= 0) & (jj < size) & (ii < size)
        x = (ii - x0 + 0.5) / pppm - ow / 2; y = oh / 2 - (jj - y0 + 0.5) / pppm
        alb, rough, occ, height = picture(x, y, f['pic'], pppm)
        pa[jj[sel], ii[sel]] = alb[sel]; pr[jj[sel], ii[sel]] = rough[sel]; po[jj[sel], ii[sel]] = occ[sel]
        pn[jj[sel], ii[sel]] = normals_from(height, 1.0 / pppm)[sel]
        uvp = lambda p: ((x0 + (p[0] + ow / 2) * pppm) / size, (y0 + (oh / 2 - p[1]) * pppm) / size)
        nz = (0, 0, 1)
        for k in range(1, len(outline) - 1):
            tri = (outline[0], outline[k], outline[k + 1])
            geo.tri([P((*p, PIC_Z)) for p in tri], [nz] * 3, [uvp(p) for p in tri], PRINT)

    # a nail in the wall above the stitch work and the wire from it, both showing
    x0, y0, w, h = wpos[('steel', 0)]
    wa[y0 - pad:y0 + h + pad, x0 - pad:x0 + w + pad] = col(0.22, 0.20, 0.18); wr[y0 - pad:y0 + h + pad, x0 - pad:x0 + w + pad] = 0.45
    wm[y0 - pad:y0 + h + pad, x0 - pad:x0 + w + pad] = 1.0
    steel = lambda a, b: uvw(x0 + (0.05 + 0.9 * a) * w, y0 + (0.05 + 0.9 * b) * h)
    def tube(a, b, r, sides, cell):
        a, b = np.array(a, float), np.array(b, float); d = (b - a) / np.linalg.norm(b - a)
        e1 = np.cross(d, (0, 0, 1.0)); e1 /= np.linalg.norm(e1); e2 = np.cross(d, e1)
        ring = [e1 * math.cos(2 * math.pi * k / sides) + e2 * math.sin(2 * math.pi * k / sides) for k in range(sides)]
        for k in range(sides):
            n0, n1 = ring[k], ring[(k + 1) % sides]
            geo.quad([a + n0 * r, a + n1 * r, b + n1 * r, b + n0 * r], [n0, n1, n1, n0],
                     [steel((cell + k / sides) / 4, 0), steel((cell + (k + 1) / sides) / 4, 0), steel((cell + (k + 1) / sides) / 4, 0.5), steel((cell + k / sides) / 4, 0.5)], WOOD)
    f = next(f for f in FRAMES if f.get('nail'))
    cx, cy = f['c']; W, H = f['size']; th = math.radians(f['tilt'])
    def on(x, y, z): return np.array((cx + math.cos(th) * x - math.sin(th) * y, cy + math.sin(th) * x + math.cos(th) * y, z))
    nail = np.array((cx + 0.004, cy + H / 2 + 0.052, 0.0062))
    for k, sx in enumerate((-1, 1)):
        tube(on(sx * W * 0.30, H / 2 - 0.010, 0.0045), nail + (sx * 0.0016, -0.0004, 0), 0.00075, 4, k)
    n = 10
    ring = lambda r, z: [nail + (r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z - nail[2]) for k in range(n)]
    foot, rim, cap = ring(0.0019, 0.0003), ring(0.0042, 0.0075), ring(0.0026, 0.0092)
    def band(r0, r1, v0, v1):
        for k in range(n):
            j = (k + 1) % n
            pts = [r0[k], r0[j], r1[j], r1[k]]
            fn = np.cross(pts[1] - pts[0], pts[2] - pts[0]); fn /= np.linalg.norm(fn)
            geo.quad(pts, [fn] * 4, [steel(k / n, v0), steel((k + 1) / n, v0), steel((k + 1) / n, v1), steel(k / n, v1)], WOOD)
    band(foot, rim, 0.52, 0.64); band(rim, cap, 0.66, 0.78)
    for k in range(1, n - 1):
        geo.tri([cap[0], cap[k], cap[k + 1]], [(0, 0, 1)] * 3, [steel(0.5 + 0.45 * math.cos(2 * math.pi * i / n), 0.9 + 0.09 * math.sin(2 * math.pi * i / n)) for i in (0, k, k + 1)], WOOD)

    g = geo.out()
    lo, hi = C.bounds(g['P'])
    shift = np.array((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, 0.0)); g['P'] = g['P'] + shift
    images = {}
    images.update(C.maps('frames_wall_mixed_wood', wa, wr, wo, wm, wn))
    images.update(C.maps('frames_wall_mixed_print', pa, pr, po, np.zeros_like(pr), pn))
    mats = {WOOD: C.spec(WOOD, 'frames_wall_mixed_wood', 1.0), PRINT: C.spec(PRINT, 'frames_wall_mixed_print', 0.0)}
    srcs = [dict(C.art_source(k), use=u) for k, u in (('painting', 'oil panel, unglazed'), ('beach', 'the family holiday snapshot in the oval'), ('street', 'the tram street photograph'))]
    srcs.append(C.source(OAK, **OAK_SRC))
    C.finish('frames_wall_mixed', {'frames_wall_mixed.glb': ([('body', np.zeros(3), g)], mats, images)}, title='five unlike pictures on one wall',
             changes=['five frames modelled by script: rubbed gilt, oval mahogany, black lacquer, pine, cherry; a nail and wire above the cherry one',
                      'a harbour oil panel (unglazed), a beach holiday snapshot with tiny figures, a tram street photograph before 1928 in a wide yellowed mount, a child\'s crayon drawing and a counted cross stitch (both drawn by script)',
                      'glazed faces are smooth (roughness 0.08-0.15 with wiped arcs, finger marks and dust), no glass surface; tilts +0.25, -0.45, -0.30, +1.7, -0.55 degrees',
                      'shop and hotel signs on the street photograph blurred past reading; the painter\'s signature cropped off'],
             sources=srcs, boxes=[], scripts=['walls.py', 'common.py', 'art.py', 'glbw.py', 'uvlib.py', 'lib.py'])

# ------------------------------------------------------------------ the two single frames: the old mouldings, new faces

def face_maps(name, res, P_xy, open_wh, p):
    """res (w, h): paint the whole texture as the face; P_xy = (x0, x1, y0, y1) of the quad."""
    W, H = res; x0, x1, y0, y1 = P_xy
    jj, ii = np.mgrid[0:H, 0:W]
    x = (ii + 0.5) / W * (x1 - x0) - (x1 - x0) / 2
    y = (y1 - y0) / 2 - (jj + 0.5) / H * (y1 - y0)
    p = dict(p, open=(x1 - x0, y1 - y0))
    alb, rough, occ, height = picture(x, y, p, W / (x1 - x0))
    return C.maps(name, alb, rough, occ, np.zeros_like(rough), normals_from(height, (x1 - x0) / W))

def single(item, old_art, new_art, res, quad, p, sources, changes, extra):
    g, mats, images = C.read_glb(f'{C.INSTALLED}/{C.OLD[item][0]}')
    keep = g['M'] != old_art
    frame = {k: v[keep] for k, v in g.items()}
    x0, x1, y0, y1, z = quad
    pts = [(x0, y1, z), (x0, y0, z), (x1, y0, z), (x1, y1, z)]
    uvs = [(0.001, 0.001), (0.001, 0.999), (0.999, 0.999), (0.999, 0.001)]
    face = Geo(); face.quad(pts, [(0, 0, 1)] * 4, uvs, new_art)
    face = face.out()
    g = {k: np.concatenate([frame[k], face[k]]) for k in frame}
    used = {m: s for m, s in mats.items() if m != old_art}
    keys = {s[k] for s in used.values() for k in ('albedo', 'orm', 'normal')}
    images = {k: v for k, v in images.items() if k in keys}
    images.update(face_maps(f'{item}_print', res, (x0, x1, y0, y1), None, p))
    used[new_art] = C.spec(new_art, f'{item}_print', 0.0)
    if item == 'picture_frame_thin_print':                    # a scrawled mark on the scan's liner, and its stark white
        key = next(s['albedo'] for m, s in used.items() if m != new_art)
        os.makedirs(f'{C.WORK}/maps', exist_ok=True)
        open(f'{C.WORK}/maps/thin_liner_old.jpg', 'wb').write(images[key])
        a = C.load(f'{C.WORK}/maps/thin_liner_old.jpg').copy(); n = a.shape[0]
        x0, x1, y0, y1 = (int(v * n) for v in (0.592, 0.632, 0.265, 0.325))
        a[y0:y1, x0:x1] = a[y0 + int(0.075 * n):y1 + int(0.075 * n), x0:x1]
        white = sm(luma(a), 0.62, 0.80)[..., None]
        a = a * (1 - white * (1 - col(0.90, 0.855, 0.75)))
        images[key] = C.jpg(a, f'{key}_liner', 95)
    old = __import__('json').load(open(f'{C.ASSETS}/{item}/{item}.provenance.json'))
    frame_src = [s for s in old['sourceFiles'] if not any(t in (s.get('file', '') + s.get('page', '')) for t in ('rustig', 'redoute', 'Redoute'))]
    for s in frame_src: s.setdefault('use', 'the frame, unchanged from the installed file')
    C.finish(item, {f'{item}.glb': ([('body', np.zeros(3), g)], used, images)}, title=extra['title'], changes=changes,
             sources=sources + frame_src, boxes=[] if item.endswith('print') else __import__('json').load(open(f'{C.ASSETS}/{item}/collision.json'))['boxes'],
             scripts=['walls.py', 'common.py', 'art.py', 'glbw.py', 'uvlib.py', 'lib.py'], extra=dict(front_is='image'), old_prov=old)

def white():
    single('picture_frame_white_wide', 'picture_frame_white_wide_art_print:interior', 'picture_frame_white_wide_art_print:interior', (2048, 1202), (-0.3008, 0.3032, -0.1797, 0.1743, 0.0074),
           dict(art='chart', glazed=True, mat=(0.034, 0.032, 0.040), mat_col=(0.60, 0.54, 0.41), sat=0.72, black=0.04, white=0.70, tint=(1.0, 0.93, 0.78), yellow=0.85, fox=0.4, seed=61),
           [dict(C.art_source('chart'), use='the chart, cropped clear of title and tables')],
           ['the panorama print replaced by an 1857 coast survey chart under a narrow ivory mount; the moulding and its pictures are the installed ones, unchanged',
            'the face is smooth (roughness 0.08-0.15 with wiped arcs and dust) so the room window gives a sheen; no glass surface'], dict(title='coast chart in a white frame'))

def thin():
    single('picture_frame_thin_print', 'picture_frame_thin_print_art:interior', 'picture_frame_thin_print_print:interior', (1400, 1916), (-0.1767, 0.1767, -0.2418, 0.2418, 0.0082),
           dict(art='botanical', glazed=True, mat=(0.052, 0.058, 0.074), mat_col=(0.64, 0.58, 0.45), sat=0.62, black=0.045, white=0.64, tint=(1.0, 0.93, 0.77), yellow=0.9, fox=0.55, seed=73),
           [dict(C.art_source('botanical'), use='the botanical plate')],
           ['the rose plate replaced by an 18th century pawpaw plate under a wide yellowed mount, as one flat smooth face (2 triangles); the moulding is the installed one; its white liner is aged to ivory and a scrawled mark on it painted out',
            'the face is smooth (roughness 0.08-0.15 with wiped arcs and dust) so the room window gives a sheen; no glass surface'], dict(title='faded botanical plate in a thin wood frame'))

want = C.args() or ['frames', 'white', 'thin']
for w in want: dict(frames=frames, white=white, thin=thin)[w]()
