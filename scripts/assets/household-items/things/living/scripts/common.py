"""Shapes shared by the groups: draped paper, page edges, body text, mugs, crockery, pens."""
import math
import numpy as np
from mathutils import Vector
import kit, lib
from lib import V, norm, sstep, fbm, vnoise
from kit import lin, LUMA

F_SERIF, F_SANS, F_COND, F_HAND = 'EBGaramond.ttf', 'LibreFranklin.ttf', 'Oswald.ttf', 'ReenieBeanie.ttf'
FONTS = ['ebgaramond', 'librefranklin', 'oswald', 'reeniebeanie', 'caveat']

def words(font, lines):
    """lines: (text, cx, baseline, size, max width) -> one triangle soup."""
    return np.concatenate([lib.typeset(font, t, x, y, s, w) for t, x, y, s, w in lines])

def body_text(c, x0, x1, y0, y1, pitch=0.0034, cols=1, gap=0.005, color=(40, 38, 36), alpha=0.8, seed=3, u=None, v=None):
    """columns of small print: too small to read at any distance the game allows, so rows of letter-sized marks."""
    u = c.local[..., 0] if u is None else u
    v = c.local[..., 1] if v is None else v
    cw = (x1 - x0 - gap * (cols - 1)) / cols
    col = np.floor((u - x0) / (cw + gap))
    xx = (u - x0) - col * (cw + gap)
    row = np.floor((y1 - v) / pitch)
    fr = ((y1 - v) / pitch) % 1.0
    inside = (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1) & (xx <= cw)
    q = np.stack([u / 0.0011, row * 7.31 + col * 31.7, np.full(u.shape, seed * 1.37)], -1)
    letters = vnoise(q, seed) > 0.42
    w = np.stack([u / 0.008, row * 3.11 + col * 13.3, np.full(u.shape, 5.5)], -1)
    spaces = vnoise(w, seed + 9) > 0.27
    ragged = vnoise(np.stack([row * 0.77, col * 3.3, np.zeros_like(row)], -1), seed + 4)
    short = xx < cw * (1 - 0.55 * (ragged > 0.72))
    m = inside & (fr > 0.2) & (fr < 0.72) & letters & spaces & short
    c.mix(m * alpha, lin(color))

def picture(c, pr, x0, y0, x1, y1, window, u=None, v=None, fade=0.0, gray=0.0):
    u = c.local[..., 0] if u is None else u
    v = c.local[..., 1] if v is None else v
    a, b = (u - x0) / (x1 - x0), (y1 - v) / (y1 - y0)
    m = (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
    if not m.any(): return m
    col = pr.at(np.clip(a, 0, 1), np.clip(b, 0, 1), window, (x1 - x0) / (y1 - y0), fade, gray)
    c.alb[m] = col[m]
    return m

def rect(c, x0, y0, x1, y1, u=None, v=None):
    u = c.local[..., 0] if u is None else u
    v = c.local[..., 1] if v is None else v
    return ((u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)).astype(np.float32)

def paper_wear(c, hx, hy, yellow=0.12):
    """creases, thumb grime at the right edge, browned margins."""
    x, y = c.local[..., 0], c.local[..., 1]
    edge = np.minimum(hx - np.abs(x), hy - np.abs(y))
    c.mix((1 - sstep(0.0, 0.018, edge)) * yellow * (0.5 + fbm(c.local, 0.03, 5)), lin((150, 120, 70)))
    thumb = np.exp(-(((x - hx) / 0.03) ** 2 + ((y + hy * 0.6) / 0.05) ** 2))
    c.mix(thumb * 0.22 * sstep(0.3, 0.7, fbm(c.local, 0.012, 9)), lin((90, 76, 60)), 0.6)
    cr = fbm(c.local, 0.045, 17, 3, (1.0, 2.6, 1.0))
    c.h += (np.abs(cr - 0.5) < 0.05) * 0.00012 * (1 - np.abs(cr - 0.5) / 0.05) + (fbm(c.local, 0.06, 23) - 0.5) * 0.0006
    c.alb *= (1 + (fbm(c.local, 0.07, 31) - 0.5) * 0.14)[..., None]

def page_edges(c, pages=0.00055, dark=0.35):
    z = c.P[..., 2] + (fbm(c.P, 0.02, 41) - 0.5) * 0.0012
    ln = vnoise(np.stack([z / pages, c.P[..., 0] * 9, c.P[..., 1] * 9], -1), 43)
    c.alb *= (1 - dark * (ln > 0.55))[..., None]

def sheet(T, name, w, d, thick, x, y, rot, surf, top=None, side=None, curl=(0, 0, 0, 0), nx=10, ny=13, wave=0.0, seed=1, stiff=5, edge_wave=0.0, jag=None):
    """a flexible stack of paper laid over what is there. curl = lift (m) of corners (-x-y, +x-y, +x+y, -x+y)."""
    a = math.radians(rot)
    R = kit.rotz(rot)
    xs, ys = np.linspace(-w / 2, w / 2, nx), np.linspace(-d / 2, d / 2, ny)
    X, Y = np.meshgrid(xs, ys)
    rng = np.random.default_rng(seed)
    if edge_wave:
        X = X + (rng.uniform(-1, 1, X.shape) * edge_wave) * ((np.abs(X) > w / 2 - 1e-6) | (np.abs(Y) > d / 2 - 1e-6))
    if jag is not None:
        Y = Y.copy(); Y[-1] -= jag
    W = np.stack([X * math.cos(a) - Y * math.sin(a) + x, X * math.sin(a) + Y * math.cos(a) + y, np.zeros_like(X)], -1)
    below = T.tree()
    H = np.array([[T.height(below, p[0], p[1]) for p in r] for r in W])
    base = H.copy()
    for _ in range(stiff):
        P = np.pad(H, 1, mode='edge')
        avg = (P[:-2, 1:-1] + P[2:, 1:-1] + P[1:-1, :-2] + P[1:-1, 2:]) / 4
        H = np.maximum(base, avg)
    lift = np.zeros_like(X)
    for (cx, cy), amt in zip(((-1, -1), (1, -1), (1, 1), (-1, 1)), curl):
        r = np.hypot(X - cx * w / 2, Y - cy * d / 2)
        lift += amt * np.clip(1 - r / 0.09, 0, 1) ** 2
    ph = rng.uniform(0, 6.28, 2)
    hump = wave * np.clip(np.sin(X / w * 5 + ph[0]) * np.sin(Y / d * 4 + ph[1]), 0, 1)
    low = W.copy(); low[..., 2] = H + lift + hump
    up = low.copy(); up[..., 2] += thick
    def add(sname, grid, painter, smooth):
        s = T._solid(sname, surf, 'body', 0)
        T._grid(s, 'side', grid, flip=False, wrap=False, smooth=smooth)
        s.R, s.T = R, V(x, y, 0)
        s.llo, s.lhi = V(-w / 2, -d / 2, 0), V(w / 2, d / 2, thick)
        if painter: s.painters = [painter]
        return T._done(s)
    out = [add(name, up, top, 50.0)]
    loop_u = np.concatenate([up[0, :], up[1:, -1], up[-1, -2::-1], up[-2:0:-1, 0], up[:1, 0]])
    loop_l = np.concatenate([low[0, :], low[1:, -1], low[-1, -2::-1], low[-2:0:-1, 0], low[:1, 0]])
    if thick > 0.0012:
        out.append(add(name + '_edge', np.stack([loop_l, loop_u]), side, 40.0))
    return out

def mug(T, name, r, h, surf, painter, base_r=None, wall=0.0042, segs=22, handle=True, inside=None):
    """lathed cup: outside, rounded lip, inside to the floor of the cup. Handle toward +x."""
    br = base_r or r * 0.92
    prof = [(br - 0.003, 0.0004), (br, 0.0035), ((br + r) / 2 + 0.0006, h * 0.35), (r, h * 0.8), (r, h - 0.0016), (r - 0.0012, h),
            (r - wall + 0.001, h), (r - wall, h - 0.002), (r - wall - 0.0004, h * 0.45), (br - wall - 0.002, 0.009), (br * 0.5, 0.0065), (0.0, 0.0065)]
    s = T.lathe(name, (0, 0, 0), (0, 0, 1), prof, surf, segs=segs, smooth=55.0)
    T.paint(s, painter)
    if handle:
        pts = []
        n = 9
        for i in range(n):
            a = math.radians(-100 + 200 * i / (n - 1))
            pts.append((r - 0.006 + (math.cos(a) + 0.17) * 0.0245, 0.0, h * 0.52 + math.sin(a) * h * 0.30))
        sec = [(0.0062 * math.cos(2 * math.pi * k / 8), 0.0038 * math.sin(2 * math.pi * k / 8)) for k in range(8)]
        hs = T.sweep(name + '_handle', lib.spline(pts, 1), sec, surf, caps=False, up=(0, 1, 0), smooth=60.0)
        T.paint(hs, painter)
    return s

def glaze_painter(body, inner=None, rim=None, coffee=None, height=0.095, r_in=0.037, chips=1):
    def f(c):
        rad = np.hypot(c.local[..., 0], c.local[..., 1])
        z = c.local[..., 2]
        c.alb[:] = np.asarray(body, np.float32) * (1 + (fbm(c.local, 0.02, 3) - 0.5) * 0.12)[..., None]
        inside = ((rad < r_in) & (z > 0.004)).astype(np.float32)
        if inner is not None:
            c.mix(inside, inner)
        if rim is not None:
            c.mix((z > height - 0.0018).astype(np.float32), rim, 0.35)
        c.mix((vnoise(c.local / 0.0009, 7) > 0.93) * 0.5, lin((80, 66, 50)))          # kiln specks
        c.mix((z < 0.0045) * 0.8, lin((150, 130, 105)), 0.75)                          # bare foot
        if coffee is not None:
            wob = (fbm(c.local, 0.012, 11) - 0.5) * 0.004
            floor = inside * (z < coffee[0] + wob)
            c.mix(floor * 0.55, lin((120, 78, 36)), 0.3)
            for lvl, a in zip(coffee, (1.0, 0.8, 0.6)):
                c.mix(inside * np.exp(-((z - lvl - wob) / 0.0017) ** 2) * a, lin((82, 48, 20)), 0.32)
            a = np.arctan2(c.local[..., 1], c.local[..., 0])
            drip = np.exp(-((a - 2.3) / 0.06) ** 2) * sstep(height * 0.35, height * 0.9, z) * (1 - inside)
            c.mix(drip * 0.6, lin((100, 64, 32)), 0.3)
        for k in range(chips):
            ang = 1.1 + k * 2.7
            p = np.array((math.cos(ang) * (r_in + 0.004), math.sin(ang) * (r_in + 0.004), height))
            d = np.linalg.norm(c.local - p, axis=-1) + (fbm(c.local, 0.003, 13) - 0.5) * 0.003
            c.mix((d < 0.0028).astype(np.float32), lin((168, 150, 128)), 0.8)
        c.h += (fbm(c.local, 0.03, 19) - 0.5) * 0.0004
    return f

# ------------------------------------------------------------ books
def scanned(scan):
    """paint from a colour scan by projection, its normal map carried over."""
    def f(c, tint=1.0):
        alb, n, rough, metal = scan.sample(c.local, c.nlocal)
        c.alb[:] = np.clip(alb * tint, 0.0, 0.8)
        c.rough[:] = np.clip(rough, 0.3, 0.95); c.metal[:] = metal
        c.wn = (n @ c.R.T).astype(np.float32)
    return f

def book(T, name, t, d, h, painter, show=('left', 'right'), board=0.0026):
    """a bound book standing: thickness along x, spine toward -y, head up. Boards stand 3 mm proud of the pages."""
    made = []
    def add(s):
        s.llo, s.lhi = V(-t / 2, -d / 2, 0), V(t / 2, d / 2, h)
        made.append(T.paint(s, painter)); return s
    spine_y = -d / 2 + 0.004
    # spine: a rounded back
    n = 4
    ring = [(-t / 2 + t * i / n, spine_y - 0.004 * math.sin(math.pi * i / n) ** 0.6) for i in range(n + 1)]
    s = T._solid(name + '_spine', 'card', 'body', 0)
    T._grid(s, 'side', np.array([[(x, y, 0.0) for x, y in ring], [(x, y, h) for x, y in ring]]), flip=False, wrap=False, smooth=50.0)
    add(T._done(s))
    for side, x0, x1 in (('left', -t / 2, -t / 2 + board), ('right', t / 2 - board, t / 2)):
        skip = '-z -y +y ' + ('+x' if side == 'left' else '-x') + ('' if side in show else (' -x' if side == 'left' else ' +x'))
        add(T.box(name + '_' + side, (x0, spine_y, 0), (x1, d / 2, h), 'card', bevel=0.0007, skip=skip))
    add(T.box(name + '_pages', (-t / 2 + board, spine_y, 0.0004), (t / 2 - board, d / 2 - 0.003, h - 0.0032), 'card', bevel=0.0, skip='-z -x +x -y +y'))
    add(T.box(name + '_cap', (-t / 2 + board, spine_y - 0.001, h - 0.0034), (t / 2 - board, spine_y + 0.002, h), 'card', bevel=0.0, skip='-z -x +x'))
    return made

def vtext(font, text, size, z0, x=0.0, length=None):
    """a title running down a spine, as triangles in (x, z)."""
    tri = lib.typeset(font, text, 0.0, 0.0, size, length)
    a = tri[..., 0].copy(); b = tri[..., 1].copy()
    a -= (a.max() + a.min()) / 2
    return np.stack([x + b - size * 0.33, z0 - a], -1)

def cloth_book(t, h, d, ground, ink_col, title, author, font, style, seed):
    def f(c):
        x, y, z = c.local[..., 0], c.local[..., 1], c.local[..., 2]
        pages = c.name.endswith('_pages')
        if pages:
            c.alb[:] = lin((186, 174, 146)) * (1 - 0.22 * (vnoise(c.local / np.array((0.0006, 0.02, 0.02)), seed) > 0.6))[..., None]
            c.alb *= (1 - 0.25 * sstep(0.3, 0.8, fbm(c.local, 0.02, seed)))[..., None]
            c.rough[:] = 0.88
        else:
            c.alb[:] = lin(ground) * np.clip(c.alb / np.maximum(c.alb.mean((0, 1)), 1e-3), 0.7, 1.3) ** 0.5
            c.rough[:] = (0.78 if style != 'gloss' else 0.42) + (fbm(c.local, 0.02, seed) - 0.5) * 0.16
            if c.name.endswith('_spine'):
                if style == 'label':
                    c.fill((np.abs(z - h * 0.72) < h * 0.13).astype(np.float32), lin((188, 176, 146)), 0.7)
                if style == 'band':
                    for zz in (0.10, 0.13, 0.86, 0.89):
                        c.fill((np.abs(z - h * zz) < 0.0012).astype(np.float32), lin(ink_col), 0.4)
                col = lin((44, 36, 28)) if style == 'label' else lin(ink_col)
                size = min(t * 0.50, 0.0135)
                if t > 0.017:
                    cz = h * 0.72 if style == 'label' else h * 0.60
                    c.ink(vtext(font, title, size, cz, 0.0, h * (0.24 if style == 'label' else 0.52)), col, 0.92, u=x, v=z)
                    c.ink(vtext(F_SANS, author, size * 0.5, h * 0.24, 0.0, h * 0.24), lin(ink_col), 0.8, u=x, v=z)
                crease = fbm(c.local, 0.012, seed + 3, 3, (1, 1, 6))
                c.mix((np.abs(crease - 0.5) < 0.012) * (0.55 if style == 'gloss' else 0.2), lin((170, 160, 140)), 0.8)
            fade = sstep(h * 0.35, h, z) * 0.22 + 0.06
            c.alb += (lin((150, 134, 108)) - c.alb) * (fade * (y < -d / 2 + 0.01))[..., None]
            worn = ((z < 0.006) | (z > h - 0.006) | (np.abs(np.abs(x) - t / 2) < 0.0012)) * sstep(0.4, 0.65, fbm(c.local, 0.006, seed + 8))
            c.mix(worn * 0.7, lin((164, 150, 124)), 0.9)
        c.dust(0.6)
    return f
