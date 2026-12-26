"""One 4096 set of long 57 mm strips of one oak under one varnish: albedo, normal (OpenGL +Y), ORM.
Each row: 3 px dark gap, 67 px wood, 3 px dark gap. Grain is the scans'; hue, chroma and tone are set in Oklab.
-> work/floor_*.jpg, rows.json"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from spec import *
from scans import cut_boards
from measure import oklab, oklab_inv, box, inside

rng = np.random.default_rng(1937)
assert len(ROWS) == NROWS

def noise1(n, m, cell_n, cell_m):
    """smooth value noise 0..1, n rows by m columns, cells in texels."""
    g = rng.random((int(n / cell_n) + 3, int(m / cell_m) + 3))
    y = np.arange(n) / cell_n + rng.random(); x = np.arange(m) / cell_m + rng.random()
    y = np.minimum(y, g.shape[0] - 1.001); x = np.minimum(x, g.shape[1] - 1.001)
    y0 = y.astype(int); x0 = x.astype(int); fy = (y - y0)[:, None]; fx = (x - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    a = g[y0][:, x0]; b = g[y0][:, x0 + 1]; c = g[y0 + 1][:, x0]; d = g[y0 + 1][:, x0 + 1]
    return ((a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy).astype(np.float32)

def grain(seg):
    """a board as its grain only: lightness about 1 with the board's own tone and slow streaks taken out and the
    range set to the photo's; what is left of its own hue and chroma as small offsets."""
    q = oklab(seg['a'])
    L = q[..., 0]
    low = box(box(L, 110, 1), 110, 1)                                # about 25 cm along the board
    low = 0.6 * low + 0.4 * low.mean(axis=1, keepdims=True)
    across = low.mean(axis=0, keepdims=True)
    low = low * (box(box(L.mean(axis=0, keepdims=True), 45, 1), 45, 1) / np.maximum(across, 1e-4))
    d = L / np.maximum(low, 1e-4); d /= d.mean()
    now = inside(oklab_inv(np.stack([d * 0.5, d * 0, d * 0], -1).astype(np.float32)))[0]
    d = 1 + (d - 1) * min(3.0, INSIDE_SD / max(now, 1e-4))
    d = np.where(d < 1, 1 - 0.24 * np.tanh((1 - d) / 0.24), 1 + 0.21 * np.tanh((d - 1) / 0.21))   # no black streaks
    d = (d / d.mean()).astype(np.float32)
    hue = np.degrees(np.arctan2(q[..., 2], q[..., 1])); cl = np.hypot(q[..., 1], q[..., 2]) / np.maximum(L, 1e-4)
    dh = np.clip((hue - np.median(hue)) * 0.3, -3, 3)
    dc = np.clip((cl / np.median(cl) - 1) * 0.3, -0.07, 0.07)
    # normals: pores and grain only; the scans' dents (the slower part) are taken out
    n = seg['n'] * 2 - 1
    xy = n[..., :2] - box(box(n[..., :2], 3, 0), 3, 1)
    return dict(d=d, dh=dh.astype(np.float32), dc=dc.astype(np.float32), xy=(xy * 0.25).astype(np.float32),
                r=seg['r'][..., 1] - seg['r'][..., 1].mean(), ao=seg['r'][..., 0], src=seg['src'])

everything = cut_boards()
boards = [grain(everything[i]) for i in KEEP]
print('scanned boards used', len(boards), 'of', len(everything), 'metres %.1f' % (sum(b['d'].shape[1] for b in boards) / DENSITY),
      {n: sum(b['src'] == n for b in boards) for n in SCANS})

KEYS = ('d', 'dh', 'dc', 'xy', 'r', 'ao')

def turned(seg):
    """end for end: a half turn, so the normal's x and y change sign."""
    out = {k: seg[k][::-1, ::-1] for k in KEYS}
    out['xy'] = -out['xy']
    return out

pool = []
def next_board():
    global pool
    if not pool: pool = list(rng.permutation(len(boards)))
    return boards[pool.pop()]

A = np.zeros((RES, RES, 3), np.float32); N = np.zeros((RES, RES, 3), np.float32); O = np.zeros((RES, RES, 3), np.float32)
gap_alb = np.array([0.011, 0.0065, 0.0035], np.float32)
A[:] = gap_alb; N[:] = (0.5, 0.5, 1.0); O[:] = (0.7, 0.75, 0.0)
FADE = int(0.08 * DENSITY)
dark = set()
for kind, count in DARK_ROWS.items():
    dark |= set(rng.choice([r for r, k in enumerate(ROWS) if k == kind], count, replace=False).tolist())
rows = []; widths = []
for r, kind in enumerate(ROWS):
    first = next_board(); have = {k: first[k] for k in KEYS}
    while have['d'].shape[1] < LEN_PX:
        seg = next_board()
        seg = turned(seg) if rng.random() < 0.5 else seg
        t = np.linspace(0, 1, FADE, dtype=np.float32)[None, :]
        for k in KEYS:
            tt = t[..., None] if have[k].ndim == 3 else t
            mix = have[k][:, -FADE:] * (1 - tt) + seg[k][:, :FADE] * tt
            have[k] = np.concatenate([have[k][:, :-FADE], mix, seg[k][:, FADE:]], 1)
    start = int(rng.integers(0, have['d'].shape[1] - LEN_PX + 1))
    cut = {k: have[k][:, start:start + LEN_PX] for k in KEYS}
    h, m = cut['d'].shape
    # how much of the worn middle each texel is: 0 at the walls, 1 in the middle of a room
    if kind == END:
        from_end = np.minimum(np.arange(m), m - 1 - np.arange(m)) / DENSITY
        mid = np.clip((from_end - END_FULL) / (END_GONE - END_FULL), 0, 1)
        mid = (mid * mid * (3 - 2 * mid))[None, :] * np.ones((h, 1))
    else:
        mid = np.full((h, m), (0.0, 0.5, 1.0)[kind])
    mid = mid.astype(np.float32)
    # the finish: one hue and one chroma, the board's own lightness
    tone = DARK_L if r in dark else float(np.clip(1 + rng.normal(0, ROW_L_SD), 0.91, 1.10))
    hue = HUE + float(np.clip(rng.normal(0, 1.6), -3, 3)); cl = CHROMA_L * float(np.clip(1 + rng.normal(0, 0.03), 0.95, 1.05))
    patchy = (noise1(h, m, 45, 260) - 0.5) * 0.05 + (noise1(h, m, 14, 60) - 0.5) * 0.025
    L = LIGHT * tone * cut['d'] * (0.945 + 0.095 * mid + patchy * (0.4 + 0.6 * mid))
    C = L * cl * (1 + cut['dc']) * (1.03 - 0.07 * mid)
    H = np.radians(hue + cut['dh'])
    q = np.stack([L, C * np.cos(H), C * np.sin(H)], -1).astype(np.float32)
    rough = 0.50 + 0.13 * mid + cut['r'] * 0.35 + (noise1(h, m, 50, 300) - 0.5) * (0.04 + 0.05 * mid)
    # fine scratches: short, straight, faint
    scr = np.zeros((h, m), np.float32)
    for _ in range((6, 11, 20, 15)[kind]):
        x = rng.uniform(0, m); y = rng.uniform(0, h); ln = math.exp(rng.uniform(math.log(0.004), math.log(0.035))) * DENSITY
        th = rng.normal(0, 0.5) if rng.random() < 0.7 else rng.uniform(-1.57, 1.57)
        al = rng.uniform(0.2, 0.55)
        ts = np.arange(0, ln, 0.7)
        px = x + np.cos(th) * ts; py = y + np.sin(th) * ts
        fade = np.sin(math.pi * (ts + 0.5) / (ln + 1)) ** 0.5
        ok = (px >= 0) & (px < m - 1) & (py >= 0) & (py < h - 1)
        xi = px[ok].astype(int); yi = py[ok].astype(int); fx = px[ok] - xi; fy = py[ok] - yi
        for dx, dy, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
            np.maximum.at(scr, (yi + dy, xi + dx), (al * fade[ok] * w).astype(np.float32))
    q[..., 0] += (0.66 - q[..., 0]) * scr * 0.55
    q[..., 1:] *= (1 - 0.25 * scr)[..., None]
    a = oklab_inv(q)
    rough = np.clip(rough + scr * 0.10, 0.45, 0.75)
    n = np.dstack([cut['xy'], np.ones((h, m), np.float32)]); n /= np.linalg.norm(n, axis=2, keepdims=True)
    ao = 1 - 0.3 * (1 - np.clip(cut['ao'], 0, 1))
    # the gap along both edges: an uneven dirt-filled line, and dirt that has crept onto the board here and there
    yy = np.arange(h, dtype=np.float32)[:, None] + 0.5
    for dist in (yy, h - yy):
        wide = noise1(1, m, 1, 90)[0] * 0.65 + noise1(1, m, 1, 17)[0] * 0.35
        half = (0.05 + 0.60 * np.clip((wide - 0.30) * 2.0, 0, 1) ** 1.3) / 1000 * DENSITY      # texels
        line = np.clip(half[None, :] - dist + 0.5, 0, 1); widths.append(line.sum(0) / DENSITY * 1000)
        here = np.clip((noise1(1, m, 1, 140)[0] - 0.55) * 5, 0, 1)
        reach = (0.001 + 0.001 * noise1(1, m, 1, 25)[0]) * DENSITY
        creep = here[None, :] * np.clip(1 - dist / reach[None, :], 0, 1) * (0.35 + 0.65 * noise1(h, m, 3, 9))
        k = np.maximum(line, creep * 0.95)[..., None]
        a = a + (gap_alb - a) * k
        rough = rough + (0.75 - rough) * k[..., 0]
        ao = ao * (1 - 0.3 * line)
        n = n + (np.array([0, 0, 1], np.float32) - n) * line[..., None]
    y0 = r * PITCH + GAP_PX
    x0 = PAD
    A[y0:y0 + h, x0:x0 + m] = a; N[y0:y0 + h, x0:x0 + m] = n / np.linalg.norm(n, axis=2, keepdims=True) * 0.5 + 0.5
    O[y0:y0 + h, x0:x0 + m] = np.stack([ao, rough, np.zeros_like(ao)], -1)
    for gy in (r * PITCH, y0 + h):
        A[gy:gy + GAP_PX] = gap_alb * (0.7 + 0.8 * noise1(GAP_PX, RES, 3, 40))[..., None]
    rows.append(dict(row=r, kind=kind, dark=r in dark, roughness_mean=round(float(rough.mean()), 3)))

os.makedirs(W, exist_ok=True)
save(f'{W}/floor_albedo.jpg', srgb(A).astype(np.float32), 90)
save(f'{W}/floor_normal.jpg', N, 90)
save(f'{W}/floor_orm.jpg', O, 90)
json.dump(rows, open(f'{W}/rows.json', 'w'))
ro = O[..., 1]
w_ = np.concatenate(widths); two = w_ + rng.permutation(w_) + 0.22
print('gap mm (both boards edges and bevels), computed: p02 %.2f p50 %.2f p98 %.2f' % tuple(np.percentile(two, [2, 50, 98])))
print('roughness p05 p50 p95', np.round(np.percentile(ro, [5, 50, 95]), 3), 'mean albedo linear', np.round(A.mean((0, 1)), 3))
print('bytes', {f: os.path.getsize(f'{W}/floor_{f}.jpg') for f in ('albedo', 'normal', 'orm')})
