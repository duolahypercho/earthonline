"""Fir strip floors (76 mm) for the bedroom, closets and stair landing, each painted once over its own room from
the oak folder's scanned boards (old_wooden_floor_01, 77 mm boards; the straight and cathedral ones chosen there),
toned to old varnished fir. No two rooms share a layout. -> work/<item>_*.jpg, <item>_boards.json.  paint_fir.py [item ...]"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *

BOARD = 0.076
# the boards the oak folder kept, numbers as on floor/work/boards_N.jpg (spec.py KEEP, the 01 scan's part)
KEEP = sorted(set(range(0, 75)) - {0, 6, 7, 9, 11, 16, 19, 20, 25, 26, 27, 31, 41, 42, 44, 50, 51})

cloud = field(f'{DL}/SurfaceImperfections008/SurfaceImperfections008_2K-JPG_Color.jpg', 1024, 3)
fine = field(f'{DL}/SurfaceImperfections008/SurfaceImperfections008_2K-JPG_Color.jpg', 2048)
smear = field(f'{DL}/Smear008/Smear008_2K-JPG_Color.jpg', 1024, 2)
spots = load(f'{DL}/SurfaceImperfections013/SurfaceImperfections013_2K-JPG_Color.jpg') @ LUMA

name = f'{DL}/old_wooden_floor_01/old_wooden_floor_01'
SRC = dict(a=lin(load(name + '_diff_4k.jpg')), n=load(name + '_nor_gl_4k.jpg'), r=load(name + '_arm_4k.jpg'))
LAYOUT = json.load(open(f'{W}/oak_layout.json'))['old_wooden_floor_01']
SIZE = 2.00

def cut_boards(D):
    """the oak folder's cut (scans.py), here at 76 mm: single boards at D texels per metre."""
    wpx = int(round(SIZE * D)); k = wpx / LAYOUT['px']; across = int(round(BOARD * D))
    out = []
    for row in LAYOUT['rows']:
        h_mm = row['h'] * SIZE / LAYOUT['px'] * 1000
        if min(57.0, h_mm - 3.0) < 52.0: continue               # the same rows the oak counted, so numbers agree
        take = int(round(min(76.0, h_mm - 2.6) / 1000 / SIZE * LAYOUT['px']))
        ys = np.arange(row['y0'] + (row['h'] - take) // 2, row['y0'] + (row['h'] - take) // 2 + take) % LAYOUT['px']
        strip = {key: resize(m[ys], wpx, across) for key, m in SRC.items()}
        j = [int(round(x * k)) for x in row['joints']] or [0]
        trim = int(0.008 * D)
        for i, a in enumerate(j):
            b = j[(i + 1) % len(j)] + (wpx if i + 1 == len(j) else 0)
            if b - a - 2 * trim < 0.30 * D: continue
            xs = np.arange(a + trim, b - trim) % wpx
            out.append({key: s[:, xs].copy() for key, s in strip.items()})
    return out

def grain(seg, D):
    """lightness about 1 with the board's own slow tone taken out, hue and chroma as small offsets, pores only."""
    q = oklab(seg['a']); L = q[..., 0]
    r = int(0.09 * D)
    pad = np.pad(L, ((0, 0), (r * 2, r * 2)), mode='reflect')
    low = box(box(pad, r, 1), r, 1)[:, r * 2:-r * 2]
    low = 0.6 * low + 0.4 * low.mean(axis=1, keepdims=True)
    d = L / np.maximum(low, 1e-4); d /= d.mean()
    d = 1 + (d - 1) * min(2.5, 0.115 / max(float(d.std()), 1e-4))
    d = np.where(d < 1, 1 - 0.27 * np.tanh((1 - d) / 0.27), 1 + 0.22 * np.tanh((d - 1) / 0.22))
    hue = np.degrees(np.arctan2(q[..., 2], q[..., 1])); cl = np.hypot(q[..., 1], q[..., 2]) / np.maximum(L, 1e-4)
    n = seg['n'] * 2 - 1
    xy = n[..., :2] - box(box(n[..., :2], 3, 0), 3, 1)
    return dict(d=(d / d.mean()).astype(np.float32), dh=np.clip((hue - np.median(hue)) * 0.35, -4, 4).astype(np.float32),
                dc=np.clip((cl / np.median(cl) - 1) * 0.35, -0.09, 0.09).astype(np.float32), xy=(xy * 0.25).astype(np.float32),
                r=(seg['r'][..., 1] - seg['r'][..., 1].mean()).astype(np.float32), ao=seg['r'][..., 0])

def strips(width):
    """(left, right) across the room for each row of boards; the odd width is shared by the two wall strips."""
    n = int(width // BOARD); rem = width - n * BOARD
    if rem < 0.0005: ws = [BOARD] * n
    elif rem >= 0.030: ws = [BOARD] * n + [rem]
    else: ws = [(BOARD + rem) / 2] + [BOARD] * (n - 1) + [(BOARD + rem) / 2]
    e = np.r_[0, np.cumsum(ws)]; e[-1] = width
    return list(zip(e[:-1], e[1:]))

def joints(rng, total, prev):
    for attempt in range(5000):
        js = []; s = float(rng.uniform(0.2, 2.0))
        while s < total - 0.2:
            js.append(s); s += 0.5 + 1.9 * float(rng.beta(1.4, 1.8))
        ends = [0.0] + js + [total]
        if max(np.diff(ends)) > 2.4: continue
        if any(abs(j - q) < (0.15 if attempt < 4000 else 0.08) for j in js for q in prev): continue
        return js
    raise SystemExit('no stagger for %.3f' % total)

def paint(item, seed):
    rng = np.random.default_rng(seed)
    C = Canvas(rect(item), ROOM_ITEMS[item][2]); D = C.D
    x0, y0, x1, y1 = C.r; h, w = C.h, C.w
    supply = [grain(s, D) for i, s in enumerate(cut_boards(D)) if i in set(KEEP)]
    lean = lambda s: float(np.abs(np.diff(blur(s['d'], 2), axis=1)).mean() / (np.abs(np.diff(blur(s['d'], 2), axis=0)).mean() + 1e-6))
    supply = sorted(supply, key=lean)[:34]
    W_px = supply[0]['d'].shape[0]
    q = np.zeros((h, w, 3), np.float32); rough = np.zeros((h, w), np.float32); ao = np.ones((h, w), np.float32)
    slope = np.zeros((h, w, 2), np.float32); gap = np.zeros((h, w), np.float32)
    used = []; boards = []; prev = []
    S = strips(x1 - x0)
    KEYS = ('d', 'dh', 'dc', 'xy', 'r', 'ao')
    for k, (l, r_) in enumerate(S):
        js = joints(rng, y1 - y0, prev); prev = js
        ends = [0.0] + js + [y1 - y0]
        for s0, s1 in zip(ends[:-1], ends[1:]):
            c0, c1 = int(round(l * D)), min(w, int(round(r_ * D)))
            ra, rb = h - int(round(s1 * D)), h - int(round(s0 * D))      # rows: the board's far end first
            ra = max(ra, 0); rb = min(rb, h)
            n_len, n_wid = rb - ra, c1 - c0
            # the least used source stretch of a few tries, so no near board shows the same wood
            best = None
            for _ in range(30):
                i = int(rng.integers(len(supply))); m = supply[i]['d'].shape[1]
                start = int(rng.integers(0, max(1, m - n_len))) if m > n_len else 0
                score = sum(max(0, min(start + n_len, b) - max(start, a)) / n_len * math.exp(-math.hypot(k - kk, (s0 - ss) * 4) / 6)
                            for j, a, b, kk, ss in used if j == i) + max(0, n_len - m) / n_len * 2 + rng.uniform(0, 0.05)
                if best is None or score < best[0]: best = (score, i, start)
            _, i, start = best
            used.append((i, start, start + n_len, k, s0))
            seg = {key: supply[i][key] for key in KEYS}
            while seg['d'].shape[1] - start < n_len:                     # a longer board than the scan's: mirrored on
                seg = {key: np.concatenate([v, v[:, ::-1][:, 40:]], 1) for key, v in seg.items()}
            cut = {key: seg[key][:, start:start + n_len] for key in KEYS}
            flip_len, flip_wid = bool(rng.random() < 0.5), bool(rng.random() < 0.5)
            for key in KEYS:
                v = cut[key]
                if flip_len: v = v[:, ::-1]
                if flip_wid: v = v[::-1]
                off = 0 if W_px <= n_wid else int(rng.integers(0, W_px - n_wid + 1))
                if W_px > n_wid: v = v[off:off + n_wid] if key != 'dh' else v[off:off + n_wid]
                elif W_px < n_wid: v = np.concatenate([v, v[-(n_wid - W_px):]], 0)
                cut[key] = v
            xy = cut['xy'].copy()
            if flip_len: xy[..., 0] *= -1
            if flip_wid: xy[..., 1] *= -1
            # turned to run along the room's y: the strip's +x (along) is plan +y, its up (across) is plan -x
            T = lambda a: np.ascontiguousarray(np.swapaxes(a, 0, 1)[::-1])
            tone = float(np.clip(1 + rng.normal(0, 0.055), 0.88, 1.12))
            if rng.random() < 0.09: tone *= 0.86
            hue = 61.0 + float(np.clip(rng.normal(0, 2.2), -4, 4)); cl = 0.166 * float(np.clip(1 + rng.normal(0, 0.06), 0.88, 1.12))
            L = 0.505 * tone * T(cut['d'])
            Cc = L * cl * (1 + T(cut['dc']))
            H = np.radians(hue + T(cut['dh']))
            sl = (slice(ra, rb), slice(c0, c1))
            q[sl] = np.stack([L, Cc * np.cos(H), Cc * np.sin(H)], -1)
            rough[sl] = 0.46 + T(cut['r']) * 0.35 + rng.normal(0, 0.02)
            ao[sl] = 1 - 0.3 * (1 - np.clip(T(cut['ao']), 0, 1))
            slope[sl] = np.stack([-T(xy[..., 1]), T(xy[..., 0])], -1)
            # the gaps: this board's two sides and two ends
            yy = (np.arange(n_len, dtype=np.float32) + 0.5)[:, None]; xx = (np.arange(n_wid, dtype=np.float32) + 0.5)[None, :]
            side = 0.00025 + 0.00125 * rng.random() ** 2.6; end = 0.0003 + 0.0006 * rng.random()
            wob = 1 + 0.6 * np.clip(C.scan(cloud, 0.35, (k * 0.13, s0))[sl], -1.2, 1.5)
            g = np.maximum.reduce([np.clip((side * wob) * D - xx + 0.5, 0, 1), np.clip((side * wob) * D - (n_wid - xx) + 0.5, 0, 1),
                                   np.clip(end * D - yy + 0.5, 0, 1) * np.ones((1, n_wid)), np.clip(end * D - (n_len - yy) + 0.5, 0, 1) * np.ones((1, n_wid))])
            gap[sl] = g
            # here and there a splinter or filled split along a side
            if rng.random() < 0.16 and n_len > 200:
                a_ = int(rng.integers(0, n_len - 120)); ln_ = int(rng.integers(60, 120))
                t_ = np.sin(np.linspace(0, math.pi, ln_))[:, None] * (0.0022 * rng.random() + 0.0008) * D
                xs_ = xx if rng.random() < 0.5 else n_wid - xx
                gap[sl][a_:a_ + ln_] = np.maximum(gap[sl][a_:a_ + ln_], np.clip(t_ - xs_ + 0.5, 0, 1))
            boards.append(dict(strip=k, x0=float(l), x1=float(r_), y0=float(s0), y1=float(s1), supply=i, start=start, flip=[flip_len, flip_wid]))

    # ---------- old finish: faded by the window, worn where one walks ----------
    XL = C.X - x0 + 0 * C.Y; YL = C.Y - y0 + 0 * C.X
    ragged = C.scan(cloud, 1.2, (0.7, 0.2)) * 0.08 + C.scan(fine, 0.7, (1.1, 3.0)) * 0.025
    window = np.zeros((h, w), np.float32); under = np.zeros((h, w), np.float32)
    if item == 'floor_fir_bedroom':
        cx = (x0 + x1) / 2
        door = (x0 + 0.62, y0)
        window = np.clip(smooth(1.9, 0.4, C.spot((cx, y1), 1.0, 1.0) + ragged * 2) , 0, 1)
        way = np.minimum(C.near_line([door, (x0 + 0.62, y0 + 0.9), (x0 + 0.55, y1 - 1.6), (x0 + 0.72, y1 - 0.55)]),
                         C.near_line([(x0 + 0.62, y0 + 0.9), (x0 + 1.9, y0 + 0.55), (x1 - 0.45, y0 + 0.5)]))
        bed = (x1 - 0.02 - 1.95, y1 - 1.42 - 0.80, x1, y1 - 1.42 + 0.80)
        under = (smooth(0.03, -0.03, np.maximum(bed[0] - C.X, 0) + 0 * C.Y) * smooth(0.03, -0.03, np.maximum(np.maximum(bed[1] - C.Y, C.Y - bed[3]), 0) + 0 * C.X)).astype(np.float32)
    else:
        way = C.near_line([(x1, (y0 + y1) / 2), ((x0 + x1) / 2, (y0 + y1) / 2)])
    walk = smooth(0.38, 0.04, way + ragged) * (1 - under)
    # sun: paler, less red
    q[..., 0] += 0.05 * window; q[..., 1:] *= (1 - 0.22 * window)[..., None]
    # walked: the varnish gone grey-brown and matte, dirt into the grain
    worn = np.clip(walk * (0.8 + 0.3 * np.clip(C.scan(fine, 0.45, (0.3, 0.8)), -1.5, 1.5)), 0, 1)
    q[..., 0] += (0.54 - q[..., 0]) * worn * 0.42
    q[..., 1:] *= (1 - 0.46 * worn)[..., None]
    rough += 0.16 * worn + 0.028 * np.clip(C.scan(smear, 1.3, (2.0, 1.0)), -1.5, 2) + 0.05
    # old varnish darkened in patches, more along the walls
    patch = np.clip(C.scan(cloud, 1.6, (3.1, 2.2), 0.6), -2, 2)
    q[..., 0] *= 1 + patch * 0.028
    alb = oklab_inv(q)
    dirt = np.array([0.028, 0.017, 0.009], np.float32)
    jag = C.scan(cloud, 0.4, (2.0, 2.0)) * 0.015 + C.scan(fine, 0.25) * 0.006
    wall = C.wall()
    grime = smooth(0.09, 0.0, wall + jag) * 0.8 + smooth(0.32, 0.0, wall + jag * 3) * 0.25
    alb = alb + (dirt - alb) * (grime * 0.6)[..., None]
    rough += 0.14 * grime
    # dust where the bed stands
    dust = under * np.clip(0.5 + 0.4 * C.scan(smear, 0.9, (0.2, 2.0)), 0, 1)
    alb = alb + (np.array([0.20, 0.17, 0.14], np.float32) - alb) * (dust * 0.16)[..., None]
    rough += 0.10 * dust
    # water marks and stains; old white wall paint spattered near the walls
    sp = C.scan(spots, 1.7, (0.4, 0.6), 1.9)
    stain = smooth(0.12, 0.5, sp) * smooth(0.6, 1.6, C.scan(cloud, 0.9, (2.4, 3.1)))
    alb = alb + (dirt * 1.5 - alb) * (stain * 0.45)[..., None]
    sp2 = C.scan(spots, 0.8, (1.4, 0.2), 0.4)
    paint = smooth(0.34, 0.60, sp2) * smooth(0.12, 0.01, wall + jag)
    alb = alb + (np.array([0.42, 0.40, 0.35], np.float32) - alb) * (paint * 0.45)[..., None]
    # scratches, mostly where walked and by the door
    p = (walk + 0.15).ravel().astype(np.float64); p /= p.sum()
    def busy():
        j = rng.choice(p.size, p=p)
        return float(j % w), float(j // w)
    area = w * h / D / D
    scratch = lines((h, w), D, rng, int(75 * area), (0.008, 0.13), (0.00016, 0.00042), at=busy)
    alb = alb + (np.array([0.46, 0.31, 0.17], np.float32) - alb) * (scratch * 0.42)[..., None]
    rough += 0.14 * scratch
    gouge = lines((h, w), D, rng, int(5 * area), (0.03, 0.34), (0.0005, 0.0013), at=busy, angle=1.5)
    alb = alb + (dirt * 2 - alb) * (gouge * 0.5)[..., None]
    # the gaps, dirt-filled
    gapc = np.array([0.012, 0.007, 0.004], np.float32)
    alb = alb + (gapc - alb) * gap[..., None]
    rough = rough + (0.8 - rough) * gap
    ao = ao * (1 - 0.3 * gap)
    slope *= (1 - gap)[..., None]
    slope += slope_normals((-gouge * 0.0002 - scratch * 0.00002).astype(np.float32), D)
    wave = blur(C.scan(cloud, 1.5, (1.9, 0.8), 0.5), 18) * 0.0005
    slope += slope_normals(wave.astype(np.float32), D)
    pack(item, alb, slope.astype(np.float32), np.clip(rough, 0.32, 0.9).astype(np.float32), np.clip(ao, 0, 1).astype(np.float32))
    json.dump(dict(item=item, boards=boards), open(f'{W}/{item}_boards.json', 'w'))
    print(' boards', len(boards), 'scanned boards', len(supply))

SEEDS = {'floor_fir_bedroom': 1941, 'floor_fir_closet': 1942, 'floor_fir_closet_tunnel': 1943, 'floor_fir_landing': 1944}
for item, seed in SEEDS.items():
    if not args() or item in args(): paint(item, seed)
