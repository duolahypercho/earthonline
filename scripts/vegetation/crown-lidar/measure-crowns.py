#!/usr/bin/env python3
"""Measure the crowns of San Francisco street trees from USGS 3DEP lidar.

Reads the EPT .laz nodes of each area, the DataSF street tree list, the
building footprints and the growth-habit rules; writes crowns.json,
crowns.csv, outlines.png and examples.png.

Frame: the game's flat frame, TRUE metres (x east, z south). The clouds are
EPSG:3857, so every plan position is unprojected to lon/lat first. Heights are
the cloud's NAVD88 metres, taken above the lidar ground.

Steps (each cached in --out/cache; --fresh redoes them):
  prep     per area: points within 20 m of a listed tree, wire and hard-surface
           flags, a 1 m ground grid, a 0.5 m footprint raster
  measure  per listed tree: segment one crown, apply the rejection rules,
           measure it
  report   statistics, superellipse fits, files and pictures
"""
import argparse, csv, glob, gzip, heapq, json, math, multiprocessing as mp, os, pickle, shutil, sys, time, zlib
from collections import Counter, defaultdict

import numpy as np
import laspy
from PIL import Image, ImageDraw, ImageFont

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..'))
WT = REPO + '/native/eo-props/data'
CLAT, CLON = 37.778, -122.4194
MLON, MLAT = 87986.24747640654, 110574.0
R_MERC = 6378137.0
# the fetch script's street districts (lat, lon); used where an area has no manifest
DISTRICT_HALF = 150.0
NO_MANIFEST = {'sunset-29th': (37.7602, -122.4876)}

# ---------------------------------------------------------------- thresholds
CELL = 0.5             # canopy raster, m
FLOOR = 2.2            # nothing below this above its own ground is crown (cars, people)
WIN = 16.0             # half window round a listed tree, m
MATCH_M = 3.0          # list position to crown centroid
MERGE_SADDLE = 0.80    # two canopy peaks are one crown if the saddle is this share of the lower peak
CONTACT_MAX = 0.15     # share of the crown's rim that may touch a neighbour at crown height
FOOTPRINT_MAX = 0.10   # share of crown cells over a building footprint
HARD_MAX = 0.05        # share of crown points on a hard flat surface
WIRE_MAX = 0.04        # share of crown points on a thin line
MULTI_MIN = 0.10       # least share of returns from split pulses (foliage)
MIN_POINTS = 120
MIN_AREA = 4.0         # m2
MIN_HEIGHT = 4.0
MIN_DEPTH = 1.5
MAX_ELONG = 2.2        # plan major/minor axis
H_HI = (1.8, 2.0)      # height > a*allometry + b : impossible for the trunk
H_LO = 0.4             # height < this * allometry : impossible for the trunk
NLEV = 16
NSEC = 12
MIN_SPECIES = 8

RULES = [
    ('no_species', 'the list names no species (Tree(s), blank)'),
    ('palm', 'palm or palm-like (no broadleaf or conifer crown to outline)'),
    ('outside', 'the listed position is outside the fetched full-depth tiles'),
    ('no_crown', f'no canopy of >= {MIN_AREA} m2 with its centroid within {MATCH_M} m of the listed position (tree gone, small or mislisted)'),
    ('ambiguous', 'a second canopy of at least half that size also reaches within 1.5 m of the listed position'),
    ('two_listed', 'another listed tree stands inside the crown outline'),
    ('edge', 'the crown outline + 1 m leaves the fetched tiles'),
    ('building', f'more than {FOOTPRINT_MAX:.0%} of the crown outline is over a building footprint (grown 0.5 m)'),
    ('hard', f'more than {HARD_MAX:.0%} of the crown returns lie on flat single-return surfaces (roof, wall, truck)'),
    ('wire', f'more than {WIRE_MAX:.0%} of the crown returns lie on thin lines (wire, pole)'),
    ('few_points', f'fewer than {MIN_POINTS} crown returns'),
    ('not_foliage', f'fewer than {MULTI_MIN:.0%} of returns from split pulses'),
    ('too_small', f'tree under {MIN_HEIGHT} m or crown under {MIN_DEPTH} m deep'),
    ('elongated', f'plan outline more than {MAX_ELONG} times as long as wide (a row or hedge)'),
    ('merged', f'more than {CONTACT_MAX:.0%} of the crown rim touches other canopy in the upper three quarters of the crown'),
    ('height_dbh', f'height over {H_HI[0]} x allometry + {H_HI[1]} m, or under {H_LO} x allometry, for the listed trunk'),
    ('no_outline', 'fewer than 12 of the 16 height levels could be measured'),
]

SOURCE = {
    'lidar': 'USGS 3D Elevation Program, CA_SanFrancisco_B23, Entwine Point Tiles (s3 usgs-lidar-public). Public domain (U.S. Government work). Attribution: U.S. Geological Survey, 3D Elevation Program.',
    'trees': 'San Francisco Street Tree Inventory (DataSF tkzw-k3nq), Open Data Commons PDDL 1.0',
    'footprints': 'DataSF Building Footprints (ynuv-fyni), PDDL 1.0; sf-city.json.gz buildings are from OpenStreetMap (ODbL 1.0), used only as a mask that rejects crowns',
    'allometry': 'USDA Forest Service Urban Tree Database, RDS-2016-0005 (McPherson, van Doorn, Peper 2016); U.S. Government work',
}


def to_game(mx, my):
    lon = np.degrees(mx / R_MERC)
    lat = np.degrees(2 * np.arctan(np.exp(my / R_MERC)) - np.pi / 2)
    return (lon - CLON) * MLON, (CLAT - lat) * MLAT


def jload(p):
    with (gzip.open(p) if p.endswith('.gz') else open(p, 'rb')) as f:
        return json.load(f)


# ---------------------------------------------------------------- inputs
def load_trees(data=WT):
    t = jload(REPO + '/public/data/sf/sf-tree-sizes.json.gz')
    sp = jload(data + '/sf-tree-species-v1.json')
    habits = jload(data + '/survey-forms-v1.habits.json')
    al = jload(REPO + '/public/data/sf/sf-tree-allometry.json')
    out = []
    for i in range(len(t['treeid'])):
        raw = t['species'][t['sp'][i]]
        nm = sp['names'].get(raw)
        row = sp['rows'][nm['row']] if nm else None
        known = row is not None and not (nm.get('why') or '').startswith('the list names no species')
        key = row['key'] if known else None
        habit = None
        if known:
            genus = key.split()[0]
            for r in habits['rules']:
                if key in r.get('species', ()) or genus in r.get('genus', ()) or row['archetype'] in r.get('archetype', ()):
                    habit = r['habit']
                    break
        palm = known and (row['archetype'].startswith('palm') or t['speciesAllometry'][t['sp'][i]] == -1 and ('palm' in row['archetype'] or key.split()[0] in
                          ('Phoenix', 'Washingtonia', 'Syagrus', 'Trachycarpus', 'Chamaerops', 'Cordyline', 'Yucca', 'Dracaena', 'Brahea', 'Butia', 'Howea', 'Archontophoenix', 'Jubaea', 'Livistona', 'Rhopalostylis', 'Musa', 'Dicksonia', 'Cyathea', 'Beaucarnea', 'Aloe')))
        d = t['dbh'][i] / 10 if t['dbh'][i] > 0 else None
        out.append(dict(treeid=t['treeid'][i], x=t['x'][i] / 10, z=t['z'][i] / 10, dbh=d, sp=key, listed=raw, habit=habit, palm=bool(palm),
                        eq=t['speciesAllometry'][t['sp'][i]], phen=(row or {}).get('leaf', {}).get('persistence')))
    return out, habits, al


def allometry_height(al, idx, cm):
    """height (m) at a DBH by the city's equations (TS4 forms)."""
    if idx is None or idx < 0:
        return None
    r = al['equations'][idx]
    e = r['height']
    lo, hi = r['dbhCm']
    x = min(max(cm, lo if lo is not None else cm), hi if hi is not None else cm)
    a, b, c, d, f = (e.get(k) or 0.0 for k in 'abcde')
    q = e['eq']
    w = lambda k: {'1': 1.0, '2': math.sqrt(x), '3': x}.get(k, x * x)
    if q == 'lin':
        v = a + b * x
    elif q == 'quad':
        v = a + b * x + c * x * x
    elif q == 'cub':
        v = a + b * x + c * x * x + d * x ** 3
    elif q == 'quart':
        v = a + b * x + c * x * x + d * x ** 3 + f * x ** 4
    elif q.startswith('loglogw'):
        v = math.exp(a + b * math.log(math.log(x + 1.0)) + w(q[7:]) * c / 2)
    elif q.startswith('expow'):
        v = math.exp(a + b * x + w(q[5:]) * c / 2)
    else:
        return None
    lo, hi = e.get('min'), e.get('max')
    return min(max(v, lo if lo is not None else v), hi if hi is not None else v)


def area_info(path):
    name = os.path.basename(path)
    meta = None
    for m in ('manifest.json', 'PROVENANCE.json'):
        if os.path.exists(f'{path}/{m}'):
            meta = jload(f'{path}/{m}')
            break
    files = sorted(glob.glob(f'{path}/ept-data/*.laz'))
    boxes = []   # game frame x0, z0, x1, z1 where the cloud is complete
    a = (meta or {}).get('area', {})
    mb = a.get('mercator_box')
    if mb is None and name in NO_MANIFEST:
        lat, lon = NO_MANIFEST[name]
        k = 1 / math.cos(math.radians(lat))
        cx = R_MERC * math.radians(lon)
        cy = R_MERC * math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))
        mb = [cx - DISTRICT_HALF * k, cy - DISTRICT_HALF * k, cx + DISTRICT_HALF * k, cy + DISTRICT_HALF * k]
    if mb:
        xs, zs = to_game(np.array([mb[0], mb[2]]), np.array([mb[1], mb[3]]))
        boxes = [(xs[0], zs[1], xs[1], zs[0])]
        full = True
    else:
        x0, y0, _, x1, _, _ = meta['ept_bounds']
        for f in files:
            d, i, j, _ = (int(v) for v in os.path.basename(f)[:-4].split('-'))
            if d != 8:
                continue
            s = (x1 - x0) / (1 << d)
            xs, zs = to_game(np.array([x0 + i * s, x0 + (i + 1) * s]), np.array([y0 + j * s, y0 + (j + 1) * s]))
            boxes.append((xs[0], zs[1], xs[1], zs[0]))
        full = False
    return dict(name=name, path=path, files=files, boxes=boxes, full=full)


class Cover:
    def __init__(self, boxes):
        b = np.array(boxes)
        self.x0, self.z0 = b[:, 0].min(), b[:, 1].min()
        w, h = int((b[:, 2].max() - self.x0) / CELL) + 2, int((b[:, 3].max() - self.z0) / CELL) + 2
        self.m = np.zeros((h, w), bool)
        for x0, z0, x1, z1 in b:
            self.m[int(math.floor((z0 - self.z0) / CELL + .5)):int((z1 - self.z0) / CELL + .5),
                   int(math.floor((x0 - self.x0) / CELL + .5)):int((x1 - self.x0) / CELL + .5)] = True

    def has(self, x, z):
        i = np.floor((np.asarray(x) - self.x0) / CELL).astype(int)
        j = np.floor((np.asarray(z) - self.z0) / CELL).astype(int)
        ok = (i >= 0) & (j >= 0) & (j < self.m.shape[0]) & (i < self.m.shape[1])
        out = np.zeros(ok.shape, bool)
        out[ok] = self.m[j[ok], i[ok]]
        return out


# ---------------------------------------------------------------- prep
def line_and_plane_flags(x, y, z, nr, sel, V=0.5, flat=(0.04, 0.06, 8)):
    """Voxel PCA (0.5 m voxels, 3x3x3 neighbourhood) of the points `sel`.
    wire: a thin line. hard: a thin flat patch of single returns."""
    idx = np.nonzero(sel)[0]
    wire = np.zeros(len(x), bool)
    hard = np.zeros(len(x), bool)
    if not len(idx):
        return wire, hard
    px, py, pz = x[idx] - x[idx].min(), y[idx] - y[idx].min(), z[idx] - z[idx].min()
    vi, vj, vk = (px / V).astype(np.int64) + 1, (py / V).astype(np.int64) + 1, (pz / V).astype(np.int64) + 1
    nx, ny = vi.max() + 2, vj.max() + 2
    key = vi + nx * (vj + ny * vk)
    u, inv = np.unique(key, return_inverse=True)
    # sums relative to each voxel's corner, shifted when added to a neighbour
    lx, ly, lz = px - (vi - 1) * V, py - (vj - 1) * V, pz - (vk - 1) * V
    n = len(u)
    cols = [np.ones_like(lx), lx, ly, lz, lx * lx, ly * ly, lz * lz, lx * ly, lx * lz, ly * lz, (nr[idx] == 1).astype(float)]
    S = np.stack([np.bincount(inv, c, n) for c in cols], 1)
    T = np.zeros_like(S)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                q = u + di + nx * (dj + ny * dk)
                p = np.minimum(np.searchsorted(u, q), n - 1)
                hit = u[p] == q
                s = S[p[hit]]
                c, sx, sy, sz, xx, yy, zz, xy, xz, yz, one = s.T
                ox, oy, oz = di * V, dj * V, dk * V
                add = np.stack([c, sx + ox * c, sy + oy * c, sz + oz * c,
                                xx + 2 * ox * sx + ox * ox * c, yy + 2 * oy * sy + oy * oy * c, zz + 2 * oz * sz + oz * oz * c,
                                xy + ox * sy + oy * sx + ox * oy * c, xz + ox * sz + oz * sx + ox * oz * c, yz + oy * sz + oz * sy + oy * oz * c, one], 1)
                T[hit] += add
    c = T[:, 0]
    m = T[:, 1:4] / c[:, None]
    cov = np.empty((n, 3, 3))
    cov[:, 0, 0] = T[:, 4] / c - m[:, 0] ** 2
    cov[:, 1, 1] = T[:, 5] / c - m[:, 1] ** 2
    cov[:, 2, 2] = T[:, 6] / c - m[:, 2] ** 2
    cov[:, 0, 1] = cov[:, 1, 0] = T[:, 7] / c - m[:, 0] * m[:, 1]
    cov[:, 0, 2] = cov[:, 2, 0] = T[:, 8] / c - m[:, 0] * m[:, 2]
    cov[:, 1, 2] = cov[:, 2, 1] = T[:, 9] / c - m[:, 1] * m[:, 2]
    ev = np.linalg.eigvalsh(cov)          # ascending
    ev = np.maximum(ev, 0)
    one = T[:, 10] / c
    is_wire = (c >= 5) & (ev[:, 1] < 0.03 * ev[:, 2]) & (ev[:, 1] < 0.12 ** 2) & (ev[:, 2] > 0.2 ** 2)
    is_hard = (c >= flat[2]) & (ev[:, 0] < flat[0] * ev[:, 1]) & (ev[:, 0] < flat[1] ** 2) & (one > 0.85) & (ev[:, 1] > 0.2 ** 2)
    wire[idx] = is_wire[inv]
    hard[idx] = is_hard[inv]
    return wire, hard


def prep_area(args):
    info, trees, out, fresh = args
    cache = f'{out}/cache/{info["name"]}.npz'
    if os.path.exists(cache) and not fresh:
        return info['name']
    cover = Cover(info['boxes'])
    T = np.array([(t['x'], t['z']) for t in trees])
    T = T[cover.has(T[:, 0], T[:, 1])]
    G = 4.0
    x0, z0 = cover.x0 - 40, cover.z0 - 40
    W, H = int((cover.m.shape[1] * CELL + 80) / G) + 1, int((cover.m.shape[0] * CELL + 80) / G) + 1
    near = np.zeros((H, W), bool)
    r = int(24 / G)
    for tx, tz in T:
        i, j = int((tx - x0) / G), int((tz - z0) / G)
        near[max(j - r, 0):j + r + 1, max(i - r, 0):i + r + 1] = True
    keep = []
    times = []
    for f in info['files']:
        las = laspy.read(f)
        px, pz = to_game(np.asarray(las.x), np.asarray(las.y))
        i = np.floor((px - x0) / G).astype(int)
        j = np.floor((pz - z0) / G).astype(int)
        ok = (i >= 0) & (j >= 0) & (i < W) & (j < H)
        ok[ok] = near[j[ok], i[ok]]
        cls = np.asarray(las.classification)
        ok &= (cls != 7) & (cls != 18)
        if not ok.any():
            continue
        gps = np.asarray(las.gps_time)[ok]
        times.append((gps.min(), gps.max()))
        keep.append((px[ok], pz[ok], np.asarray(las.z)[ok], cls[ok], np.asarray(las.return_number)[ok], np.asarray(las.number_of_returns)[ok],
                     np.asarray(las.scan_angle_rank)[ok].astype(np.int8), np.asarray(las.point_source_id)[ok], gps))
    x, z, y, cls, rn, nr, ang, src, gps = (np.concatenate([k[i] for k in keep]) for i in range(9))
    del keep
    # ground: lowest class-2 return per 1 m cell, holes filled outwards
    gx0, gz0 = x.min(), z.min()
    gw, gh = int(x.max() - gx0) + 2, int(z.max() - gz0) + 2
    g = np.full(gw * gh, np.inf)
    m = cls == 2
    np.minimum.at(g, (z[m] - gz0).astype(int) * gw + (x[m] - gx0).astype(int), y[m])
    g = g.reshape(gh, gw)
    for _ in range(200):
        holes = ~np.isfinite(g)
        if not holes.any():
            break
        p = np.pad(g, 1, constant_values=np.inf)
        nb = np.minimum.reduce([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
        g[holes] = nb[holes]
    hag = y - g[(z - gz0).astype(int), (x - gx0).astype(int)]
    hag[~np.isfinite(hag)] = -1
    # flags, tile by tile so a voxel table stays small
    wire = np.zeros(len(x), bool)
    hard = np.zeros(len(x), bool)
    tile = ((x - gx0) // 100).astype(int) * 10000 + ((z - gz0) // 100).astype(int)
    order = np.argsort(tile, kind='stable')
    cuts = np.nonzero(np.diff(tile[order]))[0] + 1
    for seg in np.split(order, cuts):
        w, h = line_and_plane_flags(x[seg], y[seg], z[seg], nr[seg], (hag[seg] >= FLOOR) & (cls[seg] == 1))
        wire[seg], hard[seg] = w, h
        # second pass on single returns alone (2.1 m neighbourhood): a roof,
        # stair or awning edge that leaves hide from the mixed pass
        single = (hag[seg] >= FLOOR) & (cls[seg] == 1) & (nr[seg] == 1)
        _, h2 = line_and_plane_flags(x[seg], y[seg], z[seg], nr[seg], single, V=0.7, flat=(0.02, 0.07, 15))
        hard[seg] |= h2 & single
    # footprints
    fx0, fz0 = gx0, gz0
    img = Image.new('1', (gw * 2 + 2, gh * 2 + 2), 0)
    dr = ImageDraw.Draw(img)
    city = jload(REPO + '/public/data/sf/sf-city.json.gz')
    blds = city['detailBuildings'] + city['coarseBuildings'] + jload(REPO + '/public/data/sf/sf-footprints.json.gz')['detailBuildings']
    for b in blds:
        p = np.asarray(b.get('points') or b.get('ring') or [], float).reshape(-1, 2)
        if len(p) < 3:
            continue
        if p[:, 0].max() < fx0 or p[:, 0].min() > fx0 + gw or p[:, 1].max() < fz0 or p[:, 1].min() > fz0 + gh:
            continue
        dr.polygon([((a - fx0) / CELL, (c - fz0) / CELL) for a, c in p], fill=1)
    fp = np.array(img, bool)
    fp = dilate(fp)
    order = np.argsort(x, kind='stable')
    np.savez(cache, x=x[order], z=z[order], y=y[order], hag=hag[order].astype(np.float32), cls=cls[order], rn=rn[order], nr=nr[order], ang=ang[order],
             src=src[order], gps=gps[order], wire=wire[order], hard=hard[order], g=g, g0=np.array([gx0, gz0]), fp=fp,
             times=np.array([min(t[0] for t in times), max(t[1] for t in times)]))
    return info['name']


# ---------------------------------------------------------------- raster helpers
def dilate(m):
    p = np.pad(m, 1)
    out = np.zeros_like(m)
    for dj in (0, 1, 2):
        for di in (0, 1, 2):
            out |= p[dj:dj + m.shape[0], di:di + m.shape[1]]
    return out


def segment(chm):
    """Watershed of the smoothed canopy height (0 = no canopy), basins merged
    into crowns. Returns labels (-1 none)."""
    n = chm.shape[0]
    rows = chm.tolist()
    lab = [[-1] * n for _ in range(n)]
    cells = np.argwhere(chm > 0)
    if not len(cells):
        return np.full(chm.shape, -1)
    order = sorted(cells.tolist(), key=lambda c: -rows[c[0]][c[1]])
    peaks = []
    for j, i in order:          # maxima within 1.5 m
        h = rows[j][i]
        sub = chm[max(j - 3, 0):j + 4, max(i - 3, 0):i + 4]
        if h >= sub.max() - 1e-9 and h >= 3.0 and all((a - j) ** 2 + (b - i) ** 2 > 9 for a, b, _ in peaks):
            peaks.append((j, i, h))
    heap = []
    for k, (j, i, h) in enumerate(peaks):
        lab[j][i] = k
        heapq.heappush(heap, (-h, j, i))
    nb = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
    while heap:
        _, j, i = heapq.heappop(heap)
        for dj, di in nb:
            a, b = j + dj, i + di
            if 0 <= a < n and 0 <= b < n and lab[a][b] < 0 and rows[a][b] > 0:
                lab[a][b] = lab[j][i]
                heapq.heappush(heap, (-rows[a][b], a, b))
    L = np.array(lab)
    # saddles between basins
    saddle = {}
    for dj, di in ((0, 1), (1, 0), (1, 1), (1, -1)):
        a = L[:n - dj, max(-di, 0):n - max(di, 0)]
        b = L[dj:, max(di, 0):n + min(di, 0)]
        ha = chm[:n - dj, max(-di, 0):n - max(di, 0)]
        hb = chm[dj:, max(di, 0):n + min(di, 0)]
        m = (a >= 0) & (b >= 0) & (a != b)
        for p, q, s in zip(a[m].tolist(), b[m].tolist(), np.minimum(ha, hb)[m].tolist()):
            k = (p, q) if p < q else (q, p)
            if s > saddle.get(k, 0):
                saddle[k] = s
    parent = list(range(len(peaks)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    members = {k: [k] for k in range(len(peaks))}
    for (p, q), s in sorted(saddle.items(), key=lambda kv: -kv[1]):
        a, b = find(p), find(q)
        if a == b:
            continue
        ha, hb = peaks[a][2], peaks[b][2]
        low, high = min(ha, hb), max(ha, hb)
        reach = max(2.5, 0.3 * high + 1.0)          # lobes of one crown are this close
        dist = math.hypot(peaks[a][0] - peaks[b][0], peaks[a][1] - peaks[b][1]) * CELL
        if s >= MERGE_SADDLE * low and dist <= reach:
            keep, drop = (a, b) if ha >= hb else (b, a)
            parent[drop] = keep
    remap = np.array([find(k) for k in range(len(peaks))] + [-1])
    out = remap[L]
    out[L < 0] = -1
    return out


def smooth_canopy(cnt, top):
    """fill pin holes, then a 3x3 mean over canopy cells"""
    p = np.pad(top, 1)
    stack = np.stack([p[dj:dj + top.shape[0], di:di + top.shape[1]] for dj in range(3) for di in range(3)])
    filled = (stack > 0).sum(0)
    mean = stack.sum(0) / np.maximum(filled, 1)
    top = np.where((top == 0) & (filled >= 5), mean, top)
    p = np.pad(top, 1)
    stack = np.stack([p[dj:dj + top.shape[0], di:di + top.shape[1]] for dj in range(3) for di in range(3)])
    return np.where(top > 0, stack.sum(0) / np.maximum((stack > 0).sum(0), 1), 0)


# ---------------------------------------------------------------- per tree
def crown_base(h, x, z, cx, cz, floor_h):
    """Lowest height of real foliage: walking down from the widest 0.25 m slice,
    the last one still covering >= 12 % (and >= 3) as many 0.5 m plan cells."""
    if len(h) < 20:
        return None
    k = ((h - floor_h) / 0.25).astype(int)
    away = (k >= 0) & (np.hypot(x - cx, z - cz) > 0.4)
    if not away.any():
        return None
    code = k[away] * 1000000 + (np.floor((x[away] - cx) / CELL).astype(int) + 500) * 1000 + (np.floor((z[away] - cz) / CELL).astype(int) + 500)
    occ = np.bincount(np.unique(code) // 1000000)
    if len(occ) > 3:       # 3-slice mean: a sparse cloud has noisy slices
        occ = np.convolve(occ, np.ones(3) / 3, mode='same')
    need = max(2.0, 0.12 * occ.max())
    i = int(occ.argmax())
    gap = 0
    low = i
    while i > 0:
        i -= 1
        if occ[i] >= need:
            low, gap = i, 0
        else:
            gap += 1
            if gap > 3:    # 0.75 m without foliage ends the crown
                break
    return floor_h + low * 0.25


def outline(h, dx, dz, base, top):
    """Radius at NLEV heights: per azimuth sector the 95th percentile distance,
    from the returns INSIDE the level only (no vertical widening: a wider window
    takes the widest part of a tapering end and squares the shape)."""
    step = (top - base) / NLEV
    lv = np.clip(((h - base) / step).astype(int), 0, NLEV - 1)
    d = np.hypot(dx, dz)
    sec = ((np.arctan2(dz, dx) + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
    key = lv * NSEC + sec
    o = np.lexsort((d, key))
    ds = d[o]
    cnt = np.bincount(key, minlength=NLEV * NSEC)
    start = np.cumsum(cnt) - cnt
    has = cnt > 0
    pos = start[has] + 0.95 * (cnt[has] - 1)
    lo = pos.astype(int)
    hi = np.minimum(lo + 1, start[has] + cnt[has] - 1)
    flat = np.full(NLEV * NSEC, np.nan)
    flat[has] = ds[lo] + (pos - lo) * (ds[hi] - ds[lo])
    sectors = flat.reshape(NLEV, NSEC)
    n = cnt.reshape(NLEV, NSEC).sum(1)
    filled = has.reshape(NLEV, NSEC).sum(1)
    sectors[n < 6] = np.nan
    empty = np.where(n >= 6, 1 - filled / NSEC, np.nan)
    # an empty sector is a real hole when the slice is well sampled and a
    # sampling miss when it is not: count it by that weight (no threshold)
    w = np.minimum(n / (4 * NSEC), 1.0)
    good = (n >= 6) & (filled >= 4)
    total = np.where(np.isfinite(sectors), sectors, 0).sum(1)
    rad = np.where(good, total / np.maximum(filled + w * (NSEC - filled), 1e-9), np.nan)
    spread = np.full(NLEV, np.nan)
    for i in np.nonzero(good)[0]:
        v = sectors[i][np.isfinite(sectors[i])]
        spread[i] = v.std() / max(v.mean(), 1e-6)
    return rad, spread, empty, sectors


def levels_widened(h, dx, dz, base, top):
    """Levels measurable with a >= 0.5 m window. Only the 'no_outline' rejection
    rule uses it, so the sample of trees does not depend on the estimator."""
    d_sec = ((np.arctan2(dz, dx) + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
    step = (top - base) / NLEV
    half = max(step / 2, 0.25)
    n = 0
    for i in range(NLEV):
        c = base + (i + 0.5) * step
        m = (h >= c - half) & (h <= c + half)
        n += int(m.sum() >= 6 and len(np.unique(d_sec[m])) >= 4)
    return n


def fill(rad):
    ti = (np.arange(NLEV) + .5) / NLEV
    good = np.isfinite(rad)
    return np.interp(ti, ti[good], rad[good])


# ---------------------------------------------------------------- forward model
# The estimator does not read a shape back unchanged. So each candidate shape is
# turned into synthetic returns with a measured tree's own return count per level,
# size and depth, and read by the SAME base, top and outline code. The fit picks
# the shape whose READING matches the reading of the real crowns.
W_GRID = np.round(np.arange(0.15, 0.751, 0.05), 3)
P_GRID = (0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.3, 2.7, 3.2, 4.0)
GRID = [(float(w), a, b) for w in W_GRID for a in P_GRID for b in P_GRID]


def synth_read(shape_list, level_points, base, height, radius, seed, jitter=0.0, shell=0.0):
    """-> readings (shapes, NLEV) as radius share, max radius read / true, base shift in crown depths"""
    rng = np.random.default_rng(seed)
    lv = np.repeat(np.arange(NLEV), level_points)
    n = len(lv)
    t = (lv + rng.random(n)) / NLEV
    u = np.sqrt(shell * shell + (1 - shell * shell) * rng.random(n))
    th = rng.random(n) * 2 * np.pi
    if jitter:          # an uneven crown: lobes by azimuth and height
        u = u * (1 + jitter * np.sin(3 * th + rng.uniform(0, 6)) + jitter * np.sin(6 * np.pi * t + rng.uniform(0, 6)) * np.cos(th + rng.uniform(0, 6)))
    h = base + t * (height - base)
    top = float(np.percentile(h, 99.7))
    cos, sin = np.cos(th) * u * radius, np.sin(th) * u * radius
    out = np.zeros((len(shape_list), NLEV), np.float32)
    k, shift = np.zeros(len(shape_list), np.float32), np.zeros(len(shape_list), np.float32)
    for g, (w, pb, pt) in enumerate(shape_list):
        pr = profile(t, w, pb, pt)
        x, z = cos * pr, sin * pr
        b = crown_base(h, x, z, 0.0, 0.0, base)
        b = base if b is None else b
        m = (h >= b - 0.125) & (h <= top + 0.25)
        rad = fill(outline(h[m], x[m], z[m], b, top)[0])
        out[g] = rad / rad.max()
        k[g] = rad.max() / radius
        shift[g] = (b - base) / (height - base)
    return out, k, shift


def forward_tree(args):
    treeid, level_points, base, height, radius, shapes = args
    return treeid, synth_read(shapes, level_points, base, height, radius, treeid)


def forward_args(r, shapes):
    return (r['treeid'], r['level_points'], r['base'], r['height'], max(r['radius_m']), shapes)


def measure_tree(t, A, cover, others, rng_thin=None):
    """A: the area's arrays. others: (k, 2) of other listed trees near."""
    tx, tz = t['x'], t['z']
    i0, i1 = np.searchsorted(A['x'], [tx - WIN, tx + WIN])
    sel = i0 + np.nonzero(np.abs(A['z'][i0:i1] - tz) < WIN)[0]
    if len(sel) < MIN_POINTS:
        return 'no_crown', None
    x, z, y, hag = A['x'][sel], A['z'][sel], A['y'][sel], A['hag'][sel]
    cls, rn, nr = A['cls'][sel], A['rn'][sel], A['nr'][sel]
    wire, hard = A['wire'][sel], A['hard'][sel]
    if rng_thin:     # thinning experiment: keep whole pulses
        key = (A['gps'][sel] * 1e6).astype(np.int64)
        keep = ((key * 2654435761) % 997) < 997 // rng_thin
        sel, x, z, y, hag, cls, rn, nr, wire, hard = (v[keep] for v in (sel, x, z, y, hag, cls, rn, nr, wire, hard))
    n = int(2 * WIN / CELL)
    ox, oz = tx - WIN, tz - WIN
    ix = np.clip(((x - ox) / CELL).astype(int), 0, n - 1)
    iz = np.clip(((z - oz) / CELL).astype(int), 0, n - 1)
    cell = iz * n + ix
    g0 = A['g0']
    jj = (((np.arange(n) + .5) * CELL + oz - g0[1]) / CELL).astype(int)
    ii = (((np.arange(n) + .5) * CELL + ox - g0[0]) / CELL).astype(int)
    fpw = A['fp'][np.ix_(np.clip(jj, 0, A['fp'].shape[0] - 1), np.clip(ii, 0, A['fp'].shape[1] - 1))]
    infp = fpw.ravel()[cell]
    veg = (hag >= FLOOR) & (hag < 50) & (cls == 1)
    cand = veg & ~wire & ~hard & ~infp
    # canopy: foliage cells off the footprints
    top = np.zeros(n * n)
    np.maximum.at(top, cell[cand], hag[cand])
    cnt = np.bincount(cell[cand], minlength=n * n)
    chm = smooth_canopy(cnt.reshape(n, n), top.reshape(n, n))
    L = segment(chm)
    yy, xx = np.mgrid[0:n, 0:n]
    cxg, czg = ox + (xx + .5) * CELL, oz + (yy + .5) * CELL
    dist = np.hypot(cxg - tx, czg - tz)
    near = Counter(L[(dist <= 1.5) & (L >= 0)].tolist())
    cands = [k for k, _ in near.most_common()] or [k for k in np.unique(L[(dist <= MATCH_M) & (L >= 0)]).tolist()]
    choices = []
    for k in cands:
        m = L == k
        d = math.hypot(cxg[m].mean() - tx, czg[m].mean() - tz)
        if m.sum() * CELL * CELL >= MIN_AREA and d <= MATCH_M:
            choices.append((near.get(k, 0), -d, k, int(m.sum())))
    if not choices:
        return 'no_crown', None
    choices.sort(reverse=True)
    k = choices[0][2]
    seg = L == k
    for other in cands:
        if other != k and near.get(other, 0) >= 3 and (L == other).sum() >= 0.5 * seg.sum():
            return 'ambiguous', None
    # drop the low fringe: cells under a quarter of the crown's height (shrubs, fences)
    htop0 = np.percentile(chm[seg], 98)
    seg &= chm >= max(FLOOR, 0.25 * htop0)
    if seg.sum() * CELL * CELL < MIN_AREA:
        return 'no_crown', None
    if len(others):
        oi = ((others[:, 0] - ox) / CELL).astype(int)
        oj = ((others[:, 1] - oz) / CELL).astype(int)
        ok = (oi >= 0) & (oj >= 0) & (oi < n) & (oj < n)
        cx0, cz0 = cxg[seg].mean(), czg[seg].mean()
        req = math.sqrt(seg.sum() * CELL * CELL / math.pi)
        if (seg[oj[ok], oi[ok]] & (np.hypot(others[ok, 0] - cx0, others[ok, 1] - cz0) < 0.8 * req)).any():
            return 'two_listed', None
    grow = dilate(dilate(seg))
    if not cover.has(cxg[grow], czg[grow]).all():
        return 'edge', None
    # outline over footprints (the canopy was cut there, so look one cell round)
    ring = dilate(seg)
    if (ring & fpw).sum() / max(ring.sum(), 1) > FOOTPRINT_MAX:
        return 'building', None
    own = dilate(seg) & ((L == k) | (L < 0))
    inown = own.ravel()[cell]
    nveg = max((inown & veg & ~infp).sum(), 1)
    if (inown & veg & ~infp & hard).sum() / nveg > HARD_MAX:
        return 'hard', None
    if (inown & veg & ~infp & wire).sum() / nveg > WIRE_MAX:
        return 'wire', None
    pm = inown & cand
    if pm.sum() < MIN_POINTS:
        return 'few_points', None
    multi = float((nr[pm] > 1).mean())
    if multi < MULTI_MIN:
        return 'not_foliage', None
    cx, cz = float(cxg[seg].mean()), float(czg[seg].mean())
    gj, gi = int(cz - g0[1]), int(cx - g0[0])
    g = A['g']
    ground = float(np.median(g[max(gj - 1, 0):gj + 2, max(gi - 1, 0):gi + 2]))
    px, pz, ph = x[pm], z[pm], y[pm] - ground
    height = float(np.percentile(ph, 99.7))
    floor_h = float(np.percentile(ph - hag[pm], 50)) + FLOOR     # the floor, above the trunk's ground
    base = crown_base(ph, px, pz, cx, cz, floor_h)
    if base is None or height < MIN_HEIGHT or height - base < MIN_DEPTH:
        return 'too_small', None
    ev = np.linalg.eigvalsh(np.cov(np.stack([cxg[seg], czg[seg]])))
    elong = math.sqrt(max(ev[1], 1e-9) / max(ev[0], 1e-9))
    if elong > MAX_ELONG:
        return 'elongated', None
    # rim contact with other canopy, at crown height
    level = base + 0.25 * (height - base)
    rim = seg & dilate(~seg)
    other = (chm >= level) & ~seg
    touch = rim & (chm >= level) & dilate(other)
    contact = float(touch.sum() / max(rim.sum(), 1))
    if contact > CONTACT_MAX:
        return 'merged', None

    body = (ph >= base - 0.125) & (ph <= height + 0.25)
    bx, bz, bh = px[body], pz[body], ph[body]
    if levels_widened(bh, bx - cx, bz - cz, base, height) < 12:
        return 'no_outline', None
    rad, spread, empty, sectors = outline(bh, bx - cx, bz - cz, base, height)
    if np.isfinite(rad).sum() < 2:
        return 'no_outline', None
    rad = fill(rad)
    rmax = float(rad.max())
    # what the drawing needs: the silhouette seen from the south, both sides
    ang_s = (np.arange(NSEC) + .5) / NSEC * 2 * np.pi - np.pi
    sec0 = np.nan_to_num(sectors)
    east = (sec0 * np.maximum(np.cos(ang_s), 0)).max(1)
    west = (sec0 * np.maximum(-np.cos(ang_s), 0)).max(1)
    first = rn[pm][body] == 1
    rad1 = outline(bh[first], bx[first] - cx, bz[first] - cz, base, height)[0]
    half_ok = np.isfinite(rad1[:NLEV // 2])
    lower_first = float(np.mean(rad1[:NLEV // 2][half_ok] / np.maximum(rad[:NLEV // 2][half_ok], .1))) if half_ok.sum() >= 4 else None
    # envelope seen from above: 24 sectors, all heights
    d = np.hypot(bx - cx, bz - cz)
    s24 = ((np.arctan2(bz - cz, bx - cx) + np.pi) / (2 * np.pi) * 24).astype(int) % 24
    env = np.full(24, np.nan)
    for s in range(24):
        v = d[s24 == s]
        if len(v) >= 3:
            env[s] = np.percentile(v, 95)
    if np.isfinite(env).sum() < 16:
        return 'no_outline', None
    env = np.where(np.isfinite(env), env, np.nanmean(env))
    R = float(env.mean())
    F = np.fft.rfft(env) / 24
    harm = (2 * np.abs(F[1:7]) / F[0].real).tolist()
    # where returns stand, centre outwards (share of returns per radius band)
    lvl = np.clip(((bh - base) / (height - base) * NLEV).astype(int), 0, NLEV - 1)
    rho = d / np.maximum(rad[lvl], 0.3)
    edges = [0, .2, .4, .6, .8, 1.0, 9]
    radial = (np.histogram(rho, edges)[0] / len(rho)).tolist()
    sec12 = ((np.arctan2(bz - cz, bx - cx) + np.pi) / (2 * np.pi) * NSEC).astype(int) % NSEC
    srad = sectors[lvl, sec12]
    srad = np.where(np.isfinite(srad), srad, rad[lvl])
    rho_s = d / np.maximum(srad, 0.3)
    radial_sector = (np.histogram(rho_s, edges)[0] / len(rho_s)).tolist()
    late = rn[pm][body] > 1
    radial_late = (np.histogram(rho[late], edges)[0] / max(late.sum(), 1)).tolist()
    level_points = np.bincount(lvl, minlength=NLEV)
    vert = (level_points / len(lvl)).tolist()

    # ---- pulses through the outline, seen from above
    gps = A['gps'][sel]
    src = A['src'][sel]
    o = np.lexsort((rn, gps, src))
    start = np.nonzero(np.concatenate([[True], (gps[o][1:] != gps[o][:-1]) | (src[o][1:] != src[o][:-1])]))[0]
    end = np.concatenate([start[1:], [len(o)]]) - 1
    f, l = o[start], o[end]
    dy = y[f] - y[l]
    slope = {}
    psrc = src[f]
    for s in np.unique(psrc):
        m = (psrc == s) & (dy > 3)
        slope[s] = (np.median((x[l][m] - x[f][m]) / dy[m]), np.median((z[l][m] - z[f][m]) / dy[m])) if m.sum() >= 10 else (0.0, 0.0)
    sx = np.zeros(len(f))
    sz = np.zeros(len(f))
    for s, (a, b) in slope.items():
        sx[psrc == s], sz[psrc == s] = a, b
    ym = ground + base + 0.5 * (height - base)
    mx = x[f] + sx * (y[f] - ym)
    mz = z[f] + sz * (y[f] - ym)
    qi = ((mx - ox) / CELL).astype(int)
    qj = ((mz - oz) / CELL).astype(int)
    ok = (qi >= 0) & (qj >= 0) & (qi < n) & (qj < n)
    ins = np.zeros(len(f), bool)
    ins[ok] = seg[qj[ok], qi[ok]]
    core = ins & (np.hypot(mx - cx, mz - cz) < 0.7 * R)
    ymax = np.maximum.reduceat((y - ground)[o], start)
    reaches = (np.minimum.reduceat(hag[o], start) < 0.5)
    ang = np.abs(A['ang'][sel][f].astype(float))

    def share(m, cond):
        return float(cond[m].mean()) if m.sum() >= 20 else None
    # a pulse through the outline with no crown return got through, whether it
    # then hit the ground, a car or a stair
    gap = share(ins, ymax < base - 0.5)
    gap_core = share(core, ymax < base - 0.5)
    gap_to_ground = share(ins, reaches & (ymax < base - 0.5))
    below = share(ins, np.minimum.reduceat((y - ground)[o], start) < base)
    # ---- underside: the base seen by first returns only, and by steep / slant pulses
    def base_of(m):
        if m.sum() < 80:
            return None
        return crown_base(ph[m], px[m], pz[m], cx, cz, floor_h)
    pang = np.abs(A['ang'][sel][pm].astype(float))
    base_first = base_of(rn[pm] == 1)
    base_late = base_of(rn[pm] > 1)
    base_nadir = base_of(pang <= 7)
    base_slant = base_of(pang >= 13)
    w_max = 2 * rmax
    rec = dict(
        treeid=t['treeid'], species=t['sp'], habit=t['habit'], listed=t['listed'], dbh_in=t['dbh'], persistence=t['phen'],
        x=round(cx, 2), z=round(cz, 2), offset_east=round(cx - tx, 2), offset_south=round(cz - tz, 2),
        height=round(height, 2), base=round(base, 2), base_over_height=round(base / height, 3), base_censored=bool(base <= floor_h + 0.26),
        width=round(2 * R, 2), width_over_height=round(2 * R / height, 3), outline_width=round(w_max, 2),
        outline_width_over_height=round(w_max / height, 3), radius_m=[round(float(v), 2) for v in rad],
        radius_share=[round(float(v / rmax), 3) for v in rad],
        sector_spread=round(float(np.nanmean(spread)), 3), sector_spread_by_level=[None if not np.isfinite(v) else round(float(v), 3) for v in spread],
        empty_sectors=round(float(np.nanmean(empty)), 3),
        lobe_amplitude=round(float(math.sqrt(sum(a * a for a in harm[1:]))), 3), squeeze_n1=round(harm[0], 3), harmonics_n1_6=[round(float(a), 3) for a in harm],
        radial_share=[round(float(v), 3) for v in radial], radial_share_later_returns=[round(float(v), 3) for v in radial_late],
        radial_share_of_sector_radius=[round(float(v), 3) for v in radial_sector],
        vertical_share=[round(float(v), 4) for v in vert],
        level_points=[int(v) for v in level_points], gap_to_ground=None if gap_to_ground is None else round(gap_to_ground, 3),
        gap=None if gap is None else round(gap, 3), gap_core=None if gap_core is None else round(gap_core, 3),
        pulses=int(ins.sum()), below_base=None if below is None else round(below, 3),
        points=int(body.sum()), pulse_density=round(float(ins.sum() / max(seg.sum() * CELL * CELL, 1)), 1),
        multi_share=round(multi, 3), contact=round(contact, 3), elongation=round(elong, 2),
        scan_angle=round(float(np.median(ang[ins])) if ins.any() else 0.0, 1),
        lower_radius_first_over_all=None if lower_first is None else round(lower_first, 3),
        side_east=[round(float(v), 2) for v in east], side_west=[round(float(v), 2) for v in west],
        base_first_over_height=None if base_first is None else round(base_first / height, 3),
        base_later_over_height=None if base_late is None else round(base_late / height, 3),
        base_nadir_over_height=None if base_nadir is None else round(base_nadir / height, 3),
        base_slant_over_height=None if base_slant is None else round(base_slant / height, 3),
    )
    pts = None
    if not rng_thin:
        # side view: everything in the crown's plan cells, trunk and ground included
        vm = inown & ~infp
        pts = np.stack([x[vm] - cx, y[vm] - ground, z[vm] - cz, rn[vm], nr[vm], cls[vm], (wire | hard)[vm]], 1).astype(np.float32)
    return 'kept', (rec, pts)


def measure_area(args):
    info, mine, all_xy, al, out = args
    A = dict(np.load(f'{out}/cache/{info["name"]}.npz'))
    cover = Cover(info['boxes'])
    res, pts = [], {}
    by_species = Counter()
    allx = all_xy[:, 0]
    for t in mine:
        i0, i1 = np.searchsorted(allx, [t['x'] - WIN, t['x'] + WIN])
        o = all_xy[i0:i1]
        o = o[(np.abs(o[:, 1] - t['z']) < WIN) & (o[:, 2] != t['treeid'])][:, :2]
        why, r = measure_tree(t, A, cover, o)
        if why == 'kept':
            rec, p = r
            rec['area'] = info['name']
            rec['full_density'] = info['full']
            d = t['dbh']
            pred = None if d is None else allometry_height(al, t['eq'], d * 2.54)
            rec['allometry_height'] = None if pred is None else round(pred, 1)
            if pred is not None and (rec['height'] > H_HI[0] * pred + H_HI[1] or rec['height'] < H_LO * pred):
                why = 'height_dbh'
                by_species[(t['sp'], why)] += 1
            else:
                pts[t['treeid']] = p
                if info['full']:      # the thinning experiment
                    w2, r2 = measure_tree(t, A, cover, o, rng_thin=6)
                    rec['thinned'] = None if w2 != 'kept' else {k: r2[0][k] for k in ('height', 'base_over_height', 'width_over_height', 'gap', 'radius_share', 'sector_spread', 'lobe_amplitude', 'pulse_density')}
                res.append(rec)
        if why != 'kept':
            pts.setdefault('_why', Counter())[why] += 1
            if why != 'height_dbh':
                by_species[(t['sp'], why)] += 1
    why = pts.pop('_why', Counter())
    times = A['times'].tolist()
    pts['_by_species'] = by_species
    return info['name'], res, why, pts, times


# ---------------------------------------------------------------- statistics and fits
def profile(t, w, pb, pt):
    t = np.asarray(t, float)
    low = t < w
    u = np.where(low, 0.9 * (w - t) / max(w, 1e-6), (t - w) / max(1 - w, 1e-6))
    p = np.where(low, pb, pt)
    return np.maximum(1 - np.minimum(u, 1) ** p, 0) ** (1 / p)


def fit(outline_share):
    """least squares of s * profile(t) to the outline (s: the free scale)."""
    ti = (np.arange(NLEV) + .5) / NLEV
    r = np.asarray(outline_share)
    ps = np.round(np.arange(0.5, 6.01, 0.1), 2)
    best = (1e9,)
    for w in np.round(np.arange(0.10, 0.851, 0.025), 3):
        low = ti < w
        cb = profile(ti[None, :], w, ps[:, None], ps[:, None])
        a = cb[:, low]                       # ps x nlow
        b = cb[:, ~low]                      # ps x nhigh
        aa, ar = (a * a).sum(1), a @ r[low]
        bb, br = (b * b).sum(1), b @ r[~low]
        s = (ar[:, None] + br[None, :]) / np.maximum(aa[:, None] + bb[None, :], 1e-9)
        e = (r * r).sum() - 2 * s * (ar[:, None] + br[None, :]) + s * s * (aa[:, None] + bb[None, :])
        i, j = np.unravel_index(np.argmin(e), e.shape)
        if e[i, j] < best[0]:
            best = (float(e[i, j]), float(w), float(ps[i]), float(ps[j]), float(s[i, j]))
    e, w, pb, pt, s = best
    res = r - s * profile(ti, w, pb, pt)
    return dict(widest=w, bottom_p=pb, top_p=pt, scale=round(s, 3), rmse=round(float(np.sqrt((res ** 2).mean())), 4), max_error=round(float(np.abs(res).max()), 3),
                at_limit=[n for n, v, lo, hi in (('widest', w, .1, .85), ('bottom_p', pb, .5, 6), ('top_p', pt, .5, 6)) if v <= lo + 1e-9 or v >= hi - 1e-9])


def engine_error(outline_share, prof):
    ti = (np.arange(NLEV) + .5) / NLEV
    r = np.asarray(outline_share)
    m = profile(ti, prof['widest'], prof['bottom_p'], prof['top_p'])
    s = float(m @ r / (m @ m))
    return dict(rmse=round(float(np.sqrt(((r - s * m) ** 2).mean())), 4), max_error=round(float(np.abs(r - s * m).max()), 3), scale=round(s, 3))


def best_shape(obs, syn):
    """obs (16,), syn (shapes, 16): free scale least squares -> index, rmse per shape, scales"""
    s = (syn @ obs) / (syn * syn).sum(1)
    e = np.sqrt(((obs[None, :] - s[:, None] * syn) ** 2).mean(1))
    return int(e.argmin()), e, s


def forward_fit(M, F, boot=200, seed=7):
    """M (trees, 16) readings of real crowns, F (trees, shapes, 16) readings of the grid's shapes"""
    obs = np.median(M, 0)
    obs = obs / obs.max()
    syn = np.median(F, 0)
    syn = syn / syn.max(1, keepdims=True)
    i, e, s = best_shape(obs, syn)
    near = np.array(GRID)[e <= e[i] + 0.008]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(boot):
        j = rng.integers(0, len(M), len(M))
        o = np.median(M[j], 0)
        y = np.median(F[j], 0)
        draws.append(GRID[best_shape(o / o.max(), y / y.max(1, keepdims=True))[0]])
    lo, hi = np.percentile(draws, [5, 95], 0)
    w, pb, pt = GRID[i]
    res = obs - s[i] * syn[i]
    names = ('widest', 'bottom_p', 'top_p')
    fit_ = dict(widest=w, bottom_p=pb, top_p=pt, scale=round(float(s[i]), 3), rmse=round(float(e[i]), 4), max_error=round(float(np.abs(res).max()), 3),
                bootstrap_90={n: [round(float(lo[k]), 2), round(float(hi[k]), 2)] for k, n in enumerate(names)},
                within_rmse_plus_0008={n: [round(float(near[:, k].min()), 2), round(float(near[:, k].max()), 2)] for k, n in enumerate(names)},
                at_limit=[n for n, v, g in (('widest', w, W_GRID), ('bottom_p', pb, P_GRID), ('top_p', pt, P_GRID)) if v <= min(g) or v >= max(g)])
    return fit_, i, syn[i], obs


def waist_depth(o):
    o = np.asarray(o)
    return float(max(min(o[:i].max(), o[i + 1:].max()) - o[i] for i in range(1, len(o) - 1)))


def q(vals, nd=3):
    v = np.array([a for a in vals if a is not None], float)
    if not len(v):
        return None
    a, b, c = np.percentile(v, [25, 50, 75])
    return dict(q25=round(float(a), nd), median=round(float(b), nd), q75=round(float(c), nd), n=int(len(v)))


SCALARS = ['height', 'base_over_height', 'width_over_height', 'outline_width_over_height', 'width', 'gap', 'gap_core', 'gap_to_ground', 'sector_spread', 'lobe_amplitude', 'squeeze_n1', 'empty_sectors', 'multi_share', 'dbh_in']


def group_stats(rows, present, fwd, extra):
    s = {'trees': len(rows), 'full_density_trees': sum(r['full_density'] for r in rows), 'base_censored': sum(r['base_censored'] for r in rows),
         'areas': dict(Counter(r['area'] for r in rows))}
    for k in SCALARS:
        s[k] = q([r[k] for r in rows])
    M = np.array([r['radius_share'] for r in rows])
    med = np.median(M, 0)
    s['outline'] = {'t': [round((i + .5) / NLEV, 4) for i in range(NLEV)], 'median': (med / med.max()).round(3).tolist(),
                    'q25': (np.percentile(M, 25, 0) / med.max()).round(3).tolist(), 'q75': (np.percentile(M, 75, 0) / med.max()).round(3).tolist(),
                    'mean': (M.mean(0) / M.mean(0).max()).round(3).tolist(), 'median_peak_before_rescale': round(float(med.max()), 3)}
    F = np.stack([fwd[r['treeid']][0] for r in rows])
    s['fit'], i, read, obs = forward_fit(M, F[:, :len(GRID)])
    s['fit_of_raw_reading (biased, do not use)'] = fit(med / med.max())
    per = []
    for k, r in enumerate(rows):
        j, e, _ = best_shape(np.asarray(r['radius_share']), F[k, :len(GRID)])
        per.append(dict(widest=GRID[j][0], bottom_p=GRID[j][1], top_p=GRID[j][2], rmse=float(e[j])))
    s['per_tree_fit'] = {k: q([p[k] for p in per]) for k in ('widest', 'bottom_p', 'top_p', 'rmse')}
    # the real outline with the estimator's distortion taken out
    ti = (np.arange(NLEV) + .5) / NLEV
    true_fit = profile(ti, s['fit']['widest'], s['fit']['bottom_p'], s['fit']['top_p'])
    k_ = true_fit / np.maximum(s['fit']['scale'] * read, 0.05)
    peak = float((obs * k_).max())
    s['outline_true'] = {'t': s['outline']['t'], 'median': (obs * k_ / peak).round(3).tolist(),
                         'q25': (np.array(s['outline']['q25']) * k_ / peak).round(3).tolist(), 'q75': (np.array(s['outline']['q75']) * k_ / peak).round(3).tolist(),
                         'formula_scale': round(1 / peak, 3)}
    reads = float(np.median([fwd[r['treeid']][1][i] for r in rows]))
    s['max_radius_read_over_true'] = round(reads, 3)
    s['profile_width_over_height'] = {k: (v if k == 'n' else round(v / reads, 3)) for k, v in s['outline_width_over_height'].items()}
    s['waist_depth_of_median'] = round(waist_depth(med / med.max()), 3)
    s['trees_with_waist_over_0.12'] = round(float(np.mean([waist_depth(r['radius_share']) > 0.12 for r in rows])), 3)
    s['formula_follows'] = bool(s['fit']['rmse'] <= 0.05 and s['fit']['max_error'] <= 0.12 and s['waist_depth_of_median'] <= 0.08)
    if present:
        p = present['profile']
        j = len(GRID) + extra.index((p['widest'], p['bottom_p'], p['top_p']))
        y = np.median(F[:, j], 0)
        y = y / y.max()
        sc = float(y @ obs / (y @ y))
        s['present_profile'] = p
        s['present_error'] = dict(rmse=round(float(np.sqrt(((obs - sc * y) ** 2).mean())), 4), max_error=round(float(np.abs(obs - sc * y).max()), 3), scale=round(sc, 3))
        s['present_error_against_raw_reading (not like for like)'] = engine_error(med / med.max(), p)
        s['present_base'] = present.get('base')
        s['present_aspect'] = present.get('aspect')
    for k in ('radial_share', 'radial_share_later_returns', 'radial_share_of_sector_radius', 'vertical_share'):
        s[k] = np.mean([r[k] for r in rows], 0).round(4).tolist()
    # returns per unit of plan annulus, bands 0-.2 ... .8-1 of the sector radius (outermost = 1)
    a = np.array(s['radial_share_of_sector_radius'][:5]) / np.diff(np.array([0, .2, .4, .6, .8, 1.0]) ** 2)
    s['radial_density_relative'] = (a / a.max()).round(3).tolist()
    return s


def bias_report(rows):
    b = {}

    def diff(a, c, sel=None):
        return q([r[a] - r[c] for r in (sel or rows) if r.get(a) is not None and r.get(c) is not None])
    b['base_first_returns_only_minus_all (share of height)'] = diff('base_first_over_height', 'base_over_height')
    b['base_later_returns_only_minus_all (share of height)'] = diff('base_later_over_height', 'base_over_height')
    b['base_slant_13deg_plus_minus_nadir_7deg_minus (same tree)'] = diff('base_slant_over_height', 'base_nadir_over_height')
    b['share_of_pulses_through_the_outline_that_get_below_the_crown_base'] = q([r['below_base'] for r in rows])
    b['lower_half_radius_first_returns_over_all_returns (same tree)'] = q([r['lower_radius_first_over_all'] for r in rows])
    for label, sel in (('censored_at_floor', True), ('seen_above_floor', False)):
        b['base_over_height_' + label] = q([r['base_over_height'] for r in rows if r['base_censored'] == sel])
    b['median_abs_scan_angle_deg'] = q([r['scan_angle'] for r in rows])
    b['base_censored_at_2.2m_floor (share of kept trees)'] = round(sum(r['base_censored'] for r in rows) / len(rows), 3)
    b['multi_return_share'] = q([r['multi_share'] for r in rows])
    th = [r for r in rows if r.get('thinned')]
    if th:
        t = {'trees': len(th), 'what': 'full-density trees measured again from 1/6 of their pulses (about the park areas\' density); values are thinned minus full',
             'full_pulse_density_per_m2': q([r['pulse_density'] for r in th], 1), 'thinned_pulse_density_per_m2': q([r['thinned']['pulse_density'] for r in th], 1)}
        for k in ('height', 'base_over_height', 'width_over_height', 'gap', 'sector_spread', 'lobe_amplitude'):
            t[k] = q([r['thinned'][k] - r[k] for r in th if r[k] is not None and r['thinned'][k] is not None])
        t['outline_share_by_level'] = np.median([np.subtract(r['thinned']['radius_share'], r['radius_share']) for r in th], 0).round(3).tolist()
        b['thinning'] = t
    # base against how opaque the crown is
    v = [(r['below_base'], r['base_over_height']) for r in rows if r['below_base'] is not None]
    if len(v) > 20:
        x, y = np.array(v).T
        b['correlation_base_over_height_with_pulse_penetration'] = round(float(np.corrcoef(x, y)[0, 1]), 3)
        k = np.quantile(x, [1 / 3, 2 / 3])
        b['base_over_height_by_penetration_third (dense, middle, open)'] = [round(float(np.median(y[x <= k[0]])), 3), round(float(np.median(y[(x > k[0]) & (x <= k[1])])), 3), round(float(np.median(y[x > k[1]])), 3)]
    first = np.mean([r['vertical_share'] for r in rows], 0)
    b['share_of_returns_in_lowest_quarter_of_crown_depth'] = round(float(first[:4].sum()), 3)
    b['share_of_returns_in_top_quarter_of_crown_depth'] = round(float(first[-4:].sum()), 3)
    return b


# ---------------------------------------------------------------- pictures
def font(sz):
    for p in ('/System/Library/Fonts/Supplemental/Arial.ttf', '/System/Library/Fonts/Helvetica.ttc'):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def outlines_png(path, species):
    W, H, cols = 420, 470, 4
    rows = (len(species) + cols - 1) // cols
    im = Image.new('RGB', (W * cols, H * rows + 56), 'white')
    d = ImageDraw.Draw(im)
    f, fs = font(17), font(13)
    d.text((14, 8), 'Crown outlines, estimator distortion removed: median (black), quartile band (grey); thin grey line = the raw reading; t = 0 crown base, 1 top', font=f, fill='black')
    d.text((14, 30), 'blue dashed: fitted formula    red: present habit profile (scaled to the data); rmse of both is on readings, like for like', font=f, fill=(150, 30, 30))
    ti = (np.arange(NLEV) + .5) / NLEV
    fine = np.linspace(0, 1, 121)
    for n, (name, s) in enumerate(species):
        ox, oy = n % cols * W, n // cols * H + 56
        cx, base, sy, sx = ox + W // 2, oy + 410, 320, 150

        def pt(r, t, side):
            return (cx + side * r * sx, base - t * sy)
        d.text((ox + 12, oy + 6), f'{name}  (n={s["trees"]})', font=f, fill='black')
        ft = s['fit']
        d.text((ox + 12, oy + 28), f'fit w {ft["widest"]:.2f} pb {ft["bottom_p"]:.1f} pt {ft["top_p"]:.1f} rmse {ft["rmse"]:.3f}', font=fs, fill=(30, 60, 170))
        if 'present_profile' in s:
            p = s['present_profile']
            d.text((ox + 12, oy + 45), f'now w {p["widest"]:.2f} pb {p["bottom_p"]:.1f} pt {p["top_p"]:.1f} rmse {s["present_error"]["rmse"]:.3f}', font=fs, fill=(170, 30, 30))
        o = s['outline_true']
        lowh = base - s['fit']['widest'] * sy
        d.rectangle([cx - sx - 20, lowh, cx + sx + 20, base], fill=(250, 240, 214))
        d.text((cx - 72, base - 16), 'below widest: method-dependent', font=fs, fill=(140, 100, 20))
        for side in (-1, 1):
            poly = [pt(min(r, 1.35), t, side) for r, t in zip(o['q75'], ti)] + [pt(min(r, 1.35), t, side) for r, t in zip(o['q25'][::-1], ti[::-1])]
            d.polygon(poly, fill=(212, 212, 212))
        for side in (-1, 1):
            d.line([pt(r, t, side) for r, t in zip(s['outline']['median'], ti)], fill=(140, 140, 140), width=1)
            d.line([pt(r, t, side) for r, t in zip(o['median'], ti)], fill='black', width=3)
            c = o['formula_scale'] * profile(fine, ft['widest'], ft['bottom_p'], ft['top_p'])
            seg = [pt(r, t, side) for r, t in zip(c, fine)]
            for i in range(0, len(seg) - 1, 6):
                d.line(seg[i:i + 4], fill=(30, 80, 200), width=2)
            if 'present_profile' in s:
                p = s['present_profile']
                m_ = profile(ti, p['widest'], p['bottom_p'], p['top_p'])
                c = float(m_ @ np.array(o['median']) / (m_ @ m_)) * profile(fine, p['widest'], p['bottom_p'], p['top_p'])
                d.line([pt(r, t, side) for r, t in zip(c, fine)], fill=(215, 40, 40), width=2)
        d.line([(cx - sx - 20, base), (cx + sx + 20, base)], fill=(120, 120, 120))
        d.line([(cx - sx - 20, base - sy), (cx + sx + 20, base - sy)], fill=(120, 120, 120))
        b, w, g = s['base_over_height'], s['width_over_height'], s['gap']
        d.text((ox + 12, oy + 420), f'base/H {b["median"]:.2f} [{b["q25"]:.2f}-{b["q75"]:.2f}]   width/H {w["median"]:.2f} [{w["q25"]:.2f}-{w["q75"]:.2f}]', font=fs, fill='black')
        d.text((ox + 12, oy + 438), f'H {s["height"]["median"]:.1f} m   gap {g["median"] if g else float("nan"):.2f}', font=fs, fill='black')
    im.save(path)


def examples_png(path, groups, pts):
    W, H = 560, 520
    im = Image.new('RGB', (W * 4, H * ((len(groups) + 1) // 2) + 40), (22, 22, 26))
    d = ImageDraw.Draw(im)
    f, fs = font(16), font(13)
    d.text((12, 8), 'Side views (looking north). Green/yellow = returns from split pulses (dark to bright by height), white = single returns, brown = ground, red = removed (wire/flat). Orange = mean radius and base; cyan = silhouette of the 12 sector radii.', font=f, fill='white')
    for n, (name, trees) in enumerate(groups):
        gx, gy = (n % 2) * W * 2, n // 2 * H + 40
        d.text((gx + 12, gy + 4), name if trees else f'{name}: no kept tree', font=f, fill=(255, 255, 255))
        for m, r in enumerate(trees):
            ox, oy = gx + m * W, gy
            p = pts[r['treeid']]
            span = max(r['height'] + 1.0, r['outline_width'] * 1.25, 6)
            s = min(450 / span, 520 / max(r['outline_width'] * 1.25, 1))
            cx, base = ox + W // 2, oy + H - 30
            order = np.argsort(-p[:, 2])
            step = max(1, len(p) // 9000)
            for x, h, _, rn, nr, cls, out in p[order][::step]:
                u, v = cx + x * s, base - h * s
                if not (ox < u < ox + W - 1 and oy + 44 < v < oy + H - 2):
                    continue
                if out:
                    col = (230, 60, 60)
                elif cls == 2:
                    col = (150, 100, 60)
                elif nr > 1:
                    k = min(max(h / r['height'], 0), 1)
                    col = (int(30 + 200 * k), int(120 + 120 * k), 50)
                else:
                    col = (215, 215, 225)
                d.point((u, v), fill=col)
                d.point((u + 1, v), fill=col)
            ti = (np.arange(NLEV) + .5) / NLEV
            hs = r['base'] + ti * (r['height'] - r['base'])
            for side, key in ((1, 'side_east'), (-1, 'side_west')):
                d.line([(cx + side * rr * s, base - hh * s) for rr, hh in zip(r[key], hs)], fill=(60, 200, 230), width=1)
            for side in (-1, 1):
                d.line([(cx + side * rr * s, base - hh * s) for rr, hh in zip(r['radius_m'], hs)], fill=(255, 140, 0), width=2)
            d.line([(cx - r['outline_width'] / 2 * s, base - r['base'] * s), (cx + r['outline_width'] / 2 * s, base - r['base'] * s)], fill=(255, 140, 0))
            d.line([(ox + 16, base), (ox + 16 + s, base)], fill='white', width=4)
            d.text((ox + 16, base + 6), '1 m', font=fs, fill='white')
            d.text((ox + 12, oy + 24), f'tree {r["treeid"]}  {r["area"]}  H {r["height"]:.1f} m  base {r["base"]:.1f}  width {r["width"]:.1f}  gap {r["gap"]}', font=fs, fill=(200, 200, 210))
    im.save(path)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--lidar', default=REPO + '/external/lidar')
    ap.add_argument('--out', required=True, help='work folder outside the repository')
    ap.add_argument('--data', default=WT, help='folder of the species table and of survey-forms-v1.habits.json')
    ap.add_argument('--jobs', type=int, default=5, help='worker processes (plus this one)')
    ap.add_argument('--fresh', action='store_true', help='rebuild the point caches')
    ap.add_argument('--report-only', action='store_true', help='reuse the measured trees')
    ap.add_argument('--area', action='append', help='only these areas (testing)')
    args = ap.parse_args()
    out = args.out
    os.makedirs(out + '/cache', exist_ok=True)
    trees, habits, al = load_trees(args.data)
    infos = [area_info(p) for p in sorted(glob.glob(args.lidar + '/*')) if os.path.isdir(p)]
    if args.area:
        infos = [i for i in infos if i['name'] in args.area]
    t0 = time.time()
    measured = out + '/cache/measured.pkl'
    if args.report_only:
        with open(measured, 'rb') as fh:
            results, counts, listed_in = pickle.load(fh)
    else:
        # each tree belongs to one area: full-density areas first
        X = np.array([(t['x'], t['z']) for t in trees])
        owner = np.full(len(trees), -1)
        for k, info in sorted(enumerate(infos), key=lambda kv: (not kv[1]['full'], kv[0])):
            c = Cover(info['boxes'])
            owner[(owner < 0) & c.has(X[:, 0], X[:, 1])] = k
        counts = Counter()
        mine = defaultdict(list)
        listed_in = Counter()
        for i, t in enumerate(trees):
            if owner[i] < 0:
                continue
            listed_in[infos[owner[i]]['name']] += 1
            if t['palm']:
                counts['palm'] += 1
            elif t['sp'] is None:
                counts['no_species'] += 1
            else:
                mine[owner[i]].append(t)
        order = np.argsort(X[:, 0])
        all_xy = np.array([(trees[i]['x'], trees[i]['z'], trees[i]['treeid']) for i in order])
        if shutil.disk_usage('/').free < 35e9:
            sys.exit('under 35 GB free: stop')
        ctx = mp.get_context('spawn')
        with ctx.Pool(args.jobs, maxtasksperchild=1) as pool:
            for name in pool.imap_unordered(prep_area, [(i, trees_in(trees, i), out, args.fresh) for i in infos], chunksize=1):
                print('prepared', name, round(time.time() - t0), 's', flush=True)
            results = []
            jobs = [(infos[k], mine[k], all_xy, al, out) for k in mine]
            jobs.sort(key=lambda j: -len(j[1]))
            for res in pool.imap_unordered(measure_area, jobs, chunksize=1):
                print('measured', res[0], len(res[1]), 'kept;', dict(res[2]), round(time.time() - t0), 's', flush=True)
                results.append(res)
        results.sort()
        with open(measured, 'wb') as fh:
            pickle.dump((results, counts, listed_in), fh)

    counts = Counter(counts)
    rows, pts, times, per_area = [], {}, {}, {}
    rej_sp = Counter()
    for name, res, why, p, t in results:
        counts.update(why)
        rows += res
        rej_sp.update(p.pop('_by_species'))
        pts.update(p)
        times[name] = t
        per_area[name] = {'listed': listed_in[name], 'kept': len(res)}
    rows.sort(key=lambda r: (r['species'], r['treeid']))
    total = sum(listed_in.values())

    present = habits['habits']
    by_sp, by_hab = defaultdict(list), defaultdict(list)
    for r in rows:
        by_sp[r['species']].append(r)
        by_hab[r['habit']].append(r)
    extra = sorted({(v['profile']['widest'], v['profile']['bottom_p'], v['profile']['top_p']) for v in present.values() if v.get('profile')})
    shapes = GRID + extra
    t1 = time.time()
    with mp.get_context('spawn').Pool(args.jobs) as pool:
        fwd = {i: v for i, v in pool.imap_unordered(forward_tree, [forward_args(r, shapes) for r in rows], chunksize=4)}
    print('forward model', len(fwd), 'trees', len(shapes), 'shapes', round(time.time() - t1), 's', flush=True)
    habit_stats = {h: (group_stats(v, present[h], fwd, extra) if len(v) >= MIN_SPECIES else {'trees': len(v), 'note': f'fewer than {MIN_SPECIES} trees: no numbers'}) for h, v in sorted(by_hab.items())}
    sp_stats = {}
    for s, v in sorted(by_sp.items(), key=lambda kv: -len(kv[1])):
        h = v[0]['habit']
        if len(v) >= MIN_SPECIES:
            sp_stats[s] = {'habit': h, **group_stats(v, present[h], fwd, extra)}
        else:
            sp_stats[s] = {'habit': h, 'trees': len(v), 'note': f'fewer than {MIN_SPECIES} kept trees: use habit "{h}"' + ('' if 'fit' in habit_stats[h] else ', which also has too few')}
    # by leaf persistence and by density class, as checks
    checks = {}
    for label, sel in (('full_density_areas', [r for r in rows if r['full_density']]), ('park_areas_depth_8', [r for r in rows if not r['full_density']])):
        if sel:
            checks[label] = {'trees': len(sel), **{k: q([r[k] for r in sel]) for k in ('height', 'base_over_height', 'width_over_height', 'gap')}}
    for s, st in sp_stats.items():
        if 'fit' in st:
            a = [r for r in by_sp[s] if r['full_density']]
            b = [r for r in by_sp[s] if not r['full_density']]
            if len(a) >= MIN_SPECIES and len(b) >= MIN_SPECIES:
                checks.setdefault('same_species_full_vs_park', {})[s] = {k: [q([r[k] for r in a]), q([r[k] for r in b])] for k in ('base_over_height', 'width_over_height', 'gap')}
    gps0 = 315964800 + 1e9 - 18
    flown = {n: [time.strftime('%Y-%m-%d', time.gmtime(gps0 + v)) for v in t] for n, t in times.items()}
    bias = bias_report(rows)
    rejected_by_species = {}
    for (name, why_), n_ in rej_sp.items():
        rejected_by_species.setdefault(name, {})[why_] = n_
    for name, st in sp_stats.items():
        st['rejected'] = rejected_by_species.get(name, {})
    off = np.array([(r['offset_east'], r['offset_south']) for r in rows])
    meta = {
        'about': 'Crown shapes of San Francisco street trees measured from airborne lidar. Lengths are true metres; heights above the lidar ground under the crown centre; t = 0 at the crown base, 1 at the top.',
        'source_and_licence': SOURCE,
        'flown': flown,
        'listed_trees_in_areas': total,
        'kept': len(rows),
        'rejected': {k: {'trees': counts.get(k, 0), 'rule': text} for k, text in RULES},
        'per_area': per_area,
        'rejected_by_species': rejected_by_species,
        'list_offset_m (crown centroid minus listed position; east, south)': {'median': np.median(off, 0).round(2).tolist(), 'median_distance': round(float(np.median(np.hypot(*off.T))), 2)},
        'point_filters_and_segmentation': {
            'dropped': 'noise classes 7 and 18; crown returns are class 1 only, >= 2.2 m above the ground under them, off footprints grown 0.5 m',
            'wire': '0.5 m voxels with their 3x3x3 neighbourhood: >= 5 points, middle PCA eigenvalue < 0.03 of the largest and < 0.12 m, longest > 0.2 m: removed',
            'hard': 'same voxels: >= 8 points, > 85 % single returns, smallest eigenvalue < 0.04 of the middle and < 0.06 m; second pass on single returns only (0.7 m voxels, >= 15 points, < 0.02 and < 0.07 m): removed',
            'canopy': '0.5 m cells, watershed from maxima >= 3 m and 1.5 m apart; basins are one crown if the saddle >= 0.8 of the lower peak and the peaks are within max(2.5, 0.3 h + 1) m; cells under a quarter of the crown height dropped',
        },
        'season': 'flown 2023-04-20: deciduous species (plane, ginkgo, sweetgum, plums, cherries, pear) were in early leaf',
        'definitions': {
            'height': '99.7th percentile of crown returns', 'base': 'lowest 0.25 m slice of continuous foliage (>= 12 % of the fullest slice\'s plan cells), never under 2.2 m. This is near the lowest leaf, not the underside of the leaf mass; definition alone moves base/H by about 0.05 (a connected-foliage 2nd percentile reads 0.02-0.07 higher). How much underside is hidden from the air is unknown, so the sign of the bias is not established: carry +/- 0.05',
            'width': 'twice the mean over 24 azimuths of the 95th percentile radius, all heights', 'outline_width': 'twice the largest of the 16 level radii',
            'radius_m': '16 levels base to top: mean over 12 azimuth sectors of the 95th percentile radius of the returns inside the level. A reading, not the true shape: see outline_true and fit', 'radius_share': 'radius_m / its largest',
            'sector_spread': 'std / mean of the sector radii, averaged over levels', 'lobe_amplitude': 'root sum square of azimuth harmonics 2-6 of the envelope over its mean radius (squeeze_n1: harmonic 1, a lopsided crown)',
            'radial_share': 'share of returns in radius bands 0-.2-.4-.6-.8-1-beyond of that level\'s outline radius', 'radial_share_of_sector_radius': 'the same bands against the radius of the level AND azimuth sector', 'radial_density_relative': 'returns per unit plan area in bands 0-1 of the sector radius, largest = 1 (seen from above: the interior is under-counted)', 'vertical_share': 'share of crown returns per level',
            'gap': 'of the pulses whose ray crosses the plan outline at mid crown height, the share with no return above base - 0.5 m (ground, car or stair below)', 'gap_to_ground': 'the same, counting only pulses that reach the ground (reads low)', 'gap_core': 'gap within 0.7 of the crown radius', 'gap_is_not': 'a view from above at about 17 degrees, April leaf, much of it at the rim: NOT a side-view sky share, do not set crown fill or transparency from it',
            'fit': 'forward model: the Volume::profile shape whose synthetic reading (same code, each tree\'s own return count per level, size and depth) best matches the median reading; bootstrap_90 resamples trees. outline_true is the median reading with that shape\'s distortion divided out', 'present_error': 'the present habit profile pushed through the same forward model', 'profile_width_over_height': 'widest level mean radius, corrected for the estimator, times 2, over height: the radius of the Volume formula before lobes. width_over_height (all azimuths, all heights) is the silhouette width: compare a habit\'s aspect with that', 'population': 'crowns that stand apart enough to be segmented: open-grown street crowns, not crowns in a touching row or canopy', 'formula_follows': 'rmse <= 0.05, max error <= 0.12 and no waist deeper than 0.08',
        },
    }
    with open(out + '/crowns.json', 'w') as fh:
        json.dump({'meta': meta, 'underside_bias': bias, 'checks': checks, 'species': sp_stats, 'habits': habit_stats,
                   'trees': [{k: v for k, v in r.items() if k != 'thinned'} for r in rows]}, fh, indent=1)
    cols = [k for k in rows[0] if k != 'thinned']
    lists = {'level_points': NLEV, 'radial_share_of_sector_radius': 6, 'side_east': NLEV, 'side_west': NLEV, 'radius_m': NLEV, 'radius_share': NLEV, 'sector_spread_by_level': NLEV, 'harmonics_n1_6': 6, 'radial_share': 6, 'radial_share_later_returns': 6, 'vertical_share': NLEV}
    with open(out + '/crowns.csv', 'w', newline='') as fh:
        fh.write('# ' + SOURCE['lidar'] + ' | ' + SOURCE['trees'] + '\n')
        w = csv.writer(fh)
        w.writerow([c for k in cols for c in ([f'{k}_{i}' for i in range(lists[k])] if k in lists else [k])])
        for r in rows:
            w.writerow([c for k in cols for c in (r[k] if k in lists else [r[k]])])
    top = [(s, st) for s, st in sp_stats.items() if 'fit' in st][:12]
    outlines_png(out + '/outlines.png', top)
    ten = ['Platanus x hispanica', 'Ficus microcarpa', 'Metrosideros excelsa', 'Prunus cerasifera', 'Lophostemon confertus', 'Magnolia grandiflora',
           'Tristaniopsis laurina', 'Pittosporum undulatum', 'Ginkgo biloba', 'Cupressus macrocarpa']
    groups = []
    for s in ten:
        v = by_sp.get(s, [])
        if v:
            # typical trees, not the prettiest: nearest the species' median outline, full density first
            med = np.median([r['radius_share'] for r in v], 0)
            v = sorted(v, key=lambda r: (not r['full_density'], float(((np.array(r['radius_share']) - med) ** 2).mean())))
        groups.append((s, v[:2]))
    examples_png(out + '/examples.png', groups, pts)

    # ---- text table
    lines = [f'listed in areas {total}, kept {len(rows)}']
    lines += [f'  {k:12s} {counts.get(k, 0):5d}  {t}' for k, t in RULES]
    fm = lambda v: '-' if v is None else f'{v["median"]:.2f} [{v["q25"]:.2f},{v["q75"]:.2f}]'
    head = f'{"name":26s} {"n":>3s} {"H m":>4s} {"width/H (all az)":>17s} {"profile width/H":>17s} {"base/H +-.05":>17s} {"widest [90%]":>17s} {"pb [90%]":>14s} {"pt [90%]":>14s} {"gap from above":>17s} {"rmse":>5s} {"now":>5s} {"waist":>5s} ok'
    for title, group in (('SPECIES', sp_stats), ('HABITS', habit_stats)):
        lines += ['', title, head]
        for s, st in sorted(group.items(), key=lambda kv: -kv[1]['trees']):
            if 'fit' not in st:
                continue
            f_ = st['fit']
            ci = f_['bootstrap_90']
            c = lambda k, d: f'{f_[k]:.{d}f} [{ci[k][0]:.{d}f},{ci[k][1]:.{d}f}]'
            lines.append(f'{s:26s} {st["trees"]:3d} {st["height"]["median"]:4.1f} {fm(st["width_over_height"]):>17s} {fm(st["profile_width_over_height"]):>17s} {fm(st["base_over_height"]):>17s} {c("widest", 2):>17s} {c("bottom_p", 1):>14s} {c("top_p", 1):>14s} '
                         f'{fm(st["gap"]):>17s} {f_["rmse"]:5.3f} {st["present_error"]["rmse"]:5.3f} {st["waist_depth_of_median"]:5.2f} {"y" if st["formula_follows"] else "N"}')
    lines += ['', 'TEN PRIORITY SPECIES']
    for s in ten:
        st = sp_stats.get(s, {'trees': 0, 'habit': None, 'rejected': {}})
        h = st['habit']
        lines.append(f'{s:28s} kept {st["trees"]:3d} habit {h} ({habit_stats.get(h, {}).get("trees", 0)} kept) numbers: {"own" if "fit" in st else "habit" if "fit" in habit_stats.get(h, {}) else "NONE"}; rejected {sum(rejected_by_species.get(s, {}).values())}: {rejected_by_species.get(s, {})}')
    lines += ['', 'species with too few trees: ' + ', '.join(f'{s} {st["trees"]} ({st["habit"]})' for s, st in sp_stats.items() if 'fit' not in st)]
    lines += ['', 'PRESENT habit profile (widest, bottom_p, top_p) for comparison']
    lines += [f'  {h:20s} {present[h]["profile"]["widest"]:.2f} {present[h]["profile"]["bottom_p"]:.1f} {present[h]["profile"]["top_p"]:.1f}' for h, st in habit_stats.items() if 'fit' in st]
    for label, key in (('outlines, estimator distortion removed (radius share at t = 1/32, 3/32 ... 31/32)', 'outline_true'), ('raw readings', 'outline')):
        lines += ['', label]
        for s, st in list(sp_stats.items())[:30]:
            if 'fit' in st:
                lines.append(f'{s:30s} ' + ' '.join(f'{v:.2f}' for v in st[key]['median']))
    with open(out + '/table.txt', 'w') as fh:
        fh.write('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(json.dumps({'bias': bias, 'checks': checks, 'flown': flown, 'offset': meta['list_offset_m (crown centroid minus listed position; east, south)'], 'per_area': per_area}))


def trees_in(trees, info):
    c = Cover(info['boxes'])
    X = np.array([(t['x'], t['z']) for t in trees])
    return [{'x': trees[i]['x'], 'z': trees[i]['z']} for i in np.nonzero(c.has(X[:, 0], X[:, 1]))[0]]


if __name__ == '__main__':
    main()
