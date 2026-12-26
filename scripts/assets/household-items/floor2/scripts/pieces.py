"""The floors of the kitchen, bath, bedroom, closets and stair landing, and the boards across the five doorways into
the hall. -> out/<item>/ (GLB, meta, provenance, collision). Rooms and doorways are read from
house-plans/walk_in_home.py of both fronts (read only). Every outline is a rectangle about its own centre line."""
import bpy, os, sys, json, math, hashlib, datetime, csv
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
SOFT = os.path.join(ROOT, 'soft', 'scripts')
sys.path.append(SOFT)
import glbw, uvlib

BEVEL_DROP = 0.00035
OAK = os.path.join(W, 'oak')                 # the oak floor's own set (copied byte for byte), for the doorway boards
OAK_PITCH, OAK_GAP, OAK_WOOD, OAK_PAD, OAK_DENSITY = 73, 3, 67, 4, 1175.0

THRESHOLDS = {'floor_threshold_oak_081': ('bath_door', 'kitchen_door', 'bedroom_door', 'stair_door'),
              'floor_threshold_oak_071': ('closet_door',)}
MATERIAL = {'floor_vinyl_kitchen': 'vinyl_sheet_floor:plastic:interior', 'floor_tile_bath': 'hex_tile_floor:ceramic:interior',
            'floor_fir_bedroom': 'fir_strip_floor_bedroom:wood:interior', **{k: 'fir_strip_floor_small:wood:interior' for k in SMALL},
            **{t: 'oak_strip_floor:wood:interior' for t in THRESHOLDS}}

class Mesh:
    def __init__(self): self.P, self.N, self.U = [], [], []
    def tri(self, pts, uvs, normals=None, want=None):
        a, b, c = (np.array(p, float) for p in pts)
        f = np.cross(b - a, c - a)
        if want is not None and np.dot(f, want) < 0:
            return self.tri(pts[::-1], uvs[::-1], None if normals is None else normals[::-1], None)
        f = f / np.linalg.norm(f)
        if normals is None: normals = [f, f, f]
        self.P.append([a, b, c]); self.N.append(list(normals)); self.U.append(list(uvs))
    def quad(self, pts, uvs, want, normals=None):
        for t in ((0, 1, 2), (0, 2, 3)):
            self.tri([pts[i] for i in t], [uvs[i] for i in t], None if normals is None else [normals[i] for i in t], want)

# ---------- one flat sheet (vinyl, tile): the top and a 2 mm skirt ----------
def sheet(item):
    x0, y0, x1, y1 = rect(item); D = ROOM_ITEMS[item][2]
    wd, ln = x1 - x0, y1 - y0
    m = Mesh()
    def uv(x, y): return ((PAD + (x + wd / 2) * D) / RES, (PAD + (ln / 2 - y) * D) / RES)
    c = [(-wd / 2, -ln / 2), (wd / 2, -ln / 2), (wd / 2, ln / 2), (-wd / 2, ln / 2)]
    m.quad([(x, y, TOP) for x, y in c], [uv(x, y) for x, y in c], (0, 0, 1))
    for k in range(4):
        (ax, ay), (bx, by) = c[k], c[(k + 1) % 4]
        out = (by - ay, ax - bx, 0.0)
        inx, iny = -(by - ay) / math.hypot(bx - ax, by - ay), (bx - ax) / math.hypot(bx - ax, by - ay)
        d = 4 / D
        m.quad([(ax, ay, TOP), (bx, by, TOP), (bx, by, 0.0), (ax, ay, 0.0)],
               [uv(ax, ay), uv(bx, by), uv(bx + inx * d, by + iny * d), uv(ax + inx * d, ay + iny * d)], out)
    return m, []

# ---------- strip boards over a painted canvas (fir) ----------
def fir(item):
    x0, y0, x1, y1 = rect(item); D = ROOM_ITEMS[item][2]
    wd, ln = x1 - x0, y1 - y0
    rng = np.random.default_rng(76)
    boards = json.load(open(f'{W}/{item}_boards.json'))['boards']
    last = max(b['strip'] for b in boards)
    m = Mesh(); u0, v0 = SMALL.get(item, (0, 0))
    def uv(x, y): return ((u0 + PAD + (x + wd / 2) * D) / RES, (v0 + PAD + (ln / 2 - y) * D) / RES)
    for b in boards:
        a0, a1 = b['x0'] - wd / 2, b['x1'] - wd / 2
        c0, c1 = b['y0'] - ln / 2, b['y1'] - ln / 2
        height = TOP + rng.uniform(-0.00015, 0.00015)
        roll = math.tan(math.radians(rng.uniform(-0.16, 0.16)))
        pitch = rng.uniform(-0.0001, 0.0001) / (c1 - c0)
        cup = rng.uniform(0.00008, 0.00026)
        bev = rng.uniform(0.0001, 0.0004); end = rng.uniform(0.0004, 0.0008)
        def z(x, y): return height + roll * (x - (a0 + a1) / 2) + pitch * (y - (c0 + c1) / 2)
        g = 0.000015
        lo = 0.0 if b['strip'] == 0 else g; hi = 0.0 if b['strip'] == last else g
        near = 0.0 if b['y0'] < 1e-6 else g; far = 0.0 if b['y1'] > ln - 1e-6 else g
        outer = [(a0 + lo, c0 + near), (a1 - hi, c0 + near), (a1 - hi, c1 - far), (a0 + lo, c1 - far)]
        inner = [(a0 + bev, c0 + end), (a1 - bev, c0 + end), (a1 - bev, c1 - end), (a0 + bev, c1 - end)]
        I = [(x, y, z(x, y)) for x, y in inner]
        O = [(x, y, z(x, y) - BEVEL_DROP) for x, y in outer]
        B = [(x, y, 0.0) for x, y in outer]
        slope = 4 * cup / (a1 - a0)
        def lean(x):
            k = -slope * (2 * (x - a0) / (a1 - a0) - 1)
            n = np.array((k, 0.0, 1.0)); return n / np.linalg.norm(n)
        m.quad(I, [uv(*p) for p in inner], (0, 0, 1), [lean(x) for x, _ in inner])
        outs = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        for k in range(4):
            i, j = k, (k + 1) % 4
            ox, oy = outs[k]
            m.quad([I[i], I[j], O[j], O[i]], [uv(*inner[i]), uv(*inner[j]), uv(*outer[j]), uv(*outer[i])], (ox, oy, 1.0))
            d = 2 / D
            m.quad([O[i], O[j], B[j], B[i]], [uv(*outer[i]), uv(*outer[j]), uv(outer[j][0] - ox * d, outer[j][1] - oy * d),
                                              uv(outer[i][0] - ox * d, outer[i][1] - oy * d)], (ox, oy, 0.0))
    return m, boards

# ---------- the boards across a doorway: two of the oak floor's, filling the wall's thickness ----------
def threshold(item, width):
    """as floor/scripts/pieces.py threshold_boards: along local X, 6 cm each across the wall (local Y)."""
    rng = np.random.default_rng(int(width * 1000))
    rows = json.load(open(f'{OAK}/rows.json'))
    m = Mesh(); boards = []
    for k, (l, r_) in enumerate(((0.0, PART / 2), (PART / 2, PART))):
        kind = (2, 1)[k]                                             # worn middle, between
        row = int(rng.choice([r['row'] for r in rows if r['kind'] == kind and not r['dark']]))
        L_px = width * OAK_DENSITY
        u0 = float(rng.uniform(OAK_PAD, RES - OAK_PAD - L_px))
        flip = bool(rng.random() < 0.5)
        height = TOP + rng.uniform(-0.00015, 0.00015); bev = rng.uniform(0.00007, 0.00015)
        cup = rng.uniform(0.0001, 0.0002)
        a0 = PART / 2 - r_; a1 = PART / 2 - l                        # across, local y
        outer = [(-width / 2, a0 + (0 if k == 1 else 0.000015)), (width / 2, a0 + (0 if k == 1 else 0.000015)),
                 (width / 2, a1 - (0 if k == 0 else 0.000015)), (-width / 2, a1 - (0 if k == 0 else 0.000015))]
        inner = [(-width / 2 + 0.0005, a0 + bev), (width / 2 - 0.0005, a0 + bev), (width / 2 - 0.0005, a1 - bev), (-width / 2 + 0.0005, a1 - bev)]
        y_wood = row * OAK_PITCH + OAK_GAP
        px_w = OAK_WOOD
        def uv(x, y, dv=0.0):
            u = u0 + ((width / 2 - x) if flip else (x + width / 2)) / width * L_px
            f = (y - a0) / (a1 - a0)
            return (u / RES, (y_wood + px_w * (1 - f) + dv) / RES)
        I = [(x, y, height) for x, y in inner]; O = [(x, y, height - BEVEL_DROP) for x, y in outer]; B = [(x, y, 0.0) for x, y in outer]
        def lean(y):
            s = -4 * cup / (a1 - a0) * (2 * (y - a0) / (a1 - a0) - 1)
            n = np.array((0.0, s, 1.0)); return n / np.linalg.norm(n)
        m.quad(I, [uv(*p) for p in inner], (0, 0, 1), [lean(y) for _, y in inner])
        outs = [(0, -1), (1, 0), (0, 1), (-1, 0)]
        for e in range(4):
            i, j = e, (e + 1) % 4
            ox, oy = outs[e]
            dv = (1.6 if oy < 0 else -1.6 if oy > 0 else 0.0)
            if oy:
                bev_uv = [uv(*inner[i]), uv(*inner[j]), uv(*outer[j], dv), uv(*outer[i], dv)]
                skirt = [uv(*outer[i], dv - 0.6), uv(*outer[j], dv - 0.6), uv(*outer[j], dv + 0.6), uv(*outer[i], dv + 0.6)]
            else:
                bev_uv = [((u0 + 2) / RES, (y_wood - 2.2) / RES), ((u0 + 2 + OAK_WOOD) / RES, (y_wood - 2.2) / RES),
                          ((u0 + 2 + OAK_WOOD) / RES, (y_wood - 1.0) / RES), ((u0 + 2) / RES, (y_wood - 1.0) / RES)]
                skirt = bev_uv
            m.quad([I[i], I[j], O[j], O[i]], bev_uv, (ox, oy, 1.0))
            m.quad([O[i], O[j], B[j], B[i]], skirt, (ox, oy, 0.0))
        boards.append(dict(strip=k, row=row, u0=round(u0), turned=flip, part='threshold'))
    return m, boards

# ---------- placements ----------
def placements(item):
    out = []
    if item in THRESHOLDS:
        for h, ds in zip(HOMES, DOORS):
            for door in THRESHOLDS[item]:
                d = ds[door]
                out.append(dict(plan=h['id'], door=door, room=d['to'], at=[d['at'][0], d['at'][1], 0.0], yaw_deg=90 if d['axis'] == 'x' else 0))
        return out
    room, only, _ = ROOM_ITEMS[item]
    for k, (h, rs) in enumerate(zip(HOMES, ROOMS)):
        if room == 'closet' and k != only: continue
        r = rs[room]; a = rect(item)
        assert abs((r[2] - r[0]) - (a[2] - a[0])) < 1e-6 and abs((r[3] - r[1]) - (a[3] - a[1])) < 1e-6, (item, r, a)
        out.append(dict(plan=h['id'], room=room, at=[round((r[0] + r[2]) / 2, 4), round((r[1] + r[3]) / 2, 4), 0.0], yaw_deg=0))
    return out

SCANS = {
    'floor_vinyl_kitchen': ['old_linoleum_flooring_01', 'concrete_floor_worn_001', 'SurfaceImperfections008', 'SurfaceImperfections013', 'Smear008'],
    'floor_tile_bath': ['concrete_floor_worn_001', 'SurfaceImperfections008', 'SurfaceImperfections013', 'Smear008'],
    **{k: ['old_wooden_floor_01', 'SurfaceImperfections008', 'SurfaceImperfections013', 'Smear008'] for k in MATERIAL if k.startswith('floor_fir')},
    **{t: ['old_wooden_floor_01', 'old_wooden_floor_02'] for t in THRESHOLDS},
}
TITLES = {
    'floor_vinyl_kitchen': 'kitchen floor, worn sheet vinyl with 166.7 mm octagon and dot print',
    'floor_tile_bath': 'bath floor, 1 in white hexagon mosaic with aged grout',
    'floor_fir_bedroom': 'bedroom floor, 76 mm fir strip', 'floor_fir_closet': 'closet floor, 76 mm fir strip',
    'floor_fir_closet_tunnel': 'closet floor (tunnel front), 76 mm fir strip', 'floor_fir_landing': 'stair landing floor, 76 mm fir strip',
    'floor_threshold_oak_081': 'oak boards across a 0.813 m doorway', 'floor_threshold_oak_071': 'oak boards across a 0.711 m doorway'}
CHANGES = {
    'floor_vinyl_kitchen': 'print cells of a scanned CC0 linoleum relaid each from another cell and turned; toned to a faded tan; seam, wear, grime, stains, cuts and waves by script from scan masks',
    'floor_tile_bath': '1 in hexagon lattice and grout drawn by script; speckle, tone, dirt and stains from CC0 scans; cracks drawn',
    'floor_fir': 'boards cut from a scanned CC0 strip floor at 76 mm, toned to old fir, laid in this room\'s own layout; wear, grime, gaps and scratches by script from scan masks',
    'floor_threshold': 'two boards of the oak strip floor (same maps) across the doorway'}
SCRIPTS = ['common.py', 'get_scans.py', 'paint_vinyl.py', 'paint_tile.py', 'paint_fir.py', 'atlas_small.py', 'pieces.py', '../../soft/scripts/glbw.py', '../../soft/scripts/uvlib.py']

manifest = list(csv.DictReader(open(f'{DL}/manifest.csv')))

def emit(item):
    mat = MATERIAL[item]
    if item in THRESHOLDS:
        width = DOORS[0][THRESHOLDS[item][0]]['width_m']
        for ds in DOORS:
            for d in THRESHOLDS[item]: assert abs(ds[d]['width_m'] - width) < 1e-9, d
        m, boards = threshold(item, width)
        maps = {k: f'{OAK}/floor_{k}.jpg' for k in ('albedo', 'normal', 'orm')}
        size = (width, PART)
    else:
        m, boards = (fir if item.startswith('floor_fir') else sheet)(item)
        maps = {k: f"{W}/{'floor_fir_small' if item in SMALL else item}_{k}.jpg" for k in ('albedo', 'normal', 'orm')}
        a = rect(item); size = (a[2] - a[0], a[3] - a[1])
    key = 'floor' if item in THRESHOLDS else 'floor_fir_small' if item in SMALL else item
    images = {f'{key}_{k}': open(v, 'rb').read() for k, v in maps.items()}
    mats = {mat: dict(name=mat, metal=0.0, rough=1.0, albedo=f'{key}_albedo', normal=f'{key}_normal', orm=f'{key}_orm')}
    P = np.array(m.P); N = np.array(m.N); U = np.array(m.U)
    to_glb = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)
    g = dict(P=to_glb(P), N=to_glb(N), U=U, M=np.full(len(P), mat))
    odir = f'{OUT}/{item}'; os.makedirs(odir, exist_ok=True)
    sources = [dict(file=r['file'], author=r['author'], page=r['link'], url=r['download_url'], licence=r['licence'], sha256=r['sha256'], bytes=int(r['bytes']))
               for r in manifest if r['id'] in SCANS[item]]
    main = sources[0]['page']
    b = glbw.write_glb(f'{odir}/{item}.glb', [('body', np.zeros(3), g)], mats, images, dict(item=item, license='CC0-1.0', source=main))
    lo, hi = glbw.bounds(g['P'])
    files = {f'{item}.glb': dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=len(P))}
    st = uvlib.stats(U, g['P'], res=4096, texres=4096)
    change = CHANGES.get(item) or CHANGES['floor_fir' if item.startswith('floor_fir') else 'floor_threshold']
    meta = dict(item=item, size_m=glbw.r4(hi - lo), outline_m=[round(size[0], 4), round(size[1], 4)], bounds_min=glbw.r4(lo), bounds_max=glbw.r4(hi),
                triangles=len(P), loader='prop', front='+Z', front_is='the -y end of the plan', mount='floor', materials=[mat], texture_px=RES,
                mm_per_texel=round(1000 / st['px_per_m_p50'], 3), uv=st, shared_uv_declared=[mat], boards=len(boards),
                topology=glbw.topology(g['P'])[0], colliders=[], files=files, changes=[change], placements=placements(item))
    json.dump(meta, open(f'{odir}/{item}.meta.json', 'w'), indent=1)
    json.dump(dict(item=item, front='+Z', boxes=[]), open(f'{odir}/collision.json', 'w'), indent=1)
    authors = sorted({r['author'] for r in manifest if r['id'] in SCANS[item]})
    prov = dict(version=f'items-{item}-v1', title=TITLES[item], author='; '.join(authors) + ' (scans); layout and wear by script',
                page=main, licence='CC0-1.0', aiGenerated=False, front='+Z', changes=[change],
                pivotAnchor='centre of the rectangle at floor level; top surface 2 mm above',
                assets={item: dict(path=f'public/assets/items/{item}/{item}.glb', sha256=files[f'{item}.glb']['sha256'], bytes=len(b), triangles=len(P), dimensionsM=meta['size_m'])},
                sourceFiles=sources,
                generator=dict(scripts={os.path.basename(f): hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in SCRIPTS},
                               blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
    json.dump(prov, open(f'{odir}/{item}.provenance.json', 'w'), indent=1)
    print('BUILT', item, 'size', meta['size_m'], 'tris', len(P), 'MB %.2f' % (len(b) / 1e6), 'texels/m', st['px_per_m_p50'])

for item in MATERIAL:
    if not args() or item in args(): emit(item)
