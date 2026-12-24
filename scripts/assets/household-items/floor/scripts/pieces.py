"""The six floor items, one board at a time, out of the one 4096 set. -> out/<item>/ (GLB, meta, provenance, collision)
Rooms and doorways are read from house-plans/walk_in_home.py of both fronts (read only). Every outline is the same
left and right of its own centre line (plan x), because a mirrored house moves an item but never mirrors it."""
import bpy, os, sys, json, math, hashlib, datetime, csv
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import *
from spec import *
sys.path += [os.path.join(ROOT, 'soft', 'scripts'), os.path.join(ROOT, '..', '..', 'house-plans')]
import glbw, uvlib
import walk_in_home as plan

MAT = 'oak_strip_floor:wood:interior'
BEVEL_DROP = 0.00035
rows = json.load(open(f'{W}/rows.json'))
rng = np.random.default_rng(57)

# ---------- what to make, from the plans ----------
homes = [plan.home(d) for d in plan.FRONTS]
OAK = {k for k, v in homes[0]['finishes'][0]['by_kind'].items() if v['floor'].startswith('oak')}
def rects(h):
    out = {}
    for q in h['levels'][1]['rooms']:
        if q['kind'] not in OAK: continue
        all_ = [q['rect']] + q.get('extra_rects', [])
        names = [q['id']] if len(all_) == 1 else [q['id'] + '_long', q['id'] + '_cross']
        for n, r in zip(names, all_): out[n] = r
    return out
R0, R1 = rects(homes[0]), rects(homes[1])
assert set(R0) == set(R1) == {'living', 'dining', 'hall_long', 'hall_cross', 'entry'}, (R0, R1)
for n in R0:
    assert abs((R0[n][2] - R0[n][0]) - (R1[n][2] - R1[n][0])) < 1e-6 and abs((R0[n][3] - R0[n][1]) - (R1[n][3] - R1[n][1])) < 1e-6, n
DOORS = [{d['id']: d for d in h['levels'][1]['doors']} for h in homes]

# which threshold goes with which piece
ITEMS = {'floor_oak_living': ('living', None), 'floor_oak_dining': ('dining', 'living_dining'),
         'floor_oak_hall_long': ('hall_long', 'living_hall'), 'floor_oak_hall_cross': ('hall_cross', None),
         'floor_oak_entry': ('entry', None), 'floor_oak_threshold_100': (None, 'entry_way')}

# ---------- walls: the wear follows the distance from them ----------
def walls(name):
    """(the walls beside the boards, the walls at their ends) as (fixed, from, to), plan metres."""
    x0, y0, x1, y1 = R0[name]
    if name.startswith('hall'):
        lx0, ly0, lx1, ly1 = R0['hall_long']; cx0, cy0, cx1, cy1 = R0['hall_cross']
        assert abs(lx1 - cx0) < 1e-6 and abs(ly1 - cy1) < 1e-6
        side = [(lx0, ly0, ly1), (lx1, ly0, cy0), (cx1, cy0, cy1)]
        end = [(cy0, cx0, cx1), (ly1, lx0, cx1), (ly0, lx0, lx1)]
    else:
        side = [(x0, y0, y1), (x1, y0, y1)]; end = [(y0, x0, x1), (y1, x0, x1)]
    return side, end

def opening(name, x, y):
    """the end of a piece that its own threshold leaves open is no wall."""
    for room, door in ITEMS.values():
        if room == name and door:
            d = DOORS[0][door]
            return abs(y - R0[name][1]) < 1e-6 and abs(x - d['at'][0]) < d['width_m'] / 2
    return False

def beside(name, x, y):
    side, _ = walls(name)
    return min([abs(x - v) for v, a, b in side if a - 1e-6 <= y <= b + 1e-6] or [9.0])

def at_end(name, x, y):
    _, end = walls(name)
    return any(abs(y - v) < 0.002 and a - 1e-6 <= x <= b + 1e-6 for v, a, b in end) and not opening(name, x, y)

# ---------- picking a stretch of the atlas no near board already shows ----------
def pick(kind, L_px, mid, used, ends=(False, False)):
    """(row, u0, turned). `ends`: which of the board's two ends stands at a wall, for an END row."""
    dark = bool(rng.random() < DARK_SHARE)
    pool = [r['row'] for r in rows if r['kind'] == kind and r['dark'] == dark]
    best = None
    for _ in range(24):
        row = int(rng.choice(pool)); flip = bool(rng.random() < 0.5)
        if kind == END:
            jitter = float(rng.uniform(0, 0.03 * DENSITY))
            at_start = bool(rng.random() < 0.5)                     # which end of the row the wall end takes
            flip = at_start if ends[1] else not at_start
            u0 = PAD + jitter if at_start else PAD + LEN_PX - L_px - jitter
        else:
            u0 = float(rng.uniform(PAD, PAD + LEN_PX - L_px))
        score = 0.0
        for r2, a, b, m2, f2 in used:
            if r2 != row: continue
            near = math.exp(-float(np.linalg.norm(mid - m2)) / 1.2)
            over = max(0.0, min(u0 + L_px, b) - max(u0, a)) / min(L_px, b - a)
            score += near * (0.15 + over * (1.0 if f2 == flip else 0.6))
        if best is None or score < best[0]: best = (score, row, u0, flip)
    _, row, u0, flip = best
    used.append((row, u0, u0 + L_px, mid, flip))
    return row, u0, flip

# ---------- one board ----------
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
        """4 corners in order; wound so the face leans toward `want`."""
        for t in ((0, 1, 2), (0, 2, 3)):
            self.tri([pts[i] for i in t], [uvs[i] for i in t], None if normals is None else [normals[i] for i in t], want)

def board(m, off_xy, org, axis, length, c0, c1, row, u0, flip, full_w, edge):
    """a board from `org` along the unit `axis`; c0..c1 is its extent across (to the right of the axis).
    `full_w`: the uncut width, so that a ripped board keeps the grain's scale. `edge`: which of its
    (c0 side, far end, c1 side, near end) is the piece's outline, where it must reach the line exactly."""
    a = np.array(axis, float); c = np.array((axis[1], -axis[0]), float)
    w = c1 - c0
    height = TOP + rng.uniform(-0.00015, 0.00015)
    roll = math.tan(math.radians(rng.uniform(-0.12, 0.12)))
    pitch = rng.uniform(-0.00007, 0.00007) / length
    cup = rng.uniform(0.00010, 0.00020)                                 # edges over the middle, by shading
    bl, br = rng.uniform(0.00007, 0.00015, 2)                           # the sides' gap is painted in the atlas
    be0, be1 = rng.uniform(0.00035, 0.00075, 2)                         # end joints are wider
    def z_at(s, t): return height + roll * (t - (c0 + c1) / 2) + pitch * (s - length / 2)
    def P(s, t, z): return (off_xy[0] + org[0] + a[0] * s + c[0] * t, off_xy[1] + org[1] + a[1] * s + c[1] * t, z)
    g = 0.000015                                                        # a hair apart inside, so neighbours do not weld
    lo_t, far, hi_t, near = (0.0 if e else g for e in edge)
    outer = [(near, c0 + lo_t), (length - far, c0 + lo_t), (length - far, c1 - hi_t), (near, c1 - hi_t)]
    inner = [(be0, c0 + bl), (length - be1, c0 + bl), (length - be1, c1 - br), (be0, c1 - br)]
    I = [P(s, t, z_at(s, t)) for s, t in inner]
    O = [P(s, t, z_at(s, t) - BEVEL_DROP) for s, t in outer]
    B = [P(s, t, 0.0) for s, t in outer]
    y_wood = row * PITCH + GAP_PX
    px_w = WOOD_PX * min(1.0, w / full_w)
    off = (0.0 if rng.random() < 0.5 else WOOD_PX - px_w)              # a ripped board keeps one painted edge
    L_px = length * DENSITY
    def U(s, t): return u0 + (length - s if flip else s) / length * L_px
    def V(t):
        f = (t - c0) / w
        return y_wood + off + px_w * (1 - f if flip else f)
    def uv(u, v): return (u / RES, v / RES)
    I_uv = [uv(U(s, t), V(t)) for s, t in inner]
    # the cupped top: flat faces, the normals leaning in from the two edges
    slope = 4 * cup / w
    def lean(t):
        k = -slope * (2 * (t - c0) / w - 1)                             # toward the middle
        n = np.array((c[0] * k, c[1] * k, 1.0)); return n / np.linalg.norm(n)
    m.quad(I, I_uv, (0, 0, 1), [lean(t) for _, t in inner])
    low_t = y_wood - 1.6; low_b = y_wood + WOOD_PX + 1.6               # the dark band above and below the row's wood
    outs = [(-c[0], -c[1]), (a[0], a[1]), (c[0], c[1]), (-a[0], -a[1])]
    for k in range(4):
        i, j = k, (k + 1) % 4
        want = (outs[k][0], outs[k][1], 1.0)
        if k in (0, 2):
            dark = low_t if (V(inner[i][1]) - y_wood - off) < px_w / 2 else low_b
            bev = [I_uv[i], I_uv[j], uv(U(*outer[j]), dark), uv(U(*outer[i]), dark)]
            skirt = [uv(U(*outer[i]), dark - 0.6), uv(U(*outer[j]), dark - 0.6), uv(U(*outer[j]), dark + 0.6), uv(U(*outer[i]), dark + 0.6)]
        else:
            x_a = u0 + 2; x_b = u0 + 2 + WOOD_PX
            bev = [uv(x_a, low_t - 0.6), uv(x_b, low_t - 0.6), uv(x_b, low_t + 0.6), uv(x_a, low_t + 0.6)]
            skirt = bev
        m.quad([I[i], I[j], O[j], O[i]], bev, want)
        m.quad([O[i], O[j], B[j], B[i]], skirt, (outs[k][0], outs[k][1], 0.0))

def lengths(total, prev, prev2):
    """joint places along a row: boards 0.4-2.0 m, 15 cm clear of the next row's joints."""
    for attempt in range(4000):
        clear = 0.15 if attempt < 3000 else 0.10
        js = []; s = float(rng.uniform(0.15, 1.7))
        while s < total - 0.15:
            js.append(s); s += 0.4 + 1.6 * float(rng.beta(1.3, 2.0))
        ends = [0.0] + js + [total]
        if max(np.diff(ends)) > 2.0: continue
        if any(abs(j - q) < clear for j in js for q in prev): continue
        if attempt < 2000 and any(abs(j - q) < 0.04 for j in js for q in prev2): continue
        return js
    raise SystemExit('no stagger found for a row of %.3f m' % total)

def strips(width):
    """(left, right) across the room for each row; the odd width is shared by the two wall strips."""
    n = int(width // BOARD); rem = width - n * BOARD
    if rem < 0.0005: w = [BOARD] * n
    elif rem >= 0.025: w = [BOARD] * n + [rem]
    else: w = [(BOARD + rem) / 2] + [BOARD] * (n - 1) + [(BOARD + rem) / 2]
    e = np.r_[0, np.cumsum(w)]; e[-1] = width
    return list(zip(e[:-1], e[1:]))

def room_boards(m, name, used):
    x0, y0, x1, y1 = R0[name]
    wd, ln = x1 - x0, y1 - y0
    prev, prev2 = [], []; boards = []
    S = strips(wd)
    for k, (l, r_) in enumerate(S):
        js = lengths(ln, prev, prev2); prev2, prev = prev, js
        ends = [0.0] + js + [ln]
        for s0, s1 in zip(ends[:-1], ends[1:]):
            L = s1 - s0
            cx = x0 + (l + r_) / 2
            d = beside(name, cx, y0 + (s0 + s1) / 2)
            wall = (s0 < 1e-6 and at_end(name, cx, y0), s1 > ln - 1e-6 and at_end(name, cx, y1))
            if d < 0.20: kind = OUTER
            elif d < 0.33: kind = HALF
            elif all(wall): kind = HALF                       # a short board from wall to wall
            elif any(wall): kind = END
            else: kind = MIDDLE
            row, u0, flip = pick(kind, L * DENSITY, np.array((cx, y0 + (s0 + s1) / 2)), used, wall)
            full = BOARD if r_ - l < BOARD + 0.0005 else r_ - l
            board(m, (0, 0), (-wd / 2, -ln / 2 + s0), (0, 1), L, l, r_, row, u0, flip, full,
                  (k == 0, s1 > ln - 1e-6, k == len(S) - 1, s0 < 1e-6))
            boards.append(dict(strip=k, a=s0, b=s1, row=row, u0=round(u0), turned=flip, kind=kind, part=name))
    return (wd, ln), boards

def threshold_boards(m, width, offset, used):
    """two boards along the doorway's width (local X), filling the wall's thickness (local Y)."""
    boards = []
    for k, (l, r_) in enumerate(((0.0, PART / 2), (PART / 2, PART))):
        kind = (MIDDLE, HALF)[k]
        row, u0, flip = pick(kind, width * DENSITY, np.array((width / 2, l)), used)
        # along +X the right side is -Y
        board(m, offset, (-width / 2, PART / 2), (1, 0), width, l, r_, row, u0, flip, r_ - l, (k == 0, True, k == 1, True))
        boards.append(dict(strip=k, a=0.0, b=width, row=row, u0=round(u0), turned=flip, kind=kind, part='threshold'))
    return boards

def centre(r): return ((r[0] + r[2]) / 2, (r[1] + r[3]) / 2)

def build(item):
    room, door = ITEMS[item]
    m = Mesh(); used = []; boards = []; parts = {}
    off = (0.0, 0.0)
    if room:
        size, b = room_boards(m, room, used); boards += b
        parts[room] = [-size[0] / 2, -size[1] / 2, size[0] / 2, size[1] / 2]
    if door:
        d = DOORS[0][door]; w = d['width_m']
        if room:
            c = centre(R0[room])
            assert abs(d['at'][0] - c[0]) < 1e-3 and abs(d['at'][1] + PART / 2 - R0[room][1]) < 1e-3, (item, d['at'], c)
            off = (0.0, -size[1] / 2 - PART / 2)
        boards += threshold_boards(m, w, off, used)
        parts['threshold_' + door] = [-w / 2, off[1] - PART / 2, w / 2, off[1] + PART / 2]
    return m, parts, boards

def placements(item):
    """where the item goes in each of the two plans (plan metres; yaw as walk_in_home's put)."""
    room, door = ITEMS[item]
    out = []
    for h, rc, ds in zip(homes, (R0, R1), DOORS):
        if room:
            c = centre(rc[room])
            out.append(dict(plan=h['id'], room=room.split('_')[0], at=[round(c[0], 4), round(c[1], 4), 0.0], yaw_deg=0))
        else:
            d = ds[door]
            out.append(dict(plan=h['id'], door=door, room=d['to'], at=[d['at'][0], d['at'][1], 0.0], yaw_deg=90 if d['axis'] == 'x' else 0))
    return out

# ---------- write ----------
images = {f'floor_{k}': open(f'{W}/floor_{k}.jpg', 'rb').read() for k in ('albedo', 'normal', 'orm')}
mats = {MAT: dict(name=MAT, metal=0.0, rough=1.0, albedo='floor_albedo', normal='floor_normal', orm='floor_orm')}
sources = [dict(file=r['file'], author=r['author'], page=r['link'], url=r['download_url'], licence=r['licence'], sha256=r['sha256'], bytes=int(r['bytes']))
           for r in csv.DictReader(open(f'{DL}/manifest.csv'))]
CHANGES = ['single boards of straight and cathedral oak grain cut from two scanned CC0 strip floors at their joints, 57 mm wide at true grain scale',
           'joined by 8 cm crossfades into 3.48 m strips; one hue, chroma and lightness, the mean of the scanned boards, set in Oklab; differences between and inside boards from a reference photo, less the display contrast; wear by distance from the walls, dirt-filled gaps and fine scratches by script',
           'every board its own geometry: cupped top (by its normals), micro bevel, skirt; height within 0.15 mm, roll within 0.12 degrees']
SCRIPTS = ['layout.py', 'scans.py', 'measure.py', 'atlas.py', 'pieces.py', 'spec.py', 'common.py', 'glbw.py', 'uvlib.py']

def emit(item):
    m, parts, boards = build(item)
    P = np.array(m.P); N = np.array(m.N); U = np.array(m.U)
    to_glb = lambda a: np.stack([a[..., 0], a[..., 2], -a[..., 1]], -1)
    g = dict(P=to_glb(P), N=to_glb(N), U=U, M=np.full(len(P), MAT))
    odir = f'{OUT}/{item}'; os.makedirs(odir, exist_ok=True)
    extras = dict(item=item, license='CC0-1.0', source='https://polyhaven.com/a/old_wooden_floor_01')
    b = glbw.write_glb(f'{odir}/{item}.glb', [('body', np.zeros(3), g)], mats, images, extras)
    lo, hi = glbw.bounds(g['P'])
    files = {f'{item}.glb': dict(sha256=hashlib.sha256(b).hexdigest(), bytes=len(b), triangles=len(P))}
    st = uvlib.stats(U, g['P'], res=4096, texres=4096)
    topo = glbw.topology(g['P'])[0]
    meta = dict(item=item, size_m=glbw.r4(hi - lo), parts_plan_xy=parts, bounds_min=glbw.r4(lo), bounds_max=glbw.r4(hi), triangles=len(P),
                loader='prop', front='+Z', front_is='the -y end of the plan', mount='floor', materials=[MAT], texture_px=RES,
                mm_per_texel=round(1000 / st['px_per_m_p50'], 3), uv=st, shared_uv_declared=[MAT], boards=len(boards),
                topology=topo, colliders=[], files=files, changes=CHANGES, placements=placements(item))
    json.dump(meta, open(f'{odir}/{item}.meta.json', 'w'), indent=1)
    json.dump(dict(item=item, front='+Z', boxes=[]), open(f'{odir}/collision.json', 'w'), indent=1)
    json.dump(dict(item=item, boards=boards), open(f'{odir}/boards.json', 'w'))
    title = 'oak strip floor, 57 mm, ' + item[len('floor_oak_'):].replace('_', ' ')
    prov = dict(version=f'items-{item}-v3', title=title, author='Charlotte Baglioni, Dario Barresi and Jenelle van Heerden (scans); boards and wear by script',
                page='https://polyhaven.com/a/old_wooden_floor_01', licence='CC0-1.0', aiGenerated=False, front='+Z', changes=CHANGES,
                pivotAnchor='centre of the main floor rectangle at floor level; top surface 2 mm above',
                assets={item: dict(path=f'public/assets/items/{item}/{item}.glb', sha256=files[f'{item}.glb']['sha256'], bytes=len(b), triangles=len(P), dimensionsM=meta['size_m'])},
                sourceFiles=sources,
                generator=dict(scripts={f: hashlib.sha256(open(os.path.join(HERE, f), 'rb').read()).hexdigest() for f in SCRIPTS},
                               blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
    json.dump(prov, open(f'{odir}/{item}.provenance.json', 'w'), indent=1)
    print('BUILT', item, 'size', meta['size_m'], 'boards', len(boards), 'kinds', [sum(q['kind'] == k for q in boards) for k in range(4)], 'tris', len(P), 'MB %.2f' % (len(b) / 1e6))

for item in ITEMS:
    emit(item)
