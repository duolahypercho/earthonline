"""Cloth from flat patterns: the rest shape is the pattern itself (metres), so the same numbers give the simulation its
lengths and the atlas its UVs. Position-based solver (edge and bending constraints, self distance, friction)."""
import bpy, bmesh, math, os, sys
import numpy as np
from mathutils import Vector
from mathutils.kdtree import KDTree
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *

class Cloth:
    def __init__(self):
        self.X = []; self.T = []; self.R = []; self.chart = []; self.kind = []; self.stiff = []
    def sheet(self, us, vs, pos, rest=None, keep=None, chart=0, kind=0, stiff=1.0):
        """grid over us x vs. pos(u,v) -> 3D start, rest(u,v) -> pattern metres, keep(uc,vc) -> face wanted."""
        rest = rest or (lambda u, v: (u, v))
        idx = np.full((len(vs), len(us)), -1)
        def vert(i, j):
            if idx[j, i] < 0: idx[j, i] = len(self.X); self.X.append(np.array(pos(us[i], vs[j]), float))
            return int(idx[j, i])
        for j in range(len(vs) - 1):
            for i in range(len(us) - 1):
                uc, vc = (us[i] + us[i + 1]) / 2, (vs[j] + vs[j + 1]) / 2
                if keep and not keep(uc, vc): continue
                q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
                split = ((0, 1, 2), (0, 2, 3)) if (i + j) % 2 else ((0, 1, 3), (1, 2, 3))
                for tri in split:
                    self.T.append([vert(*q[k]) for k in tri])
                    self.R.append([rest(us[q[k][0]], vs[q[k][1]]) for k in tri])
                    self.chart.append(chart); self.kind.append(kind); self.stiff.append(stiff)
        return idx
    def weld(self, pairs):
        par = list(range(len(self.X)))
        def find(x):
            while par[x] != x:
                par[x] = par[par[x]]; x = par[x]
            return x
        for a, b in pairs:
            a, b = find(a), find(b)
            if a != b: par[b] = a
        root = [find(i) for i in range(len(self.X))]
        keep = sorted({root[v] for t in self.T for v in t})
        new = {r: i for i, r in enumerate(keep)}
        members = {}
        for i, r in enumerate(root): members.setdefault(r, []).append(i)
        self.X = [np.mean([self.X[m] for m in members[r]], axis=0) for r in keep]
        T = [[new[root[v]] for v in t] for t in self.T]
        ok = [i for i, t in enumerate(T) if len(set(t)) == 3]
        self.T = [T[i] for i in ok]; self.R = [self.R[i] for i in ok]
        for name in ('chart', 'kind', 'stiff'): setattr(self, name, [getattr(self, name)[i] for i in ok])
        return new, root

    def constraints(self, bend):
        T = np.array(self.T); R = np.array(self.R, float)
        edges = {}
        for f in range(len(T)):
            for k in range(3):
                a, b, o = T[f][k], T[f][(k + 1) % 3], T[f][(k + 2) % 3]
                ra, rb, ro = R[f][k], R[f][(k + 1) % 3], R[f][(k + 2) % 3]
                L = np.linalg.norm(rb - ra); key = (min(a, b), max(a, b))
                e = rb - ra; e /= max(L, 1e-12)
                along = (ro - ra) @ e; high = abs(e[0] * (ro - ra)[1] - e[1] * (ro - ra)[0])
                if a > b: along = L - along
                edges.setdefault(key, []).append((o, L, along, high, self.stiff[f]))
        cons = []
        for (a, b), e in edges.items():
            L = float(np.mean([x[1] for x in e]))
            cons.append((a, b, L, 1.0))
            if len(e) == 2 and e[0][0] != e[1][0]:
                d = math.hypot(e[0][2] - e[1][2], e[0][3] + e[1][3])
                cons.append((e[0][0], e[1][0], d, min(1.0, bend * e[0][4])))
        used = [set() for _ in range(len(self.X))]; groups = []
        for c in cons:
            a, b = c[0], c[1]; g = 0
            while g in used[a] or g in used[b]: g += 1
            used[a].add(g); used[b].add(g)
            while len(groups) <= g: groups.append([])
            groups[g].append(c)
        return [tuple(np.array(x) for x in zip(*g)) for g in groups]

    def settle(self, project=None, pins=(), steps=1500, dt=1 / 420, iters=4, bend=0.12, thick=0.0, damp=0.985, log=True, memory=0.0):
        x = np.array(self.X, float); prev = x.copy(); n = len(x)
        home = x.copy()
        cons = self.constraints(bend)
        w = np.ones(n); w[list(pins)] = 0; pinned = x[list(pins)].copy()
        T = np.array(self.T)
        near = [set() for _ in range(n)]
        for t in T:
            for a in t: near[a].update(t)
        ring2 = [set().union(*(near[j] for j in near[i])) if near[i] else set() for i in range(n)]
        pa = pb = None
        for s in range(steps):
            if thick and s % 8 == 4:
                kd = KDTree(n)
                for i, q in enumerate(x): kd.insert(q, i)
                kd.balance(); pa = []; pb = []
                for i, q in enumerate(x):
                    for _, j, _d in kd.find_range(q, thick * 1.25):
                        if j > i and j not in ring2[i]: pa.append(i); pb.append(j)
                pa = np.array(pa, int); pb = np.array(pb, int)
            v = (x - prev) * (damp if s < steps - 250 else 0.9)
            prev = x.copy(); x += v; x[:, 2] -= 9.81 * dt * dt
            x[list(pins)] = pinned
            for _ in range(iters):
                for a, b, L, k in cons:
                    d = x[b] - x[a]; l = np.linalg.norm(d, axis=1)
                    c = (k * (l - L) / np.maximum(l, 1e-9) / np.maximum(w[a] + w[b], 1e-9))[:, None] * d
                    x[a] += c * w[a][:, None]; x[b] -= c * w[b][:, None]
                if pa is not None and len(pa):
                    d = x[pb] - x[pa]; l = np.linalg.norm(d, axis=1); m = l < thick
                    if m.any():
                        c = (0.25 * (l[m] - thick) / np.maximum(l[m], 1e-9))[:, None] * d[m]
                        np.add.at(x, pa[m], c * w[pa[m]][:, None]); np.add.at(x, pb[m], -c * w[pb[m]][:, None])
                if project is not None: project(x, prev)
            if memory is not None and np.any(memory): x += (home - x) * np.reshape(memory, (-1, 1))
            x[list(pins)] = pinned
            if log and (s % 300 == 299 or s in (0, 60, 150)): print(f'step {s + 1}: mean move mm {1000 * np.linalg.norm(x - prev, axis=1).mean():.4f} lo {np.round(x.min(0), 3)} hi {np.round(x.max(0), 3)}', flush=True)
        self.X = list(x)
        return x

    def smooth(self, amount=0.3, times=1, project=None):
        x = np.array(self.X); T = np.array(self.T)
        e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        e = np.unique(np.sort(e, axis=1), axis=0)
        cnt = {}
        for t in T:
            for k in range(3):
                key = tuple(sorted((t[k], t[(k + 1) % 3]))); cnt[key] = cnt.get(key, 0) + 1
        edge = {v for k, c in cnt.items() if c == 1 for v in k}
        for _ in range(times):
            acc = np.zeros_like(x); n = np.zeros(len(x))
            np.add.at(acc, e[:, 0], x[e[:, 1]]); np.add.at(acc, e[:, 1], x[e[:, 0]])
            np.add.at(n, e[:, 0], 1); np.add.at(n, e[:, 1], 1)
            y = x + (acc / n[:, None] - x) * amount
            y[list(edge)] = x[list(edge)]
            x = y
            if project: project(x, x.copy())
        self.X = list(x)

# ---------------- colliders ----------------
def boxes_project(boxes, t, friction=0.6, floor=0.0, extra=None):
    """boxes: list of (lo, hi) or callables z -> (lo, hi). Points inside (grown by t) leave by the nearest face."""
    def project(x, prev):
        moved = np.zeros(len(x), bool)
        for b in boxes:
            lo, hi = b(x[:, 2]) if callable(b) else (np.array(b[0], float)[None], np.array(b[1], float)[None])
            lo = lo - t; hi = hi + t
            inside = np.all((x > lo) & (x < hi), axis=1)
            if not inside.any(): continue
            i = np.nonzero(inside)[0]
            lo_ = np.broadcast_to(lo, x.shape)[i]; hi_ = np.broadcast_to(hi, x.shape)[i]
            d = np.concatenate([x[i] - lo_, hi_ - x[i]], 1)
            f = d.argmin(1); ax = f % 3
            x[i, ax] = np.where(f < 3, lo_[np.arange(len(i)), ax], hi_[np.arange(len(i)), ax])
            moved[i] = True
        if extra is not None: moved |= extra(x)
        low = x[:, 2] < floor
        x[low, 2] = floor; moved |= low
        prev[moved] += (x[moved] - prev[moved]) * friction
    return project

# ---------------- atlas ----------------
def pack_charts(ch_rest, gap=0.006):
    """ch_rest: list of (n,2) metre coords per chart. Returns per-chart (offset, turned), and the square side in metres."""
    dims = []
    for p in ch_rest:
        lo = p.min(0); e = p.max(0) - lo
        dims.append((lo, e, bool(e[1] > e[0])))       # lay every chart on its long side
    sizes = [(d[1][1], d[1][0]) if d[2] else (d[1][0], d[1][1]) for d in dims]
    order = sorted(range(len(sizes)), key=lambda i: -sizes[i][1])
    def attempt(S):
        x = y = row = gap; row = 0; out = [None] * len(sizes); x = gap; y = gap
        for i in order:
            w, h = sizes[i]
            if x + w + gap > S: x = gap; y += row + gap; row = 0
            if x + w + gap > S or y + h + gap > S: return None
            out[i] = (x, y); x += w + gap; row = max(row, h)
        return out
    lo, hi = 0.05, 20.0
    for _ in range(40):
        m = (lo + hi) / 2
        if attempt(m): hi = m
        else: lo = m
    return dims, attempt(hi), hi

def to_object(c, name, sharp=70):
    charts = sorted(set(c.chart))
    R = np.array(c.R, float); ch = np.array(c.chart)
    dims, place, S = pack_charts([R[ch == k].reshape(-1, 2) for k in charts])
    UV = np.zeros_like(R)
    for n, k in enumerate(charts):
        lo, e, turned = dims[n]; m = ch == k
        q = R[m] - lo
        if turned: q = np.stack([q[..., 1], e[0] - q[..., 0]], -1)
        UV[m] = (q + place[n]) / S
    me = bpy.data.meshes.new(name); me.from_pydata([list(v) for v in c.X], [], [list(t) for t in c.T]); me.update()
    me.uv_layers.new(name='UVMap').data.foreach_set('uv', UV.astype(np.float32).ravel())
    me.polygons.foreach_set('use_smooth', np.ones(len(c.T), bool))
    a = me.attributes.new('kind', 'INT', 'FACE'); a.data.foreach_set('value', np.array(c.kind, np.int32))
    a = me.attributes.new('chart', 'INT', 'FACE'); a.data.foreach_set('value', ch.astype(np.int32))
    me.materials.append(bpy.data.materials.new('atlas'))
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    turned = {k: dims[n][2] for n, k in enumerate(charts)}
    info = dict(S=S, charts={k: (dims[n][0], dims[n][1], dims[n][2], place[n]) for n, k in enumerate(charts)})
    return o, info

def decimate(o, target):
    tris = sum(len(p.vertices) - 2 for p in o.data.polygons)
    if tris <= target: return
    m = o.modifiers.new('d', 'DECIMATE'); m.ratio = target / tris; m.delimit = {'UV'}; m.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier='d')

def vertex_ao(o, others=(), rays=40, reach=0.12):
    """share of open sky per vertex, both sides of the sheet tried, the more open one kept."""
    dg = bpy.context.evaluated_depsgraph_get()
    V = []; F = []
    for q in [o, *others]:
        me = q.data; base = len(V); me.calc_loop_triangles()
        V += [q.matrix_world @ v.co for v in me.vertices]
        F += [[base + i for i in t.vertices] for t in me.loop_triangles]
    bvh = BVHTree.FromPolygons(V, F)
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(rays, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    out = np.ones(len(o.data.vertices))
    for i, v in enumerate(o.data.vertices):
        n = v.normal; p = o.matrix_world @ v.co
        best = 0.0
        for side in (1, -1):
            s = n * side; free = 0.0; total = 0.0
            for d in dirs:
                d = Vector(d)
                c = d.dot(s)
                if c <= 0.05: d = -d; c = -c
                if c <= 0.05: continue
                hit = bvh.ray_cast(p + s * 0.002, d, reach)
                total += c; free += c * (1.0 if hit[0] is None else hit[3] / reach)
            best = max(best, free / max(total, 1e-9))
        out[i] = best
    return out

def texels(o, info, res, vao=None):
    """per covered texel: 3D position, normal, pattern metres (s,t in the chart's own frame), kind, chart, ao."""
    me = o.data; me.calc_loop_triangles()
    T = np.array([t.vertices[:] for t in me.loop_triangles]); L = np.array([t.loops[:] for t in me.loop_triangles])
    P = np.array([v.co[:] for v in me.vertices]); N = np.array([v.normal[:] for v in me.vertices])
    UV = np.array([d.uv[:] for d in me.uv_layers[0].data])[L]
    poly = np.array([t.polygon_index for t in me.loop_triangles])
    kind = np.zeros(len(me.polygons), np.int32); me.attributes['kind'].data.foreach_get('value', kind)
    chart = np.zeros(len(me.polygons), np.int32); me.attributes['chart'].data.foreach_get('value', chart)
    fid, bar = raster(UV, res, res); mask = fid >= 0; f = fid[mask]; b = bar[mask]
    uv = (UV[f] * b[..., None]).sum(1)
    d = dict(mask=mask, pos=(P[T[f]] * b[..., None]).sum(1), nrm=(N[T[f]] * b[..., None]).sum(1), kind=kind[poly[f]], chart=chart[poly[f]], uv=uv)
    d['ao'] = (vao[T[f]] * b).sum(1) if vao is not None else np.ones(len(f))
    st = uv * info['S']
    s = st[:, 0].copy(); t = st[:, 1].copy()
    for k, (lo, e, turned, place) in info['charts'].items():
        m = d['chart'] == k
        a = st[m, 0] - place[0]; c = st[m, 1] - place[1]
        if turned: a, c = e[0] - c, a
        s[m] = a + lo[0]; t[m] = c + lo[1]
    d['s'] = s; d['t'] = t
    turn = np.zeros(len(f), bool)
    for k, v in info['charts'].items():
        if v[2]: turn[d['chart'] == k] = True
    d['turned'] = turn
    return d

def write_maps(tag, d, res, alb, nor, rough, occ, fill=(0.3, 0.3, 0.3)):
    """alb linear (n,3), nor = slope normal in PATTERN axes (s,t,up), rough, occ. Writes three JPEGs."""
    nor = nor.copy()
    # pattern axes -> UV tangent axes (charts laid on their side are a quarter turn round)
    t = d['turned']; x = nor[:, 0].copy(); y = nor[:, 1].copy()
    nor[t, 0] = y[t]; nor[t, 1] = -x[t]
    nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    mask = d['mask']; out = {}
    for name, a in (('albedo', srgb(np.clip(alb, 0.032, 0.78))), ('normal', nor * 0.5 + 0.5),
                    ('orm', np.stack([np.clip(occ, 0, 1), np.clip(rough, 0.3, 0.95), np.zeros(len(occ))], 1))):
        g = np.zeros((res, res, 3), np.float32); g[mask] = a
        g = dilate(g, mask, 10);
        rest = np.abs(g).sum(-1) == 0
        g[rest] = a.mean(0)
        out[name] = f'{W}/{tag}_{name}.jpg'
        save(g, out[name], 'JPEG', 95)
    return out

# ---------------- fabric detail ----------------
FAB = f'{ROOT}/pieces/fabrics'
def scan(slug):
    """(luminance / mean, normal xyz, width m, height m) of a CC0 fabric scan at its real size."""
    import json
    dim = json.load(open(f'{FAB}/ph_fabric.json'))[slug]['dimensions']
    d = f'{FAB}/{slug}/{slug}'
    lum = lin(load(d + '_diff_4k.jpg')[..., :3]) @ np.array((0.2126, 0.7152, 0.0722), np.float32)
    lum = resize(lum[..., None], 1024, 1024)[..., 0]; lum /= lum.mean()
    nor = resize(load(d + '_nor_gl_4k.jpg')[..., :3] * 2 - 1, 1024, 1024)
    return lum, nor, dim[0] / 1000, dim[1] / 1000

def fabric_files(slug):
    return [dict(path=f'{FAB}/{slug}/{slug}_{m}_4k.jpg', author='Poly Haven', page=f'https://polyhaven.com/a/{slug}') for m in ('diff', 'nor_gl')]

def sample(img, u, v):
    """bilinear wrap; u right, v up, in tiles. img (h,w) or (h,w,c)."""
    h, w = img.shape[:2]
    x = (u % 1.0) * w - 0.5; y = (1 - (v % 1.0)) * h - 0.5
    x0 = np.floor(x).astype(np.int64); y0 = np.floor(y).astype(np.int64)
    fx = x - x0; fy = y - y0
    if img.ndim == 3: fx = fx[:, None]; fy = fy[:, None]
    x0 %= w; y0 %= h; x1 = (x0 + 1) % w; y1 = (y0 + 1) % h
    return img[y0, x0] * (1 - fx) * (1 - fy) + img[y0, x1] * fx * (1 - fy) + img[y1, x0] * (1 - fx) * fy + img[y1, x1] * fx * fy

def noise3(p, cell, seed=0):
    rng = np.random.default_rng(seed); tab = rng.random(4096)
    q = p / cell + 57.3; i = np.floor(q).astype(np.int64); f = q - i; f = f * f * (3 - 2 * f)
    r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[:, 0] + dx) * 73856093 ^ (i[:, 1] + dy) * 19349663 ^ (i[:, 2] + dz) * 83492791) % 4096
                r = r + tab[h] * (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
    return r

def rim(o, width=0.006, inward=True, kinds=None):
    """gives every open edge a turned-under lip so that cloth does not end in a knife edge. Lip reuses the edge's own
    texels a little inside the chart."""
    me = o.data
    bm = bmesh.new(); bm.from_mesh(me); uvl = bm.loops.layers.uv[0]
    bm.normal_update()
    kl = bm.faces.layers.int['kind']; cl = bm.faces.layers.int['chart']
    edges = [e for e in bm.edges if len(e.link_faces) == 1 and (kinds is None or e.link_faces[0][kl] in kinds)]
    newv = {}
    for e in edges:
        for v in e.verts:
            if v in newv: continue
            f = e.link_faces[0]
            inwardv = Vector((0, 0, 0))
            for le in v.link_edges:
                if len(le.link_faces) > 1: inwardv += (le.other_vert(v).co - v.co).normalized()
            if inwardv.length < 1e-6: inwardv = f.calc_center_median() - v.co
            inwardv.normalize()
            newv[v] = (v.co - v.normal * width * 0.9 + inwardv * width * 0.5, inwardv)
    made = {v: bm.verts.new(p) for v, (p, _) in newv.items()}
    for e in edges:
        loop = e.link_loops[0]; a, b = loop.vert, loop.link_loop_next.vert
        f = loop.face
        ua, ub = loop[uvl].uv.copy(), loop.link_loop_next[uvl].uv.copy()
        nf = bm.faces.new((b, a, made[a], made[b]))
        nf.smooth = True; nf[kl] = f[kl]; nf[cl] = f[cl]
        c = Vector((0, 0))
        for l in f.loops: c += l[uvl].uv
        c /= len(f.loops)
        for l, val in zip(nf.loops, (ub, ua, ua.lerp(c, 0.6), ub.lerp(c, 0.6))): l[uvl].uv = val
    bm.to_mesh(me); bm.free(); me.update()

def lay_on_floor(o, z=0.0):
    lo = min(v.co.z for v in o.data.vertices)
    for v in o.data.vertices: v.co.z += z - lo

def text_cover(res_w, res_h, items):
    """coverage image (top row first) of lines of text: (string, x_px, y_px_of_baseline, cap_height_px, fontfile, max_w_px, centred)."""
    out = np.zeros((res_h, res_w), np.float32); ss = 3
    big = np.zeros((res_h * ss, res_w * ss), np.float32)
    for string, x, y, cap, font, maxw, centred in items:
        cu = bpy.data.curves.new('t', 'FONT'); cu.body = string; cu.size = 1.0; cu.resolution_u = 3
        cu.font = bpy.data.fonts.load(font, check_existing=True)
        ob = bpy.data.objects.new('t', cu); bpy.context.scene.collection.objects.link(ob)
        me = bpy.data.meshes.new_from_object(ob.evaluated_get(bpy.context.evaluated_depsgraph_get()))
        me.calc_loop_triangles()
        V = np.array([v.co[:2] for v in me.vertices]); T = np.array([t.vertices[:] for t in me.loop_triangles])
        bpy.data.objects.remove(ob)
        k = cap / 0.68
        width = V[:, 0].max() * k
        sx = min(1.0, maxw / max(width, 1e-6)) if maxw else 1.0
        x0 = x - width * sx / 2 if centred else x
        P = np.stack([(x0 + V[:, 0] * k * sx) * ss / (res_w * ss), 1 - (y - V[:, 1] * k) * ss / (res_h * ss)], 1)
        fid, _ = raster(P[T], res_w * ss, res_h * ss)
        big[fid >= 0] = 1
    return big.reshape(res_h, ss, res_w, ss).mean((1, 3)).astype(np.float32)

def orient(c):
    """make every triangle of a sheet wind the same way as its neighbours."""
    T = c.T; edges = {}
    for f, t in enumerate(T):
        for k in range(3): edges.setdefault(tuple(sorted((t[k], t[(k + 1) % 3]))), []).append(f)
    seen = [False] * len(T)
    for start in range(len(T)):
        if seen[start]: continue
        seen[start] = True; stack = [start]
        while stack:
            f = stack.pop(); t = T[f]
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                for g in edges[tuple(sorted((a, b)))]:
                    if seen[g]: continue
                    u = T[g]
                    if any(u[i] == a and u[(i + 1) % 3] == b for i in range(3)):     # same direction: wrong way round
                        T[g] = [u[0], u[2], u[1]]; c.R[g] = [c.R[g][0], c.R[g][2], c.R[g][1]]
                    seen[g] = True; stack.append(g)

def solidify(c, half, soften=6):
    """a single settled sheet becomes a closed padded garment: two faces half a thickness either side, rounded edges.
    half: (n,) half thickness per vertex. Face kinds are kept; the under face gets chart+100, the edge chart+200."""
    X = np.array(c.X); T = np.array(c.T); n = len(X)
    fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    N = np.zeros_like(X)
    for k in range(3): np.add.at(N, T[:, k], fn)
    e = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1), axis=0)
    for _ in range(soften):
        N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
        acc = N.copy(); np.add.at(acc, e[:, 0], N[e[:, 1]]); np.add.at(acc, e[:, 1], N[e[:, 0]]); N = acc
    N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
    half = np.broadcast_to(half, (n,))
    directed = {}
    for f, t in enumerate(T):
        for k in range(3): directed[(int(t[k]), int(t[(k + 1) % 3]))] = (f, k)
    boundary = [(a, b) for (a, b) in directed if (b, a) not in directed]
    V = list(X + N * half[:, None]) + list(X - N * half[:, None])
    T2 = [list(map(int, t)) for t in T]; R2 = [list(r) for r in c.R]; ch = list(c.chart); kd = list(c.kind); st = list(c.stiff)
    for f, t in enumerate(T):
        T2.append([int(t[0]) + n, int(t[2]) + n, int(t[1]) + n])
        r = c.R[f]; R2.append([(-r[0][0], r[0][1]), (-r[2][0], r[2][1]), (-r[1][0], r[1][1])])
        ch.append(c.chart[f] + 100); kd.append(c.kind[f]); st.append(1.0)
    out = {}
    for a, b in boundary:
        for v, o in ((a, b), (b, a)):
            out.setdefault(v, np.zeros(3))
        f, k = directed[(a, b)]
        third = X[T[f][(k + 2) % 3]]
        d = X[b] - X[a]; d /= max(np.linalg.norm(d), 1e-12)
        w = (X[a] + X[b]) / 2 - third; w -= d * (w @ d); w /= max(np.linalg.norm(w), 1e-12)
        out[a] += w; out[b] += w
    mid = {}
    for v, w in out.items():
        w = w - N[v] * (w @ N[v]); w /= max(np.linalg.norm(w), 1e-12)
        mid[v] = len(V); V.append(X[v] + w * half[v] * 0.9)
    run = {}
    for a, b in boundary:
        f, k = directed[(a, b)]; chart = c.chart[f]; kind = c.kind[f]
        L = float(np.linalg.norm(X[b] - X[a])); s0 = run.get(chart, 0.0); run[chart] = s0 + L
        h = float(half[a] + half[b]) / 2
        for (p, q, w0, w1) in ((a, b, 0.0, h * 1.35), ):
            pass
        quads = (((a, 0.0), (mid[a], h * 1.35), (mid[b], h * 1.35), (b, 0.0)), ((mid[a], h * 1.35), (a + n, h * 2.7), (b + n, h * 2.7), (mid[b], h * 1.35)))
        for q in quads:
            (p0, h0), (p1, h1), (p2, h2), (p3, h3) = q
            row = int(s0 / 0.55); w0 = s0 - row * 0.55; off = row * 0.05
            x0, x1, x2, x3 = w0, w0, w0 + L, w0 + L
            h0, h1, h2, h3 = h0 + off, h1 + off, h2 + off, h3 + off
            for tri, rr in (((p0, p1, p2), ((x0, h0), (x1, h1), (x2, h2))), ((p0, p2, p3), ((x0, h0), (x2, h2), (x3, h3)))):
                T2.append([int(i) for i in tri]); R2.append(list(rr)); ch.append(chart + 200); kd.append(kind); st.append(1.0)
    c.X = V; c.T = T2; c.R = R2; c.chart = ch; c.kind = kd; c.stiff = st
