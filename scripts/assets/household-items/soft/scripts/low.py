"""heavy_smooth -> low mesh with one chart per cloth panel (watershed along piping and crevices), UV0 upright and even."""
import bpy, bmesh, os, sys, math, heapq
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import uvlib
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from mathutils.kdtree import KDTree

# panel -> seed rays (origin, direction); positions read off the orthographic views, metres
def F(x, z): return ((x, -2, z), (0, 1, 0))
def B(x, z): return ((x, 2, z), (0, -1, 0))
def T(x, y): return ((x, y, 2), (0, 0, -1))
def U(x, y): return ((x, y, -1), (0, 0, 1))
def S(x, y, z): return ((2 * x, y, z), (-x, 0, 0))
PANELS = {}
for i, x in enumerate((-0.575, 0.0, 0.575)):
    PANELS[f'seat_top{i}'] = [T(x, -0.22), T(x - .14, -0.2), T(x + .14, -0.2), T(x, -0.12)]
    PANELS[f'seat_front{i}'] = [F(x, 0.31), F(x - .18, 0.31), F(x + .18, 0.31)]
    PANELS[f'back_face{i}'] = [F(x, 0.62), F(x - .15, 0.66), F(x + .15, 0.66), F(x, 0.55)]
    PANELS[f'back_top{i}'] = [T(x, 0.31), T(x - .15, 0.30), T(x + .15, 0.30)]
for s, x in (('l', -1), ('r', 1)):
    PANELS[f'arm_front_{s}'] = [F(x * .955, 0.45), F(x * .955, 0.25)]
    PANELS[f'arm_top_{s}'] = [T(x * .955, 0.0), T(x * .955, -0.2), T(x * .955, 0.2)]
    PANELS[f'arm_side_{s}'] = [S(x, 0, 0.3), S(x, -0.2, 0.2), S(x, 0.2, 0.2)]
    PANELS[f'foot_f{s}'] = [F(x * .955, 0.025)]
    PANELS[f'foot_b{s}'] = [B(x * .955, 0.025)]
PANELS['skirt'] = [F(0, 0.16), F(-.6, 0.16), F(.6, 0.16)]
PANELS['rear'] = [B(0, 0.35), B(-.7, 0.35), B(.7, 0.35), B(0, 0.6)]
PANELS['back_rail'] = [T(0, 0.425), T(-.6, 0.425), T(.6, 0.425)]
PANELS['bottom'] = [U(0, 0), U(-.6, 0), U(.6, 0)]
NAMES = list(PANELS)

bpy.ops.wm.open_mainfile(filepath=BL + '/heavy_smooth.blend')
heavy = bpy.data.objects['heavy']
def decim(src, tris, name):
    o = src.copy(); o.data = src.data.copy(); o.name = name; bpy.context.scene.collection.objects.link(o)
    o.data.materials.clear()
    while o.data.uv_layers: o.data.uv_layers.remove(o.data.uv_layers[0])
    bm = bmesh.new(); bm.from_mesh(o.data); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(o.data); bm.free()
    m = o.modifiers.new('d', 'DECIMATE'); m.ratio = tris / len(o.data.polygons); m.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.select_all(action='DESELECT'); o.select_set(True)
    if 'custom_normal' in o.data.attributes: o.data.attributes.remove(o.data.attributes['custom_normal'])
    bpy.ops.object.modifier_apply(modifier='d')
    return o
mid = decim(heavy, 260000, 'mid')

# ---- watershed on the mid mesh
me = mid.data
bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table()
n = len(bm.faces)
cen = [f.calc_center_median() for f in bm.faces]
nor = [f.normal.copy() for f in bm.faces]
adj = [[] for _ in range(n)]
for e in bm.edges:
    if len(e.link_faces) != 2: continue
    a, b = e.link_faces[0].index, e.link_faces[1].index
    d = (cen[a] - cen[b]).length
    k = nor[a].angle(nor[b], 0.0) / max(d, 2e-3)
    c = d * (1 + (k / 28.0) ** 2)
    adj[a].append((b, c)); adj[b].append((a, c))
tree = BVHTree.FromBMesh(bm)
lab = [-1] * n; dist = [1e9] * n; heap = []
for li, name in enumerate(NAMES):
    for o_, d_ in PANELS[name]:
        hit = tree.ray_cast(Vector(o_), Vector(d_))
        assert hit[2] is not None, (name, o_)
        dist[hit[2]] = 0; heap.append((0.0, hit[2], li))
heapq.heapify(heap)
while heap:
    d, f, l = heapq.heappop(heap)
    if lab[f] >= 0: continue
    lab[f] = l
    for g, c in adj[f]:
        if lab[g] < 0 and d + c < dist[g]:
            dist[g] = d + c; heapq.heappush(heap, (d + c, g, l))
assert min(lab) >= 0
# feet are simple blocks: by height
for i in range(n):
    if cen[i].z < 0.068 and abs(cen[i].x) > 0.8:
        lab[i] = NAMES.index(f"foot_{'f' if cen[i].y < 0 else 'b'}{'l' if cen[i].x < 0 else 'r'}")
    elif NAMES[lab[i]].startswith('foot') and cen[i].z >= 0.068:
        lab[i] = NAMES.index('bottom')
# seam polyline points of the mid mesh
seam_pts = []
for e in bm.edges:
    if len(e.link_faces) == 2 and lab[e.link_faces[0].index] != lab[e.link_faces[1].index]:
        a, b = e.verts[0].co, e.verts[1].co
        seam_pts += [a.copy(), (a + b) / 2, b.copy()]
kd = KDTree(len(seam_pts))
for i, p in enumerate(seam_pts): kd.insert(p, i)
kd.balance(); bm.free()

# ---- low mesh
low = decim(heavy, 34000, 'low')
me = low.data
bm = bmesh.new(); bm.from_mesh(me); bm.faces.ensure_lookup_table(); bm.normal_update()
L = []
for f in bm.faces:
    hit = tree.find_nearest(f.calc_center_median())
    L.append(lab[hit[2]])
def majority(it):
    for _ in range(it):
        ch = 0
        for f in bm.faces:
            nb = [L[g.index] for e in f.edges for g in e.link_faces if g is not f]
            for v in set(nb):
                if v != L[f.index] and nb.count(v) >= 2: L[f.index] = v; ch += 1
        if not ch: break
def islands():
    seen = [False] * len(bm.faces); out = []
    for f in bm.faces:
        if seen[f.index]: continue
        st = [f]; seen[f.index] = True; comp = []
        while st:
            a = st.pop(); comp.append(a.index)
            for e in a.edges:
                for g in e.link_faces:
                    if not seen[g.index] and L[g.index] == L[a.index]: seen[g.index] = True; st.append(g)
        out.append(comp)
    return out
def absorb():
    for _ in range(4):
        ch = 0
        for comp in sorted(islands(), key=len):
            if len(comp) > 90 or NAMES[L[comp[0]]].startswith('foot') and len(comp) > 8: continue
            cs = set(comp); nb = {}
            for i in comp:
                for e in bm.faces[i].edges:
                    for g in e.link_faces:
                        if g.index not in cs: nb[L[g.index]] = nb.get(L[g.index], 0) + e.calc_length()
            if not nb: continue
            best = max(nb, key=nb.get)
            for i in comp: L[i] = best
            ch += 1
        if not ch: break
majority(8); absorb(); majority(4)
# the outside back is one cloth that wraps over the top rail
for i in range(len(L)):
    if L[i] == NAMES.index('back_rail'): L[i] = NAMES.index('rear')
# slide boundary vertices onto the true seam line
moved = 0
for v in bm.verts:
    if len({L[f.index] for f in v.link_faces}) > 1:
        co, i, d = kd.find(v.co)
        if d < 0.010:
            old = v.co.copy(); v.co = co
            bm.normal_update()
            if any(f.calc_area() < 2e-6 for f in v.link_faces): v.co = old
            else: moved += 1
bm.normal_update()
for f in bm.faces: f.smooth = True
for e in bm.edges:
    e.seam = len(e.link_faces) == 2 and L[e.link_faces[0].index] != L[e.link_faces[1].index]
    e.smooth = True
    # sharp only where real: the wooden feet
    if len(e.link_faces) == 2 and (NAMES[L[e.link_faces[0].index]].startswith('foot') or NAMES[L[e.link_faces[1].index]].startswith('foot')) and e.calc_face_angle(0) > math.radians(40):
        e.smooth = False
lay = bm.faces.layers.int.new('panel')
for f in bm.faces: f[lay] = L[f.index]
# the arm side is one strip that may close on itself: nothing to cut; feet: cut one vertical edge loop
bm.to_mesh(me); bm.free()
print('low tris', len(me.polygons), 'snapped', moved)

# ---- unwrap
bpy.ops.object.select_all(action='DESELECT'); low.select_set(True); bpy.context.view_layer.objects.active = low
if not me.uv_layers: me.uv_layers.new(name='UVMap')
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT')
bpy.ops.uv.unwrap(method='MINIMUM_STRETCH', margin=0.0, iterations=40)
bpy.ops.object.mode_set(mode='OBJECT')
nf = len(me.polygons)
P = np.array([[me.vertices[v].co[:] for v in p.vertices] for p in me.polygons])
UV = np.empty(len(me.loops) * 2, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2).astype(np.float64)
panel = np.empty(nf, np.int32); me.attributes['panel'].data.foreach_get('value', panel)
# UV islands: faces joined across an edge whose uvs match
par = list(range(nf))
def find(x):
    while par[x] != x: par[x] = par[par[x]]; x = par[x]
    return x
edges = {}
for i, p in enumerate(me.polygons):
    vs = list(p.vertices)
    for k in range(3):
        a, b = vs[k], vs[(k + 1) % 3]
        key = (min(a, b), max(a, b))
        ua, ub = UV[i, k], UV[i, (k + 1) % 3]
        if a > b: ua, ub = ub, ua
        if key in edges:
            j, va, vb = edges[key]
            if np.abs(va - ua).max() < 1e-5 and np.abs(vb - ub).max() < 1e-5: par[find(i)] = find(j)
        else: edges[key] = (i, ua, ub)
isl = np.array([find(i) for i in range(nf)])
_, isl = np.unique(isl, return_inverse=True)
e1 = P[:, 1] - P[:, 0]; e2 = P[:, 2] - P[:, 0]
cr = np.cross(e1, e2); A3 = np.linalg.norm(cr, axis=1) / 2; N = cr / np.maximum(2 * A3[:, None], 1e-20)
def upright(isl_id):
    m = isl == isl_id
    u1 = UV[m, 1] - UV[m, 0]; u2 = UV[m, 2] - UV[m, 0]
    Au = (u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]) / 2
    nm = NAMES[np.bincount(panel[m]).argmax()]
    nbar = (N[m] * A3[m, None]).sum(0) / A3[m].sum()
    # warp runs front-to-back on flat panels, top-to-bottom on upright ones
    ref = np.array((0.0, 0.7, 0.7)) if not nm.startswith(('arm_side', 'foot')) else np.array((0.0, 0.0, 1.0))
    if nm.startswith('arm_top'): ref = np.array((0.0, 1.0, 0.0))
    if nm == 'bottom': ref = np.array((0.0, 1.0, 0.0))
    d = ref - N[m] * (N[m] @ ref)[:, None]
    g11 = (e1[m] ** 2).sum(1); g12 = (e1[m] * e2[m]).sum(1); g22 = (e2[m] ** 2).sum(1)
    det = np.maximum(g11 * g22 - g12 ** 2, 1e-30)
    b1 = (d * e1[m]).sum(1); b2 = (d * e2[m]).sum(1)
    a = (g22 * b1 - g12 * b2) / det; b = (g11 * b2 - g12 * b1) / det
    v = a[:, None] * u1 + b[:, None] * u2
    v /= np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-20)
    mean = (v * A3[m, None]).sum(0)
    ang = math.pi / 2 - math.atan2(mean[1], mean[0])
    c, s = math.cos(ang), math.sin(ang)
    R2 = np.array(((c, -s), (s, c)))
    k = math.sqrt(A3[m].sum() / max(np.abs(Au).sum(), 1e-20))
    low_density = 0.2 if nm == 'bottom' else 0.7 if nm == 'rear' else 1.0
    U_ = UV[m].reshape(-1, 2) @ R2.T * k * low_density
    U_ -= U_.min(0)
    UV[m] = U_.reshape(-1, 3, 2)
    return nm
names = [upright(i) for i in range(isl.max() + 1)]
UV /= 4.0
me.uv_layers[0].data.foreach_set('uv', UV.reshape(-1).astype(np.float32))
bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
bpy.ops.uv.pack_islands(rotate=False, margin_method='FRACTION', margin=0.002, shape_method='CONCAVE')
bpy.ops.object.mode_set(mode='OBJECT')
me.uv_layers[0].data.foreach_get('uv', (tmp := np.empty(nf * 6, np.float32))); UV = tmp.reshape(nf, 3, 2).astype(np.float64)
st = uvlib.stats(UV, P, res=4096, texres=4096)
print('islands', isl.max() + 1, st)
for i in range(isl.max() + 1):
    m = isl == i
    c = uvlib.raster(UV[m], 1024); ov = (c > 1).sum() / max((c > 0).sum(), 1)
    if ov > 0.004 or m.sum() > 500: print(' ', names[i], int(m.sum()), 'selfoverlap %.3f' % ov, 'area', round(float(A3[m].sum()), 3))
np.savez(W + '/low.npz', isl=isl, panel=panel, names=np.array(NAMES), mm_per_texel=1000 / st['px_per_m_p50'])
for o in [o for o in bpy.data.objects if o.name != 'low']: bpy.data.objects.remove(o)
bpy.ops.wm.save_as_mainfile(filepath=BL + '/low.blend', compress=True)
