"""jacket_over_chair: an old faded-navy cotton chore jacket dropped over the top rail of chair_wood_white and left to
Blender's own cloth solver (CPU). blender.sh jacket.py [sim|build]   (sim writes work/jacket_sim.npz; build uses it)
Coordinates here are glTF's: x right, y up, z the chair's open side; origin the chair's floor centre."""
import bpy, os, sys, math, time
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C
from common import lin, srgb, sm, noise, fbm, lib, glbw, uvlib

H = 0.018                                    # cloth grid for the solver, and of the file
HW, LEN, AH, SL, NECK = 0.243, 0.700, 0.215, 0.545, 0.072
RAIL_Z, RAIL_TOP = -0.245, 0.9565
FOLD = 0.235                                 # how far down the body from the shoulder the rail takes it
NPZ = f'{C.WORK}/jacket_sim.npz'

def B(p): return (p[0], -p[2], p[1])
def G(p): return (p[0], p[2], -p[1])

# ------------------------------------------------------------------ the pattern

def top_edge(x, front):
    k = abs(x) / HW
    s = 0.045 * k ** 1.5
    if abs(x) < NECK: s += (0.055 if front else 0.014) * math.cos(math.pi / 2 * x / NECK) ** (0.6 if front else 1.0)
    return s

def line(a, b, h=H): return np.linspace(a, b, max(2, int(round(abs(b - a) / h)) + 1))

class Pattern:
    def __init__(self):
        self.X, self.R, self.faces, self.sheets = [], [], [], {}
    def sheet(self, name, nu, nv, start, rest, outer_up):
        idx = np.zeros((nv, nu), int); uvm = np.zeros((nv, nu, 2))
        for j in range(nv):
            for i in range(nu):
                idx[j, i] = len(self.X); self.X.append(np.array(start(i, j), float)); r = rest(i, j); self.R.append(np.array(r, float))
        r = np.array([[self.R[idx[j, i]] for i in range(nu)] for j in range(nv)])
        du = r[nv // 2, -1] - r[nv // 2, 0]; dv = r[-1, nu // 2] - r[0, nu // 2]
        up = np.cross(du, dv)[1] > 0
        flip = up != outer_up
        self.sheets[name] = dict(idx=idx, flip=flip, rest=np.array([[(r[j, i, 0], -r[j, i, 2]) for i in range(nu)] for j in range(nv)]))
        for j in range(nv - 1):
            for i in range(nu - 1):
                q = [idx[j, i], idx[j, i + 1], idx[j + 1, i + 1], idx[j + 1, i]]
                if flip: q = q[::-1]
                self.faces.append(q)

def make_pattern():
    pt = Pattern()
    half = line(0.0025, HW)
    half = np.unique(np.r_[line(0.0025, NECK), line(NECK, HW)].round(5))
    xs_back = np.unique(np.r_[-half, 0.0, half].round(5))
    nv_arm = int(round(AH / H)) + 1; nv_low = int(round((LEN - AH) / H))
    def s_of(x, j, front):
        t = top_edge(x, front)
        if j < nv_arm: return t + (AH - t) * j / (nv_arm - 1)
        return AH + (LEN - AH) * (j - nv_arm + 1) / nv_low
    nv = nv_arm + nv_low
    YC, ZC = 0.943, -0.257                      # the middle of the top rail's section
    def face(y): return float(np.interp(y, (0.40, 0.45, 0.76, 0.956), (-0.150, -0.155, -0.208, -0.243)))   # front of the leaning back
    def drape(d, r):
        """d metres along the cloth from the rail's crest (negative: the seat side), r the layer's radius."""
        half = math.pi / 2 * r
        if abs(d) <= half: return YC + r * math.cos(d / r), ZC - r * math.sin(d / r)
        y = YC - (abs(d) - half)
        lean = face(y) - face(YC)
        return y, ZC + lean + (r if d < 0 else -r)
    def body(xs, front):
        def start(i, j):
            x = xs[i]; s = s_of(x, j, front)
            d = s - FOLD - 0.050 * x / HW - 0.012 * math.sin(x * 17)      # thrown on askew: one side hangs lower
            y, z = drape(d, 0.052 if front else 0.040)
            hang = min(1.0, max(0.0, abs(d) - 0.04) / 0.22)
            # the cloth starts gathered into uneven upright folds, which gravity and its stiffness then settle
            wave = 0.026 * math.sin(x * 33 + 1.1 + 1.7 * math.sin(x * 11)) + 0.012 * math.sin(x * 71 + s * 9)
            z += (-1 if d > 0 else 1) * (wave * hang + 0.020 * hang)
            return (x * (1 - 0.13 * hang) + 0.010, y, z)
        def rest(i, j):
            x = xs[i]; s = s_of(x, j, front)
            return (x, 0, -s)
        return start, rest
    for name, xs, front in (('front_l', -half[::-1], True), ('front_r', half, True), ('back', xs_back, False)):
        st, rs = body(xs, front)
        pt.sheet(name, len(xs), nv, st, rs, outer_up=front)
    # sleeves: a runs across from the shoulder (0) to under the arm, t along the arm
    tv = line(0, SL)
    a_at = [s_of(HW, j, True) - top_edge(HW, True) for j in range(nv_arm)]
    width = lambda t: float(np.interp(t, (0, 0.14, 0.36, 0.52, SL), (a_at[-1], 0.168, 0.145, 0.112, 0.108)))
    for side, sign in (('l', -1), ('r', 1)):
        for half_name, up in (('top', True), ('bot', False)):
            def rest(i, j, sign=sign):
                t = tv[i]; a = a_at[j] / a_at[-1]
                return (sign * (HW + t), 0, -(top_edge(HW, True) + a * width(t)))
            def start(i, j, sign=sign, up=up):
                t = tv[i]; a = a_at[j] / a_at[-1]
                s = top_edge(HW, True) + a * width(t)
                y, z = drape(s - FOLD, 0.052 if up else 0.040)
                root = np.array((sign * HW + 0.010, y, z))
                if sign > 0:                                           # free: out past the right post, to swing down
                    d = np.array((0.62, -0.78, -0.06)); d /= np.linalg.norm(d)
                    p = root + d * t
                else:                                                  # caught: between the fronts and the chair back
                    d = np.array((0.80, -0.60, 0.0))
                    across = np.array((-0.60, -0.80, 0.0))
                    ym = YC - 0.04 + d[1] * t + across[1] * (a - 0.5) * width(t)
                    p = np.array((-HW + 0.01 + d[0] * t + across[0] * (a - 0.5) * width(t), min(ym, 0.975), face(min(ym, 0.95)) + (0.016 if up else 0.007)))
                    k = min(1.0, t / 0.09)
                    p = root * (1 - k) + p * k
                return tuple(p)
            pt.sheet(f'sleeve_{side}_{half_name}', len(tv), nv_arm, start, rest, outer_up=up)
    # seams
    parent = list(range(len(pt.X)))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    def join(a, b): parent[find(a)] = find(b)
    fl, fr, bk = (pt.sheets[n]['idx'] for n in ('front_l', 'front_r', 'back'))
    nb = bk.shape[1]; nf = fr.shape[1]
    for j in range(nv_arm - 1, nv):                                       # side seams below the arm
        join(fl[j, 0], bk[j, 0]); join(fr[j, -1], bk[j, -1])
    for i, x in enumerate(half):                                          # shoulder seams
        if x >= NECK - 1e-6:
            join(fr[0, i], bk[0, int(np.argmin(np.abs(xs_back - x)))])
            join(fl[0, nf - 1 - i], bk[0, int(np.argmin(np.abs(xs_back + x)))])
    for side, fcol, bcol, front in (('l', 0, 0, fl), ('r', nf - 1, nb - 1, fr)):
        top = pt.sheets[f'sleeve_{side}_top']['idx']; bot = pt.sheets[f'sleeve_{side}_bot']['idx']
        for j in range(nv_arm):
            join(top[j, 0], front[j, fcol]); join(bot[j, 0], bk[j, bcol])
        for i in range(len(tv)):
            join(top[0, i], bot[0, i]); join(top[-1, i], bot[-1, i])
    roots = sorted({find(i) for i in range(len(pt.X))})
    new = {r: k for k, r in enumerate(roots)}
    remap = np.array([new[find(i)] for i in range(len(pt.X))])
    X = np.zeros((len(roots), 3)); R = np.zeros_like(X); n = np.zeros(len(roots))
    for i, k in enumerate(remap): X[k] += pt.X[i]; R[k] += pt.R[i]; n[k] += 1
    X /= n[:, None]; R /= n[:, None]
    faces = []
    for q in pt.faces:
        f = []
        for v in (remap[q]):
            if v not in f: f.append(int(v))
        if len(f) >= 3: faces.append(f)
    for s in pt.sheets.values(): s['idx'] = remap[s['idx']]
    pins = []
    for x in (-0.19, -0.11, -0.035, 0.04, 0.115, 0.19):
        k = int(np.argmin(np.abs(X[bk.ravel() if False else remap[bk].ravel()] - (x, RAIL_TOP + 0.006, RAIL_Z)).sum(1))) if False else None
        cand = pt.sheets['back']['idx'].ravel()
        k = int(cand[np.argmin(np.linalg.norm(X[cand] - (x, YC + 0.040, ZC), axis=1))])
        pins.append(k)
    return pt, X, R, faces, pins

# ------------------------------------------------------------------ the chair

def chair():
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=C.CHAIR)
    o = next(q for q in bpy.data.objects if q not in before and q.type == 'MESH')
    bpy.context.view_layer.update()
    return o

def proxy():
    """what the solver collides with: the leaning back as one slab with a rounded crest (no gaps to thread), and the seat."""
    def prism(name, ring_yz, x0, x1, nx=14):
        n = len(ring_yz)
        V = [B((x0 + (x1 - x0) * i / nx, y, z)) for i in range(nx + 1) for y, z in ring_yz]
        F = [(i * n + k, i * n + (k + 1) % n, (i + 1) * n + (k + 1) % n, (i + 1) * n + k) for i in range(nx) for k in range(n)]
        F += [tuple(range(n))[::-1], tuple(nx * n + k for k in range(n))]
        return V, F
    face = lambda y: float(np.interp(y, (0.40, 0.45, 0.76, 0.956), (-0.150, -0.155, -0.208, -0.243)))
    ys = [0.42, 0.50, 0.58, 0.66, 0.76, 0.84, 0.90, 0.942]
    ring = [(y, face(y)) for y in ys]
    ring += [(0.952, face(0.945) - 0.004), (0.9565, face(0.945) - 0.014), (0.952, face(0.945) - 0.024)]
    ring += [(y, face(y) - 0.028) for y in ys[::-1]]
    V, F = prism('back', ring, -0.214, 0.214)
    V2, F2 = prism('seat', [(0.395, 0.156), (0.447, 0.156), (0.447, -0.245), (0.395, -0.245)], -0.212, 0.210, 6)
    F += [tuple(i + len(V) for i in f) for f in F2]; V += V2
    me = bpy.data.meshes.new('proxy'); me.from_pydata(V, [], F); me.update()
    import bmesh
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.recalc_face_normals(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('proxy', me); bpy.context.scene.collection.objects.link(o)
    return o

def solid_boxes(o):
    """the chair's own pieces as boxes (glTF space), from the loose parts of its mesh."""
    me = o.data
    P = np.array([G(o.matrix_world @ v.co) for v in me.vertices])
    q = np.round(P / 2e-4).astype(np.int64)
    _, w = np.unique(q, axis=0, return_inverse=True)
    parent = list(range(w.max() + 1))
    def find(x):
        while parent[x] != x: parent[x] = parent[parent[x]]; x = parent[x]
        return x
    for poly in me.polygons:
        v = list(poly.vertices)
        for a in v[1:]: parent[find(w[a])] = find(w[v[0]])
    roots = np.array([find(x) for x in w])
    return [(P[roots == r].min(0), P[roots == r].max(0)) for r in np.unique(roots)]

# ------------------------------------------------------------------ the solver

def simulate():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    S = bpy.context.scene
    pt, X, R, faces, pins = make_pattern()
    ch = proxy()
    col = ch.modifiers.new('col', 'COLLISION')
    cs = ch.collision; cs.thickness_outer = 0.004; cs.thickness_inner = 0.004; cs.cloth_friction = 40.0; cs.damping = 0.6
    me = bpy.data.meshes.new('j'); me.from_pydata([B(p) for p in X], [], faces); me.update()
    o = bpy.data.objects.new('j', me); S.collection.objects.link(o)
    o.shape_key_add(name='Basis')
    rk = o.shape_key_add(name='rest')
    for i, k in enumerate(rk.data): k.co = B((R[i][0], RAIL_TOP + 0.01, R[i][2] + FOLD + RAIL_Z))
    vg = o.vertex_groups.new(name='pin'); vg.add(pins, 1.0, 'REPLACE')
    # the pinned points of the back ride down onto the rail in the first second; the rest falls freely
    dk = o.shape_key_add(name='down', from_mix=False)
    for i, k in enumerate(dk.data): k.co = o.data.shape_keys.key_blocks['Basis'].data[i].co
    for i in pins: dk.data[i].co = B((X[i][0], RAIL_TOP + 0.005, -0.257))
    dk.value = 0.0; dk.keyframe_insert('value', frame=2); dk.value = 1.0; dk.keyframe_insert('value', frame=28)
    md = o.modifiers.new('cloth', 'CLOTH'); s = md.settings
    s.quality = 12; s.mass = 0.8; s.air_damping = 1.0
    s.tension_stiffness = 40; s.compression_stiffness = 40; s.shear_stiffness = 30; s.bending_stiffness = 7.0
    s.tension_damping = 25; s.compression_damping = 25; s.shear_damping = 25; s.bending_damping = 0.5
    s.vertex_group_mass = 'pin'; s.pin_stiffness = 1.0
    s.rest_shape_key = o.data.shape_keys.key_blocks['rest']
    cc = md.collision_settings
    cc.collision_quality = 4; cc.distance_min = 0.004; cc.use_self_collision = True; cc.self_distance_min = 0.0028; cc.self_friction = 5; cc.impulse_clamp = 4.0; cc.self_impulse_clamp = 2.0
    frames = 110
    S.frame_start = 1; S.frame_end = frames; md.point_cache.frame_start = 1; md.point_cache.frame_end = frames
    t = time.time()
    out = None
    for f in range(1, frames + 1):
        S.frame_set(f)
        if f % 25 == 0 or f == frames:
            dg = bpy.context.evaluated_depsgraph_get(); e = o.evaluated_get(dg).to_mesh()
            V = np.array([G(v.co) for v in e.vertices])
            move = 0.0 if out is None else float(np.abs(V - out).max())
            out = V
            print('frame', f, 'time', round(time.time() - t), 'min', V.min(0).round(3), 'max', V.max(0).round(3), 'moved', round(move, 4), flush=True)
    np.savez(NPZ, X=out, pins=np.array(pins))
    print('verts', len(out), 'faces', len(faces))

# ------------------------------------------------------------------ from cloth to garment

def vertex_normals(X, faces):
    N = np.zeros_like(X)
    for f in faces:
        p = X[f]
        n = np.zeros(3)
        for k in range(len(f)): n += np.cross(p[k], p[(k + 1) % len(f)])
        N[f] += n
    return N / np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)

def inside(tree, p):
    """odd crossings on two of three slanted rays: the point is in the chair's wood."""
    votes = 0
    for d in ((0.99, 0.11, 0.07), (-0.08, 0.99, 0.12), (0.06, -0.13, -0.99)):
        d = Vector(d).normalized(); o = Vector(B(p)); n = 0
        for _ in range(12):
            h = tree.ray_cast(o, d, 2.0)
            if h[0] is None: break
            n += 1; o = h[0] + d * 1e-5
        votes += n % 2
    return votes >= 2

class Garment:
    """triangles with chart ids and flat coordinates in metres; the charts are packed into one atlas at the end."""
    def __init__(self): self.P, self.N, self.F, self.chart, self.kind = [], [], [], [], []; self.charts = {}
    def tri(self, p, n, uv, chart, kind):
        p = np.array(p)
        if np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) < 4e-9: return
        a, b, c = np.array(uv)
        if abs((b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]) < 1e-10: return
        self.P.append(p); self.N.append(np.array(n)); self.F.append(np.array(uv)); self.chart.append(chart); self.kind.append(kind)
    def quad(self, p, n, uv, chart, kind):
        d0 = np.linalg.norm(p[0] - p[2]); d1 = np.linalg.norm(p[1] - p[3])
        order = ((0, 1, 2), (0, 2, 3)) if d0 <= d1 else ((0, 1, 3), (1, 2, 3))
        for t in order: self.tri([p[i] for i in t], [n[i] for i in t], [uv[i] for i in t], chart, kind)

def build():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pt, X0, R, faces, pins = make_pattern()
    d = np.load(NPZ); X = d['X']
    assert len(X) == len(X0)
    ch = chair(); boxes = solid_boxes(ch)
    dg = bpy.context.evaluated_depsgraph_get(); chair_tree = BVHTree.FromObject(ch, dg)
    def push_out(P, gap):
        n = 0
        for i in range(len(P)):
            hit = inside(chair_tree, P[i])
            near, nor, _, dist = chair_tree.find_nearest(Vector(B(P[i])))
            near = np.array(G(near)); nor = np.array(G(nor))
            if hit:
                P[i] = near + nor * gap; n += 1
            elif dist < gap:
                P[i] = near + (P[i] - near) / max(dist, 1e-9) * gap
        return n
    print('pushed out of the chair', push_out(X, 0.003))
    # quiet the solver's small chatter without losing the folds
    nb = [set() for _ in X]
    for f in faces:
        for k in range(len(f)): nb[f[k]].add(f[(k + 1) % len(f)]); nb[f[(k + 1) % len(f)]].add(f[k])
    for it in range(2):
        for lam in (0.45, -0.47):
            avg = np.array([X[list(q)].mean(0) for q in nb])
            X = X + lam * (avg - X)
    # creases a worn cotton coat keeps: low swells along the hang
    N = vertex_normals(X, faces)
    q = R * (1.0, 1.0, 1.0)
    X = X + N * ((fbm(q[:, [0, 2]] * (1.0, 0.55), 0.075, 5) - 0.5) * 0.0075 + (fbm(q[:, [0, 2]], 0.03, 9, 2) - 0.5) * 0.0028)[:, None]
    sheets = pt.sheets
    # a sleeve keeps some of its round: part the two halves between the seams, most at the cuff
    N = vertex_normals(X, faces)
    for name, s in sheets.items():
        if not name.startswith('sleeve'): continue
        idx = s['idx']; nv, nu = idx.shape
        for j in range(1, nv - 1):
            for i in range(3, nu):
                X[idx[j, i]] += N[idx[j, i]] * 0.011 * math.sin(math.pi * j / (nv - 1)) ** 0.7 * min(1.0, (i - 2) / 6) * (0.75 + 0.25 * i / nu)
    push_out(X, 0.0035)
    N = vertex_normals(X, faces)
    g = Garment()
    OPEN = {}                                          # for each sheet: distance (in grid cells) to an opening
    THICK = 0.0026
    for name, s in sheets.items():
        idx, rest, flip = s['idx'], s['rest'], s['flip']
        nv, nu = idx.shape
        sgn = 1.0
        def uv(j, i, r=rest): return np.array((r[j, i, 0], r[j, i, 1]))       # metres: across, and down the cloth
        sleeve = name.startswith('sleeve')
        def deep(j, i):
            if sleeve: return i >= nu - 8                                  # inside the cuff
            if j >= nv - 9: return True                                    # inside the hem
            if name == 'front_l' and i >= nu - 4: return True
            if name == 'front_r' and i <= 3: return True
            return j <= 6 and abs(rest[j, i, 0]) < NECK + 0.035            # inside the neck
        for j in range(nv - 1):
            for i in range(nu - 1):
                c = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
                if flip: c = c[::-1]
                v = [idx[a] for a in c]
                p = [X[k] for k in v]; n = [N[k] for k in v]; t = [uv(*a) for a in c]
                g.quad(p, n, t, name, 0)
                if deep(j, i):
                    ip = [X[k] - N[k] * THICK for k in v]
                    g.quad(ip[::-1], [-x for x in n][::-1], t[::-1], 'in_' + name, 1)
        def rim(cells):                                   # the turned edge that shows the cloth's thickness
            run = 0.0
            for a, b in zip(cells, cells[1:]):
                va, vb = idx[a], idx[b]
                L = np.linalg.norm(X[vb] - X[va])
                pa, pb = X[va], X[vb]; qa, qb = pa - N[va] * THICK, pb - N[vb] * THICK
                e = pb - pa
                out = np.cross(e, N[va]); out /= max(np.linalg.norm(out), 1e-12)
                inner = X[idx[(min(max(a[0], 1), nv - 2), min(max(a[1], 1), nu - 2))]]
                quad = [pa, pb, qb, qa]
                if np.dot(out, inner - pa) > 0: out = -out
                if np.dot(np.cross(quad[1] - quad[0], quad[2] - quad[0]), out) < 0: quad = quad[::-1]; u = [(run + L, THICK), (run + L, 0), (run, 0), (run, THICK)][::-1]; u = [(run, THICK), (run + L, THICK), (run + L, 0), (run, 0)][::-1]
                else: u = [(run, 0), (run + L, 0), (run + L, THICK), (run, THICK)]
                g.quad(quad, [out] * 4, [np.array(x) for x in u], 'rim_' + name, 2)
                run += L
        if sleeve: rim([(j, nu - 1) for j in range(nv)])
        else:
            rim([(nv - 1, i) for i in range(nu)])
            if name == 'front_l': rim([(j, nu - 1) for j in range(nv)])
            if name == 'front_r': rim([(j, 0) for j in range(nv)])
            rim([(0, i) for i in range(nu) if abs(rest[0, i, 0]) <= NECK + 1e-4])

    # ---- points on a panel by pattern place, to lay the collar, pockets and buttons on
    def lookup(name):
        s = sheets[name]; idx, rest = s['idx'], s['rest']
        tris = []
        nv, nu = idx.shape
        for j in range(nv - 1):
            for i in range(nu - 1):
                for c in (((j, i), (j, i + 1), (j + 1, i + 1)), ((j, i), (j + 1, i + 1), (j + 1, i))):
                    tris.append(([np.array((rest[a][0], rest[a][1])) for a in c], [idx[a] for a in c]))
        def at(x, sdown, lift):
            p = np.array((x, sdown)); best = None
            for t, v in tris:
                a, b, c = t
                det = (b - a)[0] * (c - a)[1] - (b - a)[1] * (c - a)[0]
                if abs(det) < 1e-12: continue
                w1 = ((p - a)[0] * (c - a)[1] - (p - a)[1] * (c - a)[0]) / det
                w2 = ((b - a)[0] * (p - a)[1] - (b - a)[1] * (p - a)[0]) / det
                m = min(1 - w1 - w2, w1, w2)
                if best is None or m > best[0]: best = (m, w1, w2, v)
                if m >= -1e-9: break
            m, w1, w2, v = best
            w = np.clip(np.array((1 - w1 - w2, w1, w2)), 0, 1); w /= w.sum()
            n = (N[v] * w[:, None]).sum(0); n /= np.linalg.norm(n)
            return (X[v] * w[:, None]).sum(0) + n * lift, n
        return at
    FL, FR, BK = lookup('front_l'), lookup('front_r'), lookup('back')
    def applique(chart, kind, nu, nv, place, thick=0.0022):
        """place(a, b) -> (point, normal, flat) over a, b in 0..1; a face and its turned edge."""
        P = np.zeros((nv, nu, 3)); Nn = np.zeros((nv, nu, 3)); F = np.zeros((nv, nu, 2))
        for j in range(nv):
            for i in range(nu):
                P[j, i], Nn[j, i], F[j, i] = place(i / (nu - 1), j / (nv - 1))
        e = np.cross(P[nv // 2, -1] - P[nv // 2, 0], P[-1, nu // 2] - P[0, nu // 2])
        flip = np.dot(e, Nn[nv // 2, nu // 2]) < 0
        for j in range(nv - 1):
            for i in range(nu - 1):
                c = [(j, i), (j, i + 1), (j + 1, i + 1), (j + 1, i)]
                if flip: c = c[::-1]
                g.quad([P[a] for a in c], [Nn[a] for a in c], [F[a] for a in c], chart, kind)
        ring = [(0, i) for i in range(nu)] + [(j, nu - 1) for j in range(1, nv)] + [(nv - 1, i) for i in range(nu - 2, -1, -1)] + [(j, 0) for j in range(nv - 2, -1, -1)]
        centre = P.reshape(-1, 3).mean(0); run = 0.0
        for a, b in zip(ring, ring[1:]):
            pa, pb = P[a], P[b]; L = np.linalg.norm(pb - pa)
            qa, qb = pa - Nn[a] * thick, pb - Nn[b] * thick
            out = np.cross(pb - pa, Nn[a]); out /= max(np.linalg.norm(out), 1e-12)
            if np.dot(out, (pa + pb) / 2 - centre) < 0: out = -out
            quad = [pa, pb, qb, qa]; u = [(run, 0), (run + L, 0), (run + L, thick), (run, thick)]
            if np.dot(np.cross(quad[1] - quad[0], quad[2] - quad[0]), out) < 0: quad = quad[::-1]; u = [(run, thick), (run + L, thick), (run + L, 0), (run, 0)]
            g.quad(quad, [out] * 4, [np.array(x) for x in u], 'edge_' + chart, kind)
            run += L
    # collar: a turned-down point collar lying on both fronts and the back of the neck
    for name, at, sgn in (('collar_l', FL, -1), ('collar_r', FR, 1)):
        def place(a, b, at=at, sgn=sgn):
            x0 = 0.006 + (NECK + 0.006 - 0.006) * a
            s0 = top_edge(sgn * min(x0, NECK - 0.001), True) + 0.003
            wide = 0.082 * (1 - 0.40 * a)
            x = sgn * (x0 + b * (0.030 * (1 - a) + 0.012)); s = s0 + b * wide * (1 - 0.55 * a) - b * 0.006 * a
            p, n = at(x, max(s, top_edge(x, True) + 0.002), 0.0032 + 0.0045 * math.sin(math.pi * (1 - b) * 0.5) ** 2 + 0.002 * b * (1 - a))
            return p, n, np.array((a * 0.11, b * 0.08))
        applique(name, 3, 8, 5, place)
    def back_collar(a, b):
        x = -(NECK + 0.004) + 2 * (NECK + 0.004) * a
        s = top_edge(x, False) + 0.004 + b * 0.048
        p, n = BK(x, s, 0.0042 + 0.007 * (1 - b) ** 2)
        return p, n, np.array((a * 0.17, b * 0.052))
    applique('collar_b', 3, 12, 4, back_collar)
    # two patch pockets low on the fronts and one on the breast; the low right one gapes with what was left in it
    def pocket(chart, at, x0, x1, s0, s1, gape, nu=9, nv=9):
        def place(a, b):
            x = x0 + (x1 - x0) * a; s = s0 + (s1 - s0) * b
            belly = math.sin(math.pi * a) ** 0.7
            lift = 0.0036 + gape * belly * max(0, 1 - b * 1.6) + gape * 0.8 * belly * math.sin(math.pi * min(1, b * 1.05)) ** 2
            p, n = at(x, s + gape * 0.9 * belly * (1 - b) ** 2, lift)
            return p, n, np.array((a * abs(x1 - x0), b * (s1 - s0)))
        applique(chart, 4, nu, nv, place)
    pocket('pocket_r', FR, 0.050, 0.200, 0.455, 0.600, 0.016)
    pocket('pocket_l', FL, -0.200, -0.050, 0.455, 0.600, 0.004, 8, 8)
    pocket('pocket_c', FL, -0.178, -0.072, 0.140, 0.255, 0.002, 6, 6)
    # four dished buttons down the right front, three button holes on the left; one button at each cuff
    def button(at, x, s, key, r=0.0098):
        c, n = at(x, s, 0.0048)
        t1 = np.cross(n, (0.0, 1.0, 0.0) if abs(n[1]) < 0.9 else (1.0, 0.0, 0.0)); t1 /= np.linalg.norm(t1); t2 = np.cross(n, t1)
        k = 12
        ring = lambda rr, h: [c + (t1 * math.cos(2 * math.pi * i / k) + t2 * math.sin(2 * math.pi * i / k)) * rr + n * h for i in range(k)]
        foot, lip, dish = ring(r, -0.0034), ring(r * 0.93, 0.0012), ring(r * 0.52, 0.0002)
        flat = lambda rr, i: np.array((rr * math.cos(2 * math.pi * i / k), rr * math.sin(2 * math.pi * i / k)))
        for r0, r1, a0, a1 in ((foot, lip, 0.0145, 0.0098), (lip, dish, 0.0098, 0.005)):
            for i in range(k):
                j = (i + 1) % k
                p = [r0[i], r0[j], r1[j], r1[i]]
                fn = np.cross(p[1] - p[0], p[2] - p[0]); fn /= np.linalg.norm(fn)
                if np.dot(fn, p[0] - (c - n * 0.004)) < 0: p = p[::-1]; fn = -fn; uvs = [flat(a1, i), flat(a1, j), flat(a0, j), flat(a0, i)]
                else: uvs = [flat(a0, i), flat(a0, j), flat(a1, j), flat(a1, i)]
                g.quad(p, [fn] * 4, uvs, key, 5)
        for i in range(1, k - 1):
            p = [dish[0], dish[i], dish[i + 1]]
            if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), n) < 0: p = p[::-1]
            g.tri(p, [n] * 3, [flat(0.005, 0), flat(0.005, i), flat(0.005, i + 1)], key, 5)
    for k, s in enumerate((0.125, 0.235, 0.345, 0.455)):
        button(FR, 0.022, s, f'button{k}')
    for k, side in enumerate(('l', 'r')):
        sh = sheets[f'sleeve_{side}_top']; idx = sh['idx']; nv, nu = idx.shape
        at = lookup(f'sleeve_{side}_top'); r = sh['rest']
        j = nv // 2
        button(at, float(r[j, -3, 0]), float(r[j, -3, 1]), f'button_cuff{k}', 0.0082)

    P = np.array(g.P); Nn = np.array(g.N); F = np.array(g.F)
    lo, hi = C.bounds(P)
    print('raw tris', len(P), 'bounds', lo.round(4), hi.round(4))
    # ---- atlas
    names = sorted(set(g.chart)); chart = np.array(g.chart); kind = np.array(g.kind)
    size, pad = 2048, 4
    boxes2 = {}
    for n in names:
        m = chart == n
        a = F[m].reshape(-1, 2).min(0); b = F[m].reshape(-1, 2).max(0)
        scale = 0.42 if n.startswith('in_') else (1.0 if not n.startswith(('rim_', 'edge_')) else 0.6)
        boxes2[n] = (a, b - a, scale)
    def lay(ppm):
        x = y = row = 0; out = {}
        for n in sorted(names, key=lambda n: -boxes2[n][1][1] * boxes2[n][2]):
            a, wh, sc = boxes2[n]
            w, h = int(math.ceil(wh[0] * sc * ppm)) + 2 * pad, int(math.ceil(wh[1] * sc * ppm)) + 2 * pad
            turn = False
            if w > size: w, h = h, w; turn = True
            if w > size: return None
            if x + w > size: x = 0; y += row; row = 0
            if y + h > size: return None
            out[n] = (x + pad, y + pad, turn); x += w; row = max(row, h)
        return out
    l, h_ = 200.0, 4000.0
    for _ in range(24):
        m = (l + h_) / 2
        if lay(m): l = m
        else: h_ = m
    pos = lay(l); print('texels per metre', round(l))
    U = np.zeros_like(F)
    for n in names:
        m = chart == n; a, wh, sc = boxes2[n]; x, y, turn = pos[n]
        q = (F[m] - a) * sc * l
        if turn: q = np.stack([q[..., 1], wh[0] * sc * l - q[..., 0]], -1)
        U[m] = (q + (x, y)) / size                               # v down
    return g, P, Nn, U, F, chart, kind, boxes, chair_tree, ch

def paint(g, P, Nn, U, F, chart, kind, chair_tree):
    size = 2048
    up = U.copy(); up[..., 1] = 1 - up[..., 1]
    fid, bar = lib.raster(up, size, size)
    mask = fid >= 0
    f = fid[mask]; b = bar[mask][..., None]
    pos = (P[f] * b).sum(1); flat = (F[f] * b).sum(1); nor = (Nn[f] * b).sum(1)
    ck = kind[f]; cn = chart[f]
    # occlusion from the cloth itself and the chair, per corner
    tree = BVHTree.FromPolygons([tuple(v) for v in P.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(P))])
    rng = np.random.default_rng(3)
    dirs = rng.normal(size=(40, 3)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    cache = {}
    def ao_at(p, n):
        key = tuple(np.round(np.r_[p, n], 3))
        if key in cache: return cache[key]
        hit = tot = 0
        o = Vector(p + n * 0.003)
        for d in dirs:
            w = float(np.dot(d, n))
            if w <= 0.1: continue
            tot += w
            if tree.ray_cast(o, Vector(d), 0.10)[0] is not None: hit += w
            elif chair_tree.ray_cast(Vector(B(p + n * 0.003)), Vector(B(d)), 0.10)[0] is not None: hit += w
        cache[key] = 1 - hit / max(tot, 1e-6)
        return cache[key]
    vao = np.array([[ao_at(P[i, k], Nn[i, k]) for k in range(3)] for i in range(len(P))])
    ao = (vao[f] * b[..., 0]).sum(1)
    n = len(f)
    s, t = flat[:, 0].astype(np.float64), flat[:, 1].astype(np.float64)
    st = np.stack([s, t], -1)
    # faded navy cotton drill
    alb = np.ones((n, 3), np.float32) * np.array((0.046, 0.070, 0.112), np.float32)
    twill = np.sin((s + t) * 2 * math.pi / 0.0030 + 2.5 * noise(st, 0.006, 2))
    slub = noise(np.stack([s / 9, t], -1), 0.0016, 3); slub2 = noise(np.stack([s, t / 9], -1), 0.0016, 4)
    alb *= (1 + twill * 0.10 + (slub - 0.5) * 0.34 + (slub2 - 0.5) * 0.24)[:, None]
    alb *= (0.86 + 0.28 * fbm(pos, 0.13, 6))[:, None]
    pale = np.array((0.165, 0.205, 0.255), np.float32)
    faded = np.clip(sm(nor[:, 1], 0.25, 0.95) * sm(pos[:, 1], 0.78, 0.98) * 0.85 + sm(fbm(pos, 0.09, 8), 0.52, 0.82) * 0.45, 0, 1)
    alb = alb + (pale - alb) * (faded * 0.55)[:, None]
    fleck = sm(noise(st, 0.0016, 11), 0.78, 0.93)
    alb = alb + (pale - alb) * (fleck * 0.28)[:, None]
    # seams, double topstitch and the worn ridges they make
    stitch = np.zeros(n, np.float32); ridge = np.zeros(n, np.float32); height = np.zeros(n, np.float32)
    def along(d, coord):
        nonlocal stitch, ridge, height
        for off in (0.0045, 0.0105):
            line_ = np.abs(d - off) < 0.0008
            stitch = np.maximum(stitch, line_ * (0.55 + 0.45 * (np.sin(coord * 2 * math.pi / 0.0048) > -0.3)))
        ridge = np.maximum(ridge, (1 - sm(np.abs(d), 0.001, 0.004)) * 1.0)
        height = height + 0.0006 * np.exp(-((d - 0.0075) / 0.004) ** 2) - 0.0008 * np.exp(-(d / 0.0016) ** 2)
    for name in np.unique(cn):
        m = cn == name
        ss, tt = s[m], t[m]
        base = name[3:] if name.startswith('in_') else name
        fld = []
        if base.startswith('sleeve'):
            sgn = -1 if '_l_' in base else 1
            arm = sgn * ss - HW
            fld = [(arm, tt), (SL - arm - 0.050, tt), (SL - arm, tt)]
        elif base.startswith(('front', 'back')):
            fld = [(LEN - tt - 0.022, ss), (HW - np.abs(ss), tt)]
            if base.startswith('front'): fld.append((np.abs(np.abs(ss) - 0.034), tt))
            if base == 'back': fld.append((np.abs(tt - 0.105), ss))
        elif base.startswith(('pocket', 'collar')):
            a0, a1, b0, b1 = ss.min(), ss.max(), tt.min(), tt.max()
            fld = [(ss - a0, tt), (a1 - ss, tt), (b1 - tt, ss)]
            fld.append((tt - b0 + (0.004 if base.startswith('pocket') else 0.0), ss))
        sub_st, sub_r, sub_h = stitch[m], ridge[m], height[m]
        for dist, coord in fld:
            for off in (0.0045, 0.0105):
                hit = np.abs(dist - off) < 0.0008
                sub_st = np.maximum(sub_st, hit * (0.5 + 0.5 * (np.sin(coord * 2 * math.pi / 0.0048) > -0.3)))
            sub_r = np.maximum(sub_r, 1 - sm(np.abs(dist - 0.0005), 0.001, 0.004))
            sub_h = sub_h + 0.0007 * np.exp(-((dist - 0.0075) / 0.0042) ** 2) - 0.0007 * np.exp(-(dist / 0.0016) ** 2)
        stitch[m], ridge[m], height[m] = sub_st, sub_r, sub_h
    pucker = noise(st, 0.006, 13)
    alb = alb + (pale - alb) * (ridge * 0.55 * sm(noise(st, 0.014, 14), 0.3, 0.75))[:, None]
    alb = alb + (np.array((0.17, 0.165, 0.14), np.float32) - alb) * (stitch * 0.6)[:, None]
    height = height - 0.0004 * stitch
    # button holes on the left front, chalky grime at the cuffs and pocket mouths
    for hs in (0.125, 0.235, 0.345, 0.455):
        hole = (cn == 'front_l') & (np.abs(s + 0.022) < 0.0095) & (np.abs(t - hs) < 0.0024)
        alb[hole] *= np.where(np.abs(t[hole] - hs) < 0.0007, 0.25, 1.9)[:, None]; height[hole] -= 0.0004
    mouth = np.char.startswith(cn.astype(str), 'pocket') & (t < 0.014)
    cuff = np.char.startswith(cn.astype(str), 'sleeve') & (np.abs(s) - HW > SL - 0.022)
    grime = (mouth * 0.8 + cuff * 1.0) * sm(noise(pos, 0.011, 15), 0.3, 0.8)
    alb = alb + (np.array((0.10, 0.085, 0.062), np.float32) - alb) * (grime * 0.5)[:, None]
    paint_fleck = sm(noise(pos, 0.0042, 16), 0.935, 0.97) * sm(noise(pos, 0.08, 17), 0.62, 0.75)
    alb = alb + (np.array((0.45, 0.43, 0.38), np.float32) - alb) * (paint_fleck * 0.7)[:, None]
    rough = 0.88 + 0.08 * (noise(st, 0.01, 20) - 0.5) - ridge * 0.06
    # the collar is the same drill, less faded, rubbed pale along its points
    cord = np.char.find(cn.astype(str), 'collar') >= 0
    alb[cord] *= (0.90 + 0.12 * np.sin((s[cord] - t[cord]) * 2 * math.pi / 0.0030))[:, None]
    inner = ck == 1
    alb[inner] *= np.array((0.80, 0.82, 0.86), np.float32)
    but = ck == 5
    rr = np.hypot(s, t)
    br = np.array((0.050, 0.028, 0.016), np.float32) * (0.75 + 0.6 * noise(pos, 0.004, 21))[:, None]
    br[(np.hypot(np.abs(s) - 0.0022, np.abs(t) - 0.0000) < 0.0011) & (rr < 0.006)] = 0.004
    br[(np.abs(t) < 0.00045) & (np.abs(s) < 0.0024)] = (0.12, 0.11, 0.09)
    alb[but] = br[but]; rough[but] = 0.34; height[but] = 0
    occ = np.clip(0.30 + 0.70 * ao, 0, 1)
    # tangent normals from the height and the weave
    def full(v, fill):
        a = np.full((size, size) + v.shape[1:], fill, np.float32); a[mask] = v; return a
    weave = 0.00007 * twill + 0.00010 * (slub - 0.5) + 0.00007 * (pucker - 0.5)
    H_ = full((height + weave * (~but)).astype(np.float32), 0.0)
    ppm = np.sqrt(np.abs(np.cross(np.c_[U[:, 1] - U[:, 0]], np.c_[U[:, 2] - U[:, 0]])) * size ** 2 / np.maximum(np.abs(np.cross(F[:, 1] - F[:, 0], F[:, 2] - F[:, 0])), 1e-12))
    H_ = lib.dilate(H_[..., None], mask, 4)[..., 0]
    dy, dx = np.gradient(H_)
    k = full(ppm[f].astype(np.float32), 1000.0)
    nrm = np.stack([-dx * k, dy * k, np.ones_like(dx)], -1); nrm[~mask] = (0, 0, 1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    A = lib.dilate(full(alb.astype(np.float32), 0.0), mask, 8)
    Rg = lib.dilate(full(rough.astype(np.float32), 0.0)[..., None], mask, 8)[..., 0]
    O = lib.dilate(full(occ.astype(np.float32), 0.0)[..., None], mask, 8)[..., 0]
    nrm = lib.dilate(nrm.astype(np.float32), mask, 8)
    grown = lib.dilate(mask.astype(np.float32)[..., None], mask, 8)[..., 0] > 0.5
    A[~grown] = (0.04, 0.055, 0.085); Rg[~grown] = 0.9; O[~grown] = 1
    return C.maps('jacket_over_chair', A, Rg, O, np.zeros_like(Rg), nrm)

def finish():
    g, P, Nn, U, F, chart, kind, boxes, chair_tree, ch = build()
    images = paint(g, P, Nn, U, F, chart, kind, chair_tree)
    name = 'jacket_over_chair:fabric:interior'
    geo = dict(P=P, N=Nn / np.maximum(np.linalg.norm(Nn, axis=2, keepdims=True), 1e-12), U=U, M=np.full(len(P), name))
    bpy.data.objects.remove(ch)
    geo = glbw.clean(geo, [])
    if len(geo['M']) > 9900:
        n0 = len(geo['M'])
        geo = glbw.decimate(geo, 9700 / n0, [name])
        print('decimated', n0, '->', len(geo['M']))
    # does it cut into the chair, and does it rest on the rail
    V = geo['P'].reshape(-1, 3)
    mids = np.concatenate([V, geo['P'].mean(1), (geo['P'] + np.roll(geo['P'], 1, 1)).reshape(-1, 3) / 2])
    depth = np.zeros(len(mids))
    for i, p in enumerate(mids):
        if inside(chair_tree, p): depth[i] = chair_tree.find_nearest(Vector(B(p)))[3]
    cut = int((depth > 0.002).sum())
    rail = max(boxes, key=lambda b: (b[1][1], b[1][0] - b[0][0]))
    near = V[(np.abs(V[:, 0]) < 0.18) & (np.abs(V[:, 2] - RAIL_Z) < 0.03) & (V[:, 1] > 0.9)]
    gaps = []
    for x in np.linspace(-0.17, 0.17, 18):
        col = near[np.abs(near[:, 0] - x) < 0.015]
        if len(col): gaps.append(col[:, 1].max() - RAIL_TOP)
    report = dict(samples=len(mids), samples_deeper_than_2mm_inside_the_chair=cut, deepest_mm=round(float(depth.max()) * 1000, 1),
                  cloth_top_over_rail_mm=[round(float(min(gaps)) * 1000, 1), round(float(max(gaps)) * 1000, 1)] if gaps else None, lowest_point_m=round(float(V[:, 1].min()), 3))
    print('CHAIR', report)
    old = __import__('json').load(open(f'{C.ASSETS}/jacket_over_chair/jacket_over_chair.provenance.json'))
    mats = {name: C.spec(name, 'jacket_over_chair', 0.0)}
    C.finish('jacket_over_chair', {'jacket_over_chair.glb': ([('body', np.zeros(3), geo)], mats, images)}, title='faded navy chore jacket left over a chair back',
             changes=['a sewn pattern (two fronts, back, two two-piece sleeves) dropped on the chair by Blender\'s cloth solver, self collision on; one sleeve free, one caught inside',
                      'turned edges, lined openings, point collar, three patch pockets (one gaping), four buttons and two cuff buttons added on the draped cloth',
                      'faded navy cotton drill, double topstitching, wear and fading drawn by script; occlusion by ray casting, in the ORM map only'],
             sources=[C.source(C.CHAIR, author='Kuutti Siitonen', page='https://polyhaven.com/a/painted_wooden_chair_01', licence='CC0-1.0', use='the chair the cloth was settled on; nothing of it is in the file')],
             boxes=[], scripts=['jacket.py', 'common.py', 'glbw.py', 'uvlib.py', 'lib.py'], extra=dict(origin='the origin of chair_wood_white: place both with one transform', chair_contact=report), old_prov=old)

if __name__ == '__main__':
    a = C.args()
    if not a or 'sim' in a: simulate()
    if not a or 'build' in a: finish()
