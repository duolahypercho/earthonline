"""Groups of small things lying as they were left: build, place by dropping, paint, one atlas, one material.

Model frame: x right, y away from the viewer (front faces -y), z up, metres. GLB: +Y up, front +Z.
Objects are built at their own origin, then turned and dropped onto what is already there.
Charts, packing, scans and lettering come from lib.py (copy of hard/scripts/lib.py).
"""
import bpy, csv, datetime, hashlib, json, math, os, struct, sys
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lib, build, check
from lib import V, norm, sstep, fbm, vnoise

LIVING, TEAM, OUT = lib.LIVING, lib.TEAM, lib.OUT
ITEMS = os.path.join(TEAM, 'items', 'out')
DOWN = os.path.join(LIVING, 'downloads')
LUMA = build.LUMA.astype(np.float32)

def lin(c):
    """sRGB 0..255 -> linear."""
    return build.lin(np.array(c, np.float64) / 255.0).astype(np.float32)

# ------------------------------------------------------------ surfaces: scan, repeat (m), mean colour, ...
def S(sid, tile, color, contrast=1.0, rough=0.6, rough_var=1.0, bump=1.0, metal=0.0, rot=False):
    return lib.Surf(sid, tile, color, contrast, rough, rough_var, bump, metal, rot)

SURFS = {
    'paper':     S('Paper001', 0.22, lin((212, 207, 196)), 0.6, 0.82, 0.5, 0.6),
    'newsprint': S('Paper001', 0.22, lin((182, 176, 160)), 0.8, 0.88, 0.5, 0.8),
    'cardboard': S('Chipboard004', 0.6, lin((150, 120, 84)), 0.5, 0.78, 0.7, 0.4),
    'card':      S('Paper001', 0.3, lin((190, 182, 168)), 0.6, 0.62, 0.5, 0.4),
    'glaze':     S('Porcelain002', 0.3, lin((214, 208, 194)), 0.4, 0.16, 0.4, 0.3),
    'plastic':   S('Plastic010', 0.18, lin((34, 33, 32)), 0.5, 0.45, 0.8, 0.6),
    'plastic_s': S('Plastic013B', 0.25, lin((60, 58, 55)), 0.4, 0.38, 0.6, 0.5),
    'rubber':    S('Rubber004', 0.15, lin((45, 44, 43)), 0.6, 0.70, 0.6, 0.7),
    'metal':     S('Metal032', 0.25, lin((150, 146, 140)), 0.5, 0.40, 0.8, 0.5, 1.0),
    'brass':     S('Metal032', 0.25, lin((150, 118, 66)), 0.6, 0.42, 0.8, 0.5, 1.0),
    'paint':     S('Paint001', 0.5, lin((198, 192, 176)), 0.35, 0.55, 0.6, 0.45),
    'fibre':     S('Fabric030', 0.12, lin((110, 100, 90)), 1.0, 0.92, 0.6, 1.2),
    'wood':      S('fine_grained_wood', 0.6, lin((110, 82, 55)), 1.0, 0.55, 0.8, 0.8),
}

# ------------------------------------------------------------ colour scans from items/out and CC0 pictures
_img = {}

def image_from_bytes(data, ext='jpg'):
    p = os.path.join(bpy.app.tempdir, 'src.' + ext)
    open(p, 'wb').write(data)
    return build.load_px(p)[..., :3].astype(np.float32)

def bil(img, u, v):
    """u right, v down, 0..1, clamped."""
    H, W = img.shape[:2]
    x = np.clip(u * W - 0.5, 0, W - 1.001); y = np.clip(v * H - 0.5, 0, H - 1.001)
    x0 = x.astype(np.int64); y0 = y.astype(np.int64)
    fx = (x - x0)[..., None]; fy = (y - y0)[..., None]
    a = img[y0, x0] * (1 - fx) + img[y0, x0 + 1] * fx
    b = img[y0 + 1, x0] * (1 - fx) + img[y0 + 1, x0 + 1] * fx
    return a * (1 - fy) + b * fy

class Print:
    """a CC0 picture, used only as a printed picture. window = (u0, v0, u1, v1) of the file."""
    used = set()
    def __init__(self, pid):
        self.pid = pid
        Print.used.add(pid)
        if pid not in _img:
            a = image_from_bytes(open(f'{DOWN}/prints/{pid}.jpg', 'rb').read())
            k = max(1, a.shape[1] // 2400)
            a = a[:a.shape[0] // k * k, :a.shape[1] // k * k]
            a = a.reshape(a.shape[0] // k, k, a.shape[1] // k, k, 3).mean((1, 3))
            _img[pid] = build.lin(a).astype(np.float32)
        self.a = _img[pid]

    def at(self, u, v, window, aspect, fade=0.0, gray=0.0):
        """u, v in 0..1 of the printed area (v down); aspect = printed width / height."""
        u0, v0, du = window
        H, W = self.a.shape[:2]
        dv = du * W / aspect / H
        c = bil(self.a, u0 + u * du, np.clip(v0 + v * dv, 0, 1))
        if gray:
            c = c + (((c @ LUMA)[..., None] * np.array((1.05, 1.0, 0.9), np.float32)) - c) * gray
        c = 0.045 + np.clip(c, 0, 1) * 0.66
        c = c + (np.array((0.55, 0.52, 0.47), np.float32) - c) * fade
        return np.clip(c, 0.04, 0.75).astype(np.float32)

class Scan:
    """one item of items/out: its mesh in the model frame and its maps, sampled by projection.
    fit(lo, hi) stretches its bounds to the asked box; spin turns it (deg about z) first."""
    used = set()
    def __init__(self, item, spin=0.0, match=None):
        Scan.used.add(item)
        key = (item, match)
        if key not in _img:
            path = f'{ITEMS}/{item}/{item}.glb'
            raw = open(path, 'rb').read()
            jl = struct.unpack_from('<I', raw, 12)[0]; j = json.loads(raw[20:20 + jl]); blob = raw[28 + jl:]
            def acc(i):
                a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
                t = {5126: np.float32, 5125: np.uint32, 5123: np.uint16}[a['componentType']]; n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
                return np.frombuffer(blob, t, a['count'] * n, v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(a['count'], n)
            def tex(t):
                if t is None: return None
                im = j['images'][j['textures'][t['index']]['source']]; v = j['bufferViews'][im['bufferView']]
                return image_from_bytes(blob[v['byteOffset']:v['byteOffset'] + v['byteLength']], 'png' if 'png' in im['mimeType'] else 'jpg')
            P, U, M, mats = [], [], [], []
            for node in j['nodes']:
                if 'mesh' not in node: continue
                tr = np.array(node.get('translation', [0, 0, 0]))
                for p in j['meshes'][node['mesh']]['primitives']:
                    m = j['materials'][p['material']]
                    if 'glass' in m.get('name', '') or m.get('alphaMode') == 'BLEND': continue
                    idx = acc(p['indices']).reshape(-1, 3).astype(np.int64)
                    q = (acc(p['attributes']['POSITION']) + tr)[idx]
                    P.append(np.stack([q[..., 0], -q[..., 2], q[..., 1]], -1))
                    U.append(acc(p['attributes']['TEXCOORD_0'])[idx])
                    pbr = m.get('pbrMetallicRoughness', {})
                    alb = tex(pbr.get('baseColorTexture'))
                    mats.append(dict(name=m.get('name'), alb=build.lin(alb).astype(np.float32), nrm=tex(m.get('normalTexture')), orm=tex(pbr.get('metallicRoughnessTexture'))))
                    M += [len(mats) - 1] * len(idx)
            _img[key] = (np.concatenate(P).astype(float), np.concatenate(U).astype(np.float32), np.array(M), mats)
        P, U, M, mats = _img[key]
        a = math.radians(spin)
        R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        self.P, self.U, self.M, self.mats = P @ R.T, U, M, mats
        self.lo, self.hi = self.P.reshape(-1, 3).min(0), self.P.reshape(-1, 3).max(0)
        self.mean = None

    def fit(self, lo, hi):
        k = (V(*hi) - V(*lo)) / np.maximum(self.hi - self.lo, 1e-6)
        Q = (self.P - self.lo) * k + V(*lo)
        s = Scan.__new__(Scan); s.__dict__.update(self.__dict__); s.P, s.lo, s.hi = Q, V(*lo), V(*hi)
        s.tree = BVHTree.FromPolygons([tuple(v) for v in Q.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(Q))])
        e1 = Q[:, 1] - Q[:, 0]; e2 = Q[:, 2] - Q[:, 0]
        d1 = self.U[:, 1] - self.U[:, 0]; d2 = self.U[:, 2] - self.U[:, 0]
        det = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        det = np.where(np.abs(det) < 1e-12, 1e-12, det)[:, None]
        T = norm((e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / det)
        B = norm(-(e2 * d1[:, 0:1] - e1 * d2[:, 0:1]) / det)      # OpenGL green: against v
        N = norm(np.cross(e1, e2))
        s.T, s.B, s.N = T, B, N
        return s

    def sample(self, P, N):
        """P, N: (h, w, 3) in this scan's frame -> linear albedo, normal (same frame), roughness, metal."""
        flat = P.reshape(-1, 3).astype(float); nf = N.reshape(-1, 3).astype(float)
        n = len(flat)
        tri = np.zeros(n, np.int64); hit = np.zeros((n, 3))
        for i in range(n):
            o = Vector(flat[i] + nf[i] * 0.02); d = Vector(-nf[i])
            h = self.tree.ray_cast(o, d, 0.08)
            if h[0] is None:
                h = self.tree.find_nearest(Vector(flat[i]))
            hit[i] = h[0]; tri[i] = h[2]
        A = self.P[tri, 0]; e1 = self.P[tri, 1] - A; e2 = self.P[tri, 2] - A; w = hit - A
        a = (e1 * e1).sum(1); b = (e1 * e2).sum(1); c = (e2 * e2).sum(1); d = (w * e1).sum(1); e = (w * e2).sum(1)
        den = np.maximum(a * c - b * b, 1e-20)
        v1 = np.clip((c * d - b * e) / den, 0, 1); v2 = np.clip((a * e - b * d) / den, 0, 1)
        uv = self.U[tri, 0] * (1 - v1 - v2)[:, None] + self.U[tri, 1] * v1[:, None] + self.U[tri, 2] * v2[:, None]
        alb = np.zeros((n, 3), np.float32); nn = self.N[tri].astype(np.float32); rough = np.full(n, 0.6, np.float32); metal = np.zeros(n, np.float32)
        for k, m in enumerate(self.mats):
            s = self.M[tri] == k
            if not s.any(): continue
            u, v = uv[s, 0] % 1.0, uv[s, 1] % 1.0
            alb[s] = bil(m['alb'], u, v)
            if m['orm'] is not None:
                o = bil(m['orm'], u, v); rough[s] = o[..., 1]; metal[s] = o[..., 2]
            if m['nrm'] is not None:
                t = bil(m['nrm'], u, v) * 2 - 1
                nn[s] = norm(self.T[tri[s]] * t[..., 0:1] + self.B[tri[s]] * t[..., 1:2] + self.N[tri[s]] * t[..., 2:3])
        sh = P.shape[:2]
        return alb.reshape(P.shape), nn.reshape(P.shape), rough.reshape(sh), metal.reshape(sh)

# ------------------------------------------------------------ the group
def rotz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])

def rotx(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])

def roty(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])

class Thing(lib.Model):
    def __init__(self, item, wall=False):
        super().__init__(0)
        self.item, self.wall = item, wall
        self.groups = []                       # (name, first solid, one past last)

    # every solid can carry its own painter and surface
    def paint(self, solid, fn=None, surf=None):
        if surf: solid.surf = surf
        if fn: solid.painters = getattr(solid, 'painters', []) + [fn]
        return solid

    def _solid(self, name, mat, node, detail):
        s = super()._solid(name, mat, node, detail)
        s.surf = mat; s.painters = []; s.R, s.T = np.eye(3), np.zeros(3)
        return s

    def move(self, solids, R=None, T=(0, 0, 0)):
        """rigid move of finished solids; painters keep seeing the object's own frame."""
        R = np.eye(3) if R is None else R
        T = V(*T)
        for s in solids:
            if not hasattr(s, 'llo'):
                s.llo, s.lhi = s.lo.copy(), s.hi.copy()
            s.tri = [list(np.array(t) @ R.T + T) for t in s.tri]
            p = np.array(s.tri).reshape(-1, 3); s.lo, s.hi = p.min(0), p.max(0)
            for c in self.charts.values():
                if c.solid is s:
                    def fn(ss, tt, f=c.fn, R=R, T=T):
                        P, N = f(ss, tt)
                        return P @ R.T + T, N @ R.T
                    c.fn = fn
            s.T = R @ s.T + T; s.R = R @ s.R

    # ---- support and dropping ----
    def tree(self, solids=None, ground=True):
        P = [np.array(s.tri).reshape(-1, 3) for s in (self.solids if solids is None else solids) if s.tri]
        if ground:
            if self.wall:
                P.append(V(-3, 0, -3, 3, 0, 3, 3, 0, -3, -3, 0, -3, -3, 0, 3, 3, 0, 3).reshape(-1, 3))
            else:
                P.append(V(-3, -3, 0, 3, -3, 0, 3, 3, 0, -3, -3, 0, 3, 3, 0, -3, 3, 0).reshape(-1, 3))
        P = np.concatenate(P)
        return BVHTree.FromPolygons([tuple(v) for v in P], [(i, i + 1, i + 2) for i in range(0, len(P), 3)])

    def height(self, tree, x, y, top=3.0):
        h = tree.ray_cast(Vector((float(x), float(y), top)), Vector((0, 0, -1)))
        return 0.0 if h[0] is None else max(h[0].z, 0.0)

    def _need(self, solids, under, below):
        P = np.array([t for s in solids for t in s.tri])
        pts = np.concatenate([P.reshape(-1, 3), P.mean(1), (P[:, 0] + P[:, 1]) / 2, (P[:, 1] + P[:, 2]) / 2, (P[:, 2] + P[:, 0]) / 2])
        need = -9.0
        for p in np.unique(np.round(pts, 5), axis=0):
            h = below.ray_cast(Vector((p[0], p[1], 3.0)), Vector((0, 0, -1)))
            if h[0] is not None: need = max(need, h[0].z - p[2])
        mine = self.tree(solids, ground=False)
        lo, hi = P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)
        for s in under:
            if not s.tri: continue
            for q in np.unique(np.round(np.array(s.tri).reshape(-1, 3), 5), axis=0):
                if lo[0] - .002 < q[0] < hi[0] + .002 and lo[1] - .002 < q[1] < hi[1] + .002:
                    h = mine.ray_cast(Vector((q[0], q[1], -3.0)), Vector((0, 0, 1)))
                    if h[0] is not None: need = max(need, q[2] - h[0].z)
        return need

    def _lower(self, solids, under, below, lift=0.0):
        self.move(solids, T=(0, 0, self._need(solids, under, below) + lift))

    def drop(self, solids, under=None, lift=0.0, settle=True):
        """lower (or raise) solids as one rigid thing until they rest on what was there before them."""
        ids = {id(s) for s in solids}
        under = [s for s in self.solids if id(s) not in ids] if under is None else under
        below = self.tree(under)
        need = self._need(solids, under, below)
        self.move(solids, T=(0, 0, need + lift))
        for _ in range(3 if settle else 0):
            # lean a rigid thing onto what is really under it: fit a plane to the support below its lowest points
            Q = np.array([t for s in solids for t in s.tri]).reshape(-1, 3)
            bottom = np.unique(np.round(Q[Q[:, 2] < Q[:, 2].min() + 0.004], 4), axis=0)
            if len(bottom) > 2:
                rg = np.random.default_rng(3)
                pick = rg.integers(0, len(bottom), (80, 3)); wt = rg.dirichlet((1, 1, 1), 80)
                bottom = np.concatenate([bottom, (bottom[pick] * wt[..., None]).sum(1)])
            A, z = [], []
            for p in bottom:
                h = below.ray_cast(Vector((p[0], p[1], p[2] + 0.006)), Vector((0, 0, -1)))
                if h[0] is not None:
                    A.append((p[0], p[1], 1.0)); z.append(h[0].z - p[2])
            if len(A) < 3: break
            A, z = np.array(A), np.array(z)
            if np.ptp(A[:, 0]) < 0.004 or np.ptp(A[:, 1]) < 0.004: break
            w = np.ones(len(z))
            for _k in range(4):              # weight the high points: it rests on those
                sol = np.linalg.lstsq(A * w[:, None], z * w, rcond=None)[0]
                res = z - A @ sol
                w = np.where(res > 0, 1.0, 0.25)
            ax, ay = np.clip(sol[:2], -0.09, 0.09)
            if abs(ax) + abs(ay) < 0.002: break
            cen = Q.mean(0)
            R = roty(-math.degrees(math.atan(ax))) @ rotx(math.degrees(math.atan(ay)))
            self.move(solids, R=R, T=cen - R @ cen)
            self.move(solids, T=(0, 0, 0.05))
            self._lower(solids, under, below, lift)
        Q = np.array([t for s in solids for t in s.tri]).reshape(-1, 3)
        bottom = np.unique(np.round(Q[Q[:, 2] < Q[:, 2].min() + 0.0003], 5), axis=0)
        gaps = []
        for p in bottom:
            h = below.ray_cast(Vector((p[0], p[1], p[2] + 0.002)), Vector((0, 0, -1)))
            gaps.append(p[2] - (h[0].z if h[0] is not None else 0.0))
        print('rest', solids[0].name, 'bottom points', len(gaps), 'gap mm min/med/max', np.round([min(gaps) * 1000, np.median(gaps) * 1000, max(gaps) * 1000], 1))
        return need

    def group(self, name):
        return _Group(self, name)

class _Group:
    def __init__(self, thing, name):
        self.t, self.name = thing, name
    def __enter__(self):
        self.a = len(self.t.solids)
        return self
    def __exit__(self, *e):
        self.t.groups.append((self.name, self.a, len(self.t.solids)))
        return False
    @property
    def solids(self):
        return self.t.solids[self.a:]
    def place(self, x, y, rot=0.0, z=0.0, drop=True, tilt=None, lift=0.0, settle=True):
        t = self.t
        if tilt is not None:
            t.move(self.solids, R=tilt)
        t.move(self.solids, R=rotz(rot), T=(x, y, z + 0.4 if drop else z))
        if drop:
            t.drop(self.solids, lift=lift, settle=settle)

# ------------------------------------------------------------ painting one chart
class Ctx(lib.Ctx):
    def edge(self):
        d = np.sort(np.minimum(np.abs(self.local - self.lo), np.abs(self.hi - self.local)), axis=-1)
        return d[..., 1]

    def fill(self, mask, color, rough=None, metal=None):
        self.mix(mask, np.asarray(color, np.float32), rough, metal)

    def ink(self, tris, color, alpha=1.0, rough=None, u=None, v=None):
        """letters (triangles in the object's own (u, v), v upward along the rows of this chart)."""
        u = self.local[..., 0] if u is None else u
        v = self.local[..., 1] if v is None else v
        if len(tris) == 0: return
        a = lib.ink(u, v, tris) * alpha
        self.mix(a, np.asarray(color, np.float32), rough)

    def dust(self, amount=0.35):
        up = np.clip((self.N[..., 2] - 0.75) * 4, 0, 1)
        d = up * amount * sstep(0.35, 0.85, fbm(self.P, 0.05, 71, 4))
        d = d + up * amount * 1.4 * (vnoise(self.P / 0.0016, 93) > 0.965)
        self.mix(d * 0.55, np.array((0.34, 0.31, 0.27), np.float32), 0.9)

def shade(chart, D, pad, seed):
    D = D * chart.k
    s0 = chart.solid
    wpx = int(math.ceil(chart.w * D)) + 2 * pad; hpx = int(math.ceil(chart.h * D)) + 2 * pad
    s = (np.arange(wpx, dtype=np.float32) + 0.5 - pad) / D
    t = (hpx - pad - (np.arange(hpx, dtype=np.float32) + 0.5)) / D
    ss, tt = np.meshgrid(s, t)
    cs, ct = np.clip(ss, 0, chart.w), np.clip(tt, 0, chart.h)
    P, N = chart.fn(cs, ct)
    P = P.astype(np.float32); N = np.ascontiguousarray(N, np.float32)
    sf = SURFS[s0.surf]
    col, nxy, rgh, met, mean, rmean = lib.scan(sf.sid)
    h = int(hashlib.md5(f'{seed}|{s0.name}'.encode()).hexdigest()[:8], 16)
    off = ((h % 997) / 997.0, (h // 997 % 991) / 991.0)
    turn = (not (chart.grain == 't')) != sf.rot
    a, b = (tt, -ss) if turn else (ss, tt)
    u, v = a / sf.tile + off[0], b / sf.tile + off[1]
    c = Ctx()
    base = lib.bilinear(col, u, v)
    lum = np.clip((base @ LUMA) / max(float(mean @ LUMA), 1e-4), 0.05, 6.0)[..., None]
    ratio = np.clip(base / np.maximum(mean, 1e-4), 0.05, 6.0)
    ratio = lum * (ratio / np.maximum(lum, 0.05)) ** 0.3
    c.alb = (np.asarray(sf.color, np.float32) * ratio ** sf.contrast).astype(np.float32)
    c.rough = np.clip(sf.rough + (lib.bilinear(rgh, u, v) - rmean) * sf.rough_var, 0.05, 0.97).astype(np.float32)
    c.metal = np.full(ss.shape, sf.metal, np.float32)
    n2 = lib.bilinear(nxy, u, v) * sf.bump
    if turn:
        n2 = np.stack([-n2[..., 1], n2[..., 0]], -1)
    c.n2 = n2
    c.h = np.zeros(ss.shape, np.float32)
    c.P, c.N, c.s, c.t, c.w, c.ht = P, N, cs, ct, chart.w, chart.h
    c.name, c.face, c.seed = s0.name, chart.key.split('|')[1], seed + h % 100000
    c.local = ((P - s0.T) @ s0.R).astype(np.float32)
    c.nlocal = (N @ s0.R).astype(np.float32)
    c.lo, c.hi = getattr(s0, 'llo', s0.lo), getattr(s0, 'lhi', s0.hi)
    c.wn = None
    c.R = s0.R
    for fn in s0.painters:
        fn(c)
    n2 = c.n2
    if c.wn is not None:                 # world normals from a scan -> this chart's tangent frame
        gs = np.gradient(P, axis=1); gt = -np.gradient(P, axis=0)
        def fill(g):
            bad = (np.abs(g).sum(-1) < 1e-9)
            if bad.any() and (~bad).any():
                g[bad] = np.median(g[~bad], 0)
            return g
        Ts = norm(fill(gs)); Tt = norm(fill(gt))
        nz = np.maximum((c.wn * N).sum(-1), 0.3)
        n2 = np.stack([(c.wn * Ts).sum(-1) / nz, (c.wn * Tt).sum(-1) / nz], -1) * 0.8
        n2 = np.clip(n2, -0.8, 0.8)
        n2 = n2 / np.sqrt(1 + (n2 ** 2).sum(-1))[..., None]
    dhds = np.gradient(c.h, axis=1) * D
    dhdt = -np.gradient(c.h, axis=0) * D
    nz = np.sqrt(np.clip(1 - (n2 ** 2).sum(-1), 0.05, 1))
    nn = norm(np.stack([n2[..., 0] / nz - dhds, n2[..., 1] / nz - dhdt, np.ones_like(nz)], -1))
    diel = c.metal < 0.5
    alb = c.alb.copy()
    L = alb @ LUMA
    low = diel & (L < 0.032)
    alb[low] += (0.032 - L[low])[:, None]
    alb = build.srgb(np.clip(alb, 0.02, 0.80))
    orm = np.stack([np.ones_like(c.rough), np.clip(c.rough, 0.06, 0.95), np.clip(c.metal, 0, 1)], -1)
    return alb.astype(np.float32), (nn * 0.5 + 0.5).astype(np.float32), orm.astype(np.float32), P, N

def occlusion(tree, P, N, step=4, reach=0.03, strength=0.6):
    """contact darkening only (short rays), sampled every few texels."""
    ys = np.unique(np.r_[np.arange(0, P.shape[0], step), P.shape[0] - 1]); xs = np.unique(np.r_[np.arange(0, P.shape[1], step), P.shape[1] - 1])
    k = 10
    i = np.arange(k) + 0.5
    r = np.sqrt(i / k); th = i * 2.39996
    dirs = np.stack([r * np.cos(th), r * np.sin(th), np.sqrt(1 - r * r)], -1)
    occ = np.zeros((len(ys), len(xs)), np.float32)
    for a, y in enumerate(ys):
        for b, x in enumerate(xs):
            n = norm(N[y, x].astype(float))
            t = norm(np.cross(n, (0, 0, 1) if abs(n[2]) < 0.9 else (1, 0, 0))); bt = np.cross(n, t)
            o = Vector(P[y, x].astype(float) + n * 0.0007)
            s = 0.0
            for d in dirs:
                w = t * d[0] + bt * d[1] + n * d[2]
                h = tree.ray_cast(o, Vector(w), reach)
                if h[0] is not None:
                    s += 1 - 0.5 * h[3] / reach
            occ[a, b] = s / k
    full = np.empty((P.shape[0], len(xs)), np.float32)
    for b in range(len(xs)):
        full[:, b] = np.interp(np.arange(P.shape[0]), ys, occ[:, b])
    out = np.empty(P.shape[:2], np.float32)
    for y in range(P.shape[0]):
        out[y] = np.interp(np.arange(P.shape[1]), xs, full[y])
    return 1 - strength * np.clip(out, 0, 1)

# ------------------------------------------------------------ export
def rows(path):
    return list(csv.DictReader(open(path))) if os.path.exists(path) else []

def sha_file(p):
    return hashlib.sha256(open(p, 'rb').read()).hexdigest()

def export(T, title, changes, references, size_notes, collision=(), res=2048, seed=7, fonts=(), density=None, limit=6000, extra=None):
    item = T.item
    out = os.path.join(OUT, item); os.makedirs(out, exist_ok=True)
    used = {k for s in T.solids for k in s.ch}
    charts = {k: c for k, c in T.charts.items() if k in used}
    for c in charts.values():
        c.k = density(c) if density else 1.0
    pad = 3
    D, place = lib.pack(charts, res, pad)
    ntri = sum(len(s.tri) for s in T.solids)
    print('charts', len(charts), 'density', round(D), 'px/m', 'tris', ntri, flush=True)
    atlas = [np.zeros((res, res, 3), np.float32) for _ in range(3)]
    atlas[0][:] = 0.4; atlas[1][:] = (0.5, 0.5, 1.0); atlas[2][:] = (1.0, 0.6, 0.0)
    tree = T.tree()
    for key, c in charts.items():
        alb, nrm, orm, P, N = shade(c, D, pad, seed)
        orm[..., 0] = occlusion(tree, P, N)
        x, y = place[key]
        h, w = alb.shape[:2]
        for a, m in zip(atlas, (alb, nrm, orm)):
            a[y:y + h, x:x + w] = m[:res - y, :res - x]
    images = {f'{item}_{k}': build.jpg_bytes(a, 95) for k, a in zip(('albedo', 'normal', 'orm'), atlas)}
    geo = lib.geometry(T, place, charts, D, pad, res)['body']
    geo['M'] = np.where(geo['M'] == 'glass', 'ledge_glass:clear-glass', item)
    metal = 1.0 if (atlas[2][..., 2] > 0.5).any() else 0.0
    mats = {item: dict(name=item, metal=metal, rough=1.0, albedo=f'{item}_albedo', normal=f'{item}_normal', orm=f'{item}_orm')}
    if (geo['M'] != item).any():
        mats['ledge_glass:clear-glass'] = dict(name='ledge_glass:clear-glass', metal=0.0, rough=0.08, color=[0.82, 0.88, 0.85, 0.16], blend=True)
    extras = dict(item=item, license='CC0-1.0', source='original model, this project; CC0 scans (see provenance)')
    path = f'{out}/{item}.glb'
    blob = build.write_glb(path, [('body', np.zeros(3), geo)], mats, images, extras)
    boxes = []
    for a, b in collision:
        p = np.array([a, b]); q = np.stack([p[:, 0], p[:, 2], -p[:, 1]], -1)
        boxes.append(dict(min=lib.r4(q.min(0)), max=lib.r4(q.max(0))))
    json.dump(dict(item=item, front='+Z', boxes=boxes), open(f'{out}/collision.json', 'w'), indent=1)
    m = check.measure(path)
    for name, a, b in T.groups:
        P = np.concatenate([np.array(s.tri).reshape(-1, 3) for s in T.solids[a:b] if s.tri])
        print('group', name, 'x', np.round([P[:, 0].min(), P[:, 0].max()], 3), 'y', np.round([P[:, 1].min(), P[:, 1].max()], 3), 'z', np.round([P[:, 2].min(), P[:, 2].max()], 3), 'tris', sum(len(s.tri) for s in T.solids[a:b]))
    if m['nonmanifold_edges']:
        for s in T.solids:
            if s.tri:
                n = build.topology(np.array(s.tri))[0]['nonmanifold_edges']
                if n: print('nonmanifold in', s.name, n)
        Q = np.round(np.concatenate([np.array(s.tri) for s in T.solids if s.tri]).reshape(-1, 3) / 1e-5).astype(np.int64)
        _, ix = np.unique(Q, axis=0, return_inverse=True); ix = ix.reshape(-1, 3)
        names = [s.name for s in T.solids for _ in s.tri]
        E = {}
        for f, (a, b, c) in enumerate(ix):
            for u, v in ((a, b), (b, c), (c, a)): E.setdefault((min(u, v), max(u, v)), []).append(f)
        for fs in E.values():
            if len(fs) > 2: print('nonmanifold shared by', [names[f] for f in fs])
    lo, hi = geo['P'].reshape(-1, 3).min(0), geo['P'].reshape(-1, 3).max(0)
    u = list(m['uv'].values())[0]
    meta = dict(item=item, front='+Z', mount='wall' if T.wall else 'floor', size_m=lib.r4(hi - lo), size_note='size_m is [width x, height y, depth z] in the GLB',
                bounds_min=lib.r4(lo), bounds_max=lib.r4(hi), triangles=m['triangles'], triangle_limit=limit, texture_px=res, textures=m['textures'],
                median_texels_per_m=u['px_per_m_p50'], p05_texels_per_m=u['px_per_m_p05'], uv_overlap_pct=u['overlap_pct'], references=references, size_sources=size_notes,
                groups=[g[0] for g in T.groups], **(extra or {}))
    json.dump(meta, open(f'{out}/{item}.meta.json', 'w'), indent=1)
    fails = []
    if m['triangles'] > limit: fails.append(f'{m["triangles"]} triangles over {limit}')
    for k in ('bad_normals', 'zero_area', 'nonmanifold_edges', 'inside_out_closed_shells'):
        if m[k]: fails.append(f'{k} {m[k]}')
    if m['normals_against_face_pct'] > 0.5: fails.append(f'normals against face {m["normals_against_face_pct"]}%')
    if u['overlap_pct'] > 0.1: fails.append(f'uv overlap {u["overlap_pct"]}')
    if not T.wall and abs(lo[1]) > 0.0011: fails.append(f'lowest point {lo[1]:.4f} m')
    if T.wall and lo[2] < -0.0011: fails.append(f'behind the wall {lo[2]:.4f} m')
    if u['px_per_m_p50'] < (extra or {}).get('density_floor', 1000): fails.append(f'median density {u["px_per_m_p50"]} under 1000')
    srcs = []
    sids = sorted({SURFS[s.surf].sid for s in T.solids if s.tri and s.surf != 'glass'})
    cc0 = os.path.join(TEAM, '..', 'earth-online', 'external', 'cc0')
    for sid in [x for x in sids if os.path.isabs(x)]:
        aid = os.path.basename(sid)
        found = None
        repo = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(cc0))), 'native', 'assets', 'cc0-manifest.json')
        for jf in [os.path.join(cc0, j) for j in sorted(os.listdir(cc0)) if j.endswith('.json')] + [repo]:
            if found or not os.path.exists(jf): continue
            stack = [json.load(open(jf))]
            while stack and not found:
                o = stack.pop()
                if isinstance(o, dict):
                    if o.get('id') == aid and 'licence' in o: found = o
                    stack += list(o.values())
                elif isinstance(o, list):
                    stack += o
        assert found, ('no provenance for', aid)
        for f in sorted(os.listdir(sid)):
            if any(k in f for k in ('_diff', '_Color', '_nor_gl', '_NormalGL', '_arm', '_Roughness')) and '4k' not in f:
                p = os.path.join(sid, f)
                srcs.append(dict(file=f'external/cc0/{os.path.relpath(p, os.path.realpath(cc0))}', page=found.get('page'), author=', '.join(found.get('authors', [])), licence=found['licence'], sha256=sha_file(p), bytes=os.path.getsize(p)))
    for r in rows(f'{lib.HARD}/surfaces/manifest.csv'):
        if r['id'] in sids:
            srcs.append(dict(file=r['file'], page=r['page'], author=r['author'], licence=r['licence'], url=r['download_url'], sha256=r['sha256'], bytes=int(r['bytes'])))
    for it in sorted(Scan.used):
        p = json.load(open(f'{ITEMS}/{it}/{it}.provenance.json'))
        f = f'{ITEMS}/{it}/{it}.glb'
        srcs.append(dict(file=f'items/out/{it}/{it}.glb', page=p['page'], author=p['author'], licence=p['licence'], sha256=sha_file(f), bytes=os.path.getsize(f), sources=p.get('sourceFiles')))
    for r in rows(f'{DOWN}/manifest.csv'):
        if r['id'] in Print.used:
            srcs.append(dict(file=r['file'], page=r['page'], author=r['author'], licence=r['licence'], url=r['download_url'], sha256=r['sha256'], bytes=int(r['bytes'])))
    scripts = {f: sha_file(os.path.join(HERE, f)) for f in ('lib.py', 'kit.py', 'build.py', 'check.py', f'{item}.py')}
    prov = dict(version=f'things-{item}-v1', title=title, author='this project', page='not published: original model', licence='CC0-1.0', front='+Z',
                changes=changes, pivotAnchor=(extra or {}).get('origin') or ('middle of the back, on the wall' if T.wall else 'middle of the footprint at the standing height') + '; front +Z',
                assets={item: dict(path=f'public/assets/items/{item}/{item}.glb', sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob), triangles=m['triangles'], dimensionsM=meta['size_m'])},
                sourceFiles=srcs, fonts=[r for r in rows(f'{lib.HARD}/fonts/manifest.csv') if r['id'] in fonts],
                generator=dict(scripts=scripts, blender=bpy.app.version_string, date=datetime.date.today().isoformat()))
    json.dump(prov, open(f'{out}/{item}.provenance.json', 'w'), indent=1)
    json.dump(dict(item=item, fails=fails, measure=m), open(f'{out}/check.json', 'w'), indent=1)
    print('BUILT', item, meta['size_m'], 'tris', m['triangles'], 'texels/m', u['px_per_m_p50'], 'min_y', m['min_y'], 'FAIL' if fails else 'PASS', fails, flush=True)
