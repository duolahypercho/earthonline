"""A thin dark fringed throw, dropped on the low couch with cloth simulation. Item origin = the couch's origin."""
import bpy, bmesh, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
import cloth, drape
from mathutils import Vector
from mathutils.bvhtree import BVHTree
WIDE, LONG, STEP = 1.27, 1.52, 0.016          # 50 x 60 in, the common throw blanket size
ATLAS = 1.66                                  # metres across the atlas
RES = 4096
skip_sim = 'compose' in args()
bpy.ops.wm.open_mainfile(filepath=BL + '/low.blend')
S = cpu(32)
couch = bpy.data.objects['low']
dg = bpy.context.evaluated_depsgraph_get()
tree = BVHTree.FromObject(couch, dg)
def push_out(p, gap):
    p = p.copy(); p.y = min(p.y, 0.487)
    hit, n, i, d = tree.find_nearest(p)
    side = (p - hit).dot(n)
    if side < 0 and d < 0.06: return hit + n * gap
    if side >= 0 and d < gap: return hit + n * gap
    return p
nx, ny = int(WIDE / STEP) + 1, int(LONG / STEP) + 1
BACK = 0.465                                   # the couch's back plane (+Y here, -Z in the file)
YMAX = BACK + 0.022                            # nothing may go more than 3 cm behind it
if not skip_sim:
    # start wrapped loosely over the back: seat, up the back cushion, over its top, down the outside
    path = np.array([(-0.31, 0.55), (-0.02, 0.56), (0.10, 0.93), (0.22, 0.96), (0.38, 0.94), (0.485, 0.80), (0.487, 0.02)])
    cum = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    ang = math.radians(7)
    rest = []; start = []
    for j in range(ny):
        for i in range(nx):
            x = -WIDE / 2 + WIDE * i / (nx - 1); v = LONG * j / (ny - 1)
            rest.append((x, v, 0.0))
            # turned a little, so one corner hangs lower; gathered across, so folds form
            along = min(max(v + x * math.tan(ang) + 0.02, 0.0), cum[-1])
            y = float(np.interp(along, cum, path[:, 0])); z = float(np.interp(along, cum, path[:, 1]))
            ripple = 0.022 * math.sin(x * 19 + 1.3 * math.sin(v * 3.1)) + 0.012 * math.sin(x * 37 - v * 4.3)
            front = max(0.0, min(1.0, (1.0 - along) / 0.3))
            start.append((-0.43 + x * 0.90 + 0.018 * math.sin(v * 5 + x * 7), y - max(ripple, -0.004) * (1 - front) * 0.3, z + (ripple + 0.02) * front))
    rest = np.array(rest); start = np.array(start); start[:, 1] = np.minimum(start[:, 1], YMAX)
    field = drape.Field(couch, dg, (-1.12, -0.55, -0.01), (0.38, 0.56, 1.10))
    out = drape.settle(start, nx, ny, rest, field, 0.0065, YMAX, log=print)
    np.save(W + '/throw_grid.npy', out.astype(np.float32))
    d, _ = field.at(out)
    cen = (out.reshape(ny, nx, 3)[:-1, :-1] + out.reshape(ny, nx, 3)[1:, 1:]).reshape(-1, 3) / 2
    dc, _ = field.at(cen)
    stretch = np.linalg.norm(np.diff(out.reshape(ny, nx, 3), axis=0), axis=2) / (LONG / (ny - 1))
    print('settled: z', out[:, 2].min(), out[:, 2].max(), 'y', out[:, 1].min(), out[:, 1].max(), 'x', out[:, 0].min(), out[:, 0].max())
    print('inside the couch: verts %.2f%% cells %.2f%% worst mm %.1f; stretch p50 %.3f p99 %.3f; touching (<10 mm) %.0f%%' % (
        100 * (d < -0.001).mean(), 100 * (dc < -0.001).mean(), 1000 * min(d.min(), dc.min()), np.median(stretch), np.percentile(stretch, 99), 100 * (d < 0.01).mean()))
P = [Vector(p) for p in np.load(W + '/throw_grid.npy')]
# ---- mesh: cloth grid plus fringe ribbons on the two short ends
V = list(P); F = []; UVs = []
u0, v0 = 0.004, 0.004
def guv(i, j): return (u0 + WIDE * i / (nx - 1) / ATLAS, v0 + LONG * j / (ny - 1) / ATLAS)
for j in range(ny - 1):
    for i in range(nx - 1):
        q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
        F.append([b * nx + a for a, b in q]); UVs.append([guv(a, b) for a, b in q])
grid_faces = len(F)
rng = np.random.default_rng(5)
FL, FW, SEG = 0.072, 0.0036, 4
cellw, cellh = 0.0042, FL * 1.35 / ATLAS
fx0 = u0 + WIDE / ATLAS + 0.012; cols = int((0.996 - fx0) / cellw)
cell = 0
down = Vector((0, 0, -1))
for end, inner in ((0, 1), (ny - 1, ny - 2)):
    x = 0.006
    while x < WIDE - 0.004:
        f = x / WIDE * (nx - 1); i = min(int(f), nx - 2); a = f - i
        p = P[end * nx + i].lerp(P[end * nx + i + 1], a); q = P[inner * nx + i].lerp(P[inner * nx + i + 1], a)
        along = (P[end * nx + i + 1] - P[end * nx + i]).normalized()
        d = (p - q).normalized()
        d = (d + along * rng.normal(0, 0.22)).normalized()
        ln = FL * (0.8 + 0.4 * rng.random()); pts = [p]
        for k in range(SEG):
            d = (d * 0.55 + down * 0.45 + along * rng.normal(0, 0.12)).normalized()
            nxt = push_out(pts[-1] + d * (ln / SEG), 0.0045)
            d = (nxt - pts[-1]).normalized(); pts.append(nxt)
        side = along * (FW / 2)
        cu = fx0 + (cell % cols) * cellw; cv = v0 + (cell // cols) * cellh; cell += 1
        base = len(V)
        for k, pt in enumerate(pts):
            w = 1.0 - 0.45 * k / SEG + (0.35 if k == 1 else 0.0) * 0
            V += [pt - side * w, pt + side * w]
        for k in range(SEG):
            a0 = base + 2 * k; va, vb = cv + cellh * 0.9 * k / SEG, cv + cellh * 0.9 * (k + 1) / SEG
            F.append([a0, a0 + 1, a0 + 3, a0 + 2]); UVs.append([(cu, va), (cu + cellw * 0.82, va), (cu + cellw * 0.82, vb), (cu, vb)])
        x += 0.0085
assert cell // cols < int(0.99 / cellh), 'fringe cells overflow the atlas'
me = bpy.data.meshes.new('throw_item'); me.from_pydata([v[:] for v in V], [], F); me.update()
uvl = me.uv_layers.new(name='UVMap')
uvl.data.foreach_set('uv', np.array([c for f in UVs for c in f], np.float32).ravel())
for p in me.polygons: p.use_smooth = True
me.materials.append(bpy.data.materials.new('throw'))
o = bpy.data.objects.new('throw', me); S.collection.objects.link(o)
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free(); me.update()
print('throw tris', len(me.polygons), 'fringe strands', cell)
# ---- AO with the couch under it
img = bpy.data.images.new('ao', 1024, 1024, alpha=True, float_buffer=True); img.colorspace_settings.name = 'Non-Color'
nt = me.materials[0]; nt.use_nodes = True; tn = nt.node_tree.nodes.new('ShaderNodeTexImage'); tn.image = img; nt.node_tree.nodes.active = tn
w = bpy.data.worlds.new('w'); S.world = w; w.light_settings.distance = 0.2; S.cycles.samples = 32
bpy.ops.object.select_all(action='DESELECT'); o.select_set(True); bpy.context.view_layer.objects.active = o
S.render.bake.margin = 6
bpy.ops.object.bake(type='AO')
ao = np.empty(1024 * 1024 * 4, np.float32); img.pixels.foreach_get(ao); ao = np.flipud(ao.reshape(1024, 1024, 4))[..., 0]
ao = np.repeat(np.repeat(ao, 4, 0), 4, 1)
nt.node_tree.nodes.remove(tn)
# ---- maps
nf = len(me.polygons)
UV = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2)
fid, bar = raster(UV, RES); mask = fid >= 0
f = fid[mask]; b = bar[mask]
uv = (UV[f] * b[..., None]).sum(1)
s = (uv[:, 0] - u0) * ATLAS; t = (uv[:, 1] - v0) * ATLAS
fringe = uv[:, 0] > fx0 - 0.006
n = len(s); P3 = np.stack([s, t, fringe * 1.0], 1).astype(np.float32)
atlas_m = ATLAS / RES
sc = cloth.scan('poly_wool_herringbone', atlas_m)
u = (s + (noise(P3, 0.09, 1) - 0.5) * 0.007) / sc['w']; v = (t + (noise(P3, 0.12, 2) - 0.5) * 0.007) / sc['h']
lum = sample(sc['l'], u, v)[:, 0]; det = sample(sc['n'], u, v); rough = 0.9 + (sample(sc['r'], u, v)[:, 0] - sc['r'].mean()) * 0.5
yarn = np.clip(1 + (lum - 1) * 1.4 + (noise(P3, 0.0022, 3) - 0.5) * 0.5, 0.5, 1.8)
base = np.array([0.043, 0.049, 0.064], np.float32)
alb = base[None, :] * yarn[:, None]
# a plain woven border near both ends: one broad pale stripe, two thin ones
e = np.minimum(t, LONG - t) + (noise(P3, 0.03, 4) - 0.5) * 0.002
for a0, a1, colr in ((0.075, 0.105, (0.27, 0.23, 0.17)), (0.058, 0.066, (0.16, 0.065, 0.035)), (0.114, 0.122, (0.16, 0.065, 0.035))):
    band = (e > a0) & (e < a1) & ~fringe
    alb[band] = np.array(colr, np.float32) * np.clip(yarn[band] * (0.9 + 0.2 * ((lum[band] > 1) * 1.0)), 0.5, 1.6)[:, None]
tw = 0.5 + 0.5 * np.sin((t * 1400 + (uv[:, 0] - fx0) / cellw * 9))   # twisted strands
alb[fringe] = base * (0.75 + 0.9 * tw[fringe] * noise(P3[fringe], 0.004, 6))[:, None]
# washed and used: paler patches, lint
alb *= (1 + (noise(P3, 0.21, 7) - 0.5) * 0.25)[:, None]
creased = np.clip((1 - ao[mask]) * 1.8, 0, 1) ** 2 + 0.03
cover, dark = cloth.lint(s, t, np.where(fringe, 0, creased), rng, 48, atlas_m)
alb = cloth.add_lint(alb, cover, dark, 0.45)
d = det.copy(); d[:, :2] *= 1.4; d[fringe] = (0, 0, 1)
d[fringe, 0] = (tw[fringe] - 0.5) * 0.8
d /= np.linalg.norm(d, axis=1, keepdims=True)
occ = 1 - 0.5 * (1 - np.clip(ao[mask], 0, 1)); occ[fringe] = 1
orm = np.stack([occ, np.clip(rough, 0.05, 0.97), np.zeros(n)], 1).astype(np.float32)
cloth.write_maps('throw', mask, alb, d, orm, RES)
bpy.data.objects.remove(couch)
bpy.ops.wm.save_as_mainfile(filepath=BL + '/throw.blend', compress=True)
print('mm per texel', atlas_m * 1000, 'albedo p50', float(np.median(alb @ LUMA)))
