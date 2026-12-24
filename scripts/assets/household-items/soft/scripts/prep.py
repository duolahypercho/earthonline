"""Raw generated couch -> metres, front -Y (glTF +Z), floor z=0; a lightly smoothed copy for baking."""
import bpy, bmesh, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=ROOT + '/generated/raw/couch/couch.glb')
o = next(x for x in bpy.data.objects if x.type == 'MESH')
me = o.data
M = Matrix = None
from mathutils import Matrix
me.transform(o.matrix_world); o.matrix_world = Matrix.Identity(4)
me.transform(Matrix.Rotation(math.radians(-90), 4, 'Z'))
co = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3)
lo, hi = co.min(0), co.max(0)
s = 2.13 / (hi[0] - lo[0])
co = (co - np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])) * s
me.vertices.foreach_set('co', co.ravel()); me.update()
print('size', co.max(0) - co.min(0))
bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-6); bm.to_mesh(me); bm.free()
o.name = 'heavy'
for p in me.polygons: p.use_smooth = True
bpy.ops.wm.save_as_mainfile(filepath=BL + '/heavy.blend', compress=True)
def neighbours(me):
    n = len(me.vertices)
    E = np.empty(len(me.edges) * 2, np.int64); me.edges.foreach_get('vertices', E); return n, E.reshape(-1, 2)
def round_ends(me):
    """the backrest ends stick out as a flat chamfered slab above the arms: round them."""
    n, E = neighbours(me)
    co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3).astype(np.float64)
    ramp = lambda v, a, b: np.clip((v - a) / (b - a), 0, 1)
    w = ramp(np.abs(co[:, 0]), 0.84, 0.90) * ramp(co[:, 1], 0.20, 0.27) * ramp(co[:, 2], 0.55, 0.62)
    act = np.flatnonzero(w > 0)
    use = (w[E[:, 0]] > 0) | (w[E[:, 1]] > 0); E2 = E[use]
    deg = np.bincount(E2.ravel(), minlength=n).astype(np.float64)
    for it in range(700):
        s = np.empty_like(co)
        for k in range(3):
            s[:, k] = np.bincount(E2[:, 0], co[E2[:, 1], k], n) + np.bincount(E2[:, 1], co[E2[:, 0], k], n)
        co[act] += (0.6 * w[act])[:, None] * (s[act] / deg[act][:, None] - co[act])
    me.vertices.foreach_set('co', co.astype(np.float32).ravel()); me.update()
    print('rounded vertices', len(act))
round_ends(me)
bpy.ops.wm.save_as_mainfile(filepath=BL + '/heavy_round.blend', compress=True)
# bake source: take out what is at weave size (a few mm), keep piping (10 mm) and folds
bm = bmesh.new(); bm.from_mesh(me)
bm.verts.ensure_lookup_table()
n = len(bm.verts)
E = np.array([(e.verts[0].index, e.verts[1].index) for e in bm.edges], np.int64); bm.free()
co = np.empty(n * 3, np.float32); me.vertices.foreach_get('co', co); co = co.reshape(-1, 3).astype(np.float64)
deg = np.bincount(E.ravel(), minlength=n)[:, None]
def lap(x):
    s = np.zeros_like(x)
    for k in range(3):
        s[:, k] = np.bincount(E[:, 0], x[E[:, 1], k], n) + np.bincount(E[:, 1], x[E[:, 0], k], n)
    return s / deg - x
for it in range(12):   # Taubin: smooths ripples, no shrink
    co += 0.6 * lap(co); co -= 0.63 * lap(co)
print('mean edge mm', float(np.linalg.norm(co[E[:, 0]] - co[E[:, 1]], axis=1).mean() * 1000))
me.vertices.foreach_set('co', co.astype(np.float32).ravel()); me.update()
np.save(W + '/smooth_co.npy', co.astype(np.float32))
bpy.ops.wm.save_as_mainfile(filepath=BL + '/heavy_smooth.blend', compress=True)
