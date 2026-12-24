"""Two mismatched loose cushions from the CC0 scan pair: one is the printed one, faded and soiled; the other gets
a plain dusty green hessian-weave cover.  pillows.py"""
import bpy, bmesh, os, sys, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from tex import *
import cloth
from mathutils import Vector, Matrix
RES = 4096
src = ROOT + '/pieces/models/throw_pillows_01'
old = {k: load(f'{src}/textures/throw_pillows_01_{k}_2k.jpg') for k in ('diff', 'nor_gl', 'rough')}
for which, tag, width, weave in (('pillow01', 'cushion_print', 0.46, 'poly_wool_herringbone'), ('pillow02', 'cushion_green', 0.43, 'hessian_380')):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=src + '/throw_pillows_01_2k.gltf')
    o = next(x for x in bpy.data.objects if x.name.endswith(which))
    for x in [x for x in bpy.data.objects if x is not o]:
        if x.type == 'MESH': bpy.data.objects.remove(x)
    me = o.data; me.transform(o.matrix_world); o.parent = None; o.matrix_world = Matrix.Identity(4)
    co = np.array([v.co[:] for v in me.vertices])
    c = co.mean(0); ev, evec = np.linalg.eigh(np.cov((co - c).T)); normal = evec[:, 0]
    if normal[1] > 0: normal = -normal
    yaw = math.atan2(normal[0], -normal[1])
    R = Matrix.Rotation(-yaw, 4, 'Z'); me.transform(Matrix.Translation(-Vector(c))); me.transform(R)
    co = np.array([v.co[:] for v in me.vertices])
    k = width / float(np.ptp((co - co.mean(0)) @ np.linalg.eigh(np.cov(co.T))[1][:, 2]))   # its long face axis
    me.transform(Matrix.Scale(k, 4))
    co = np.array([v.co[:] for v in me.vertices]); lo, hi = co.min(0), co.max(0)
    me.transform(Matrix.Translation((-(lo[0] + hi[0]) / 2, -(lo[1] + hi[1]) / 2, -lo[2])))
    bm = bmesh.new(); bm.from_mesh(me); bmesh.ops.triangulate(bm, faces=bm.faces); bm.to_mesh(me); bm.free()
    nf = len(me.polygons)
    oldlayer = me.uv_layers[0].name
    UV0 = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV0); UV0 = UV0.reshape(nf, 3, 2)
    # its own atlas
    o.select_set(True); bpy.context.view_layer.objects.active = o
    bpy.ops.object.mode_set(mode='EDIT'); bpy.ops.mesh.select_all(action='SELECT'); bpy.ops.uv.select_all(action='SELECT')
    bpy.ops.uv.average_islands_scale(); bpy.ops.uv.pack_islands(rotate=False, margin_method='FRACTION', margin=0.004)
    bpy.ops.object.mode_set(mode='OBJECT')
    me = o.data
    UV = np.empty(nf * 6, np.float32); me.uv_layers[0].data.foreach_get('uv', UV); UV = UV.reshape(nf, 3, 2)
    P = np.array([[me.vertices[v].co[:] for v in p.vertices] for p in me.polygons], np.float32)
    N = np.array([p.normal[:] for p in me.polygons], np.float32)
    A3 = np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1) / 2
    u1 = UV[:, 1] - UV[:, 0]; u2 = UV[:, 2] - UV[:, 0]
    atlas_m = math.sqrt(A3.sum() / (np.abs(u1[:, 0] * u2[:, 1] - u1[:, 1] * u2[:, 0]).sum() / 2)) / RES
    for p in me.polygons: p.use_smooth = True
    fid, bar = raster(UV, RES); mask = fid >= 0
    f = fid[mask]; b = bar[mask]
    pos = (P[f] * b[..., None]).sum(1); uv = (UV[f] * b[..., None]).sum(1); uo = (UV0[f] * b[..., None]).sum(1)
    s = uv[:, 0] * RES * atlas_m; t = uv[:, 1] * RES * atlas_m; n = len(f)
    od = lin(sample(old['diff'], uo[:, 0], uo[:, 1])); on = sample(old['nor_gl'] * 2 - 1, uo[:, 0], uo[:, 1]); orr = sample(old['rough'], uo[:, 0], uo[:, 1])[:, 0]
    sc = cloth.scan(weave, atlas_m)
    u = (s + (noise(pos, 0.08, 1) - 0.5) * 0.005) / sc['w']; v = (t + (noise(pos, 0.1, 2) - 0.5) * 0.005) / sc['h']
    lum = sample(sc['l'], u, v)[:, 0]; det = sample(sc['n'], u, v)
    yarn = np.clip(1 + (lum - 1) * 1.3 + (noise(pos, 0.0024, 3) - 0.5) * 0.45, 0.5, 1.7)
    rim = np.clip(1 - np.abs((N[f] @ np.array((0, -1, 0.25), np.float32))) , 0, 1) ** 2    # the piped edge
    grime = np.clip(rim * (0.4 + 1.2 * noise(pos, 0.07, 4)) + np.clip(noise(pos, 0.11, 5) - 0.62, 0, 1) * 1.6, 0, 1)
    if tag == 'cushion_print':
        grey = (od @ LUMA)[:, None]
        alb = od + (grey - od) * 0.42                                        # washed out
        alb = alb * 0.82 + np.array([0.075, 0.062, 0.045], np.float32)
        sun = np.clip((pos[:, 0] / width + 0.5) * (pos[:, 2] / width), 0, 1)     # one upper side bleached
        alb = alb * (1 + 0.28 * sun[:, None]) * (0.55 + 0.45 * yarn)[:, None]
        base_n = on
    else:
        alb = np.array([0.105, 0.14, 0.108], np.float32)[None, :] * yarn[:, None]
        alb *= (0.75 + 0.25 * np.clip((od @ LUMA) / np.median(od @ LUMA), 0.6, 1.4) ** 0.0)[:, None]
        # the scan's creases only; its print's relief is inside them at a much smaller size
        base_n = on
    alb *= (1 - 0.3 * grime)[:, None]; alb *= (1 + (noise(pos, 0.13, 6) - 0.5) * 0.2)[:, None]
    rng = np.random.default_rng(9)
    hit, hc = cloth.specks(s, t, np.ones(n, bool), rng, 90, 0.0005, [(0.6, 0.58, 0.52), (0.06, 0.05, 0.04), (0.35, 0.25, 0.14)], 10.0)
    alb[hit] = alb[hit] * 0.35 + hc[hit] * 0.65
    base_n = base_n / np.linalg.norm(base_n, axis=1, keepdims=True)
    d = det.copy(); d[:, :2] *= 1.2; d /= np.linalg.norm(d, axis=1, keepdims=True)
    nor = rnm(base_n, d)
    rough = np.clip(0.9 + (orr - np.median(orr)) * 0.3 - 0.08 * grime, 0.05, 0.97)
    orm = np.stack([np.ones(n) * 1.0 - 0.18 * rim, rough, np.zeros(n)], 1).astype(np.float32)
    cloth.write_maps(tag, mask, alb, nor, orm, RES)
    o.name = tag
    me.materials.clear(); me.materials.append(bpy.data.materials.new(tag))
    for x in [x for x in bpy.data.objects if x is not o]: bpy.data.objects.remove(x)
    bpy.ops.wm.save_as_mainfile(filepath=f'{BL}/{tag}.blend', compress=True)
    co = np.array([v.co[:] for v in me.vertices])
    print(tag, 'size', np.round(np.ptp(co, axis=0), 3), 'tris', nf, 'mm per texel', atlas_m * 1000)
