"""Shared by laundry.py and jacket.py: a flat pattern cut as triangles, a cloth simulation in Blender, decimation,
and atlas maps with a metal channel."""
import bpy, bmesh, os, sys, math
import numpy as np
from mathutils import Vector
from mathutils.geometry import delaunay_2d_cdt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib import *
from clothlib import *
CC0 = os.path.abspath(f'{ROOT}/../earth-online/external/cc0/polyhaven')

def inside(p, poly):
    n = len(poly); hit = np.zeros(len(p), bool)
    for i in range(n):
        a, b = poly[i], poly[(i + 1) % n]
        c = (a[1] > p[:, 1]) != (b[1] > p[:, 1])
        with np.errstate(divide='ignore', invalid='ignore'):
            x = (b[0] - a[0]) * (p[:, 1] - a[1]) / (b[1] - a[1]) + a[0]
        hit ^= c & (p[:, 0] < x)
    return hit

def seg_dist(p, poly):
    d = np.full(len(p), 1e9)
    for i in range(len(poly)):
        a = np.array(poly[i]); b = np.array(poly[(i + 1) % len(poly)]); e = b - a
        t = np.clip((p - a) @ e / max(e @ e, 1e-12), 0, 1)
        d = np.minimum(d, np.linalg.norm(p - a - t[:, None] * e, axis=1))
    return d

def cut(poly, h):
    """pattern (u, w up) outline -> (points, triangles wound counter-clockwise), even triangles of about h."""
    out = []
    for i in range(len(poly)):
        a = np.array(poly[i], float); b = np.array(poly[(i + 1) % len(poly)], float)
        n = max(1, int(round(np.linalg.norm(b - a) / h)))
        out += [a + (b - a) * k / n for k in range(n)]
    out = np.array(out)
    lo, hi = out.min(0), out.max(0); pts = []
    for j, y in enumerate(np.arange(lo[1] + h * 0.6, hi[1], h * 0.866)):
        for x in np.arange(lo[0] + h * (0.5 if j % 2 else 1.0), hi[0], h): pts.append((x, y))
    pts = np.array(pts); pts = pts[inside(pts, out) & (seg_dist(pts, out) > h * 0.55)]
    allp = [Vector(p) for p in np.concatenate([out, pts])]
    n = len(out)
    V, _, F, *_ = delaunay_2d_cdt(allp, [(i, (i + 1) % n) for i in range(n)], [list(range(n))], 1, 1e-6)
    V = np.array([v[:] for v in V]); F = [list(f) for f in F]
    for f in F:
        a, b, c = V[f]
        if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) < 0: f[1], f[2] = f[2], f[1]
    return V, F

def mesh_object(name, X, F, rest):
    me = bpy.data.meshes.new(name); me.from_pydata([list(map(float, v)) for v in X], [], F); me.update()
    uv = me.uv_layers.new(name='rest')
    uv.data.foreach_set('uv', np.array([rest[i] for f in F for i in f], np.float32).ravel())
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    return o

def simulate(o, rest3, pins, *, frames=90, gravity=(0, 0, -9.81), mass=0.3, tension=15, bend=0.5, hem=None, hem_bend=6.0,
             air=1.0, self_col=True, dist=0.004, quality=8, shrink=0.0):
    """Blender's own cloth solver. o: mesh at its hung start; rest3: (n,3) flat pattern positions (the cloth's true
    lengths); pins: vertex ids held where they start; mass: kg per vertex set from the area weight."""
    S = bpy.context.scene; S.gravity = gravity; S.frame_start = 1; S.frame_end = frames
    o.shape_key_add(name='hung')
    k = o.shape_key_add(name='flat', from_mix=False)
    for v, p in zip(k.data, rest3): v.co = [float(x) for x in p]
    g = o.vertex_groups.new(name='pin')
    if len(pins): g.add([int(i) for i in pins], 1.0, 'REPLACE')
    m = o.modifiers.new('cloth', 'CLOTH'); s = m.settings
    s.quality = quality; s.mass = mass; s.air_damping = air
    s.tension_stiffness = s.compression_stiffness = tension; s.shear_stiffness = tension * 0.4
    s.tension_damping = s.compression_damping = s.shear_damping = 8; s.bending_stiffness = bend; s.bending_damping = 2.0
    s.vertex_group_mass = 'pin'; s.pin_stiffness = 1.0; s.rest_shape_key = k
    if hem is not None:
        h = o.vertex_groups.new(name='hem'); h.add([int(i) for i in hem], 1.0, 'REPLACE')
        s.vertex_group_bending = 'hem'; s.bending_stiffness_max = hem_bend
    c = m.collision_settings
    c.use_self_collision = self_col; c.self_distance_min = dist; c.self_friction = 5; c.collision_quality = 4
    c.distance_min = dist
    m.point_cache.frame_start = 1; m.point_cache.frame_end = frames
    for f in range(1, frames + 1):
        S.frame_set(f)
        if f % 30 == 0 or f == frames:
            x = evaluated(o); print(o.name, 'frame', f, 'lo', np.round(x.min(0), 3), 'hi', np.round(x.max(0), 3), flush=True)
    return evaluated(o)

def evaluated(o):
    e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); me = e.to_mesh()
    x = np.empty(len(me.vertices) * 3, np.float32); me.vertices.foreach_get('co', x); e.to_mesh_clear()
    return x.reshape(-1, 3).astype(float)

def relax(X, F, times, amount=0.5):
    """take the solver's small buckles out; the outline stays where it settled along its own run."""
    X = np.array(X, float); T = np.array(F)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]); e.sort(axis=1)
    u, c = np.unique(e, axis=0, return_counts=True)
    b = u[c == 1]; edge = np.zeros(len(X), bool); edge[b] = True
    for _ in range(times):
        for pairs, sel in ((u, ~edge), (b, edge)):
            acc = np.zeros_like(X); n = np.zeros(len(X))
            np.add.at(acc, pairs[:, 0], X[pairs[:, 1]]); np.add.at(acc, pairs[:, 1], X[pairs[:, 0]])
            np.add.at(n, pairs[:, 0], 1); np.add.at(n, pairs[:, 1], 1)
            y = acc / np.maximum(n, 1)[:, None]
            X[sel] += (y[sel] - X[sel]) * (amount if sel is not edge else amount * 0.5)
    return X

def reduce(name, X, F, rest, target):
    """decimate a settled sheet to about `target` triangles; -> (X, F, per-corner pattern metres)."""
    o = mesh_object(name + '_r', X, F, rest)
    if len(F) > target:
        md = o.modifiers.new('d', 'DECIMATE'); md.ratio = target / len(F); md.use_collapse_triangulate = True
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.modifier_apply(modifier='d')
    me = o.data
    V = np.array([v.co[:] for v in me.vertices], float)
    T = [list(p.vertices) for p in me.polygons]
    uv = np.array([d.uv[:] for d in me.uv_layers[0].data], float)
    R = [[tuple(uv[l]) for l in p.loop_indices] for p in me.polygons]
    bpy.data.objects.remove(o)
    return V, T, R

def add(c, V, T, R, chart, kind):
    base = len(c.X); c.X += list(np.array(V, float))
    for t, r in zip(T, R):
        c.T.append([base + i for i in t]); c.R.append(list(r)); c.chart.append(chart); c.kind.append(kind); c.stiff.append(1.0)

def write_orm_maps(tag, d, res, alb, nor, rough, occ, metal):
    nor = nor.copy(); t = d['turned']; x = nor[:, 0].copy(); y = nor[:, 1].copy()
    nor[t, 0] = y[t]; nor[t, 1] = -x[t]; nor /= np.linalg.norm(nor, axis=1, keepdims=True)
    mask = d['mask']; out = {}
    for name, a in (('albedo', srgb(np.clip(alb, 0.03, 0.80))), ('normal', nor * 0.5 + 0.5),
                    ('orm', np.stack([np.clip(occ, 0, 1), np.clip(rough, 0.3, 0.95), metal], 1))):
        g = np.zeros((res, res, 3), np.float32); g[mask] = a
        g = dilate(g, mask, 8); g[np.abs(g).sum(-1) == 0] = a.mean(0)
        out[name] = f'{W}/{tag}_{name}.jpg'; save(g, out[name], 'JPEG', 93)
    return out

def c8(*c): return lin(np.array(c, np.float32) / 255).astype(np.float32)

def scan_at(folder, slug, width_m, res_tag='2k', col='diff', nor='nor_gl', ext='jpg', px=1024):
    d = f'{folder}/{slug}'
    stem = lambda m: f'{d}/{slug}_{m}_{res_tag}.{ext}' if res_tag in ('2k', '4k') else f'{d}/{slug}_{res_tag}_{m}.{ext}'
    lum = lin(load(stem(col))[..., :3]) @ np.array((0.2126, 0.7152, 0.0722), np.float32)
    lum = resize(lum[..., None], px, px)[..., 0]; lum /= lum.mean()
    n = resize(load(stem(nor))[..., :3] * 2 - 1, px, px)
    return dict(lum=lum, nor=n, w=width_m, files=[stem(col), stem(nor)])

def files_of(scan, page, author):
    return [dict(path=p, author=author, page=page) for p in scan['files']]
