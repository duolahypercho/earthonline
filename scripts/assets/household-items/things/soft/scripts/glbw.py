"""GLB writer and mesh checks, copied from soft/scripts/glbw.py (same loader, same format); PNG and alpha mask added."""
import bpy, bmesh, struct, json, hashlib, math
import numpy as np
from mathutils import Vector
import uvlib

def sha(b): return hashlib.sha256(b).hexdigest()

def read_object(o, scale):
    """corner arrays in glTF space (+Y up, +Z front): pos, nrm, uv (v down), material name per triangle."""
    me = o.data
    me.calc_loop_triangles()
    M = o.matrix_world
    N = M.to_3x3().inverted_safe().transposed()
    cn = [Vector(c.vector) for c in me.corner_normals]
    uv = me.uv_layers[0].data
    P, Nn, U, mats = [], [], [], []
    for t in me.loop_triangles:
        for li, vi in zip(t.loops, t.vertices):
            p = M @ me.vertices[vi].co * scale
            n = (N @ cn[li]).normalized()
            P.append((p.x, p.z, -p.y))
            Nn.append((n.x, n.z, -n.y))
            U.append((uv[li].uv.x, 1.0 - uv[li].uv.y))
        mats.append(me.materials[t.material_index].name)
    return dict(P=np.array(P, np.float64).reshape(-1, 3, 3), N=np.array(Nn, np.float64).reshape(-1, 3, 3),
                U=np.array(U, np.float64).reshape(-1, 3, 2), M=np.array(mats))

def select(g, m): return {k: v[m] for k, v in g.items()}

def concat(gs): return {k: np.concatenate([g[k] for g in gs]) for k in gs[0]}

def clean(g, log):
    """drop zero-area and exactly doubled triangles; fix unit normals; flip inside-out closed shells."""
    P = g['P']
    area = 0.5 * np.linalg.norm(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), axis=1)
    keep = area > 1e-12
    seen = {}
    for i in range(len(P)):
        if not keep[i]: continue
        a = [tuple(np.round(p, 6)) for p in P[i]]
        k = min((a[0], a[1], a[2]), (a[1], a[2], a[0]), (a[2], a[0], a[1]))  # same winding only
        if k in seen: keep[i] = False
        seen[k] = i
    if (~keep).sum():
        log.append(f'removed {int((~keep).sum())} zero-area or doubled triangles')
    g = select(g, keep)
    n = g['N']
    l = np.linalg.norm(n, axis=2, keepdims=True)
    face = np.cross(g['P'][:, 1] - g['P'][:, 0], g['P'][:, 2] - g['P'][:, 0])
    face /= np.maximum(np.linalg.norm(face, axis=1, keepdims=True), 1e-20)
    bad = (l[..., 0] < 0.5)
    n = n / np.maximum(l, 1e-20)
    n[bad] = np.repeat(face[:, None, :], 3, 1)[bad]
    g['N'] = n
    return g

def topology(P):
    """welded-by-position edge use: boundary, non-manifold (>2), closed inside-out shells."""
    q = np.round(P.reshape(-1, 3) / 1e-5).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_inverse=True)
    T = idx.reshape(-1, 3)
    edges = {}
    for f, (a, b, c) in enumerate(T):
        for u, v in ((a, b), (b, c), (c, a)):
            edges.setdefault((min(u, v), max(u, v)), []).append(f)
    par = list(range(len(T)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    for fs in edges.values():
        for f in fs[1:]:
            par[find(f)] = find(fs[0])
    boundary = sum(1 for f in edges.values() if len(f) == 1)
    nonman = sum(1 for f in edges.values() if len(f) > 2)
    openroots = {find(f[0]) for f in edges.values() if len(f) != 2}
    vol = {}
    signed = np.einsum('ij,ij->i', P[:, 0], np.cross(P[:, 1], P[:, 2])) / 6
    for f in range(len(T)):
        r = find(f); vol[r] = vol.get(r, 0) + signed[f]
    inside_out = [r for r, v in vol.items() if r not in openroots and v < -1e-9]
    return dict(boundary_edges=boundary, nonmanifold_edges=nonman, shells=len(vol), inside_out_closed_shells=len(inside_out)), inside_out, np.array([find(f) for f in range(len(T))])

def fix_winding(g, log):
    _, bad, root = topology(g['P'])
    if bad:
        m = np.isin(root, bad)
        for k in ('P', 'N', 'U'):
            g[k][m] = g[k][m][:, ::-1]
        g['N'][m] *= -1
        log.append(f'flipped {len(bad)} inside-out shells')
    return g

def write_glb(path, nodes, materials, images, extras):
    """nodes: [(name, translation, geom)], materials: {name: dict(spec)} -> one primitive per material."""
    blob = bytearray(); views = []; accs = []
    def view(data, target=None):
        while len(blob) % 4: blob.append(0)
        v = dict(buffer=0, byteOffset=len(blob), byteLength=len(data))
        if target: v['target'] = target
        blob.extend(data); views.append(v); return len(views) - 1
    def acc(a, comp, typ, target, minmax=False):
        d = dict(bufferView=view(a.tobytes(), target), componentType=comp, count=len(a), type=typ)
        if minmax: d['min'] = a.min(0).tolist(); d['max'] = a.max(0).tolist()
        accs.append(d); return len(accs) - 1
    used_mats = []
    meshes = []; gnodes = []
    for name, tr, g in nodes:
        prims = []
        for m in [m for m in materials if (g['M'] == m).any()]:
            s = select(g, g['M'] == m)
            v = np.concatenate([(s['P'] - np.array(tr)).reshape(-1, 3), s['N'].reshape(-1, 3), s['U'].reshape(-1, 2)], 1).astype(np.float32)
            u, idx = np.unique(v, axis=0, return_inverse=True)
            if m not in used_mats: used_mats.append(m)
            prims.append(dict(attributes=dict(POSITION=acc(np.ascontiguousarray(u[:, 0:3]), 5126, 'VEC3', 34962, True),
                                             NORMAL=acc(np.ascontiguousarray(u[:, 3:6]), 5126, 'VEC3', 34962),
                                             TEXCOORD_0=acc(np.ascontiguousarray(u[:, 6:8]), 5126, 'VEC2', 34962)),
                              indices=acc(idx.astype(np.uint32).ravel(), 5125, 'SCALAR', 34963), material=used_mats.index(m)))
        meshes.append(dict(name=name, primitives=prims))
        gnodes.append(dict(name=name, mesh=len(meshes) - 1, translation=[float(x) for x in tr]))
    gm = []; gtex = []; gimg = []; imgmap = {}
    def tex(key):
        if key not in imgmap:
            gimg.append(dict(mimeType='image/png' if images[key][:4] == b'\x89PNG' else 'image/jpeg', bufferView=view(images[key]), name=key))
            gtex.append(dict(source=len(gimg) - 1, sampler=0)); imgmap[key] = len(gtex) - 1
        return imgmap[key]
    for m in used_mats:
        s = materials[m]
        d = dict(name=s['name'], doubleSided=s.get('doubleSided', False))
        p = dict(metallicFactor=s['metal'], roughnessFactor=s['rough'])
        if 'albedo' in s:
            p['baseColorTexture'] = dict(index=tex(s['albedo'])); p['metallicRoughnessTexture'] = dict(index=tex(s['orm']))
            d['normalTexture'] = dict(index=tex(s['normal'])); d['occlusionTexture'] = dict(index=tex(s['orm']))
        if 'color' in s: p['baseColorFactor'] = s['color']
        if s.get('blend'): d['alphaMode'] = 'BLEND'
        if s.get('mask'): d['alphaMode'] = 'MASK'; d['alphaCutoff'] = 0.5
        d['pbrMetallicRoughness'] = p; gm.append(d)
    while len(blob) % 4: blob.append(0)
    j = dict(asset=dict(version='2.0', generator='items/src-scripts/build.py', extras=extras), scene=0,
             scenes=[dict(nodes=list(range(len(gnodes))))], nodes=gnodes, meshes=meshes, materials=gm,
             accessors=accs, bufferViews=views, buffers=[dict(byteLength=len(blob))])
    if gimg:
        j.update(images=gimg, textures=gtex, samplers=[dict(magFilter=9729, minFilter=9987)])
    js = json.dumps(j, separators=(',', ':')).encode()
    js += b' ' * (-len(js) % 4)
    out = struct.pack('<4sII', b'glTF', 2, 28 + len(js) + len(blob)) + struct.pack('<I4s', len(js), b'JSON') + js + struct.pack('<I4s', len(blob), b'BIN\0') + bytes(blob)
    open(path, 'wb').write(out)
    return out

def decimate(g, ratio, mats):
    me = bpy.data.meshes.new('d')
    P = g['P'].reshape(-1, 3); q = np.round(P / 1e-5).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    verts = P[first]; faces = inv.reshape(-1, 3)
    ok = np.array([len(set(f)) == 3 for f in faces])
    me.from_pydata(verts.tolist(), [], faces[ok].tolist())
    uvl = me.uv_layers.new(name='u')
    uvl.data.foreach_set('uv', g['U'][ok].reshape(-1).astype(np.float32))
    for m in mats: me.materials.append(bpy.data.materials.new(m))
    names = g['M'][ok]
    me.polygons.foreach_set('material_index', np.array([mats.index(x) for x in names], np.int32))
    me.polygons.foreach_set('use_smooth', np.ones(len(names), bool))
    # seams and hard edges
    bm = bmesh.new(); bm.from_mesh(me)
    for e in bm.edges:
        if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(40): e.smooth = False
    bm.to_mesh(me); bm.free()
    o = bpy.data.objects.new('d', me); bpy.context.scene.collection.objects.link(o)
    mod = o.modifiers.new('dec', 'DECIMATE'); mod.ratio = ratio; mod.delimit = {'SEAM', 'UV', 'MATERIAL'}; mod.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = o
    bpy.ops.object.modifier_apply(modifier='dec')
    me = o.data; me.calc_loop_triangles()
    cn = [Vector(c.vector) for c in me.corner_normals]
    uv = me.uv_layers[0].data
    out = dict(P=[], N=[], U=[], M=[])
    for t in me.loop_triangles:
        for li, vi in zip(t.loops, t.vertices):
            out['P'].append(tuple(me.vertices[vi].co)); out['N'].append(tuple(cn[li])); out['U'].append(tuple(uv[li].uv))
        out['M'].append(me.materials[t.material_index].name.split('.')[0])
    bpy.data.objects.remove(o)
    for m in list(bpy.data.materials): bpy.data.materials.remove(m)
    return clean(dict(P=np.array(out['P']).reshape(-1, 3, 3), N=np.array(out['N']).reshape(-1, 3, 3), U=np.array(out['U']).reshape(-1, 3, 2), M=np.array(out['M'])), [])

def lod_ok(g, names, mats):
    P = g['P']
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    if (np.einsum('ij,ij->i', g['N'].mean(1), fn) < 0).mean() > 0.005:
        return False
    for m in names:
        s = g['M'] == m
        if not s.any() or 'bristles' in m or 'clear-glass' in mats[m]['name']:
            continue
        u = uvlib.stats(g['U'][s] - np.floor(g['U'][s].mean(1))[:, None, :], P[s])
        if u['overlap_pct'] > 0.1 or u['zero_uv_area_tris']:
            return False
    return topology(P)[0]['nonmanifold_edges'] == 0

def bounds(P): return P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)

def r4(v): return [round(float(x), 4) for x in v]
