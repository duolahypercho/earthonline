"""Scan glTF -> clean item GLBs (own writer, so normals and image bytes are exactly what we set).
blender -b --python build.py -- [item ...]      (CPU only, no rendering here)"""
import bpy, bmesh, sys, os, json, glob, struct, hashlib, math
import numpy as np
from mathutils import Vector, Matrix
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, uvlib, source, wear, zlib

def sha(b): return hashlib.sha256(b).hexdigest()

# ---------- geometry ----------
def read_object(o, scale):
    """corner arrays in glTF space (+Y up, +Z front): pos, nrm, uv (v down), material name per triangle."""
    me = o.data
    me.calc_loop_triangles()
    M = o.matrix_world
    N = M.to_3x3().inverted_safe().transposed()
    cn = [Vector(c.vector) for c in me.corner_normals]
    uv = (me.uv_layers.get('standard_uv') or me.uv_layers[0]).data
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
    keep = area > 6e-11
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
    against = np.einsum('ij,ij->i', n.mean(1), face) < 0
    if against.any():                    # source normals that point against their own triangle
        n[against] = np.repeat(face[against][:, None, :], 3, 1)
        log.append(f'{int(against.sum())} triangles given their face normal (source normals pointed backwards)')
    g['N'] = n
    return g

def split_touching(g, log):
    """an edge used by four faces (two sheets touching): the two smallest keep their own corners, 0.1 mm off."""
    total = 0
    for _ in range(4):
        P = g['P']; q = np.round(P.reshape(-1, 3) / 1e-5).astype(np.int64)
        _, idx = np.unique(q, axis=0, return_inverse=True); T = idx.reshape(-1, 3)
        E = {}
        for f, (a, b, c) in enumerate(T):
            for u, v in ((a, b), (b, c), (c, a)):
                E.setdefault((min(u, v), max(u, v)), []).append(f)
        bad = [e for e, fs in E.items() if len(fs) > 2]
        if not bad: break
        fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = np.linalg.norm(fn, axis=1); fn = fn / np.maximum(area[:, None], 1e-20)
        for e in bad:
            two = sorted(E[e], key=lambda f: area[f])[:2]
            away = fn[two[0]] + fn[two[1]]
            away = away / np.linalg.norm(away) if np.linalg.norm(away) > 1e-6 else fn[two[0]]
            for f in two:
                for c in range(3):
                    if T[f, c] in e:
                        g['P'][f, c] = g['P'][f, c] + away * 1e-4
            total += 1
    if total:
        log.append(f'{total} edges shared by more than two faces separated by 0.1 mm')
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

# ---------- images ----------
def load_px(path):
    im = bpy.data.images.load(path)
    im.colorspace_settings.name = 'Non-Color'
    w, h = im.size
    a = np.empty(w * h * 4, np.float32); im.pixels.foreach_get(a)
    ch = im.channels
    bpy.data.images.remove(im)
    return np.flipud(a.reshape(h, w, 4)).copy()  # top row first

def jpg_bytes(a, quality=95):
    h, w = a.shape[:2]
    im = bpy.data.images.new('tmp', w, h, alpha=False)
    im.colorspace_settings.name = 'Non-Color'
    b = np.ones((h, w, 4), np.float32); b[..., :3] = np.flipud(a[..., :3])
    im.pixels.foreach_set(b.ravel())
    p = os.path.join(bpy.app.tempdir, 'enc.jpg')
    im.filepath_raw = p; im.file_format = 'JPEG'
    im.save(quality=quality)
    bpy.data.images.remove(im)
    return open(p, 'rb').read()

def img_bytes(a):
    """JPEG, or PNG where the alpha carries a cut-out."""
    if a[..., 3].min() > 0.99:
        return jpg_bytes(a)
    h, w = a.shape[:2]
    im = bpy.data.images.new('tmp', w, h, alpha=True); im.colorspace_settings.name = 'Non-Color'; im.alpha_mode = 'CHANNEL_PACKED'
    im.pixels.foreach_set(np.ascontiguousarray(np.flipud(a), np.float32).ravel())
    p = os.path.join(bpy.app.tempdir, 'enc.png'); im.filepath_raw = p; im.file_format = 'PNG'; im.save()
    bpy.data.images.remove(im)
    return open(p, 'rb').read()

def lin(c): return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
def srgb(c): return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.maximum(c, 0) ** (1 / 2.4) - 0.055)
LUMA = np.array([0.2126, 0.7152, 0.0722])

def calibrate(arr, changed, used, mat, log):
    """dielectric albedo floor/ceiling 0.03-0.85 linear luminance; roughness 0.04-0.98; only used texels counted."""
    alb, orm = arr[0], arr[2]
    diel = orm[..., 2] < 0.5
    L = lin(alb[..., :3]) @ LUMA
    low = diel & (L < 0.031); high = diel & (L > 0.845)
    frac_lo = float((low & used).sum() / max(used.sum(), 1)); frac_hi = float((high & used).sum() / max(used.sum(), 1))
    if frac_lo + frac_hi > 0.0005:
        # soft knee, not a hard clamp, so the dark and light detail survives
        top = max(float(L[diel].max()) if diel.any() else 0.0, 0.846)
        dark = diel & (L < 0.045); light = diel & (L > 0.80)
        c = lin(alb[..., :3])
        c[dark] = c[dark] + (0.031 + L[dark] * (0.014 / 0.045) - L[dark])[:, None]
        c[light] = c[light] * ((0.80 + (L[light] - 0.80) * (0.044 / (top - 0.80))) / L[light])[:, None]
        alb[..., :3] = srgb(np.clip(c, 0, 1))
        changed[0] = True
        log.append(f'{mat}: albedo eased into 0.03-0.85 linear luminance ({frac_lo*100:.2f}% of used texels were below, {frac_hi*100:.2f}% above)')
    r = orm[..., 1]
    bad = float((((r < 0.04) | (r > 0.98)) & used).sum() / max(used.sum(), 1))
    if bad > 0.0005:
        orm[..., 1] = np.clip(r, 0.042, 0.978); changed[2] = True
        log.append(f'{mat}: roughness limited to 0.04-0.98 ({bad*100:.2f}% of used texels)')

def fill_collapsed(g, m, arr, changed, log):
    """give triangles with zero UV area their own small cell, painted with the texel they sampled."""
    U = g['U']; P = g['P']
    a = U[:, 1] - U[:, 0]; b = U[:, 2] - U[:, 0]
    bad = np.where((g['M'] == m) & (np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) < 1e-11))[0]
    if not len(bad): return
    res = arr[0].shape[0]
    occ = uvlib.raster(U[g['M'] == m], res) > 0
    cell = 8
    blocks = occ.reshape(res // cell, cell, res // cell, cell).any((1, 3))
    pad = blocks.copy()
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            pad |= np.roll(np.roll(blocks, dy, 0), dx, 1)
    free = np.argwhere(~pad)
    assert len(free) >= len(bad) // 2 + 1, 'no free atlas space'
    for n, t in enumerate(bad):
        y, x = free[n // 2] * cell
        src = (np.clip(U[t].mean(0), 0, 0.999) * res).astype(int)
        for k in range(3):
            v = arr[k][src[1], src[0]].copy()
            if k == 1: v = np.array([0.5, 0.5, 1, 1])
            arr[k][y - 2:y + cell + 2, x - 2:x + cell + 2] = v
        if n % 2 == 0: tri = [(x + .5, y + .5), (x + 6.5, y + .5), (x + .5, y + 6.5)]
        else: tri = [(x + 7.5, y + 1.5), (x + 7.5, y + 7.5), (x + 1.5, y + 7.5)]
        U[t] = np.array(tri) / res
    for k in range(3): changed[k] = True
    log.append(f'{len(bad)} triangles with collapsed UVs moved to their own cells, same texel colour')

def uv_pieces(U):
    """triangles joined where they share a UV edge."""
    q = np.round(U.reshape(-1, 2) * 1e5).astype(np.int64)
    _, idx = np.unique(q, axis=0, return_inverse=True)
    T = idx.reshape(-1, 3); par = list(range(len(T)))
    def find(x):
        while par[x] != x:
            par[x] = par[par[x]]; x = par[x]
        return x
    seen = {}
    for f, (a, b, c) in enumerate(T):
        for u, v in ((a, b), (b, c), (c, a)):
            e = (min(u, v), max(u, v))
            if e in seen: par[find(f)] = find(seen[e])
            else: seen[e] = f
    return np.array([find(f) for f in range(len(T))])

def unshare(g_list, m, arr, changed, log):
    """pieces lying on another piece's texels get their own patch in free atlas space, texels copied unchanged."""
    merged = concat([g for g in g_list])
    sel = np.where(merged['M'] == m)[0]
    U = merged['U'][sel]; off = np.floor(U.mean(1))[:, None, :]; V = U - off
    res = arr[0].shape[0]
    if uvlib.stats(V, merged['P'][sel], res, res)['overlap_pct'] <= 0.002:
        return
    lab = uv_pieces(V)
    pieces = sorted(np.unique(lab), key=lambda r: -(lab == r).sum())
    occ = np.zeros((res, res), bool); move = []; folded = []
    for r in pieces:
        k_ = uvlib.raster(V[lab == r], res); c = k_ > 0
        if (c & occ).sum() > max(4, 0.0002 * c.sum()):
            move.append(r)
        else:
            occ |= c
            if (k_ > 1).sum() > 4: folded.append(r)
    own = np.zeros((res, res), bool)    # a piece folded onto itself: move the single triangles that lie on others
    for t in np.where(np.isin(lab, folded))[0]:
        a_ = V[t] * res; x0, y0 = np.maximum(np.floor(a_.min(0)).astype(int), 0); x1, y1 = np.minimum(np.ceil(a_.max(0)).astype(int), res)
        if x1 <= x0 or y1 <= y0: continue
        sm = uvlib.raster((V[t:t + 1] * res - (x0, y0)) / max(x1 - x0, y1 - y0), max(x1 - x0, y1 - y0))[:y1 - y0, :x1 - x0] > 0
        if (sm & own[y0:y1, x0:x1]).sum() > 1:
            lab[t] = -1 - t; move.append(-1 - t)
        else:
            own[y0:y1, x0:x1] |= sm
    cell = 4
    taken = uvlib.raster(V[~np.isin(lab, move)], res) > 0
    grid = taken.reshape(res // cell, cell, res // cell, cell).any((1, 3))
    done = 0
    for r in move:
        t = lab == r; a = V[t].reshape(-1, 2) * res
        x0, y0 = np.maximum(np.floor(a.min(0)).astype(int) - 4, 0); x1, y1 = np.minimum(np.ceil(a.max(0)).astype(int) + 4, res)
        w, h = -(-(x1 - x0) // cell), -(-(y1 - y0) // cell)
        integral = np.zeros((grid.shape[0] + 1, grid.shape[1] + 1), np.int64); integral[1:, 1:] = grid.cumsum(0).cumsum(1)
        if h >= integral.shape[0] or w >= integral.shape[1]:
            continue
        free = integral[h:, w:] - integral[:-h, w:] - integral[h:, :-w] + integral[:-h, :-w]
        spots = np.argwhere(free == 0)
        if not len(spots):
            continue
        py, px = spots[0] * cell
        ww, hh = min(x1 - x0, res - px), min(y1 - y0, res - py)
        for k in range(3):
            arr[k][py:py + hh, px:px + ww] = arr[k][y0:y0 + hh, x0:x0 + ww].copy()
        V[t] += np.array((px - x0, py - y0)) / res
        grid[py // cell:py // cell + h, px // cell:px // cell + w] = True
        done += 1
    if not done:
        return
    at = 0
    for g in g_list:
        s = g['M'] == m; k = int(s.sum()); g['U'][s] = V[at:at + k]; at += k
    for k in range(3): changed[k] = True
    log.append(f'{m}: {done} of {len(move)} pieces that lay on other texels moved to their own patch, texels copied unchanged')

# ---------- GLB writer ----------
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

# ---------- detail levels ----------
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
        out['M'].append(mats[t.material_index])
    bpy.data.objects.remove(o)
    for m in list(bpy.data.materials): bpy.data.materials.remove(m)
    return clean(dict(P=np.array(out['P']).reshape(-1, 3, 3), N=np.array(out['N']).reshape(-1, 3, 3), U=np.array(out['U']).reshape(-1, 3, 2), M=np.array(out['M'])), [])

def lod_ok(g, names, mats, shared=()):
    P = g['P']
    fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    if (np.einsum('ij,ij->i', g['N'].mean(1), fn) < 0).mean() > 0.005:
        return False
    for m in names:
        s = g['M'] == m
        if not s.any() or 'bristles' in m or m in shared or 'clear-glass' in mats[m]['name']:
            continue
        u = uvlib.stats(g['U'][s] - np.floor(g['U'][s].mean(1))[:, None, :], P[s])
        if u['overlap_pct'] > 0.1 or u['zero_uv_area_tris']:
            return False
    return topology(P)[0]['nonmanifold_edges'] == 0

# ---------- measures ----------
def bounds(P): return P.reshape(-1, 3).min(0), P.reshape(-1, 3).max(0)

def ray_down(g, x, z):
    """highest surface height under (x,z)."""
    best = None
    for a, b, c in g['P']:
        d = (b[0]-a[0])*(c[2]-a[2]) - (c[0]-a[0])*(b[2]-a[2])
        if abs(d) < 1e-12: continue
        u = ((x-a[0])*(c[2]-a[2]) - (c[0]-a[0])*(z-a[2]))/d
        v = ((b[0]-a[0])*(z-a[2]) - (x-a[0])*(b[2]-a[2]))/d
        if u >= 0 and v >= 0 and u+v <= 1:
            y = a[1]+u*(b[1]-a[1])+v*(c[1]-a[1])
            best = y if best is None else max(best, y)
    return best

def r4(v): return [round(float(x), 4) for x in v]

def colliders(kind, g):
    lo, hi = bounds(g['P'])
    box = lambda a, b: dict(min=r4(a), max=r4(b))
    if kind != 'chair': return [box(lo, hi)]
    seat = max(y for y in (ray_down(g, (lo[0]+hi[0])/2 + dx, (lo[2]+hi[2])/2 + 0.04) for dx in (-0.02, 0.0, 0.02, 0.07)) if y is not None and y < hi[1]*0.75)
    pts = g['P'].reshape(-1, 3)
    back = pts[pts[:, 1] > seat + 0.25]
    bz = back[:, 2].max()
    return [box(lo, (hi[0], seat, hi[2])), box((lo[0], seat, lo[2]), (hi[0], hi[1], bz))]

# ---------- source materials ----------
GREY = lambda res, v: np.full((res, res, 4), v, np.float32)

def scan_materials(c, names):
    """source material name -> dict(glass, mask, arr=[albedo, normal, orm] | None, data=[original bytes or None], emissive, files)."""
    out = {}
    if c.get('add'):
        first = scan_materials(dict(c, add=None), [n for n in names if not n.startswith(c['add'])])
        first.update(scan_materials(dict(c, add=None, src=c['add']), [n for n in names if n.startswith(c['add'])]))
        return first
    sdir = f'{config.MODELS}/{c["src"]}'; k4 = f'{config.ROOT}/items/downloads/{c["src"]}'
    gltf = glob.glob(sdir + '/*.gltf')
    if gltf:
        gj = json.load(open(gltf[0]))
        for sm in gj['materials']:
            name = sm['name']
            if name not in names:
                name = next((n for n in names if n.split('.')[0] == sm['name']), None)
                if name is None: continue
            pbr = sm.get('pbrMetallicRoughness', {})
            d = dict(glass='glass' in sm['name'].lower() and sm.get('alphaMode') == 'BLEND', mask=sm.get('alphaMode') == 'MASK', emissive=sm.get('emissiveFactor'), files={}, up4k=False)
            if not d['glass']:
                arr, data = [], []
                for k, info in enumerate((pbr.get('baseColorTexture'), sm.get('normalTexture'), pbr.get('metallicRoughnessTexture'))):
                    if info is None:
                        arr.append(None); data.append(None); continue
                    uri = gj['images'][gj['textures'][info['index']]['source']]['uri']
                    p = os.path.join(sdir, uri)
                    big = os.path.join(k4, os.path.basename(uri).replace('_2k.', '_4k.'))
                    if '_2k.' in uri and os.path.exists(big):
                        p = big; d['up4k'] = True
                    b = open(p, 'rb').read(); a = load_px(p)
                    d['files'][os.path.relpath(p, config.ROOT)] = sha(b)
                    if k == 2 and 'rough' in os.path.basename(p) and np.abs(a[..., 0] - a[..., 2]).max() < 0.02:
                        o = np.ones_like(a); o[..., 1] = a[..., 0]; o[..., 2] = 0; a = o; b = None
                    arr.append(a); data.append(b)
                res = max(a.shape[0] for a in arr if a is not None)
                for k, fill in enumerate((0.5, None, None)):
                    if arr[k] is None:
                        arr[k] = GREY(res, 1.0)
                        arr[k][..., :3] = (0.5, 0.5, 0.5) if k == 0 else (0.5, 0.5, 1.0) if k == 1 else (1.0, pbr.get('roughnessFactor', 0.8), 0.0)
                    elif arr[k].shape[0] != res:
                        r = res // arr[k].shape[0]; arr[k] = np.repeat(np.repeat(arr[k], r, 0), r, 1); data[k] = None
                mask = f'{k4}/{sm["name"]}_alpha_2k.png'
                if d['mask'] and os.path.exists(mask):
                    al = load_px(mask); f = arr[0].shape[0] // al.shape[0]
                    arr[0][..., 3] = np.repeat(np.repeat(al[..., 0], f, 0), f, 1); data[0] = None
                    d['files'][os.path.relpath(mask, config.ROOT)] = sha(open(mask, 'rb').read())
                else:
                    d['mask'] = False
                d.update(arr=arr, data=data)
            out[name] = d
        return out
    if glob.glob(sdir + '/*.obj'):          # ambientCG: colour, OpenGL normal, AO; no roughness map
        base = os.path.join(k4, c['src'] + '_SQ-4K-JPG_'); up = os.path.exists(base + 'Color.jpg')
        if not up: base = os.path.join(sdir, c['src'] + '_SQ-2K-JPG_')
        ps = [base + s + '.jpg' for s in ('Color', 'NormalGL', 'AmbientOcclusion')]
        alb, nrm, ao = (load_px(p) for p in ps)
        orm = np.ones_like(alb); orm[..., 0] = ao[..., 0]; orm[..., 1] = 0.55; orm[..., 2] = 0
        return {names[0]: dict(glass=False, mask=False, emissive=None, up4k=up, files={os.path.relpath(p, config.ROOT): sha(open(p, 'rb').read()) for p in ps},
                               arr=[alb, nrm, orm], data=[open(ps[0], 'rb').read(), open(ps[1], 'rb').read(), None], note='roughness 0.55 is chosen, the scan has no roughness map')}
    for name in names:                      # the book set: paper texture plus one cover image through the scan's 'cover' UVs
        kind = name.rsplit('_', 1)[0]; cover = name.rsplit('_', 1)[1]; t = sdir + '/textures/'
        ps = [t + f'{kind}_diff_4k.jpg', t + f'{kind}_{cover}_4k.png', t + f'{kind}_mask02_4k.png', t + f'{kind}_nor_gl_4k.exr', t + f'{kind}_roughness_4k.jpg']
        diff, cov, pages, nrm, rough = (load_px(p) for p in ps)
        res = diff.shape[0]
        alb = compose_cover(bpy.data.objects[name], diff, cov, pages[..., 0] < 0.5)
        n = np.ones_like(diff); n[..., :3] = np.clip(nrm[..., :3], 0, 1)
        orm = np.ones_like(diff); orm[..., 1] = rough[..., 0]; orm[..., 2] = 0
        out[name] = dict(glass=False, mask=False, emissive=None, up4k=True, files={os.path.relpath(p, config.ROOT): sha(open(p, 'rb').read()) for p in ps},
                         arr=[alb, n, orm], data=[None, None, None], note='albedo composed from the paper map and the cover image; normal converted from EXR')
    return out

def compose_cover(o, diff, cov, bound):
    """for every bound (non page) texel of the paper atlas, sample the cover image at that point's 'cover' UV."""
    me = o.data; me.calc_loop_triangles()
    S = np.array([d.uv for d in me.uv_layers['standard_uv'].data]); C = np.array([d.uv for d in me.uv_layers['cover'].data])
    res = diff.shape[0]; ch, cw = cov.shape[:2]
    out = diff.copy()
    lum = diff[..., :3].mean(2); shade = np.clip(lum / max(float(np.median(lum[bound])), 0.05), 0.82, 1.12)
    for tri in me.loop_triangles:
        a = S[list(tri.loops)] * (1, -1) + (0, 1); c = C[list(tri.loops)]
        a = a * res
        x0, y0 = np.maximum(np.floor(a.min(0)).astype(int) - 2, 0); x1, y1 = np.minimum(np.ceil(a.max(0)).astype(int) + 2, res)
        if x1 <= x0 or y1 <= y0:
            continue
        (ax, ay), (bx, by), (cx, cy) = a
        d = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(d) < 1e-9:
            continue
        X, Y = np.meshgrid(np.arange(x0, x1) + .5, np.arange(y0, y1) + .5)
        w0 = ((bx - X) * (cy - Y) - (by - Y) * (cx - X)) / d; w1 = ((cx - X) * (ay - Y) - (cy - Y) * (ax - X)) / d; w2 = 1 - w0 - w1
        m = (w0 >= -0.01) & (w1 >= -0.01) & (w2 >= -0.01) & bound[y0:y1, x0:x1]
        if not m.any():
            continue
        uv = np.stack([w0[m], w1[m], w2[m]], 1) @ c
        ok = (uv[:, 0] >= -0.002) & (uv[:, 0] <= 1.002) & (uv[:, 1] >= -0.002) & (uv[:, 1] <= 1.002)
        yy, xx = np.nonzero(m); yy = yy[ok] + y0; xx = xx[ok] + x0; uv = np.clip(uv[ok], 0, 0.99999)
        out[yy, xx, :3] = np.clip(cov[((1 - uv[:, 1]) * ch).astype(int).clip(0, ch - 1), (uv[:, 0] * cw).astype(int), :3] * shade[yy, xx, None], 0, 1)
    return out

def paint_out(c, mname, arr, log):
    hits = [p for p in c.get('paint', []) if p[0] == mname]
    for p in hits:
        ref, x0, y0, x1, y1 = p[1:6]; how = p[6] if len(p) > 6 else None
        for a in arr:
            s = a.shape[0] / ref
            X0, Y0, X1, Y1 = (int(round(v * s)) for v in (x0, y0, x1, y1))
            box = a[Y0:Y1, X0:X1, :3]
            if how == 'disc':
                yy, xx = np.mgrid[-1:1:box.shape[0] * 1j, -1:1:box.shape[1] * 1j]; r = np.hypot(xx, yy)
                ring = box[(r > 0.72) & (r < 0.95)]; light = ring[ring.sum(1) >= np.percentile(ring.sum(1), 60)]
                box[r < 0.86] = np.median(light, axis=0)
            elif how and how[0] == 'clone':
                dx, dy = int(how[1] * s), int(how[2] * s)
                src = a[Y0 + dy:Y1 + dy, X0 + dx:X1 + dx, :3].copy()
                h, w = box.shape[:2]; f = max(2, min(h, w) // 8)
                wy = np.clip(np.minimum(np.arange(h), np.arange(h)[::-1]) / f, 0, 1); wx = np.clip(np.minimum(np.arange(w), np.arange(w)[::-1]) / f, 0, 1)
                m = np.minimum(wy[:, None], wx[None, :])[..., None]
                box[...] = box * (1 - m) + src * m
            else:
                l = a[Y0:Y1, X0 - 6:X0, :3].mean(1, keepdims=True); r = a[Y0:Y1, X1:X1 + 6, :3].mean(1, keepdims=True)
                t = np.linspace(0, 1, X1 - X0)[None, :, None]
                box[...] = l * (1 - t) + r * t
        log.append(f'painted out a printed maker name in {mname} at {(x0, y0, x1, y1)} of {ref} px, all three maps')
    return bool(hits)

def surface_picks(name, groups):
    """centroids and area-weighted normal of the triangles that show the front surface (picked on the source UVs)."""
    if name not in config.FRONT_SURFACE: return None
    mat, rect = config.FRONT_SURFACE[name]
    g = concat([g for _, _, g in groups])
    sel = g['M'] == mat
    if rect:
        c = g['U'].mean(1); c = (c - np.floor(c)) * 2048
        sel &= (c[:, 0] >= rect[0]) & (c[:, 0] <= rect[2]) & (c[:, 1] >= rect[1]) & (c[:, 1] <= rect[3])
    assert sel.any(), (name, 'front surface not found')
    P = g['P'][sel]; fn = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    return sel, P.mean(1), fn.sum(0) / max(np.linalg.norm(fn.sum(0)), 1e-12)

def close_lid(lid, can):
    """turn a lid's axis upright with the dome and handle on top, a little crooked, and rest it on the can."""
    P = lid['P'].reshape(-1, 3); c = P.mean(0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[2]
    h = (P - c) @ n; r = np.linalg.norm(P - c - h[:, None] * n, axis=1); R_ = r.max()
    if h[r < 0.45 * R_].mean() < h[(r > 0.85 * R_) & (r < 0.99 * R_)].mean(): n = -n
    R = np.array(Vector(n).rotation_difference(Vector((0, 1, 0))).to_matrix())
    tilt = np.array(Matrix.Rotation(math.radians(1.5), 3, 'Z') @ Matrix.Rotation(math.radians(-0.8), 3, 'X'))
    R = tilt @ R
    Q = (lid['P'] - c) @ R.T
    lo, hi = bounds(can['P']); qlo, qhi = bounds(Q)
    Q += np.array(((lo[0] + hi[0]) / 2 + 0.008 - (qlo[0] + qhi[0]) / 2, hi[1] + 0.15 - qlo[1], (lo[2] + hi[2]) / 2 - 0.004 - (qlo[2] + qhi[2]) / 2))
    # the skirt comes 34 mm down over the rim, which puts the flange's underside on it (a dented lid rides a little differently)
    Q[..., 1] -= np.percentile(Q.reshape(-1, 3)[r > 0.85 * R_, 1], 3) - (hi[1] - 0.034)
    lid['P'] = Q; lid['N'] = lid['N'] @ R.T
    return float(h.max() - h.min())

def invented_print(arr, seed, log):
    """a plain faded poster: paper, a few soft colour fields. Replaces placeholder text."""
    res = arr[0].shape[0]
    y, x = np.mgrid[0:res, 0:res].astype(np.float32) / res
    p = np.stack([x, y, x * 0], 2)
    n = wear.value_noise(p, 0.006, seed)[..., None]; big = wear.value_noise(p, 0.21, seed + 5)
    rgb = np.ones((res, res, 3), np.float32) * np.array((0.84, 0.80, 0.72), np.float32)
    for cx, cy, rx, ry, col in ((0.5, 0.36, 0.20, 0.17, (0.72, 0.42, 0.27)), (0.5, 0.62, 0.34, 0.10, (0.33, 0.43, 0.45)), (0.5, 0.74, 0.34, 0.045, (0.67, 0.55, 0.30))):
        d = np.maximum(np.abs((x - cx) / rx), np.abs((y - cy) / ry)) if ry < 0.15 else np.hypot((x - cx) / rx, (y - cy) / ry)
        w = (1 - wear.smooth(d + (big - 0.5) * 0.08, 0.96, 1.02))[..., None]
        rgb = rgb * (1 - w) + np.array(col, np.float32) * w
    arr[0][..., :3] = np.clip(rgb * (0.965 + 0.07 * n), 0, 1)
    arr[1][..., :3] = (0.5, 0.5, 1.0); arr[2][..., :3] = (1.0, 0.86, 0.0)
    log.append('placeholder poster replaced with an invented abstract print (no text)')

# ---------- per-file atlas: copy only the used texels (exact copy, same density) ----------
def islands(U, res, pad=8):
    """rectangles (texels) covering the triangles, merged while they overlap; returns rects and each triangle's rect."""
    off = np.floor(U.mean(1))[:, None, :]; V = (U - off) * res
    lo = np.maximum(np.floor(V.min(1)).astype(int) - pad, 0); hi = np.minimum(np.ceil(V.max(1)).astype(int) + pad, res)
    occ = np.zeros((res // 4, res // 4), np.uint8)
    for a, b in zip(lo // 4, -(-hi // 4)):
        occ[a[1]:b[1], a[0]:b[0]] = 1
    lab = np.zeros(occ.shape, np.int32); rects = []
    for y, x in np.argwhere(occ):
        if lab[y, x]: continue
        k = len(rects) + 1; lab[y, x] = k; st = [(y, x)]; r = [x, y, x + 1, y + 1]
        while st:
            cy, cx = st.pop()
            r = [min(r[0], cx), min(r[1], cy), max(r[2], cx + 1), max(r[3], cy + 1)]
            for ny, nx in ((cy + 1, cx), (cy - 1, cx), (cy, cx + 1), (cy, cx - 1)):
                if 0 <= ny < occ.shape[0] and 0 <= nx < occ.shape[1] and occ[ny, nx] and not lab[ny, nx]:
                    lab[ny, nx] = k; st.append((ny, nx))
        rects.append([v * 4 for v in r])
    owner = np.array([lab[min((a[1] // 4 + b[1] // 4) // 2, res // 4 - 1), min((a[0] // 4 + b[0] // 4) // 2, res // 4 - 1)] for a, b in zip(lo, hi)])
    owner = np.array([lab[a[1] // 4, a[0] // 4] for a in lo]) - 1
    return rects, owner, off, V

def shelf(rects, S):
    x = y = row = 0; pos = [None] * len(rects)
    for i in sorted(range(len(rects)), key=lambda i: -(rects[i][3] - rects[i][1])):
        w = rects[i][2] - rects[i][0]; h = rects[i][3] - rects[i][1]
        if x + w > S: x = 0; y += row; row = 0
        if w > S or y + h > S: return None
        pos[i] = (x, y); x += w; row = max(row, h)
    return pos

def repack(U, arrays):
    """smaller square atlas holding only what U uses, or None. Returns (new U, new arrays)."""
    res = arrays[0].shape[0]
    rects, owner, off, V = islands(U, res)
    S = 256
    while S < res:
        pos = shelf(rects, S)
        if pos: break
        S *= 2
    if S >= res: return None
    new = []
    for a in arrays:
        n = np.ones((S, S, 4), np.float32); n[..., :3] = a[..., :3].reshape(-1, 3).mean(0)
        for (x0, y0, x1, y1), (px, py) in zip(rects, pos):
            n[py:py + y1 - y0, px:px + x1 - x0] = a[y0:y1, x0:x1]
        new.append(n)
    shift = np.array([(px - r[0], py - r[1]) for r, (px, py) in zip(rects, pos)], np.float64)
    return (V + shift[owner][:, None, :]) / S, new

def shrink(a, side):
    f = a.shape[0] // side
    return a if f <= 1 else a.reshape(side, f, side, f, 4).mean((1, 3))

# ---------- one item ----------
def build(name):
    c = config.ITEMS[name]; src = c['src']; sdir = f'{config.MODELS}/{src}'; log = []
    b2 = name not in config.BATCH1
    objs_b = source.open_item(name)
    objs = {o.name: read_object(o, c['scale']) for o in objs_b}
    origins = {o.name: np.array((o.matrix_world.translation.x, o.matrix_world.translation.z, -o.matrix_world.translation.y)) * c['scale'] for o in objs_b}
    parts = {k: (v if isinstance(v, dict) else dict(nodes=v)) for k, v in c.get('parts', {}).items()}
    used = {m for g in objs.values() for m in g['M']}
    for g in objs.values():              # one source material loaded twice ('name' and 'name.001') is one material
        g['M'] = np.array([m[:-4] if m[-4:-3] == '.' and m[-3:].isdigit() and m[:-4] in used else m for m in g['M']])
    # moving parts posed open or laid aside in the scan are put in their closed pose first
    for pn, spec in parts.items():
        if name.startswith('trash_can') and pn == 'lid':
            close_lid(objs[spec['nodes'][0]], objs[c['nodes'][0]])
            log.append('lid taken from beside the can, turned dome up, and rested on the rim, 1.7 degrees crooked and 9 mm off centre (chosen)')
    partobj = [x for v in parts.values() for x in v['nodes']]
    body = concat([g for k, g in objs.items() if k not in partobj])
    allg = concat(list(objs.values()))
    groups = [('body', np.zeros(3), body)] + [(pn, None, concat([objs[x] for x in v['nodes']])) for pn, v in parts.items()]
    if name == 'toolbox_metal':          # shown open in the scan: swing the lid group shut about the lid node
        lid = bpy.data.objects['metal_toolbox_lid']
        q = lid.matrix_world.to_quaternion(); R = np.array(q.to_matrix().inverted())
        M = np.array(((1, 0, 0), (0, 0, 1), (0, -1, 0))); R = M @ R @ M.T; piv = origins[lid.name]
        for i, (n, t, g) in enumerate(groups):
            if n == 'lid':
                groups[i] = (n, t, dict(g, P=(g['P'] - piv) @ R.T + piv, N=g['N'] @ R.T))
        log.append(f'lid swung shut ({math.degrees(q.angle):.1f} degrees about the lid node; the scan poses it open)')
    if c.get('shorten'):
        g = groups[0][2]; P = g['P'].reshape(-1, 3)
        wide = np.hypot(P[:, 0], P[:, 2]) > 0.03
        ys = np.sort(P[wide, 1]); gap = int(np.argmax(np.diff(ys))); a, b = float(ys[gap]) + 0.005, float(ys[gap + 1]) - 0.005
        d = min(c['shorten'], b - a - 0.03)
        y = g['P'][..., 1]
        g['P'][..., 1] = np.where(y <= a, y + d, np.where(y < b, b - (b - y) * (b - a - d) / (b - a), y))
        log.append(f'cord shortened by {d:.2f} m (chosen) so the globe hangs higher in a low room')
    if c.get('split'):
        g = groups[0][2]
        _, _, root = topology(g['P'])
        owner = np.array(['body'] * len(root), dtype=object)
        for r in np.unique(root):
            m = root == r; lo0, hi0 = bounds(g['P'][m]); mid = (lo0 + hi0) / 2
            for pn, rule in c['split'].items():
                hit = rule.get('material') is not None and (g['M'][m] == rule['material']).all()
                if not hit and ('y' in rule or 'z' in rule):
                    hit = all(rule.get(k, (-9, 9))[0] < mid[i] <= rule.get(k, (-9, 9))[1] for k, i in (('y', 1), ('z', 2)))
                if hit:
                    owner[m] = pn; break
        groups = [('body', np.zeros(3), select(g, owner == 'body'))] + [(pn, None, select(g, owner == pn)) for pn in c['split']]
        parts = {pn: dict(rule, nodes=[], motion=rule.get('motion'), split=True) for pn, rule in c['split'].items()}
    yaw = config.YAW.get(name, 0)
    if config.FRONT[name] == 'label':          # a label on a round thing: turn its printed title to +Z
        n_ = surface_picks(name, groups)[2]
        yaw = -round(math.degrees(math.atan2(n_[0], n_[2])), 1)
    if yaw:
        t_ = math.radians(yaw); Y = np.array(((math.cos(t_), 0, math.sin(t_)), (0, 1, 0), (-math.sin(t_), 0, math.cos(t_))))
        groups = [(n, t, dict(g, P=g['P'] @ Y.T, N=g['N'] @ Y.T)) for n, t, g in groups]
        origins = {k: v @ Y.T for k, v in origins.items()}
        log.append(f'turned {yaw} degrees about +Y so the {config.FRONT[name]} faces +Z')
    groups = [(n, t, split_touching(fix_winding(clean(g, log), log), log)) for n, t, g in groups]
    lo, hi = bounds(np.concatenate([g['P'] for _, _, g in groups])); blo, bhi = bounds(groups[0][2]['P'])
    mount = config.MOUNT.get(name, 'floor')
    if mount == 'wall':
        off = np.array(((lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]))
    elif mount == 'ceiling':
        cen = bounds(groups[0][2]['P'][groups[0][2]['P'][..., 1] > hi[1] - 0.02])
        off = np.array(((cen[0][0] + cen[1][0]) / 2, hi[1], (cen[0][2] + cen[1][2]) / 2))
    else:
        off = np.array(((blo[0] + bhi[0]) / 2, lo[1], (blo[2] + bhi[2]) / 2))
    if c['scale'] != 1.0: log.append(f'uniform scale {c["scale"]}')
    if c.get('pair'): log.append(f'the pair was moved together to {c["pair"]} m between centres (chosen)')
    log.append({'floor': 'origin on the floor at the centre of the body footprint', 'wall': 'origin at the middle of the back, on the wall plane',
                'ceiling': 'origin at the top centre of the mount, on the ceiling plane'}[mount] + f' (offset {r4(off)} m)')
    log.append('front faces +Z, +Y up; node rotations baked into the vertices')
    groups = [(n, t, dict(g, P=g['P'] - off)) for n, t, g in groups]

    # parts: pivot and motion
    pj = []
    for i, (n, t, g) in enumerate(groups):
        if n == 'body': continue
        a, b = bounds(g['P']); spec = parts[n]
        d = dict(name=n, node=n, asset=f'{name}__{n}', loaded_at='item origin')
        P = g['P'].reshape(-1, 3)
        if spec.get('split'):
            low = P[P[:, 1] < a[1] + 0.012].mean(0); far = P[np.argmax(np.linalg.norm(P - low, axis=1))]
            if spec['motion'] is None:
                d.update(motion=None, note='separate so its material and light can be set; it does not move'); piv = (a + b) / 2
            else:
                piv = P[P[:, 2] > b[2] - 0.012].mean(0) if n in ('arm_upper', 'shade') else low
                d.update(motion='hinge', axis=[1, 0, 0], range_deg='not verified', handle_point=r4(far),
                         note='pivot estimated from the piece ends; parts do not carry each other (no hierarchy in the loader)')
            d['pivot'] = r4(piv); groups[i] = (n, piv, g); pj.append(d); continue
        node0 = origins[spec['nodes'][0]] - off
        if n == 'drawer':
            box = P[P[:, 2] < b[2] - 0.035]; front = P[P[:, 2] > b[2] - 0.004]
            length = float(box[:, 2].max() - box[:, 2].min()); piv = np.array(((a[0]+b[0])/2, a[1], box[:, 2].max()))
            d.update(motion='slide', axis=[0, 0, 1], travel_m=[0, round(length - 0.09, 3)], handle_point=r4(front.mean(0)),
                     note=f'drawer box depth {length:.3f} m measured; travel keeps 0.09 m inside the case (chosen)')
        elif n in ('lid', 'tray') and spec.get('motion', 'slide') == 'slide':
            piv = np.array(((a[0]+b[0])/2, a[1], (a[2]+b[2])/2)); top = P[P[:, 1] > b[1] - 0.002]
            d.update(motion='slide', axis=[0, 1, 0], travel_m=spec.get('travel_m', [0, 0.08]), handle_point=r4(top.mean(0)), note=f'lifts off; travel chosen to clear the body')
        elif spec.get('motion') == 'hinge':
            piv = node0
            far = P[np.argmax(np.linalg.norm(P - piv, axis=1))]
            d.update(motion='hinge', axis=spec['axis'], range_deg=spec.get('range_deg', [0, -56.5] if name == 'toolbox_metal' else 'not verified'), handle_point=r4(far),
                     note='axis through the source node origin')
        elif spec.get('motion') == 'track':
            piv = node0
            d.update(motion='track', axis=None, handle_point=r4(P[np.argmax(P[:, 2])]),
                     note='slatted sliding door; the scan has a guide curve that glTF does not keep, so the path points are not measured: not verified')
        else:
            piv = node0.copy(); piv[2] = (a[2]+b[2])/2
            if name.startswith('stove'): piv = (a + b) / 2
            tip = P[np.argmax(np.linalg.norm(P - piv, axis=1))]
            d.update(motion='turn', axis=spec.get('axis', [0, 0, -1]), range_deg=spec.get('range_deg', 'free'), handle_point=r4(tip), note='turns about the axis through the pivot')
        d['pivot'] = r4(piv)
        groups[i] = (n, piv, g); pj.append(d)

    picks = surface_picks(name, groups)
    front_surface = None
    if picks:
        cen = picks[1][::max(1, len(picks[1]) // 60)]
        front_surface = dict(centroids=[r4(v) for v in cen], normal=r4(picks[2]))

    # materials and images
    merged = concat([g for _, _, g in groups])
    present = list(dict.fromkeys(merged['M'].tolist()))
    info = scan_materials(c, present)
    assert set(info) >= set(present), (name, present, list(info))
    mats = {}; maps = {}; imgfacts = {}
    for i, mname in enumerate(present):
        sm = info[mname]
        if b2:
            low = mname.lower()
            tag = (f'{name}_glazing:clear-glass' if sm['glass'] else f'{name}_art:interior' if 'artwork' in low else f'{name}_shade:frosted-glass' if 'glass' in low else
                   f'{name}_{i}:{c["sub"]}' if len(present) > 1 else f'{name}:{c["sub"]}')
        else:
            tag = c['mats'][mname]
        if sm['glass'] or ':clear-glass' in tag:
            mats[mname] = dict(name=tag, metal=0.0, rough=0.06, color=c.get('glass_color', [1.0, 1.0, 1.0, 0.08]), blend=True)
            log.append(f'{mname}: scan glass had no alpha map (drew opaque black); now a flat blend pane, colour and alpha {c.get("glass_color", [1.0, 1.0, 1.0, 0.08])}, roughness 0.06 (chosen)')
            continue
        arr = sm['arr']; data = list(sm['data']); changed = [d is None for d in data]
        if sm.get('note'): log.append(f'{mname}: {sm["note"]}')
        if sm['up4k'] and src != 'decorative_book_set_01': log.append(f'{mname}: 4K maps used (downloaded, CC0)')
        erase = c.get('erase', []) if mname == src else []
        for x0, y0, x1, y1 in erase:
            paint = dict(paint=[(mname, arr[0].shape[0], x0, y0, x1, y1)]); paint_out(paint, mname, arr, log); changed = [True] * 3
        if paint_out(c, mname, arr, log): changed = [True] * 3
        if name == 'picture_frame_tall_poster' and 'artwork' in mname.lower():
            invented_print(arr, zlib.crc32(name.encode()), log); changed = [True] * 3
        for _, _, g in groups:
            fill_collapsed(g, mname, arr, changed, log)
        if mname not in config.KEEP_SHARED:
            unshare([g for _, _, g in groups], mname, arr, changed, log)
        merged = concat([g for _, _, g in groups])
        res = arr[0].shape[0]
        U = merged['U'][merged['M'] == mname]
        used = uvlib.raster(U - np.floor(U.mean(1))[:, None, :], res) > 0
        calibrate(arr, changed, used, mname, log)
        if config.WEAR[name][1] and 'artwork' not in mname.lower():
            seat = colliders('chair', merged)[0]['max'][1] if c['collide'] == 'chair' else None
            dial = config.DIAL.get(name)
            if dial:
                cy = origins[parts['minute_hand']['nodes'][0]][1] - off[1] if dial[0] == 'hands' else dial[0]
                dial = (0.0, float(cy), dial[1])
            stats = wear.apply(name, merged, mname, arr[0], arr[2], seat=seat, strength=config.WEAR[name][1], dial=dial)
            changed[0] = changed[2] = True
            log.append(f'{mname}: restrained use-wear painted into albedo and roughness {stats}')
        L = (lin(arr[0][..., :3]) @ LUMA)[used]; R = arr[2][..., 1][used]; Mt = arr[2][..., 2][used]
        imgfacts[mname] = dict(size=res, albedo_lin_p01_p50_p99=r4(np.percentile(L, [1, 50, 99])), roughness_p01_p50_p99=r4(np.percentile(R, [1, 50, 99])),
                               metal_share=round(float((Mt > 0.5).mean()), 3), reencoded=[x for x, ch in zip(('albedo', 'normal', 'orm'), changed) if ch], source_files=sm['files'])
        mats[mname] = dict(name=tag, metal=0.0 if (Mt > 0.5).mean() < 0.001 else 1.0, rough=1.0)
        maps[mname] = (arr, [None if ch else d for ch, d in zip(changed, data)])
        if mname.endswith('bristles') or sm['mask']: mats[mname]['doubleSided'] = True
        if sm['mask']: mats[mname]['mask'] = True
        if sm['emissive']: log.append(f'{mname}: source marks it emissive; written without emission, the engine lamp system should drive it')

    bulb = None
    if c.get('bulb'):
        allP = concat([g for _, _, g in groups])
        blo_, bhi_ = bounds(allP['P'][allP['M'] == c['bulb']]); bulb = r4((blo_ + bhi_) / 2)
    if c.get('nodes') is not None:       # an item cut from a set keeps only its own texels
        for m, (arr, data) in maps.items():
            whole = concat([g for _, _, g in groups])
            packed = repack(whole['U'][whole['M'] == m], arr)
            if packed:
                at = 0
                for _, _, g in groups:
                    s_ = g['M'] == m; k_ = int(s_.sum()); g['U'][s_] = packed[0][at:at + k_]; at += k_
                maps[m] = (packed[1], [None] * 3)
                log.append(f'{m}: atlas cut down to this item, texels copied unchanged ({arr[0].shape[0]} -> {packed[1][0].shape[0]} px)')

    out = f'{config.OUT}/{name}'; os.makedirs(out, exist_ok=True)
    for f in glob.glob(out + '/*.glb'): os.remove(f)
    extras = dict(item=name, license='CC0-1.0', source=f'https://ambientcg.com/a/{src}' if src.startswith('3D') else f'https://polyhaven.com/a/{src}')
    files = {}; cache = {}
    def emit(fn, nodes, lod=False):
        """write one GLB with only the texels it uses; detail levels carry 512 px maps (the prop path resamples to that)."""
        nodes = [(n, t, dict(g, U=g['U'].copy())) for n, t, g in nodes]
        images = {}; fm = {m: dict(v) for m, v in mats.items()}
        whole = concat([g for _, _, g in nodes])
        for m, (arr, data) in maps.items():
            if not (whole['M'] == m).any(): continue
            use = arr
            if lod and use[0].shape[0] > 512:
                use = [shrink(a, 512) for a in use]; data = [None] * 3
            for k, kind in enumerate(('albedo', 'normal', 'orm')):
                key = f'{m}_{kind}'
                if data[k] is None:
                    h = (key, use[k].shape[0], hashlib.sha1(use[k].tobytes()).hexdigest())
                    if h not in cache: cache[h] = img_bytes(use[k])
                    images[key] = cache[h]
                else:
                    images[key] = data[k]
            fm[m].update(albedo=f'{m}_albedo', normal=f'{m}_normal', orm=f'{m}_orm')
        b = write_glb(f'{out}/{fn}', nodes, fm, images, extras)
        files[fn] = dict(sha256=sha(b), bytes=len(b), triangles=int(sum(len(n[2]['M']) for n in nodes)))
    emit(f'{name}.glb', groups)
    for n, t, g in (groups if parts else []):
        emit(f'{name}__{n}.glb', [(n, t, g)])
    whole = concat([g for _, _, g in groups])
    ntri = len(whole['M'])
    for lvl, ratio, floor in ((1, 0.45, 600), (2, 0.15, 250)):
        r = max(ratio, min(1.0, floor / ntri))
        for rr in (r, min(1.0, r * 1.7), min(1.0, r * 2.8), 1.0):
            g = decimate(whole, rr, list(mats)) if rr < 0.999 else whole
            if rr >= 0.999 or lod_ok(g, list(mats), mats, config.KEEP_SHARED):
                break
        emit(f'{name}_lod{lvl}.glb', [('body', np.zeros(3), g)], lod=True)
    a, b = bounds(whole['P'])
    still = []                           # declared only where pieces really still share a patch
    for m in c.get('shared_uv', []):
        s_ = whole['M'] == m
        if s_.any() and m in mats:
            V_ = whole['U'][s_] - np.floor(whole['U'][s_].mean(1))[:, None, :]
            if uvlib.stats(V_, whole['P'][s_])['overlap_pct'] > 0.1: still.append(m)
    state = config.WEAR[name]
    meta = dict(item=name, front_surface=front_surface, front='+Z', front_is=config.FRONT[name], mount=mount, bulb=bulb, size_m=r4(b - a), bounds_min=r4(a), bounds_max=r4(b), triangles=ntri, size_note=c['size_note'],
                wear_in_scan=state[0], wear_added=bool(state[1]), loader=c['loader'], materials=[m['name'] for m in mats.values()],
                shared_uv_declared=[mats[m]['name'] for m in still], textures=imgfacts,
                colliders=colliders(c['collide'], whole), files=files, changes=log)
    json.dump(meta, open(f'{out}/{name}.meta.json', 'w'), indent=1)
    if pj:
        json.dump(dict(item=name, units='m, +Y up, +Z front, item origin', front='+Z', front_is=config.FRONT[name], bulb=bulb, parts=pj), open(f'{out}/parts.json', 'w'), indent=1)
    json.dump(dict(item=name, front='+Z', front_is=config.FRONT[name], boxes=meta['colliders']), open(f'{out}/collision.json', 'w'), indent=1)

    man = [l.strip().split(',') for l in open(config.ROOT + '/pieces/manifest.csv') if l.startswith(src + ',')]
    used_files = {k: v for t in imgfacts.values() for k, v in t['source_files'].items()}
    d4 = config.ROOT + '/items/downloads/manifest.csv'
    urls = {l.split(',')[1]: l.strip().split(',')[2] for l in open(d4) if l.startswith(src + ',')} if os.path.exists(d4) else {}
    sources = [dict(file=r[1], url=r[4], sha256=r[7], bytes=int(r[8])) for r in man]
    sources += [dict(file=k, url=urls.get(os.path.basename(k)), sha256=v) for k, v in used_files.items() if k.startswith('items/downloads/')]
    assets = {}
    for fn, f in files.items():
        e = dict(path=f'public/assets/items/{name}/{fn}', sha256=f['sha256'], bytes=f['bytes'], triangles=f['triangles'])
        if fn == f'{name}.glb': e['dimensionsM'] = meta['size_m']
        if any(m.get('doubleSided') for m in mats.values()): e['thinSheet'] = True
        assets[fn[:-4]] = e
    prov = dict(version=f'items-{name}-v1', title=src, author=man[0][2], page=man[0][3], licence='CC0-1.0',
                changes=log, pivotAnchor=f'{mount} mount; front +Z', front='+Z', front_is=config.FRONT[name], bulb=bulb, assets=assets, sourceFiles=sources,
                sourceFilesChecked=all(sha(open(f'{sdir}/{r[1]}', 'rb').read()) == r[7] for r in man),
                generator=dict(script='items/src-scripts/build.py', scriptSha256=sha(open(__file__, 'rb').read()), blender=bpy.app.version_string))
    json.dump(prov, open(f'{out}/{name}.provenance.json', 'w'), indent=1)
    print('BUILT', name, meta['size_m'], ntri, sum(f['bytes'] for f in files.values()) // 1000, 'kB', flush=True)

if __name__ == '__main__':
    for n in (sys.argv[sys.argv.index('--') + 1:] or list(config.ITEMS)):
        build(n)
