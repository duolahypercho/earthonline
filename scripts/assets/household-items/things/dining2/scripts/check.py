"""Re-read every exported GLB and measure it; re-import in Blender; render beside nothing else (CPU Cycles).
blender -b --python check.py -- [--no-render] [item ...]"""
import bpy, sys, os, json, struct, hashlib, math, glob
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config, uvlib, rlib, build
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'work', 'renders')

def read_glb(path):
    b = open(path, 'rb').read()
    jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]
    def acc(i):
        a = j['accessors'][i]; v = j['bufferViews'][a['bufferView']]
        t = {5126: np.float32, 5125: np.uint32}[a['componentType']]; n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
        return np.frombuffer(blob, t, a['count'] * n, v.get('byteOffset', 0)).reshape(a['count'], n)
    P, N, U, M = [], [], [], []
    for node in j['nodes']:
        tr = np.array(node.get('translation', [0, 0, 0]))
        for p in j['meshes'][node['mesh']]['primitives']:
            at = p['attributes']; idx = acc(p['indices']).reshape(-1, 3)
            P.append((acc(at['POSITION']) + tr)[idx]); N.append(acc(at['NORMAL'])[idx]); U.append(acc(at['TEXCOORD_0'])[idx])
            M += [j['materials'][p['material']]['name']] * len(idx)
    assert P, f'{path}: no triangles'
    sizes = []
    for im in j.get('images', []):
        v = j['bufferViews'][im['bufferView']]; d = blob[v['byteOffset']:v['byteOffset'] + v['byteLength']]
        p = 2
        while True:
            m = d[p + 1]
            if d[:4] == b'\x89PNG':
                w, h = struct.unpack('>II', d[16:24]); sizes.append((w, h, 'png', 4)); break
            if m in (0xC0, 0xC1, 0xC2):
                h, w = struct.unpack('>HH', d[p + 5:p + 9]); sizes.append((w, h, 'baseline' if m == 0xC0 else 'progressive', d[p + 9])); break
            p += 2 + struct.unpack('>H', d[p + 2:p + 4])[0]
    return dict(P=np.concatenate(P).astype(float), N=np.concatenate(N).astype(float), U=np.concatenate(U).astype(float), M=np.array(M)), sizes, j

def measure(path):
    g, sizes, j = read_glb(path)
    P, N, U = g['P'], g['N'], g['U']
    lo, hi = build.bounds(P)
    face = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]); area = np.linalg.norm(face, axis=1)
    fn = face / np.maximum(area[:, None], 1e-20)
    nl = np.linalg.norm(N, axis=2)
    against = float(((np.einsum('ij,ij->i', N.mean(1), fn) < 0) & (area > 1e-9)).mean())
    topo, _, _ = build.topology(P)
    uv = {}
    for m in sorted(set(g['M'])):
        s = g['M'] == m
        if 'clear-glass' in m: continue
        uv[m] = uvlib.stats(U[s] - np.floor(U[s].mean(1))[:, None, :], P[s])
    return dict(size_m=build.r4(hi - lo), min_y=round(float(lo[1]), 5), triangles=len(P), bad_normals=int((np.abs(nl - 1) > 0.02).sum()),
                normals_against_face_pct=round(against * 100, 2), zero_area=int((area < 1e-10).sum()), uv=uv,
                textures=sorted(set(f'{w}x{h} {k} {c}ch' for w, h, k, c in sizes)), materials=[m['name'] for m in j['materials']], **topo)

def backface_mat():
    m = bpy.data.materials.new('bf'); m.use_nodes = True; nt = m.node_tree; nt.nodes.clear()
    geo = nt.nodes.new('ShaderNodeNewGeometry'); mix = nt.nodes.new('ShaderNodeMixShader')
    a = nt.nodes.new('ShaderNodeEmission'); a.inputs[0].default_value = (0, 0.25, 0, 1)
    b = nt.nodes.new('ShaderNodeEmission'); b.inputs[0].default_value = (1, 0, 0, 1)
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(geo.outputs['Backfacing'], mix.inputs[0]); nt.links.new(a.outputs[0], mix.inputs[1]); nt.links.new(b.outputs[0], mix.inputs[2]); nt.links.new(mix.outputs[0], out.inputs[0])
    return m

def backface_share(objs, tag):
    """share of item pixels showing a back side, seen from 8 directions (holes and inside-out faces)."""
    sc = bpy.context.scene
    sc.view_settings.view_transform = 'Standard'
    sc.world.node_tree.nodes['Background'].inputs[1].default_value = 0.0
    lo, hi = rlib.world_bbox(objs); c = (lo + hi) / 2; d = max(hi - lo) * 2.2
    m = backface_mat()
    for o in objs:
        o.data.materials.clear(); o.data.materials.append(m)
        for p in o.data.polygons: p.material_index = 0
    red = tot = 0; worst = 0.0
    for k in range(8):
        az = math.radians(45 * k + 12); el = math.radians(35 if k % 2 else 12)
        eye = c + Vector((math.cos(az) * math.cos(el), math.sin(az) * math.cos(el), math.sin(el))) * d
        p = f'{bpy.app.tempdir}/bf.png'
        rlib.shot(p, c, eye, 34, (400, 400))
        im = bpy.data.images.load(p); a = np.empty(400 * 400 * 4, np.float32); im.pixels.foreach_get(a); bpy.data.images.remove(im)
        a = a.reshape(400, 400, 4)
        r = ((a[..., 0] > 0.6) & (a[..., 1] < 0.3)).sum(); g = ((a[..., 1] > 0.3) & (a[..., 0] < 0.3)).sum()
        red += r; tot += r + g
        if r / max(r + g, 1) > worst: worst = r / max(r + g, 1); os.replace(p, f'{R}/backface_{tag}.png')
    return round(100 * red / max(tot, 1), 3), round(100 * float(worst), 3)

def load(path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=path)
    return [o for o in bpy.data.objects if o.type == 'MESH']

if __name__ == '__main__':
    args = sys.argv[sys.argv.index('--') + 1:]
    norender = '--no-render' in args
    names = [a for a in args if not a.startswith('--')] or list(config.ITEMS)
    os.makedirs(R + '/clean', exist_ok=True)
    for n in names:
        d = f'{config.OUT}/{n}'; res = {}
        for f in sorted(glob.glob(d + '/*.glb')):
            res[os.path.basename(f)] = measure(f)
            objs = load(f)  # must import
            res[os.path.basename(f)]['blender_import_tris'] = sum(len(p.vertices) - 2 for o in objs for p in o.data.polygons)
        meta = json.load(open(f'{d}/{n}.meta.json'))
        fails = []
        shared = meta.get('shared_uv_declared', [])   # materials whose pieces share texels on purpose
        for fn, r in res.items():
            if r['nonmanifold_edges']: fails.append(f'{fn}: {r["nonmanifold_edges"]} non-manifold edges')
            if r['bad_normals']: fails.append(f'{fn}: {r["bad_normals"]} non-unit normals')
            if r['normals_against_face_pct'] > 0.5: fails.append(f'{fn}: {r["normals_against_face_pct"]}% normals against their face')
            if r['inside_out_closed_shells']: fails.append(f'{fn}: inside-out shells')
            if r['zero_area']: fails.append(f'{fn}: zero-area triangles')
            for m, u in r['uv'].items():
                if u['overlap_pct'] > 0.1 and m not in shared: fails.append(f'{fn}: UV overlap {u["overlap_pct"]}% on {m}')
                if u['zero_uv_area_tris']: fails.append(f'{fn}: {u["zero_uv_area_tris"]} collapsed-UV triangles on {m}')
            if any('progressive' in t or ' 1ch' in t for t in r['textures']): fails.append(f'{fn}: texture encoding')
            if r['blender_import_tris'] != r['triangles']: fails.append(f'{fn}: import triangle count differs')
        if meta.get('front') != '+Z' or not meta.get('front_is'): fails.append('front not recorded')
        base = f'{d}/{n}__body.glb' if os.path.exists(f'{d}/{n}__body.glb') else f'{d}/{n}.glb'
        # a cord hangs from the thing and lies where it likes: it says nothing about where the thing stands
        solid = lambda g: g['P'][np.char.find(g['M'].astype(str), '_cord:') < 0]
        blo, bhi = build.bounds(solid(read_glb(base)[0])); lo_, hi_ = build.bounds(solid(read_glb(f'{d}/{n}.glb')[0]))
        mid = (blo + bhi) / 2
        off = {'floor': (lo_[1], mid[0], mid[2]), 'wall': (lo_[2], (lo_[0] + hi_[0]) / 2, (lo_[1] + hi_[1]) / 2), 'ceiling': (hi_[1],)}[meta['mount']]
        if max(abs(v) for v in off) > 0.002: fails.append(f'origin does not fit a {meta["mount"]} mount: {[round(float(v), 4) for v in off]}')
        if os.path.exists(f'{d}/parts.json'):
            for p in json.load(open(f'{d}/parts.json'))['parts']:
                if not os.path.exists(f'{d}/{n}__{p["node"]}.glb') or p['node'] not in [x['name'] for x in read_glb(f'{d}/{n}.glb')[2]['nodes']]:
                    fails.append(f'part {p["node"]} has no node or file')
        if os.path.exists(f'{d}/parts.json'):    # a part at rest touches its body
            def tree_of(f):
                P = read_glb(f)[0]['P']
                return P, BVHTree.FromPolygons([tuple(v) for v in P.reshape(-1, 3)], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(P))])
            # joined to the body directly or through another joined part (a jointed lamp is a chain)
            joined = [tree_of(f'{d}/{n}__body.glb')]
            todo = [(p['node'],) + tree_of(f'{d}/{n}__{p["node"]}.glb') for p in json.load(open(f'{d}/parts.json'))['parts']]
            res['part_gap_mm'] = {}
            def gap_to(PP, pt):
                best = 9.0
                for BP, bt in joined:
                    if pt.overlap(bt): return 0.0
                    best = min(best, min(min(t.find_nearest(Vector(v))[3] for v in np.unique(V.reshape(-1, 3), axis=0)) for t, V in ((bt, PP), (pt, BP))))
                return best
            while todo:
                gaps = [(gap_to(PP, pt), k) for k, (node, PP, pt) in enumerate(todo)]
                gap, k = min(gaps)
                node, PP, pt = todo.pop(k)
                res['part_gap_mm'][node] = round(1000 * gap, 2)
                if gap > 0.003: fails.append(f'part {node} floats {1000 * gap:.1f} mm off the body')
                else: joined.append((PP, pt))
        if meta['front_is'] in ('image', 'face', 'screen', 'label'):    # that surface faces +Z
            want = meta.get('front_surface')
            if not want:
                fails.append('front surface not recorded')
            else:
                P = read_glb(f'{d}/{n}.glb')[0]['P']; C = P.mean(1)
                idx = sorted({int(np.argmin(((C - np.array(v)) ** 2).sum(1))) for v in want['centroids'] if np.sqrt(((C - np.array(v)) ** 2).sum(1).min()) < 0.002})
                fn = np.cross(P[idx, 1] - P[idx, 0], P[idx, 2] - P[idx, 0]).sum(0) if idx else np.zeros(3)
                z = float(fn[2] / max(np.linalg.norm(fn), 1e-12))
                res['front_surface_z'] = round(z, 3)
                if len(idx) < 0.8 * len(want['centroids']) or z < 0.85: fails.append(f'{meta["front_is"]} does not face +Z (normal z {z:.2f})')
        same = {}                      # the loader gives an item's files one material per name: the maps must be identical
        for f in [f for f in res if f.endswith('.glb') and '_lod' not in f]:
            b = open(f'{d}/{f}', 'rb').read(); jl = struct.unpack_from('<I', b, 12)[0]; j = json.loads(b[20:20 + jl]); blob = b[28 + jl:]
            for m in j['materials']:
                t = m.get('pbrMetallicRoughness', {}).get('baseColorTexture')
                if t:
                    v = j['bufferViews'][j['images'][j['textures'][t['index']]['source']]['bufferView']]
                    same.setdefault(m['name'], set()).add(hashlib.sha256(blob[v['byteOffset']:v['byteOffset'] + v['byteLength']]).hexdigest())
        if any(len(v) > 1 for v in same.values()): fails.append('files of this item carry different maps under one material name')
        if not norender:
            objs = load(f'{d}/{n}.glb')
            lo, hi = rlib.world_bbox(objs)
            fl = rlib.setup(); fl.location.z = lo.z - 0.001
            rlib.views(lo, hi, f'{R}/clean/{n}')
            bpy.data.objects.remove(fl)
            res['backface_pct_mean_worst'] = backface_share(objs, n)
        elif os.path.exists(f'{d}/check.json'):
            old = json.load(open(f'{d}/check.json'))
            if 'backface_pct_mean_worst' in old['files']: res['backface_pct_mean_worst'] = old['files']['backface_pct_mean_worst']
        json.dump(dict(item=n, fails=fails, shared_uv_declared=shared, files=res), open(f'{d}/check.json', 'w'), indent=1)
        print('CHECK', n, 'FAIL' if fails else 'PASS', fails, 'backface', res.get('backface_pct_mean_worst'), flush=True)
