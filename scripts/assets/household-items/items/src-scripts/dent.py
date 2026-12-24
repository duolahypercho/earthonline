"""trash_can_metal_dented: the rusty galvanised can (Poly Haven metal_trash_can, GurJas Studios, CC0)
with one side pushed in, the lid sitting crooked on it and its own stains. Run through blender.sh:
    sh blender.sh dent.py
Depth, place and tilt of the damage and the stains are chosen; no measurement of a dented can was found.
Reads out/trash_can_metal_rusty, writes out/trash_can_metal_dented. GLB axes: +Y up, +Z front."""
import hashlib, json, math, os, struct, sys
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.dont_write_bytecode = True
import build, check

SRC, DST = 'trash_can_metal_rusty', 'trash_can_metal_dented'
ROOT = os.path.dirname(HERE)
IN, OUT = os.path.join(ROOT, 'out', SRC), os.path.join(ROOT, 'out', DST)

# the dent: angle from +Z toward +X, height, half widths along the girth and up, depth (m)
DENTS = [(math.radians(28), 0.60, 0.215, 0.27, 0.095), (math.radians(64), 0.17, 0.11, 0.09, 0.028)]
LID_TILT, LID_SLIDE = math.radians(5.0), 0.024


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def reach(P):
    """how far inside each dent a point of the wall is: 1 at its middle, 0 at its edge."""
    r = np.hypot(P[..., 0], P[..., 2])
    th = np.arctan2(P[..., 0], P[..., 2])
    out = []
    for phi, y0, half_s, half_y, depth in DENTS:
        s = np.angle(np.exp(1j * (th - phi))) * 0.25
        # a crease that runs a little slant, not a round bowl
        dy = P[..., 1] - y0 - 0.35 * s
        out.append(np.clip(1 - np.sqrt((s / half_s) ** 2 + (dy / half_y) ** 2), 0, 1) * smooth(0.12, 0.20, r))
    return out


def dent_points(P):
    r = np.hypot(P[..., 0], P[..., 2])
    push = sum(depth * k ** 0.85 for (_, _, _, _, depth), k in zip(DENTS, reach(P)))
    k = np.where(r > 1e-6, (r - push) / np.maximum(r, 1e-6), 1.0)
    Q = P.copy()
    Q[..., 0] *= k
    Q[..., 2] *= k
    return Q


def dent_normals(P, N, h=2e-4):
    J = np.stack([(dent_points(P + e) - dent_points(P - e)) / (2 * h) for e in np.eye(3) * h], -1)
    M = np.linalg.inv(J).swapaxes(-1, -2)
    n = np.einsum('...ij,...j->...i', M, N)
    return n / np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-9)


def lid_matrix(lid_P):
    """tilt about a line under the rim on the far side, so the edge over the dent stands up."""
    phi = DENTS[0][0]
    out = np.array((math.sin(phi), 0.0, math.cos(phi)))
    axis = np.array((-math.cos(phi), 0.0, math.sin(phi)))       # positive turn lifts the dent's side
    low = float(lid_P[..., 1].min())
    rim = float(np.hypot(lid_P[..., 0], lid_P[..., 2]).max())
    pivot = -out * rim * 0.93 + np.array((0, low + 0.012, 0))
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    R = np.eye(3) + math.sin(LID_TILT) * K + (1 - math.cos(LID_TILT)) * K @ K
    if (R @ (out * rim - pivot))[1] < (out * rim - pivot)[1]:
        R = R.T
    slide = np.array((-math.cos(phi), 0.0, math.sin(phi))) * LID_SLIDE
    return R, pivot, slide


def move_lid(P, m):
    R, pivot, slide = m
    return (P - pivot) @ R.T + pivot + slide


def split_long(g, limit=0.055):
    """halve long edges where the wall is about to bend, so that it can; no cracks."""
    for _ in range(2):
        P = g['P']
        key = lambda a, b: tuple(sorted((tuple(np.round(a, 5)), tuple(np.round(b, 5)))))
        mark = set()
        for i, t in enumerate(P):
            for e in ((0, 1), (1, 2), (2, 0)):
                a, b = t[e[0]], t[e[1]]
                near = sum(k for k in reach(np.stack([a, (a + b) / 2, b, a * 0.75 + b * 0.25, a * 0.25 + b * 0.75]))).max()
                if near > 0.02 and np.linalg.norm(b - a) > limit:
                    mark.add(key(a, b))
        if not mark:
            break
        new = {k: [] for k in g}
        for i, t in enumerate(P):
            V = [{k: g[k][i][j] for k in ('P', 'N', 'U')} for j in range(3)]
            m = [key(t[j], t[(j + 1) % 3]) in mark for j in range(3)]
            mid = lambda a, b: {k: (a[k] + b[k]) / 2 for k in a}
            tris = []
            if not any(m):
                tris = [V]
            elif all(m):
                a, b, c = V
                ab, bc, ca = mid(a, b), mid(b, c), mid(c, a)
                tris = [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
            else:
                # turn the triangle so that edge 0 is marked and, with two, edge 1 too
                for r in range(3):
                    mm = [m[(r + j) % 3] for j in range(3)]
                    if mm[0] and (sum(m) == 1 or mm[1]):
                        break
                a, b, c = [V[(r + j) % 3] for j in range(3)]
                ab = mid(a, b)
                if sum(m) == 1:
                    tris = [[a, ab, c], [ab, b, c]]
                else:
                    bc = mid(b, c)
                    tris = [[ab, b, bc], [a, ab, bc], [a, bc, c]]
            for tri in tris:
                for k in ('P', 'N', 'U'):
                    new[k].append([v[k] for v in tri])
                new['M'].append(g['M'][i])
        g = {k: np.array(v) for k, v in new.items()}
    return g


def images_of(j, blob):
    out = {}
    for im in j['images']:
        v = j['bufferViews'][im['bufferView']]
        out[im['name']] = bytes(blob[v['byteOffset']:v['byteOffset'] + v['byteLength']])
    return out


def nodes_of(path):
    b = open(path, 'rb').read()
    jl = struct.unpack_from('<I', b, 12)[0]
    j, blob = json.loads(b[20:20 + jl]), b[28 + jl:]

    def acc(i):
        a = j['accessors'][i]
        v = j['bufferViews'][a['bufferView']]
        t = {5126: np.float32, 5125: np.uint32}[a['componentType']]
        n = {'VEC3': 3, 'VEC2': 2, 'SCALAR': 1}[a['type']]
        return np.frombuffer(blob, t, a['count'] * n, v.get('byteOffset', 0)).reshape(a['count'], n)
    nodes, mats = [], {}
    for node in j['nodes']:
        tr = np.array(node.get('translation', [0, 0, 0]), float)
        gs = []
        for p in j['meshes'][node['mesh']]['primitives']:
            at, idx = p['attributes'], acc(p['indices']).reshape(-1, 3)
            d = j['materials'][p['material']]
            gs.append(dict(P=(acc(at['POSITION']) + tr)[idx], N=acc(at['NORMAL'])[idx].astype(float), U=acc(at['TEXCOORD_0'])[idx].astype(float),
                           M=np.array([d['name']] * len(idx))))
            tex = lambda t: j['images'][j['textures'][t['index']]['source']]['name']
            q = d['pbrMetallicRoughness']
            mats[d['name']] = dict(name=d['name'], metal=q['metallicFactor'], rough=q['roughnessFactor'], doubleSided=d.get('doubleSided', False),
                                   albedo=tex(q['baseColorTexture']), orm=tex(q['metallicRoughnessTexture']), normal=tex(d['normalTexture']))
        nodes.append((node['name'], tr, build.concat(gs)))
    return nodes, mats, images_of(j, blob), j['asset']['extras']


def pixels(data):
    path = os.path.join(bpy.app.tempdir, 'dent_tex')
    open(path, 'wb').write(data)
    im = bpy.data.images.load(path, check_existing=False)
    im.colorspace_settings.name = 'Non-Color'
    w, h = im.size
    a = np.empty(w * h * 4, np.float32)
    im.pixels.foreach_get(a)
    bpy.data.images.remove(im)
    return a.reshape(h, w, 4)[::-1, :, :3].copy()          # row 0 is the top, as glTF's v


def position_map(P, U, res):
    """the 3D place of every used texel, from the undented can."""
    pos, used = np.zeros((res, res, 3), np.float32), np.zeros((res, res), bool)
    for tp, tu in zip(P, U):
        q = (tu - np.floor(tu.mean(0))) * res
        x0, y0 = np.floor(q.min(0) - 1).astype(int)
        x1, y1 = np.ceil(q.max(0) + 1).astype(int)
        if x1 <= x0 or y1 <= y0 or x1 - x0 > res or y1 - y0 > res:
            continue
        xs, ys = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        d = (q[1, 1] - q[2, 1]) * (q[0, 0] - q[2, 0]) + (q[2, 0] - q[1, 0]) * (q[0, 1] - q[2, 1])
        if abs(d) < 1e-9:
            continue
        a = ((q[1, 1] - q[2, 1]) * (xs + 0.5 - q[2, 0]) + (q[2, 0] - q[1, 0]) * (ys + 0.5 - q[2, 1])) / d
        b = ((q[2, 1] - q[0, 1]) * (xs + 0.5 - q[2, 0]) + (q[0, 0] - q[2, 0]) * (ys + 0.5 - q[2, 1])) / d
        c = 1 - a - b
        inside = (a > -0.02) & (b > -0.02) & (c > -0.02)
        gx, gy = xs[inside] % res, ys[inside] % res
        pos[gy, gx] = a[inside, None] * tp[0] + b[inside, None] * tp[1] + c[inside, None] * tp[2]
        used[gy, gx] = True
    return pos, used


def noise(P, scale, seed):
    """value noise at 3D points."""
    q = P / scale
    i = np.floor(q).astype(np.int64)
    f = q - i
    f = f * f * (3 - 2 * f)
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = ((i[..., 0] + dx) * 73856093) ^ ((i[..., 1] + dy) * 19349663) ^ ((i[..., 2] + dz) * 83492791) ^ (seed * 2654435761)
                h = ((h * 1274126177) >> 8) & 0xffff
                w = (f[..., 0] if dx else 1 - f[..., 0]) * (f[..., 1] if dy else 1 - f[..., 1]) * (f[..., 2] if dz else 1 - f[..., 2])
                out = out + w * h / 65535.0
    return out


def stain(albedo, orm, P, used):
    alb = build.lin(albedo)
    out = orm.copy()
    y = P[..., 1]
    th = np.arctan2(P[..., 0], P[..., 2])

    def mix(mask, rgb=None, rough=None):
        m = (np.clip(mask, 0, 1) * used)[..., None]
        if rgb is not None:
            alb[...] = alb + (build.lin(np.array(rgb) / 255.0) - alb) * m
        if rough is not None:
            out[..., 1] = out[..., 1] + (rough - out[..., 1]) * m[..., 0]
    # soil splashed up from the ground, higher on one side
    top = 0.17 + 0.09 * np.cos(th - 2.1) + (noise(P, 0.05, 3) - 0.5) * 0.14
    mix(smooth(top + 0.05, top - 0.07, y) * 0.7, (118, 100, 76), 0.95)
    mix(smooth(top + 0.14, top, y) * smooth(0.66, 0.78, noise(P, 0.014, 5)) * 0.8, (104, 88, 66), 0.95)
    # something dark that ran down from under the lid
    for at, width, to in ((-0.55, 0.075, 0.30), (-0.20, 0.028, 0.52), (1.45, 0.045, 0.44)):
        s = np.angle(np.exp(1j * (th - at - (noise(P, 0.09, 11) - 0.5) * 0.16))) * 0.25
        run = np.exp(-(s / width) ** 2) * smooth(to - 0.10, to + 0.22, y) * smooth(0.90, 0.84, y) * (np.hypot(P[..., 0], P[..., 2]) > 0.19)
        mix(run * (0.45 + 0.4 * noise(P * np.array((1, 0.18, 1)), 0.012, 13)), (38, 32, 26), 0.55)
    # the dent's creased middle: the zinc is gone and fresh orange rust has started
    k = reach(P)[0]
    mix(smooth(0.42, 0.80, k + (noise(P, 0.03, 17) - 0.5) * 0.55) * 0.85, (132, 76, 40), 0.88)
    mix(smooth(0.62, 0.72, noise(P, 0.008, 19)) * smooth(0.1, 0.4, k) * 0.7, (158, 154, 146), 0.45)     # scrapes
    return build.srgb(np.clip(alb, 0.031, 0.84)), out


def main():
    os.makedirs(OUT, exist_ok=True)
    names = [f'{SRC}.glb', f'{SRC}__body.glb', f'{SRC}__lid.glb', f'{SRC}_lod1.glb', f'{SRC}_lod2.glb']
    nodes, mats, images, _ = nodes_of(os.path.join(IN, names[0]))
    parts = {n: g for n, _, g in nodes}
    body, lid = parts['body'], parts['lid']
    lm = lid_matrix(lid['P'])
    mat = next(iter(mats.values()))
    albedo, orm = pixels(images[mat['albedo']]), pixels(images[mat['orm']])
    all_g = build.concat([body, lid])
    pos, used = position_map(all_g['P'], all_g['U'], albedo.shape[0])
    albedo, orm = stain(albedo, orm, pos, used)

    def small(a, side):
        k = a.shape[0] // side
        return a.reshape(side, k, side, k, 3).mean((1, 3))

    def of_lid(g):
        """which triangles of a merged level are the lid's: the shells that lie wholly up at the lid."""
        ids, parent = {}, []

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        tri = []
        for t in g['P']:
            v = []
            for p in t:
                k = tuple(np.round(p, 4))
                if k not in ids:
                    ids[k] = len(parent)
                    parent.append(len(parent))
                v.append(ids[k])
            for a, b in ((v[0], v[1]), (v[1], v[2])):
                parent[find(a)] = find(b)
            tri.append(v[0])
        shell = np.array([find(i) for i in tri])
        low = float(lid['P'][..., 1].min()) - 0.02
        mask = np.zeros(len(shell), bool)
        for c in np.unique(shell):
            if g['P'][shell == c][..., 1].min() >= low:
                mask |= shell == c
        print('LID SHELL', int(mask.sum()), 'of', len(mask), 'lid has', len(lid['P']))
        return mask

    def bend(g):
        g = split_long(g) if len(g['P']) > 3000 else g
        return dict(P=dent_points(g['P']), N=dent_normals(g['P'], g['N']), U=g['U'], M=g['M'])

    def lift(g):
        return dict(P=move_lid(g['P'], lm), N=g['N'] @ lm[0].T, U=g['U'], M=g['M'])

    files, counts = {}, {}
    for fn in names:
        nodes, mats, images, extras = nodes_of(os.path.join(IN, fn))
        out_nodes = []
        for name, tr, g in nodes:
            if name == 'lid':
                g, tr = lift(g), move_lid(tr, lm)
            elif len(nodes) == 1 and fn.endswith(('lod1.glb', 'lod2.glb')):
                mask = of_lid(g)
                pick = lambda m: {k: v[m] for k, v in g.items()}
                if mask.any():
                    a, b = dict(P=dent_points(pick(~mask)['P']), N=dent_normals(pick(~mask)['P'], pick(~mask)['N']), U=g['U'][~mask], M=g['M'][~mask]), lift(pick(mask))
                    g = build.concat([a, b])
                else:
                    g = bend(g)
            else:
                g = bend(g)
            out_nodes.append((name, tr, g))
        new_mats = {}
        for k, d in mats.items():
            nk = k.replace(SRC, DST)
            new_mats[nk] = dict(d, name=nk)
        for _, _, g in out_nodes:
            g['M'] = np.array([m.replace(SRC, DST) for m in g['M']])
        side = pixels(images[next(iter(mats.values()))['albedo']]).shape[0]
        new_images = dict(images)
        for d in mats.values():
            new_images[d['albedo']] = build.jpg_bytes(small(albedo, side), 93)
            new_images[d['orm']] = build.jpg_bytes(small(orm, side), 93)
        out_fn = fn.replace(SRC, DST)
        data = build.write_glb(os.path.join(OUT, out_fn), out_nodes, new_mats, new_images, dict(extras, item=DST) if 'item' in extras else extras)
        counts[fn] = sum(len(g['P']) for _, _, g in nodes)
        files[out_fn] = dict(sha256=hashlib.sha256(data).hexdigest(), bytes=len(data), triangles=int(sum(len(g['P']) for _, _, g in out_nodes)))

    meas = {fn: check.measure(os.path.join(OUT, fn)) for fn in files}
    whole, _, _ = check.read_glb(os.path.join(OUT, f'{DST}.glb'))
    lo, hi = build.bounds(whole['P'])
    box = [dict(min=build.r4(lo), max=build.r4(hi))]
    read = lambda f: json.load(open(os.path.join(IN, f)))
    write = lambda f, d: json.dump(d, open(os.path.join(OUT, f), 'w'), indent=1)
    write('check.json', dict(item=DST, files=meas))
    write('collision.json', dict(read('collision.json'), item=DST, boxes=box))
    parts = json.loads(json.dumps(read('parts.json')).replace(SRC, DST))
    for p in parts['parts']:
        for k in ('handle_point', 'pivot'):
            p[k] = build.r4(move_lid(np.array(p[k]), lm))
        p['axis'] = build.r4(lm[0] @ np.array(p['axis']))
    write('parts.json', parts)
    change = ['from trash_can_metal_rusty: one side pushed in 95 mm (a second small dent 28 mm), long edges halved round the dents',
              'lid tilted 5 degrees onto the dented side and 24 mm off centre',
              'own stains painted into albedo and roughness by 3D position: soil splash, dark runs from under the lid, fresh rust and scrapes in the crease (all chosen)']
    meta = json.loads(json.dumps(read(f'{SRC}.meta.json')).replace(SRC, DST))
    meta.update(size_m=build.r4(hi - lo), bounds_min=build.r4(lo), bounds_max=build.r4(hi), triangles=files[f'{DST}.glb']['triangles'], colliders=box, files=files, wear_added=True)
    write(f'{DST}.meta.json', meta)
    prov = json.loads(json.dumps(read(f'{SRC}.provenance.json')).replace(SRC, DST))
    prov['version'] = f'items-{DST}-v1'
    prov['changes'] = prov['changes'] + change
    for fn, f in files.items():
        a = prov['assets'][fn[:-4]]
        a.update(f)
        if 'dimensionsM' in a:
            a['dimensionsM'] = build.r4(hi - lo)
    prov['generator'] = dict(script='items/src-scripts/dent.py', scriptSha256=hashlib.sha256(open(__file__, 'rb').read()).hexdigest(), blender=bpy.app.version_string)
    write(f'{DST}.provenance.json', prov)
    for fn, f in files.items():
        print('BUILT', fn, f['triangles'], 'was', counts[fn.replace(DST, SRC)], 'bad_n', meas[fn]['bad_normals'], 'against', meas[fn]['normals_against_face_pct'])
    print('SIZE', build.r4(hi - lo), 'painted texels', int(used.sum()))


main()
