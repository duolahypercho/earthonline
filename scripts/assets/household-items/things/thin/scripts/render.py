"""Matched pictures, original beside thin: Cycles on the CPU, same camera, light, seed. 1:1 pixels of a 1080p game view
(focal length 1000 px, so one pixel is 0.5 mm at 0.5 m).  sh blender.sh render.py <item> [thin.glb]"""
import os, sys, json, math
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, bpy
from mathutils import Vector
import glb

args = sys.argv[sys.argv.index('--') + 1:]
item = args[0]
RES, FOCAL = 700, 1000.0
PICS = os.path.join(glb.THIN, 'pictures'); os.makedirs(PICS, exist_ok=True)
TMP = os.path.join(glb.THIN, 'work', item, 'render'); os.makedirs(TMP, exist_ok=True)

def B(P): return np.stack([P[:, 0], -P[:, 2], P[:, 1]], 1)

def image(j, blob, ti, color):
    src = j['textures'][ti]['source']
    p = os.path.join(TMP, f'tex{src}.{"png" if j["images"][src]["mimeType"] == "image/png" else "jpg"}')
    open(p, 'wb').write(glb.view_bytes(j, blob, j['images'][src]['bufferView']))
    im = bpy.data.images.load(p)
    if not color: im.colorspace_settings.name = 'Non-Color'
    return im

def material(j, blob, m):
    mat = bpy.data.materials.new(m['name']); mat.use_nodes = True
    nt = mat.node_tree; bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')
    pbr = m.get('pbrMetallicRoughness', {})
    def tex(ti, color):
        n = nt.nodes.new('ShaderNodeTexImage'); n.image = image(j, blob, ti, color); return n
    if 'baseColorTexture' in pbr:
        nt.links.new(tex(pbr['baseColorTexture']['index'], True).outputs['Color'], bsdf.inputs['Base Color'])
    if 'metallicRoughnessTexture' in pbr:
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        nt.links.new(tex(pbr['metallicRoughnessTexture']['index'], False).outputs['Color'], sep.inputs[0])
        nt.links.new(sep.outputs[1], bsdf.inputs['Roughness'])
    if 'normalTexture' in m:
        nm = nt.nodes.new('ShaderNodeNormalMap')
        nt.links.new(tex(m['normalTexture']['index'], False).outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])
    return mat

def build(path):
    j, blob = glb.read(path)
    objs = []
    for mi, pi, m, P, N, U, F in glb.prims(j, blob):
        tr = np.array(j['nodes'][0].get('translation', [0, 0, 0]))
        V, inv = glb.weld(P + tr)
        G = inv[F]
        ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
        # separate vertices where two sheets share the same three points
        _, first = np.unique(np.sort(G[ok], 1), axis=0, return_index=True)
        if len(first) != ok.sum():
            V, G, ok = P + tr, F, np.ones(len(F), bool)
        G, F = G[ok], F[ok]
        me = bpy.data.meshes.new(f'm{mi}_{pi}')
        me.from_pydata(B(V).tolist(), [], G.tolist())
        assert len(me.polygons) == len(G)
        uvl = me.uv_layers.new(name='u')
        uv = U[F.ravel()].copy(); uv[:, 1] = 1 - uv[:, 1]
        uvl.data.foreach_set('uv', uv.astype(np.float32).ravel())
        me.materials.append(material(j, blob, m))
        me.polygons.foreach_set('use_smooth', np.ones(len(G), bool))
        me.normals_split_custom_set(B(N[F.ravel()]).tolist())
        o = bpy.data.objects.new(me.name, me); bpy.context.scene.collection.objects.link(o); objs.append(o)
    return objs

def scene(low):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'; sc.cycles.device = 'CPU'
    sc.cycles.samples = 48; sc.cycles.use_adaptive_sampling = False; sc.cycles.use_denoising = False
    sc.cycles.max_bounces = 2; sc.cycles.seed = 3
    sc.render.threads_mode = 'FIXED'; sc.render.threads = 6
    sc.view_settings.view_transform = 'AgX'
    w = bpy.data.worlds.new('sky'); sc.world = w; w.use_nodes = True
    bg = w.node_tree.nodes['Background']; bg.inputs[0].default_value = (0.75, 0.77, 0.8, 1); bg.inputs[1].default_value = 0.6
    sun = bpy.data.lights.new('sun', 'SUN'); sun.energy = 3.0; sun.angle = math.radians(0.5)
    o = bpy.data.objects.new('sun', sun); sc.collection.objects.link(o); o.rotation_euler = (math.radians(48), 0, math.radians(38))
    me = bpy.data.meshes.new('floor'); me.from_pydata([(-6, -6, low - 0.001), (6, -6, low - 0.001), (6, 6, low - 0.001), (-6, 6, low - 0.001)], [], [(0, 1, 2, 3)])
    fm = bpy.data.materials.new('floor'); fm.use_nodes = True
    b = next(n for n in fm.node_tree.nodes if n.type == 'BSDF_PRINCIPLED'); b.inputs['Base Color'].default_value = (0.18, 0.18, 0.18, 1); b.inputs['Roughness'].default_value = 0.9
    me.materials.append(fm); sc.collection.objects.link(bpy.data.objects.new('floor', me))

def shot(path, target, eye):
    sc = bpy.context.scene
    cam = bpy.data.cameras.new('c'); cam.angle = 2 * math.atan(RES / 2 / FOCAL); cam.clip_start = 0.02
    o = bpy.data.objects.new('c', cam); sc.collection.objects.link(o); o.location = eye
    o.rotation_euler = (Vector(target) - Vector(eye)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = o; sc.render.resolution_x = sc.render.resolution_y = RES
    sc.render.filepath = path; bpy.ops.render.render(write_still=True)

def pixels(p):
    im = bpy.data.images.load(p); a = np.array(im.pixels[:], np.float32).reshape(im.size[1], im.size[0], 4); bpy.data.images.remove(im)
    return a[..., :3]

def save(p, a):
    im = bpy.data.images.new('o', a.shape[1], a.shape[0], alpha=True)
    im.pixels = np.concatenate([a, np.ones(a.shape[:2] + (1,), np.float32)], 2).astype(np.float32).ravel()
    im.filepath_raw = p; im.file_format = 'PNG'; im.save(); bpy.data.images.remove(im)

# views: per primitive, one point on it (from the original), seen from the front and a little above
j, blob = glb.read(glb.source(item))
all_p = np.vstack([x[3] for x in glb.prims(j, blob)]); low = float(all_p[:, 1].min())
views = []
spots = json.load(open(os.path.join(glb.HERE, 'spots.json'))).get(item, {})
for name, (target, az, el) in spots.items():
    if isinstance(target, str):
        P, F = glb.prims(j, blob)[0][3], glb.prims(j, blob)[0][6]
        V, inv = glb.weld(P); G = inv[F]
        comp = sorted(glb.parts(G, len(V)), key=len)
        if target == 'fringe':                               # the strand nearest the front, low down
            c = np.array([V[G[f]].reshape(-1, 3).mean(0) for f in comp[:-1]])
            target = c[(c[:, 2] - 0.3 * c[:, 1]).argmax()]
        else:                                                # the front-most point of the large sheet
            q = V[G[comp[-1]]].reshape(-1, 3)
            target = q[q[:, 2].argmax()]
    views.append((name, np.array(target, float), az, el))
thin = args[1] if len(args) > 1 else glb.out_path(item)
results = {}
for name, t, az, el in views:
    # target in GLB axes, snapped to the nearest vertex of the original
    t = all_p[((all_p - t) ** 2).sum(1).argmin()]
    tb = Vector((t[0], -t[2], t[1]))
    a, e = math.radians(az), math.radians(el)
    d = Vector((math.sin(a) * math.cos(e), -math.cos(a) * math.cos(e), math.sin(e)))
    for dist in (0.5, 1.5):
        shots = []
        for which, path in (('original', glb.source(item)), ('thin', thin)):
            scene(low); build(path)
            p = os.path.join(TMP, f'{name}_{dist}_{which}.png'); shot(p, tb, tb + d * dist); shots.append(p)
        x, y = pixels(shots[0]), pixels(shots[1])
        diff = np.abs(x - y)
        key = f'{name}_{dist}m'
        results[key] = dict(mean_255=round(float(diff.mean()) * 255, 4), max_255=round(float(diff.max()) * 255, 1),
                            over_8_pct=round(float((diff.max(2) > 8 / 255).mean()) * 100, 4))
        gap = np.ones((RES, 6, 3), np.float32)
        out = os.path.join(PICS, f'{item}_{key}.png')
        save(out, np.concatenate([x, gap, y, gap, np.clip(diff * 8, 0, 1)], 1))
        print('PICTURE', out, results[key], flush=True)
json.dump(results, open(os.path.join(glb.THIN, 'work', item, 'pictures.json'), 'w'), indent=1)
