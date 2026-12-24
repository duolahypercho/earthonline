"""Re-read every exported GLB, measure it, and import it in Blender (items/src-scripts/check.py's measure)."""
import bpy, os, sys, json, glob, hashlib, math
import numpy as np
from mathutils import Vector
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import *
sys.path.append(ITEMS_SRC)
import importlib.util
spec = importlib.util.spec_from_file_location('items_check', os.path.join(ITEMS_SRC, 'check.py')); ic = importlib.util.module_from_spec(spec); spec.loader.exec_module(ic)
for d in [OUT + '/' + n for n in ('bed_double_slept_in', 'armchair_wood_leather_worn')]:
    name = os.path.basename(d); res = {}
    for f in sorted(glob.glob(d + '/*.glb')):
        r = ic.measure(f); objs = ic.load(f)
        r['blender_import_tris'] = sum(len(p.vertices) - 2 for o in objs for p in o.data.polygons)
        r['sha256'] = hashlib.sha256(open(f, 'rb').read()).hexdigest(); r['bytes'] = os.path.getsize(f)
        res[os.path.basename(f)] = r
    meta = json.load(open(f'{d}/{name}.meta.json'))
    fails = []
    for fn, r in res.items():
        lod = '_lod' in fn
        if r['nonmanifold_edges']: fails.append(f'{fn}: non-manifold edges')
        if r['bad_normals']: fails.append(f'{fn}: non-unit normals')
        if r['normals_against_face_pct'] > 0.5: fails.append(f'{fn}: normals against their face')
        if r['inside_out_closed_shells']: fails.append(f'{fn}: inside-out shells')
        if r['zero_area']: fails.append(f'{fn}: zero-area triangles')
        if r['blender_import_tris'] != r['triangles']: fails.append(f'{fn}: import triangle count differs')
        for m, u in r['uv'].items():
            if u['overlap_pct'] > (1.0 if lod else 0.1): fails.append(f'{fn}: UV overlap {u["overlap_pct"]}%')
    if not json.load(open(f'{d}/collision.json'))['boxes']: fails.append('no collision box')
    # depth: nothing may go more than 3 cm behind the back plane of the couch (glTF -Z is behind)
    couch = json.load(open(OUT + '/couch_three_seat_worn/couch_three_seat_worn.meta.json'))
    limit = -couch['bounds_min'][2] + 0.03
    behind = None
    P = ic.read_glb(f'{d}/{name}.glb')[0]['P'].reshape(-1, 3)
    if name.startswith('throw'):
        behind = float(-P[:, 2].min())                       # shares the couch origin
    elif meta.get('placed_on_couch'):
        q = meta['placed_on_couch']; yaw = math.radians(q['turn_deg'])
        behind = -9.0
        for lean in (-q['pitch_deg'], q['pitch_deg']):       # either sign of the lean: take the worse
            a = math.radians(lean)
            back = -P[:, 2]; up = P[:, 1]; side = P[:, 0]
            back = back * math.cos(a) + up * math.sin(a)
            behind = max(behind, float((q['v'] + side * math.sin(yaw) + back * math.cos(yaw)).max()))
    if name.startswith('bed'):                              # no blanket vertex may lie under the quilt
        bpy.ops.wm.open_mainfile(filepath=BL + '/bed.blend')
        from mathutils.bvhtree import BVHTree
        me = bpy.data.objects['bed'].data
        K = np.empty(len(me.polygons), np.int32); me.attributes['kind'].data.foreach_get('value', K)
        KINDS = ['sheet', 'wood', 'quilt', 'quilt_under', 'quilt_edge', 'pillow', 'blanket', 'blanket_edge']
        co = [v.co.copy() for v in me.vertices]
        quilt = [list(p.vertices) for p in me.polygons if KINDS[K[p.index]] == 'quilt']
        tree = BVHTree.FromPolygons(co, quilt)
        blanket = [p for p in me.polygons if KINDS[K[p.index]].startswith('blanket')]
        pts = [co[i] for i in {i for p in blanket for i in p.vertices}] + [p.center.copy() for p in blanket]
        under = sum(1 for p in pts if tree.ray_cast(p, Vector((0, 0, 1)))[0] is not None)
        both = sum(1 for p in pts if tree.ray_cast(p, Vector((0, 0, -1)))[0] is not None)
        print('BLANKET', name, 'points under the quilt', under, 'of', len(pts), '; over it', both)
        if under: fails.append(f'{under} blanket points under the quilt')
        if not both: fails.append('blanket does not lie over the quilt')
    lim = {'bed_double_slept_in': (None, None, 2.0), 'coat_on_hook': (0.55, None, 0.20)}.get(name)
    if lim:                                  # room limits: width (x) and depth (glTF z)
        ext = P.max(0) - P.min(0)
        print('LIMIT', name, 'width %.3f depth %.3f' % (ext[0], ext[2]), lim)
        if (lim[0] and ext[0] > lim[0]) or ext[2] > lim[2]: fails.append('over the room limit')
        if name.startswith('coat') and P[:, 2].min() < -0.001: fails.append('goes into the wall')
    if behind is not None:
        print('DEPTH', name, 'furthest back %.3f m, limit %.3f m' % (behind, limit))
        if behind > limit: fails.append(f'goes {behind - limit:.3f} m past the depth limit')
    json.dump(dict(item=name, fails=fails, files=res, behind_m=behind), open(d + '/check.json', 'w'), indent=1)
    print('RESULT', name, 'FAIL' if fails else 'PASS', fails)
    for fn, r in res.items():
        print('CHECK', fn, 'tris', r['triangles'], r['blender_import_tris'], 'nonman', r['nonmanifold_edges'], 'badN', r['bad_normals'], 'Nagainst%', r['normals_against_face_pct'], 'zero', r['zero_area'], 'min_y', r['min_y'],
              'overlap', [u['overlap_pct'] for u in r['uv'].values()], 'size', r['size_m'], r['textures'], 'mats', r['materials'], r['bytes'], r['sha256'][:16])
