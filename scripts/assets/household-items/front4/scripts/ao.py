"""Ambient occlusion of the whole item (level 0 mesh, plus the ground) baked in Cycles on the processor,
into the same atlas the painter fills. Cut-off distance DIST metres. Returns a res x res array, top row first."""
import bpy, math
import numpy as np

DIST, SAMPLES = 0.05, 96


def bake(groups, rects, res):
    """groups: [dict(P, N, U)] in glTF space (U from the top). rects: [(x, y, w, h)] of the charts in texels."""
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = SAMPLES
    sc.render.threads_mode = 'FIXED'
    sc.render.threads = 6
    img = bpy.data.images.new('ao', res, res, alpha=True, float_buffer=True)
    img.pixels.foreach_set(np.zeros(res * res * 4, np.float32))
    mat = bpy.data.materials.new('ao')
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    node = nt.nodes.new('ShaderNodeAmbientOcclusion')
    node.inputs['Distance'].default_value = DIST
    em = nt.nodes.new('ShaderNodeEmission')
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    nt.links.new(node.outputs['AO'], em.inputs['Color'])
    nt.links.new(em.outputs[0], out.inputs['Surface'])
    tex = nt.nodes.new('ShaderNodeTexImage')
    tex.image = img
    nt.nodes.active = tex

    def add(P, U=None, m=mat):
        me = bpy.data.meshes.new('m')
        n = len(P)
        me.from_pydata(P.reshape(-1, 3).tolist(), [], np.arange(n * 3).reshape(n, 3).tolist())
        if U is not None:
            uv = me.uv_layers.new(name='UVMap')
            f = U.reshape(-1, 2).copy()
            f[:, 1] = 1 - f[:, 1]
            uv.data.foreach_set('uv', f.astype(np.float32).ravel())
        me.materials.append(m)
        o = bpy.data.objects.new('o', me)
        sc.collection.objects.link(o)
        return o

    obj = add(np.concatenate([g['P'] for g in groups]), np.concatenate([g['U'] for g in groups]))
    # the ground the door stands on (glTF y = up)
    q = np.array([(-3, -0.006, -3), (3, -0.006, -3), (3, -0.006, 3), (-3, -0.006, 3)], float)
    plain = bpy.data.materials.new('g')
    add(np.array([q[[0, 2, 1]], q[[0, 3, 2]]]), m=plain)
    for o in sc.collection.objects:
        o.select_set(o is obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.bake(type='EMIT', margin=0, use_clear=True)
    a = np.empty(res * res * 4, np.float32)
    img.pixels.foreach_get(a)
    a = np.flipud(a.reshape(res, res, 4))
    val, have = a[..., 0].copy(), a[..., 3] > 0.5
    full = np.ones((res, res), np.float32)
    for x, y, w, h in rects:
        v, m = val[y:y + h, x:x + w].copy(), have[y:y + h, x:x + w].copy()
        if not m.any():
            continue
        for _ in range(12):                        # grow the baked texels into the chart's padding
            if m.all():
                break
            s = np.zeros_like(v); c = np.zeros_like(v)
            vp, mp = np.pad(v * m, 1), np.pad(m.astype(np.float32), 1)
            for dy, dx in ((0, 1), (2, 1), (1, 0), (1, 2), (0, 0), (0, 2), (2, 0), (2, 2)):
                s += vp[dy:dy + v.shape[0], dx:dx + v.shape[1]]
                c += mp[dy:dy + v.shape[0], dx:dx + v.shape[1]]
            new = ~m & (c > 0)
            v[new] = s[new] / c[new]
            m |= new
        v[~m] = 1.0
        p = np.pad(v, 1, mode='edge')             # one light 3 x 3 pass against sampling grain
        b = sum(p[i:i + v.shape[0], j:j + v.shape[1]] * wi * wj for i, wi in enumerate((1, 2, 1)) for j, wj in enumerate((1, 2, 1))) / 16
        full[y:y + h, x:x + w] = b
    return np.clip(full, 0, 1)
