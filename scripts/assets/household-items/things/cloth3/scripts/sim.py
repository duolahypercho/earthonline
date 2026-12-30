"""Blender's own cloth solver on the processor: flat rest shape, a start pose, optional pins that travel to new places."""
import bpy, time
import numpy as np

def collider(name, tris, thick=0.004):
    """tris (n,3,3): a still body the cloth cannot pass."""
    P = np.asarray(tris, float).reshape(-1, 3)
    me = bpy.data.meshes.new(name); me.from_pydata(P.tolist(), [], [(3 * i, 3 * i + 1, 3 * i + 2) for i in range(len(P) // 3)]); me.update()
    o = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(o)
    o.modifiers.new('c', 'COLLISION')
    o.collision.thickness_outer = thick; o.collision.thickness_inner = 0.02; o.collision.cloth_friction = 40
    return o

def settle(X, T, rest, *, pins=(), pin_end=None, move=1, frames=80, mass=0.3, tension=25, bend=1.0, air=1.0,
           self_dist=0.006, dist=0.006, quality=8, stiff=None, stiff_bend=8.0, label='cloth'):
    t0 = time.time()
    me = bpy.data.meshes.new(label); me.from_pydata([list(map(float, v)) for v in X], [], [list(map(int, t)) for t in T]); me.update()
    o = bpy.data.objects.new(label, me); bpy.context.scene.collection.objects.link(o)
    S = bpy.context.scene; S.gravity = (0, 0, -9.81); S.frame_start = 1; S.frame_end = frames
    o.shape_key_add(name='start')
    flat = o.shape_key_add(name='flat', from_mix=False)
    for v, p in zip(flat.data, rest): v.co = [float(x) for x in p]
    if pin_end is not None:                       # pinned points follow the key before the cloth modifier
        k = o.shape_key_add(name='moved', from_mix=False)
        for i, p in zip(pins, pin_end): k.data[int(i)].co = [float(x) for x in p]
        k.value = 0.0; k.keyframe_insert('value', frame=1); k.value = 1.0; k.keyframe_insert('value', frame=move)
    g = o.vertex_groups.new(name='pin')
    if len(pins): g.add([int(i) for i in pins], 1.0, 'REPLACE')
    m = o.modifiers.new('cloth', 'CLOTH'); s = m.settings
    s.quality = quality; s.mass = mass; s.air_damping = air
    s.tension_stiffness = s.compression_stiffness = tension; s.shear_stiffness = tension * 0.4
    s.tension_damping = s.compression_damping = s.shear_damping = 12; s.bending_stiffness = bend; s.bending_damping = 3.0
    s.vertex_group_mass = 'pin'; s.pin_stiffness = 1.0; s.rest_shape_key = flat
    if stiff is not None:
        h = o.vertex_groups.new(name='stiff'); h.add([int(i) for i in stiff], 1.0, 'REPLACE')
        s.vertex_group_bending = 'stiff'; s.bending_stiffness_max = stiff_bend
    c = m.collision_settings
    c.use_self_collision = self_dist > 0; c.self_distance_min = max(self_dist, 0.001); c.self_friction = 5; c.collision_quality = 4
    c.distance_min = dist
    m.point_cache.frame_start = 1; m.point_cache.frame_end = frames
    def now():
        e = o.evaluated_get(bpy.context.evaluated_depsgraph_get()); q = e.to_mesh()
        x = np.empty(len(q.vertices) * 3, np.float32); q.vertices.foreach_get('co', x); e.to_mesh_clear()
        return x.reshape(-1, 3).astype(float)
    prev = None
    for f in range(1, frames + 1):
        S.frame_set(f)
        if f == frames - 1: prev = now()
    x = now()
    print(label, 'verts', len(x), 'frames', frames, 'last move mm', round(1000 * float(np.linalg.norm(x - prev, axis=1).mean()), 3),
          'lo', np.round(x.min(0), 3), 'hi', np.round(x.max(0), 3), 'seconds', round(time.time() - t0), flush=True)
    bpy.data.objects.remove(o)
    return x
