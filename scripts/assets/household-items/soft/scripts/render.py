"""generated/scripts/look.py (same floor, wall, lights, cameras) plus a 0.5 m view of a seat cushion.
render.py GLB OUTDIR WIDTH_M [shot,shot] : Cycles on the processor only."""
import bpy, sys, math, os
from mathutils import Vector
a = sys.argv[sys.argv.index("--")+1:]
glb, out, width = a[:3]; width = float(width); only = a[3].split(",") if len(a) > 3 else None
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=glb)
S = bpy.context.scene; obs = [o for o in S.objects if o.type == "MESH"]
def box():
    p = [o.matrix_world @ Vector(c) for o in obs for c in o.bound_box]
    return Vector([min(q[i] for q in p) for i in range(3)]), Vector([max(q[i] for q in p) for i in range(3)])
lo, hi = box(); d = hi - lo; root = bpy.data.objects.new("root", None); S.collection.objects.link(root)
for o in obs:
    if not o.parent: o.parent = root
if d.y > d.x: root.rotation_euler.z = math.radians(-90)  # these models face +X in glTF; the camera stands at -Y
bpy.context.view_layer.update(); lo, hi = box(); root.scale = [width / (hi.x - lo.x)] * 3
bpy.context.view_layer.update(); lo, hi = box(); root.location = (-(lo.x + hi.x) / 2, -(lo.y + hi.y) / 2, -lo.z)
bpy.context.view_layer.update(); lo, hi = box(); d = hi - lo
print("SIZE_M", [round(v, 3) for v in d], "TRIS", sum(len(o.data.polygons) for o in obs), "IMAGES", [(i.name, tuple(i.size)) for i in bpy.data.images])
S.render.engine = "CYCLES"; S.cycles.device = "CPU"; S.cycles.samples = 64; S.cycles.use_denoising = True
S.render.threads_mode = "FIXED"; S.render.threads = 8; S.render.resolution_x, S.render.resolution_y = 1280, 800
S.view_settings.view_transform = "AgX"
def mat(name, col, rough=.7):
    m = bpy.data.materials.new(name); m.use_nodes = True; b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*col, 1); b.inputs["Roughness"].default_value = rough; return m
bpy.ops.mesh.primitive_plane_add(size=30); bpy.context.object.data.materials.append(mat("floor", (.32, .30, .27)))
bpy.ops.mesh.primitive_plane_add(size=30, location=(0, 3.2, 0), rotation=(math.radians(90), 0, 0)); bpy.context.object.data.materials.append(mat("wall", (.6, .58, .54)))
w = bpy.data.worlds.new("w"); S.world = w; w.use_nodes = True; bg = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND"); bg.inputs[0].default_value = (.75, .85, 1, 1); bg.inputs[1].default_value = .35
def area(loc, size, watts, at):
    l = bpy.data.lights.new("a", "AREA"); l.size = size; l.energy = watts; o = bpy.data.objects.new("a", l); S.collection.objects.link(o); o.location = loc
    o.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
area((-3.2, -2.2, 2.2), 1.6, 160, (0, 0, .4))
c = bpy.data.cameras.new("c"); cam = bpy.data.objects.new("c", c); S.collection.objects.link(cam); S.camera = cam; c.clip_start = .02
def shot(name, loc, at, mm=32):
    if only and name not in only: return
    cam.location = loc; c.lens = mm; cam.rotation_euler = (Vector(at) - Vector(loc)).to_track_quat("-Z", "Y").to_euler(); S.render.filepath = f"{out}/{name}.png"; bpy.ops.render.render(write_still=True); print("DONE", name, flush=True)
z = d.z
shot("eye", (1.5, -2.4, 1.6), (0, 0, z * .45)); shot("close", (.35, -d.y / 2 - .42, z * .95), (.12, -d.y * .1, z * .55), 35)
shot("arm", (d.x / 2 + .55, -d.y / 2 - .5, z * .9), (d.x / 2 - .2, 0, z * .45), 35)
t = Vector((.56, -.2, z * .53)); shot("seat05", t + Vector((-.25, -.62, .74)).normalized() * .5, t, 35)
if only and not any(n.startswith("clay") for n in only): sys.exit(0)
clay = mat("clay", (.55, .55, .55), .8)
for o in obs: o.data.materials.clear(); o.data.materials.append(clay)
shot("clay_eye", (1.5, -2.4, 1.6), (0, 0, z * .45)); shot("clay_close", (.35, -d.y / 2 - .42, z * .95), (.12, -d.y * .1, z * .55), 35)
