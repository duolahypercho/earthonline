"""Shared lighting and cameras. Inside Blender:

    import stage
    stage.new()                        empty file, metres, returns the scene
    stage.load("doors", "wheels")      append those parts/<name>.blend collections (all that exist when no name is given)
    stage.street()                     sky and sun, ground, for judging the look
    stage.studio()                     grey room with long soft boxes, for judging the surface
    stage.photo("A", out)              render from the solved camera of photo A (transparent); then run tools/compare.py
    stage.view("right"|"left"|"front"|"rear"|"top", out)     flat views at a fixed scale
    stage.look(out, eye, at, width_m)  any camera; width_m is the field width at the target
    stage.save_part("doors")           checks and writes parts/doors.blend (compressed)
Renders use Cycles on the GPU at low samples. Keep pictures at or under 1920 px, 48 samples while working.
"""
import contextlib
import fcntl
import math
import os
import sys
import time
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import photocam  # noqa: E402

SUN = {"A": (-62, 48), "B": (-40, 35), "C": (30, 60), "D": (-150, 45), "E": (150, 40)}  # azimuth from the nose toward the street side, height


def new():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    return s


def load(*names):
    got = []
    for p in sorted((ROOT / "parts").glob("*.blend")):
        if names and p.stem not in names:
            continue
        with bpy.data.libraries.load(str(p)) as (src, dst):
            dst.collections = [c for c in src.collections if c == p.stem]
        for c in dst.collections:
            bpy.context.scene.collection.children.link(c)
            got.append(p.stem)
    # one copy of each shared material
    for m in list(bpy.data.materials):
        stem, dot, num = m.name.rpartition(".")
        if dot and num.isdigit() and stem in bpy.data.materials:
            m.user_remap(bpy.data.materials[stem])
            bpy.data.materials.remove(m)
    print("LOADED", got, flush=True)
    return got


def _engine(samples):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 8
    s.cycles.transparent_max_bounces = 16
    s.view_settings.view_transform = "Khronos PBR Neutral"  # keeps paint colours true; AgX turns the reds pink
    s.render.image_settings.file_format = "PNG"
    if os.environ.get("BUS_CPU"):  # the GPU kernels fill the shared Metal cache on disk; the CPU ones do not
        s.cycles.device = "CPU"
        return
    try:
        p = bpy.context.preferences.addons["cycles"].preferences
        p.compute_device_type = "METAL"
        p.get_devices()
        for d in p.devices:
            d.use = d.type != "CPU"
        s.cycles.device = "GPU"
    except Exception as e:
        print("GPU unavailable:", e)


def _world(color, strength):
    w = bpy.data.worlds.new("w")
    w.use_nodes = True
    b = next(n for n in w.node_tree.nodes if n.type == "BACKGROUND")
    b.inputs[0].default_value = (*color, 1)
    b.inputs[1].default_value = strength
    bpy.context.scene.world = w
    return w, b


def _ground(col, rough=.85):
    bpy.ops.mesh.primitive_plane_add(size=120)
    g = bpy.context.object
    g.name = "stage ground"
    m = bpy.data.materials.new("stage ground")
    m.use_nodes = True
    b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    b.inputs["Base Color"].default_value = (*col, 1)
    b.inputs["Roughness"].default_value = rough
    g.data.materials.append(m)
    return g


def _clear():
    for o in list(bpy.data.objects):
        if o.name.startswith("stage "):
            bpy.data.objects.remove(o)


def street(azimuth=-55, height=42):
    _clear()
    w, b = _world((.5, .6, .8), .085)
    sky = w.node_tree.nodes.new("ShaderNodeTexSky")
    sky.sky_type = "NISHITA"
    sky.sun_disc = False
    sky.sun_elevation = math.radians(height)
    w.node_tree.links.new(sky.outputs[0], b.inputs[0])
    d = bpy.data.lights.new("stage sun", "SUN")
    d.energy, d.angle, d.color = 4.2, math.radians(.6), (1, .95, .88)
    o = bpy.data.objects.new("stage sun", d)
    bpy.context.scene.collection.objects.link(o)
    a, h = math.radians(azimuth), math.radians(height)
    o.rotation_euler = Vector((math.sin(a) * math.cos(h), -math.cos(a) * math.cos(h), math.sin(h))).to_track_quat("Z", "Y").to_euler()
    bpy.context.scene.view_settings.exposure = .25
    return _ground((.11, .11, .115))


def studio():
    _clear()
    _world((.6, .62, .65), .45)
    bpy.context.scene.view_settings.exposure = 0
    for n, loc, size, e in (("roof", (0, 0, 8), (3, 16), 1500), ("left", (9, 0, 4), (16, 1.4), 1100), ("right", (-9, 0, 4), (16, 1.4), 1100), ("nose", (0, -14, 4), (6, 1.4), 600), ("tail", (0, 14, 4), (6, 1.4), 600)):
        d = bpy.data.lights.new("stage " + n, "AREA")
        d.shape, d.size, d.size_y, d.energy = "RECTANGLE", *size, e
        o = bpy.data.objects.new("stage " + n, d)
        o.location = loc
        o.rotation_euler = (Vector((0, 0, 1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        if n in ("roof", "left", "right"):
            o.rotation_euler = (Vector((0, 0, 1)) - Vector(loc)).to_track_quat("-Z", "X").to_euler()
        bpy.context.scene.collection.objects.link(o)
    return _ground((.4, .4, .42), .7)


@contextlib.contextmanager
def _turn():
    """At most three bus renders at a time: the owner's game shares this GPU."""
    d = ROOT / "logs/render-slots"
    d.mkdir(parents=True, exist_ok=True)
    while True:
        for i in range(3):
            f = open(d / str(i), "w")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            try:
                yield
            finally:
                f.close()
            return
        time.sleep(1.5)


def _render(out, samples, scale=1.0):
    _engine(samples)
    s = bpy.context.scene
    s.render.resolution_percentage = int(100 * scale)
    s.render.filepath = str(out)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with _turn():
        bpy.ops.render.render(write_still=True)
    print("SHOT", out, flush=True)


def photo(name, out, samples=48, scale=1.0, sun=True):
    if sun:
        street(*SUN[name]).is_shadow_catcher = True
    c = photocam.blender_camera(name)
    bpy.context.scene.render.film_transparent = True
    _render(out, samples, scale)
    bpy.data.objects.remove(c)


def look(out, eye, at, width_m, samples=48, res=(1600, 1000), ortho=False):
    d = bpy.data.cameras.new("look")
    o = bpy.data.objects.new("look", d)
    bpy.context.scene.collection.objects.link(o)
    eye, at = Vector(eye), Vector(at)
    o.location = eye
    o.rotation_euler = (at - eye).to_track_quat("-Z", "Y").to_euler()
    d.sensor_width = 36
    d.clip_start, d.clip_end = .02, 400
    if ortho:
        d.type, d.ortho_scale = "ORTHO", width_m
    else:
        d.lens = 36 * (at - eye).length / width_m
    s = bpy.context.scene
    s.render.film_transparent = False
    s.render.resolution_x, s.render.resolution_y = res
    s.camera = o
    _render(out, samples)
    bpy.data.objects.remove(o)


def view(name, out, samples=48):
    eye, at, w, res = {
        "right": ((-60, 0, 1.6), (0, 0, 1.6), 13.6, (1920, 560)), "left": ((60, 0, 1.6), (0, 0, 1.6), 13.6, (1920, 560)),
        "front": ((0, -60, 1.65), (0, 0, 1.65), 3.9, (1100, 1000)), "rear": ((0, 60, 1.65), (0, 0, 1.65), 3.9, (1100, 1000)),
        "top": ((-.001, 0, 60), (0, 0, 0), 13.6, (1920, 560)),
    }[name]
    look(out, eye, at, w, samples, res, ortho=True)


def report(coll):
    """Triangles, bounds and basic mesh faults of one collection."""
    dg = bpy.context.evaluated_depsgraph_get()
    tri, faults, lo, hi = 0, [], [9e9] * 3, [-9e9] * 3
    for o in coll.all_objects:
        if o.type != "MESH":
            continue
        me = o.evaluated_get(dg).to_mesh()
        me.calc_loop_triangles()
        tri += len(me.loop_triangles)
        if any(t.area < 1e-10 for t in me.loop_triangles):
            faults.append(f"{o.name}: zero-area faces")
        used = {i for p in me.polygons for i in p.vertices}
        if len(used) != len(me.vertices):
            faults.append(f"{o.name}: {len(me.vertices) - len(used)} loose vertices")
        if not me.uv_layers:
            faults.append(f"{o.name}: no UV map")
        if not me.materials or any(m is None for m in me.materials):
            faults.append(f"{o.name}: a face has no material")
        if max(abs(v - 1) for v in o.scale) > 1e-4:
            faults.append(f"{o.name}: scale not applied")
        for v in me.vertices:
            p = o.matrix_world @ v.co
            for i in range(3):
                lo[i], hi[i] = min(lo[i], p[i]), max(hi[i], p[i])
        o.evaluated_get(dg).to_mesh_clear()
    print("PART", coll.name, "triangles", tri, "from", [round(v, 3) for v in lo], "to", [round(v, 3) for v in hi], flush=True)
    for f in faults[:40]:
        print("FAULT", f, flush=True)
    return tri, faults


def save_part(name):
    bpy.context.view_layer.update()
    c = bpy.data.collections[name]
    tri, faults = report(c)
    out = ROOT / "parts" / f"{name}.blend"
    bpy.data.libraries.write(str(out), {c}, fake_user=True, compress=True)
    print("SAVED", out, round(out.stat().st_size / 1e6, 1), "MB", len(faults), "faults", flush=True)
