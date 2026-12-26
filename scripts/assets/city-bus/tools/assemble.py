"""Put all finished parts together, list faults, and make the review pictures.

Blender -b --factory-startup --python tools/assemble.py -- [--shots right,left,front,rear,top,A..E,fr,fl,rr,rl,cabin,driver,low,roof] [--scheme NAME]
        [--parts a,b] [--save] [--dir renders/bus] [--samples 64] [--open]
"""
import argparse
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import stage  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shots", default="fr,A,C,E")
ap.add_argument("--scheme", default="silver-red")
ap.add_argument("--parts", default="")
ap.add_argument("--dir", default="renders/bus")
ap.add_argument("--samples", type=int, default=64)
ap.add_argument("--save", action="store_true")
ap.add_argument("--open", action="store_true", help="doors open")
a = ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])

s = stage.new()
got = stage.load(*[p for p in a.parts.split(",") if p])
total = 0
for n in got:
    total += stage.report(bpy.data.collections[n])[0]
meshes = {o.data for o in bpy.data.objects if o.type == "MESH"}
print("BUS", len(got), "parts", total, "triangles", len([o for o in bpy.data.objects if o.type == "MESH"]), "objects", len(meshes), "meshes", len(bpy.data.materials), "materials", flush=True)
mats.get("VehiclePaint")
mats.refresh("VehicleGlass", "VehicleGlassTint", "VehicleWindshield")
print("GLASS", {m.name: sum(1 for o in bpy.data.objects if o.type == "MESH" and m.name in o.data.materials) for m in bpy.data.materials if "Glass" in m.name or "Windshield" in m.name}, flush=True)
mats.set_scheme(a.scheme)
if a.open:
    import math
    for o in bpy.data.objects:
        if o.name.startswith("Door_") and "open_deg" in o:
            o.rotation_euler["XYZ".index(o.get("axis", "Z"))] += math.radians(o["open_deg"])
if a.save:
    (ROOT / "final").mkdir(exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(ROOT / "final/city-bus.blend"), compress=True)

LOOK = {  # eye, target, field width in metres, sun azimuth and height
    "fr": ((-7.6, -13.2, 1.7), (-.2, -.9, 1.45), 10.6, (-55, 42)), "fl": ((7.6, -13.2, 1.7), (.2, -.9, 1.45), 10.6, (55, 42)),
    "rr": ((-7.6, 13.2, 1.7), (-.2, .9, 1.45), 10.6, (-125, 42)), "rl": ((7.6, 13.2, 1.7), (.2, .9, 1.45), 10.6, (125, 42)),
    "low": ((-3.4, -10.2, .55), (-.4, -4.5, 1.35), 5.2, (-40, 35)), "roof": ((-9, -12, 8.5), (0, 0, 2.6), 13, (-55, 50)),
    "nose": ((-1.7, -9.6, 1.5), (0, -6, 1.35), 3.1, (-35, 45)), "tailc": ((-2.2, 9.6, 1.5), (0, 6, 1.5), 3.1, (-150, 45)),
    "cabin": ((0, -3.9, 1.75), (0, 2.5, 1.45), 8.2, (-55, 42)), "aisle": ((.05, 4.6, 2.2), (0, -3, 1.3), 9.4, (-55, 42)),
    "driver": ((.62, -4.98, 1.72), (.45, -6.6, 1.45), 2.7, (30, 45)), "rwheel": ((-2.9, 3.3, .75), (-1.2, 2.72, .55), 1.7, (-75, 40)), "fwheel": ((-3.2, -5.2, .75), (-1.2, -4.0, .55), 1.7, (-60, 40)),
    "door": ((-3.6, -5.9, 1.6), (-1.2, -5.2, 1.4), 2.7, (-70, 40)),
}
def inside():
    """The cabin lamps on, and the exposure a camera would pick in there."""
    for sx in (1, -1):
        d = bpy.data.lights.new("stage cabin lamps", "AREA")
        d.shape, d.size, d.size_y, d.energy, d.color = "RECTANGLE", .12, 9.0, 130, (1, .97, .92)
        o = bpy.data.objects.new("stage cabin lamps", d)
        o.location = (sx * .60, .4, 2.62)
        bpy.context.scene.collection.objects.link(o)
    bpy.context.scene.view_settings.exposure = 1.6


for shot in filter(None, a.shots.split(",")):
    out = ROOT / a.dir / f"{shot}{'' if a.scheme == 'silver-red' else '-' + a.scheme}{'-open' if a.open else ''}.png"
    if len(shot) == 1:
        stage.photo(shot, out, a.samples)
    elif shot in LOOK:
        eye, at, w, sun = LOOK[shot]
        stage.street(*sun)
        if shot in ("cabin", "aisle", "driver"):
            inside()
        stage.look(out, eye, at, w, a.samples, (1920, 1080))
    else:
        stage.studio()
        stage.view(shot, out, a.samples)
