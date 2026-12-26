"""Pictures of the doors part. usage: Blender -b --python build/doors_shots.py -- [shot ...]
Shots: A B E (photo cameras), or a name from VIEWS. Add @0.5 for half open, @1 open, @r for ramp out; +ctx loads the other parts."""
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import stage  # noqa: E402

OUT = ROOT / "renders/doors"
VIEWS = {  # eye, target, width in metres
    "front": ((-5.2, -7.6, 1.6), (-1.3, -5.27, 1.35), 2.6), "rear": ((-5.2, -1.6, 1.6), (-1.3, .95, 1.35), 2.6),
    "flat_front": ((-9, -5.28, 1.35), (-1.3, -5.28, 1.35), 2.5), "flat_rear": ((-9, .96, 1.35), (-1.3, .96, 1.35), 2.5),
    "low_front": ((-2.9, -6.7, 1.15), (-1.27, -5.35, .47), 1.1), "low_rear": ((-2.9, -.2, 1.1), (-1.27, 1.0, .47), 1.1),
    "top_front": ((-3.1, -6.6, 1.75), (-1.26, -5.45, 2.2), 1.1), "top_rear": ((-3.0, -.3, 1.75), (-1.26, 1.05, 2.2), 1.1),
    "in_front": ((.35, -4.3, 1.65), (-1.2, -5.25, 1.25), 2.3), "in_rear": ((.55, -.3, 1.65), (-1.2, .95, 1.25), 2.4),
    "in_low": ((-.15, -4.4, 1.2), (-1.1, -5.25, .45), 1.2), "in_top": ((-.05, .1, 1.75), (-1.1, 1.0, 2.33), 1.2),
    "edge": ((-1.9, -5.9, 1.0), (-1.27, -5.25, .62), .55), "bend": ((-2.6, -6.5, 1.55), (-1.27, -5.4, 1.62), .9),
    "seal": ((-1.75, -5.05, .75), (-1.25, -5.25, .5), .36), "slot": ((-1.75, .95, .62), (-1.25, 1.35, .47), .42),
    "nose_seam": ((-2.3, -5.45, 1.2), (-1.27, -5.80, 1.15), .5), "notch": ((-1.95, .75, 2.05), (-1.25, 1.35, 2.3), .5),
}
args = sys.argv[sys.argv.index("--") + 1:]
opt = {"n": 40, "ctx": False, "studio": False}
shots = []
for a in args:
    if a.startswith("+"):
        k, _, v = a[1:].partition("=")
        opt[k] = int(v) if v else True
    else:
        shots.append(a)
stage.new()
stage.load(*(() if opt["ctx"] else ("doors",)))
mats.set_scheme("silver-red-nose" if opt.get("rednose") else "silver-red")
rest = {o.name: o.matrix_basis.copy() for o in bpy.data.objects if o.type == "EMPTY"}


def pose(t, ramp=False):
    for o in bpy.data.objects:
        if o.name in rest:
            o.matrix_basis = rest[o.name]
        if o.name.startswith("Door_") and o.type == "EMPTY":
            o.matrix_basis = rest[o.name] @ Matrix.Rotation(math.radians(o["open_deg"] * t), 4, "Z")
        if o.name == "Ramp" and ramp:
            o.matrix_basis = rest[o.name] @ Matrix.Rotation(math.radians(o["open_deg"] * (1 if ramp is True else ramp)), 4, "Y")
    bpy.context.view_layer.update()


for s in shots:
    name, _, p = s.partition("@")
    ramp = p.endswith("r")
    pose(float(p.rstrip("r") or 0) if p else 0, ramp)
    out = OUT / f"{name}{('_' + p.replace('.', '')) if p else ''}.png"
    if name in "ABCDE":
        stage.photo(name, out, samples=opt["n"])
    else:
        (stage.studio if opt["studio"] else lambda: stage.street(-62, 48))()
        eye, at, w = VIEWS[name]
        res = (1100, 1000) if w < 2 else (1000, 1100)
        stage.look(out, eye, at, w, opt["n"], res)
