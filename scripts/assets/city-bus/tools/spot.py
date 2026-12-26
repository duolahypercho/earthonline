"""Close-ups from the parts. Blender -b --factory-startup --python tools/spot.py -- NAME ...   -> renders/spot/NAME.png
An inside view gets its own soft light, since the street light hardly reaches the ceiling."""
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import stage  # noqa: E402

# eye, target, width at the target in metres, inside?
SPOTS = {
    "over-front-door": ((.35, -4.6, 1.75), (-1.1, -5.2, 2.35), 1.5, True), "over-rear-door": ((.5, .6, 1.7), (-1.1, .95, 2.4), 2.0, True),
    "kneel": ((-2.4, -5.2, 1.4), (-1.29, -4.52, 1.17), .55, False), "arch": ((-3.0, -4.6, 1.3), (-1.29, -3.6, .75), 1.9, False), "nose": ((3.6, -9.6, 1.7), (.3, -5.9, 1.5), 3.4, False), "tail": ((3.4, 9.4, 1.8), (.2, 5.9, 1.6), 3.4, False), "window": ((-3.4, -1.0, 1.9), (-1.29, -.1, 1.5), 1.5, False), "mirror": ((-2.4, -8.0, 2.0), (-1.36, -6.35, 2.05), .8, False),
    "mirror-back": ((-2.9, -4.9, 2.2), (-1.3, -6.2, 2.1), .9, False), "rack": ((-1.5, -8.2, 1.4), (-.1, -6.4, .75), 1.7, False),
    "headlamp": ((1.6, -8.0, 1.1), (1.0, -6.05, .95), .8, False), "taillamps": ((2.2, 8.3, 1.4), (1.15, 6.1, 1.25), 1.0, False),
    "band-end": ((-3.0, -7.6, 2.35), (-1.25, -5.55, 2.62), .62, False), "wheel": ((-3.4, -4.9, .8), (-1.25, -3.6, .5), 1.25, False), "fuel": ((-3.0, 2.6, 1.2), (-1.29, 2.3, .95), .9, False),
    "roof-front": ((-3.6, -9.0, 4.6), (0, -5.0, 3.05), 3.2, False), "dash": ((.62, -4.85, 1.75), (.5, -5.9, 1.2), 1.5, True),
    "seats": ((.1, -2.2, 1.75), (-.3, 1.6, 1.1), 2.6, True), "rear-seats": ((0, 1.9, 1.95), (0, 5.2, 1.5), 2.6, True), "low-curb": ((-4.2, -8.6, .55), (-.6, -4.4, 1.0), 3.6, False),
}
want = sys.argv[sys.argv.index("--") + 1:] or list(SPOTS)
stage.new()
stage.load()
mats.set_scheme("silver-red")
for n in want:
    eye, at, w, inside = SPOTS[n]
    stage.street(*((55, 42) if eye[1] > 0 else (-55, 42)))
    for o in [o for o in bpy.data.objects if o.name.startswith("stage lamp")]:
        bpy.data.objects.remove(o)
    if inside:
        for k, y in enumerate((-4.8, -2, 1, 4)):
            d = bpy.data.lights.new("stage lamp", "AREA")
            d.shape, d.size, d.size_y, d.energy = "RECTANGLE", .5, 1.4, 14
            o = bpy.data.objects.new(f"stage lamp {k}", d)
            o.location = (.1, y, 2.25)
            bpy.context.scene.collection.objects.link(o)
    stage.look(ROOT / f"renders/spot/{n}.png", eye, at, w, 40, (1100, 760))
