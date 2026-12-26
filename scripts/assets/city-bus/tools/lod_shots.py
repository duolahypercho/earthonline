"""The exported game files side by side, from the files themselves.

BUS_CPU=1 Blender -b --factory-startup --python tools/lod_shots.py -- [view ...]     -> renders/lod/<view>-<level>.png
Views: near (LOD0 and 1 at 10 m), mid (LOD0, 1 and 2 at 35 m, long lens), cab (LOD0 from the driver's eye)
"""
import os
import sys
from pathlib import Path

import bpy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import stage  # noqa: E402

VIEW = {"band": ((9, -3.5, 2.2), (1.3, -1.2, 2.3), 4.2, (0, 1)), "near": ((-7.6, -13.2, 1.7), (-.2, -.9, 1.45), 10.6, (0, 1)), "mid": ((-17, -31, 1.7), (-.2, -.9, 1.45), 12.5, (0, 1, 2)), "rear": ((17, 31, 1.7), (.2, .9, 1.45), 12.5, (0, 1, 2)),
        "cab": ((.62, -4.98, 1.72), (.45, -6.6, 1.45), 2.7, (0,)), "nose": ((-1.7, -9.6, 1.5), (0, -6, 1.35), 3.1, (0, 1))}
want = sys.argv[sys.argv.index("--") + 1:] or ["near", "mid"]
for level in map(int, os.environ.get("LEVELS", "012")):
    todo = [v for v in want if level in VIEW[v][3]]
    if not todo:
        continue
    stage.new()
    bpy.ops.import_scene.gltf(filepath=str(ROOT / f"game/cityBus-lod{level}.glb"))
    tris = 0
    for o in bpy.data.objects:
        if o.type == "MESH":
            o.data.calc_loop_triangles()
            tris += len(o.data.loop_triangles)
    print("LOD", level, tris, "triangles", len(bpy.data.objects), "objects", flush=True)
    mats.set_scheme("silver-red")
    for v in todo:
        eye, at, w, _ = VIEW[v]
        stage.street(*((55, 42) if eye[1] > 0 else (-55, 42)))
        stage.look(ROOT / f"renders/lod/{v}-{level}.png", eye, at, w, 40, (1400, 700))
