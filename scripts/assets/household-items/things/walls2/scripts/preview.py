"""quick look at the solved cloth on the chair. blender.sh preview.py"""
import bpy, os, sys, math
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C, jacket as J
from render import mat, plane, window, shot, bring, B, reset
pt, X0, R, faces, pins = J.make_pattern()
X = np.load(J.NPZ)['X']
reset(12)
bring(C.CHAIR)
me = bpy.data.meshes.new('j'); me.from_pydata([B(p) for p in X], [], faces); me.update()
me.materials.append(mat('j', (0.08, 0.12, 0.2), 0.9)); me.polygons.foreach_set('use_smooth', np.ones(len(faces), bool))
o = bpy.data.objects.new('j', me); bpy.context.scene.collection.objects.link(o)
plane([(-3, 0, -1.2), (-3, 0, 3), (3, 0, 3), (3, 0, -1.2)], mat('f', (0.2, 0.1, 0.05)))
window((-2.2, 1.6, 0.8), (1.2, 1.4), (0, 0.7, -0.1), 80)
for k, (az, h) in enumerate(((0.55, 1.5), (math.pi - 0.55, 1.5), (math.pi / 2, 1.0))):
    shot(f'{C.WORK}/prev{k}.png', (1.9 * math.sin(az), h, -0.1 + 1.9 * math.cos(az)), (0, 0.68, -0.1), 60, (450, 540))
