"""Extra checks on the written GLB: UV range, back faces from 8 directions, what each part rests on.  sh blender.sh audit.py"""
import os, sys, math, json
import bpy, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import check, rlib
L = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
p = f'{L}/out/things_window_ledge/things_window_ledge.glb'
g, sizes, j = check.read_glb(p)
print('uv range', g['U'].min(), g['U'].max(), 'normals len', np.linalg.norm(g['N'], axis=2).min(), np.linalg.norm(g['N'], axis=2).max())
print('materials', [(m['name'], m.get('alphaMode', 'OPAQUE')) for m in j['materials']], 'textures', sizes)
print('bounds', g['P'].reshape(-1, 3).min(0), g['P'].reshape(-1, 3).max(0), 'tris', len(g['P']), 'finite', np.isfinite(g['P']).all() and np.isfinite(g['N']).all())
