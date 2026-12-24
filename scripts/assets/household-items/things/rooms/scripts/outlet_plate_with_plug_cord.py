"""Duplex outlet with a two-wire plug, its cord down the wall, over the baseboard and along its foot.
Origin: middle of the plate's back, on the wall. The run goes +x. Plate shape and paint: hard/scripts/plates.py.
bl.sh outlet_plate_with_plug_cord.py"""
import math, os, sys
import numpy as np
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kit, lib
from kit import Thing, lin, V, export
from lib import sstep, fbm, vnoise
sys.path.append(os.path.join(lib.HARD, 'scripts'))
import plates

PLATE_Z = 0.319                     # the plan's living_outlet height (centre above the storey floor)
FLOOR = -(PLATE_Z - 0.005)          # the laid floor's top (plan LAID_TOP) in the item's frame
BASEBOARD = 0.083                   # plan BASEBOARD
TRIM_T = 0.0143                     # WM 623 base, 9/16 in thick (recalled, not read)

T = Thing('outlet_plate_with_plug_cord', wall=True)

for name, sid_surf in plates.SURFS.items():
    mat = {'plate': plates.P_MAT, 'insert': plates.I_MAT, 'screw': plates.S_MAT, 'dark': plates.K_MAT}[name]
    kit.SURFS[mat] = sid_surf

plates.make_outlet(T)
paint = plates.painter('outlet')
for s in T.solids:
    T.paint(s, paint)

def cord_paint(c):
    c.alb[:] = lin((84, 60, 42)) * (1 + (fbm(c.P, 0.05, 3) - 0.5) * 0.3)[..., None]
    c.rough[:] = 0.46 + (fbm(c.P, 0.012, 4) - 0.5) * 0.3
    scuff = sstep(0.62, 0.78, fbm(c.P, 0.006, 8)) * sstep(0.4, 0.7, fbm(c.P, 0.09, 9))
    c.mix(scuff * 0.5, lin((130, 112, 92)), 0.7)
    c.dust(0.9)

def plug_paint(c):
    c.alb[:] = lin((74, 54, 40)) * (1 + (fbm(c.local, 0.02, 7) - 0.5) * 0.2)[..., None]
    c.rough[:] = 0.42 + (fbm(c.local, 0.008, 9) - 0.5) * 0.2
    c.mix((1 - sstep(0.0004, 0.003, c.edge())) * sstep(0.45, 0.7, fbm(c.local, 0.008, 8)) * 0.4, lin((134, 114, 94)), 0.6)
    c.dust(0.8)

# the plug sits in the lower receptacle (centre FACE_Z under the plate's middle), its cord leaving downward
pz = -plates.FACE_Z
T.paint(T.box('plug', (-0.0125, -0.0245, pz - 0.0140), (0.0125, -0.0060, pz + 0.0110), 'rubber', bevel=0.0045, skip='+y'), plug_paint)
T.paint(T.box('relief', (-0.0055, -0.0215, pz - 0.0270), (0.0055, -0.0095, pz - 0.0140), 'rubber', bevel=0.002, skip='+z'), plug_paint)

# flat two-wire cord, about 7.6 x 3.8 mm (SPT-2, recalled)
SEC = [(-0.0038, 0.0), (-0.0028, -0.0018), (-0.0012, -0.0019), (0.0, -0.0011), (0.0012, -0.0019), (0.0028, -0.0018), (0.0038, 0.0),
       (0.0028, 0.0018), (0.0012, 0.0019), (0.0, 0.0011), (-0.0012, 0.0019), (-0.0028, 0.0018)]
f = FLOOR + 0.0020
out = TRIM_T + 0.0025               # clear of the baseboard's face
pts = [(0.0, -0.0155, pz - 0.0265), (0.003, -0.012, -0.075), (0.012, -0.0050, -0.130), (0.020, -0.0045, -0.180),
       (0.022, -0.0060, FLOOR + BASEBOARD + 0.035), (0.025, -out, FLOOR + BASEBOARD + 0.004),
       (0.030, -out - 0.001, FLOOR + 0.050), (0.040, -out - 0.006, FLOOR + 0.012), (0.065, -0.032, f), (0.130, -0.052, f),
       (0.215, -0.040, f), (0.300, -0.020, f), (0.390, -0.024, f), (0.470, -0.047, f), (0.545, -0.043, f), (0.600, -0.028, f)]
P = lib.spline(np.array(pts), 6)
step = 14
for k, a in enumerate(range(0, len(P) - 1, step)):
    s = T.sweep(f'cord{k}', P[a:a + step + 1], SEC, 'plastic_s', caps=False, up=(0, -1, 0), smooth=70.0, collide=False)
    T.paint(s, cord_paint)
cap = T._solid('cordend', 'plastic_s', 'body', 0)
d = P[-1] - P[-2]
d = d / np.linalg.norm(d)
A = lib.norm(np.cross(V(0, -1, 0), d)); B = np.cross(d, A)
T._cap(cap, 'c', [P[-1] + A * a + B * b for a, b in SEC], d)
cap.normal_mode = 1.0
T.paint(T._done(cap), cord_paint)

export(T, 'duplex outlet with a two-wire plug and its cord along the baseboard',
       ['ivory duplex plate (the geometry and paint of the plain outlet_plate), a brown two-wire plug and flat cord, modelled by script; yellowing, scuffs, dust painted by script'],
       ['refs/photos/h_interior/c149648649.jpg and c163891546.jpg (wall meeting floor)', 'r33 living room plan: outlet at 0.319 m'],
       dict(plate='0.114 x 0.070 m, as outlet_plate (pieces/PIECES.md row 8, unconfirmed)', cord='7.6 x 3.8 mm flat SPT-2 (recalled, not looked up)',
            plug='0.025 x 0.025 x 0.019 m (chosen; not found)', baseboard='0.083 high (plan), 0.0143 thick (WM 623, recalled)', run='0.60 m, chosen to end behind a nightstand or under a cabinet'),
       limit=3000, res=1024)
