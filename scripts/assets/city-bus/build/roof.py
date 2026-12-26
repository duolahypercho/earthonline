"""Roof of the city bus: skin, side fairings with front shoulders, roof equipment, hatches, antennas, exhaust.

Positions come from photos A to E (solved cameras) and from the drone-height photo of bus 8851, whose camera
was solved on layout.json points (1.5 px). Run: Blender -b --factory-startup --python build/roof.py [-- shots ...]
"""
import math
import random
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

stage.new()
COL = bpy.data.collections.new("roof")
bpy.context.scene.collection.children.link(COL)

PAINT = mats.paint()
BLACK = mats.get("VehicleTrimBlack")
RUBBER = mats.get("VehicleRubberSeal")
DARK = mats.get("VehicleMetalDark")
UNIT = mats.get("VehicleLiveryWhite | roof unit", base=(.40, .42, .44), rough=.46, metal=.25)
WHITE = mats.get("VehicleLiveryWhite | roof cover", base=(.72, .73, .72), rough=.42)
PLASTIC = mats.get("VehicleLiveryWhite | antenna", base=(.80, .80, .78), rough=.5)
ALU = mats.get("VehicleBrushed | roof plate", base=(.50, .52, .54), rough=.42)
STEEL = mats.get("VehicleSteel")
GRIP = mats.get("VehicleTrimBlack | walkway strip", base=(.02, .02, .021), rough=.92)
MAT = mats.get("VehicleTrimBlack | walkway mat", base=(.115, .118, .122), rough=.94)
FAN = mats.get("VehicleMetalCast | fan", base=(.36, .37, .38), rough=.5, metal=.6)
PIPE = mats.get("VehicleSteel | exhaust tip", base=(.52, .39, .25), rough=.42, metal=.55)
SOOT = mats.get("VehicleUnderbody")
LENS = mats.get("VehicleInstrumentGlass")


# ---------------------------------------------------------------- mesh helpers
class Part:
    """Collects faces with a material and an optional UV in metres, then makes one clean object."""

    def __init__(self, name, sharp=32):
        self.name, self.sharp, self.v, self.f, self.mats = name, sharp, [], [], []

    def slot(self, m):
        if m not in self.mats:
            self.mats.append(m)
        return self.mats.index(m)

    def grid(self, rows, mat, flip=False, close=False, uv=None, mask=None):
        """Quads between rows of points. mat: a material or f(i, j). uv: rows of (u, v) in metres."""
        rows = np.asarray(rows, float)
        n, m = rows.shape[:2]
        b = len(self.v)
        self.v += [tuple(p) for p in rows.reshape(-1, 3)]
        for i in range(n - 1):
            for j in range(m if close else m - 1):
                k = (j + 1) % m
                if mask and not mask(i, j):
                    continue
                q = [b + i * m + j, b + i * m + k, b + (i + 1) * m + k, b + (i + 1) * m + j]
                t = None if uv is None else [tuple(uv[a][c]) for a, c in ((i, j), (i, j + 1), (i + 1, j + 1), (i + 1, j))]
                if flip:
                    q, t = q[::-1], t and t[::-1]
                self.f.append((q, self.slot(mat(i, j) if callable(mat) and not isinstance(mat, bpy.types.Material) else mat), t))
        return b

    def poly(self, pts, mat, flip=False):
        b = len(self.v)
        self.v += [tuple(map(float, p)) for p in pts]
        q = list(range(b, b + len(pts)))
        self.f.append((q[::-1] if flip else q, self.slot(mat), None))

    def loops(self, loops, mat, cap0=False, cap1=True, mat1=None):
        """Loops counter-clockwise seen from above, bottom to top: outward faces."""
        self.grid(loops, mat, close=True)
        if cap0:
            self.poly(loops[0], mat, flip=True)
        if cap1:
            self.poly(loops[-1], mat1 or mat)

    def lathe(self, prof, c, mat, n=16, axis=(0, 0, 1), cap1=True, cap0=False):
        """prof: (radius, height) from bottom to top, turned round an axis through c."""
        w = np.asarray(axis, float) / np.linalg.norm(axis)
        u = np.cross(w, (0, 1, 0) if abs(w[1]) < .9 else (1, 0, 0))
        u /= np.linalg.norm(u)
        s = np.cross(w, u)
        a = np.linspace(0, 2 * math.pi, n, endpoint=False)
        L = [[np.asarray(c) + r * (math.cos(t) * u + math.sin(t) * s) + h * w for t in a] for r, h in prof]
        self.loops(L, mat, cap0, cap1)

    def tube(self, path, r, mat, n=8, cap=True):
        path = np.asarray(path, float)
        r = np.broadcast_to(r, len(path))
        t = np.gradient(path, axis=0)
        t /= np.linalg.norm(t, axis=1)[:, None]
        u = np.cross(t[0], (0, 0, 1) if abs(t[0][2]) < .9 else (0, 1, 0))
        L = []
        for p, d, q in zip(path, t, r):
            u = u - d * (u @ d)
            u /= np.linalg.norm(u)
            w = np.cross(d, u)
            L.append([p + q * (math.cos(a) * u + math.sin(a) * w) for a in np.linspace(0, 2 * math.pi, n, endpoint=False)])
        self.loops(L, mat, cap, cap)

    def box(self, x, y, z, mat, r=.004, e=.002, seg=2, base=False, tilt=None):
        """Rounded box: vertical corner radius r, top edge bevel e."""
        o = lambda i: rrect(x, y, r, seg, i)
        L = [[(*p, z[0]) for p in o(0)], [(*p, z[1] - e) for p in o(0)]]
        if e:
            L += [[(*p, z[1] - .3 * e) for p in o(.3 * e)], [(*p, z[1]) for p in o(e)]]
        if tilt:
            L = [[tilt(*p) for p in l] for l in L]
        self.loops(L, mat, base)

    def make(self, sharp=None):
        me = bpy.data.meshes.new("Roof_" + self.name)
        bm = bmesh.new()
        vs = [bm.verts.new(p) for p in self.v]
        uvl = bm.loops.layers.uv.new("UVMap")
        done = bm.faces.layers.int.new("given")
        for q, s, t in self.f:
            if len({self.v[i] for i in q}) < 3:
                continue
            f = bm.faces.new([vs[i] for i in q])
            f.material_index, f.smooth = s, True
            if t:
                f[done] = 1
                for l, c in zip(f.loops, t):
                    l[uvl].uv = c
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=2e-5)
        bmesh.ops.delete(bm, geom=[v for v in bm.verts if not v.link_faces], context="VERTS")
        big = [f for f in bm.faces if len(f.verts) > 4]
        bmesh.ops.triangulate(bm, faces=big, ngon_method="BEAUTY")
        thin = [f for f in bm.faces if f.calc_area() < 1e-9]
        bmesh.ops.delete(bm, geom=thin, context="FACES_ONLY")
        given = [bool(f[done]) for f in bm.faces]
        bm.faces.layers.int.remove(done)
        bm.to_mesh(me)
        bm.free()
        for m in self.mats:
            me.materials.append(m)
        me.set_sharp_from_angle(angle=math.radians(sharp or self.sharp))
        o = bpy.data.objects.new("Roof_" + self.name, me)
        COL.objects.link(o)
        finish(o, given)
        return o


def finish(o, given):
    """Weighted normals, then one UV layout with even density."""
    vl = bpy.context.view_layer
    for q in bpy.context.selected_objects:
        q.select_set(False)
    vl.objects.active = o
    o.select_set(True)
    w = o.modifiers.new("w", "WEIGHTED_NORMAL")
    w.keep_sharp, w.weight = True, 60
    bpy.ops.object.modifier_apply(modifier="w")
    me = o.data
    me.polygons.foreach_set("select", [not g for g in given])
    bpy.context.tool_settings.mesh_select_mode = (False, False, True)
    bpy.ops.object.mode_set(mode="EDIT")
    if not all(given):
        bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.002, area_weight=0, correct_aspect=True, scale_to_bounds=False)
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.average_islands_scale()
    bpy.ops.uv.pack_islands(rotate=True, margin=.004)
    bpy.ops.object.mode_set(mode="OBJECT")


def copy(o, name, loc=(0, 0, 0)):
    c = bpy.data.objects.new("Roof_" + name, o.data)
    c.location = loc
    COL.objects.link(c)
    return c


def rrect(x, y, r, seg=3, inset=0.0):
    """Rounded rectangle, counter-clockwise. r: one radius or four (front curb, front street, rear street, rear curb)."""
    r = [r] * 4 if isinstance(r, (int, float)) else r
    x0, x1, y0, y1 = x[0] + inset, x[1] - inset, y[0] + inset, y[1] - inset
    out = []
    for (cx, cy, a), q in zip(((x0, y0, 180), (x1, y0, 270), (x1, y1, 0), (x0, y1, 90)), r):
        q = max(q - inset, 1e-4)
        sx, sy = (1 if cx == x0 else -1), (1 if cy == y0 else -1)
        for t in np.linspace(a, a + 90, seg + 1):
            t = math.radians(t)
            out.append((cx + sx * q + q * math.cos(t), cy + sy * q + q * math.sin(t)))
    return out


mono = skin._mono
rz = lambda x, y: float(skin.roof_z(x, y))
smooth = lambda a, b, t: (lambda q: q * q * (3 - 2 * q))(min(1, max(0, (t - a) / (b - a))))
lerp = lambda a, b, t: a + (b - a) * t


# ---------------------------------------------------------------- fairing (street side +X; curb side mirrored)
Z0 = 2.857        # lower edge of the fairing panels: 11 mm above the drip rail
XIN = .885        # inner wall
SEAM_CAP = -5.42  # where the shoulder piece lands on the front cap (photo A, curb side)
NOSE_END = {1: -3.80, -1: -3.76}
TAIL_END = {1: 5.325, -1: 5.71}  # rear face; the street side stops short to leave room for the exhaust (photos A, B, C, drone)
CUT = 1.15  # length of the rear corner cut at the crest
JOINTS = {1: [(-1.17, .0034), (1.80, .0022)], -1: [(-1.20, .0022), (1.90, .0026)]}
# outer face, base to crest, read off the joint lines in photos C, B, A and E
MAIN = [(1.288, 2.860), (1.2865, 2.880), (1.2725, 2.975), (1.2430, 3.107), (1.2300, 3.146), (1.2080, 3.176), (1.1800, 3.1965), (1.1400, 3.2105), (1.0900, 3.2190), (1.0300, 3.2225)]
CREST = 3.2225
top_z = mono([-5.42, -5.34, -5.285, -5.245, -5.20, -5.13, -5.05, -4.94, -4.70, -4.55, -4.40, -4.10, -3.80, -2.5, 0, 4.5, 5.72], [3.020, 3.024, 3.036, 3.060, 3.086, 3.114, 3.136, 3.156, 3.184, 3.197, 3.208, 3.219, 3.219, 3.211, 3.208, 3.203, 3.192])
in_x = mono([-5.42, -5.38, -5.32, -5.22, -5.10, -4.95, -4.80, -3.8], [.45, .58, .70, .80, .855, .88, .885, .885])
ledge_x = mono([-5.42, -5.26, -5.15, -4.96, -4.83, -4.64, -4.47, -4.32, -4.15, -3.95, -3.80], [.93, 1.04, 1.075, 1.095, 1.12, 1.141, 1.165, 1.190, 1.222, 1.262, 1.288])
ledge_z = mono([-5.42, -5.26, -5.15, -4.96, -4.83, -4.64, -4.47, -4.32, -4.15, -3.95, -3.80], [2.995, 2.992, 2.987, 2.986, 2.984, 2.978, 2.965, 2.945, 2.915, 2.876, 2.857])


LEAN = lambda z: -.075 * min(1, max(0, (z - 2.87) / .33)) ** 1.3  # the front joint leans forward toward the crest


def main_section(y):
    """Fairing panel at y: underside lip, outer face, crest, inner edge, inner wall down to the roof."""
    t = float(top_z(y))
    k = (t - MAIN[0][1]) / (CREST - MAIN[0][1])
    out = [(1.255, Z0), (1.285, Z0)] + [(x, MAIN[0][1] + (z - MAIN[0][1]) * k) for x, z in MAIN]
    return out + [(XIN + .012, t), (XIN + .003, t - .0035), (XIN, t - .012), (XIN, rz(XIN, y) - .012)]


# top of the front part's cap (rays onto parts/front.blend), which the shoulder piece laps over by 2.5 mm at its front edge:
# heights over CAPX, then half its width at the heights CAPH
CAPX = [0, .25, .45, .58, .7, .78, .85, .93, 1.0, 1.05, 1.1, 1.15, 1.19, 1.22, 1.245, 1.265, 1.28]
CAPY = [-5.44, -5.42, -5.40, -5.385, -5.365, -5.345, -5.32, -5.30, -5.255, -5.21, -5.15, -5.07, -4.98]
CAPH = [2.835, 2.845, 2.855, 2.87]
CAPZ = [[2.9905, 2.9904, 2.9894, 2.9879, 2.9853, 2.9828, 2.9800, 2.9757, 2.9701, 2.9642, 2.9504, 2.9365, 2.9204, 2.9046, 2.8873, 2.8697, 2.8530],
        [2.9944, 2.9942, 2.9934, 2.9920, 2.9895, 2.9872, 2.9846, 2.9803, 2.9748, 2.9693, 2.9559, 2.9424, 2.9259, 2.9097, 2.8935, 2.8776, 2.8605],
        [2.9982, 2.9981, 2.9973, 2.9960, 2.9938, 2.9916, 2.9891, 2.9851, 2.9795, 2.9740, 2.9607, 2.9470, 2.9310, 2.9146, 2.8978, 2.8817, 2.8668],
        [3.0001, 3.0000, 2.9993, 2.9982, 2.9961, 2.9942, 2.9919, 2.9882, 2.9831, 2.9776, 2.9639, 2.9501, 2.9339, 2.9177, 2.9009, 2.8843, 2.8689],
        [3.0023, 3.0022, 3.0015, 3.0004, 2.9984, 2.9964, 2.9942, 2.9905, 2.9854, 2.9802, 2.9673, 2.9543, 2.9376, 2.9211, 2.9042, 2.8877, 2.8715],
        [3.0045, 3.0044, 3.0038, 3.0026, 3.0007, 2.9987, 2.9965, 2.9928, 2.9877, 2.9824, 2.9696, 2.9564, 2.9407, 2.9244, 2.9070, 2.8900, 2.8738],
        [3.0067, 3.0066, 3.0059, 3.0047, 3.0027, 3.0006, 2.9983, 2.9947, 2.9897, 2.9846, 2.9718, 2.9585, 2.9426, 2.9264, 2.9099, 2.8929, 2.8760],
        [3.0082, 3.0081, 3.0073, 3.0060, 3.0038, 3.0015, 2.9988, 2.9948, 2.9897, 2.9841, 2.9718, 2.9594, 2.9441, 2.9277, 2.9108, 2.8939, 2.8775],
        [3.0114, 3.0113, 3.0104, 3.0086, 3.0056, 3.0026, 2.9992, 2.9945, 2.9882, 2.9822, 2.9700, 2.9573, 2.9421, 2.9267, 2.9108, 2.8947, 2.8785],
        [3.0144, 3.0142, 3.0130, 3.0107, 3.0066, 3.0027, 2.9983, 2.9916, 2.9839, 2.9769, 2.9641, 2.9511, 2.9364, 2.9219, 2.9070, 2.8919, 2.8763],
        [3.0178, 3.0176, 3.0159, 3.0128, 3.0072, 3.0017, 2.9956, 2.9863, 2.9760, 2.9671, 2.9533, 2.9393, 2.9243, 2.9102, 2.8962, 2.8823, 2.8689],
        [3.0209, 3.0206, 3.0184, 3.0142, 3.0068, 2.9993, 2.9909, 2.9782, 2.9640, 2.9516, 2.9359, 2.9200, 2.9038, 2.8899, 2.8768, 2.8647, 2.8539],
        [3.0236, 3.0233, 3.0208, 3.0159, 3.0074, 2.9984, 2.9882, 2.9734, 2.9551, 2.9411, 2.9248, 2.9052, 2.8878, 2.8735, 2.8608, 2.8499, 2.8413]]
CAPW = [[1.2911, 1.2857, 1.2784, 1.2647],
        [1.2948, 1.2902, 1.2840, 1.2721],
        [1.2962, 1.2933, 1.2885, 1.2771],
        [1.2971, 1.2951, 1.2902, 1.2791],
        [1.2977, 1.2956, 1.2912, 1.2813],
        [1.2978, 1.2960, 1.2921, 1.2829],
        [1.2977, 1.2964, 1.2928, 1.2843],
        [1.2977, 1.2963, 1.2931, 1.2852],
        [1.2977, 1.2964, 1.2934, 1.2859],
        [1.2976, 1.2964, 1.2932, 1.2847],
        [1.2976, 1.2955, 1.2910, 1.2790],
        [1.2970, 1.2898, 1.2788, 1.2567],
        [1.2900, 1.2735, 1.2557, 1.2270]]
CAP = []
for z_, w_ in zip(CAPZ, CAPW):
    rim = [(w, h) for w, h in zip(w_, CAPH) if w > CAPX[-1] + .001][::-1]
    CAP.append(([*CAPX, *(w for w, _ in rim), 1.298], [*z_, *(h for _, h in rim), 2.826]))


def cap_z(x, y):
    if y >= CAPY[-1]:
        return rz(min(abs(x), 1.298), y)
    return float(np.interp(y, CAPY, [np.interp(abs(x), *q) for q in CAP]))


LAPS = .0028
ARC = (0, 7, 14, 21, 29, 37, 45, 53, 61, 69, 76)


def nose_section(y):
    lx, lz = float(ledge_x(y)), float(ledge_z(y))
    own = smooth(-5.42, -5.16, y)  # 0: lies on the cap, 1: the measured shape
    s2 = lambda x: cap_z(x, y) + LAPS * math.hypot(1, (cap_z(x - .006, y) - cap_z(x, y)) / .006)  # square to the cap
    lz = lerp(s2(lx), lz, own)
    out = []
    clear = (lambda x, z: max(z, s2(min(x, 1.298)))) if y < CAPY[-1] else (lambda x, z: z)  # never under the cap
    edge = lerp(float(np.interp(y, CAPY, [w[0] for w in CAPW])) - .002, 1.2995, own)  # its foot dips into the cap's side
    for q in ARC:
        a = math.radians(q)
        x = lx + (edge - lx) * math.cos(a)
        z = lerp(s2(min(x, 1.298)), 2.832 + (lz - 2.832) * math.sin(a), own)
        out.append((x, clear(x, z) if q else z))
    xi, t = float(in_x(y)), float(top_z(y))
    cx = xi + .145 * smooth(-5.3, -4.2, y) + .03
    w = smooth(-5.15, -3.9, y)
    n = len(MAIN)
    for j, (mx, mz) in enumerate(MAIN):
        s = j / (n - 1)
        u = lerp(s, (MAIN[0][0] - mx) / (MAIN[0][0] - MAIN[-1][0]), w)
        v = lerp((1 - math.cos(math.pi * s ** .92)) / 2, (mz - MAIN[0][1]) / (CREST - MAIN[0][1]), w)
        out.append((lx + (cx - lx) * u, lz + (t - lz) * v))
    return out + [(xi + .012, t), (xi + .003, t - .0035), (xi, t - .012), (xi, rz(xi, y) - .012)]


def arc_uv(rows, side):
    """UV rows in metres: arc length round the section, y along the bus."""
    out = []
    for r in rows:
        d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(r, axis=0), axis=1))]
        out.append([(side * v, p[1]) for v, p in zip(d, r)])
    return out


def section_normals(r):
    d = np.gradient(np.asarray(r), axis=0)
    n = np.column_stack([d[:, 1], -d[:, 0]])
    return n / np.maximum(np.linalg.norm(n, axis=1), 1e-9)[:, None]


def fairing(side):
    name = "Fairing_Street" if side > 0 else "Fairing_Curb"
    P, S = Part(name, 38), Part("Gap_Street" if side > 0 else "Gap_Curb")
    M = lambda pts, y, k=0: [(side * x, y + k * LEAN(z), z) for x, z in pts]
    ye, yd = NOSE_END[side], TAIL_END[side] - CUT
    fl = side < 0
    # shoulder piece
    ys = [-5.42, -5.40, -5.38, -5.36, -5.34, -5.32, -5.30, -5.28, -5.255, -5.23, -5.21, -5.18, -5.15, -5.11, -5.07, -5.02, -4.96, -4.82, -4.67, -4.51, -4.35, -4.20, -4.05, -3.92, ye - .0025]
    rows = [M(nose_section(y), y, 0 if y < -4.3 else smooth(-4.3, ye, y)) for y in ys]
    first = [(x - side * .012 * smooth(1.2, 1.285, abs(x)), y - .0015, z - .0008 if k else z) for k, (x, y, z) in enumerate(rows[0])]
    first = [(x, y, min(z, cap_z(x, y)) - .012) for x, y, z in first]
    rows = [first] + rows
    back = [(x - side * .010 * (abs(x) > 1.0), y + .0005, z - .010) for x, y, z in rows[-1][len(ARC):]]
    P.grid(rows, PAINT, flip=fl, uv=arc_uv(rows, side))
    P.grid([rows[-1][len(ARC):], back], BLACK, flip=fl)
    # long panels: one shell with real grooves at the joints
    rng = random.Random(7 + side)
    st = [(ye + .0025, 0, 0)]
    for y0, g in JOINTS[side]:
        a = st[-1][0]
        k = max(1, round((y0 - a) / .75))
        st += [(lerp(a, y0, i / k), rng.uniform(-.0009, .0009), 0) for i in range(1, k)]
        if g:
            st += [(y0 - g / 2, 0, 0), (y0 - g / 2 + .0002, 0, .007), (y0 + g / 2 - .0002, 0, .007), (y0 + g / 2, 0, 0)]
    a = st[-1][0]
    st += [(lerp(a, yd, i / 3), rng.uniform(-.0009, .0009) * (i < 3), 0) for i in range(1, 4)]
    rows, floor = [], set()
    for i, (y, wob, deep) in enumerate(st):
        s = np.array(main_section(y))
        nrm = section_normals(s)
        off = -deep * np.ones(len(s)) + wob * np.r_[0, 0, 0, .3, 1, 1, .6, .4, .5, .6, .8, .8, .3, 0, 0, 0]
        off[:2] = off[-1] = 0
        s = s + nrm * off[:, None]
        rows.append(M(s, y, max(0, 1 - (y - ye) / .5)))
        if deep and i + 1 < len(st) and st[i + 1][2]:
            floor.add(i)
    P.grid(rows, lambda i, j: BLACK if i in floor else PAINT, flip=fl, uv=arc_uv(rows, side))
    lip = [(x - side * .010 * (abs(x) > 1.0), y - .0005, z - .010) for x, y, z in rows[0]]
    P.grid([lip, rows[0]], BLACK, flip=fl)
    # tail end: a steep rear face, square on the well side; the outer corner is cut further forward the higher it gets
    cut = mono([0, .3, .5, .745, .85, .93, 1.0], [.37, .385, .46, .60, .82, 1.02, CUT])
    lean = mono([0, .3, .745, .93, 1.0], [0, .004, .016, .028, .040])
    sec = main_section(yd)
    zb, zt = MAIN[0][1], sec[2 + len(MAIN)][1]
    A = np.radians([0, 12, 25, 39, 54, 71, 90])

    def ring(xo, z, off=0.0, drop=0.0):
        v = max(0, (z - zb) / (zt - zb))
        xi = XIN + (.012 if z >= zt - .0005 else .003 if z > zt - .005 else 0) + off
        end, b = TAIL_END[side] - float(lean(v)) - off, float(cut(v)) - off
        xc, h = xi + .028, xo - off - xi - .028
        out = [(xo - off, yd)] + [(xc + h * math.cos(a) ** (2 / 2.3), end - b + b * math.sin(a) ** (2 / 2.3)) for a in A]
        out += [(xi + .008, end - .008), (xi, end - .028), (xi, yd)]
        res = []
        for x, y in out:
            t = float(top_z(y))
            lo = max(zb, rz(min(x, 1.298), y) + .012)
            res.append((side * x, y, lerp(lo, t, v) - drop))
        return res

    rings = [ring(1.288, zb, .033, .003), ring(1.288, zb, .003, .003)] + [ring(x, z) for x, z in sec[2:2 + len(MAIN)]]
    P.grid(rings, PAINT, flip=not fl, mask=lambda i, j: abs(rings[i][j][1] - rings[i][j + 1][1]) + abs(rings[i][j][0] - rings[i][j + 1][0]) > 1e-6)
    P.poly(rings[-1], PAINT, flip=fl)
    foot = ring(1.288, zb)[-1]  # close the well-side wall down to the roof where the long panel ends
    P.poly([foot, (foot[0], foot[1], rz(XIN, yd) - .012), (foot[0], foot[1] + .3, foot[2])], PAINT, flip=not fl)
    # rubber behind the open gap, along the side and round the tail end
    path = [(side * 1.262, y) for y in np.linspace(ye - .01, yd, 7)] + [q[:2] for q in ring(1.288, zb, .026)[1:]]
    S.grid([[(x, y, rz(min(abs(x), 1.298), y) - .03) for x, y in path], [(x, y, max(Z0 + .004, rz(min(abs(x), 1.298), y) + .014)) for x, y in path]], RUBBER, flip=not fl)
    return P.make(), S.make()


fairing(1)
fairing(-1)

# low lip that joins the two shoulders in front of the well
P = Part("Cowl_Lip", 40)
rows = []
for x in np.linspace(-.452, .452, 9):
    b = cap_z(x, -5.42)
    t = 3.013
    rows.append([(x, -5.4232, b - .012), (x, -5.4220, t - .004), (x, -5.4180, t), (x, -5.390, t), (x, -5.3855, t - .004), (x, -5.3845, b - .012)])
P.grid(rows, PAINT)
P.make()


# ---------------------------------------------------------------- roof skin
TAIL_SEAM, LAP = 5.588, .034  # behind the seam the tail part rolls its own edge over, and the roof laps onto it


def tail_edge(x):
    """Rear edge of the roof: the body outline moved in by LAP."""
    y = 5.95
    for _ in range(12):
        o = skin.plan(min(rz(x, y), 2.98))
        o = o[(o[:, 0] > -.2) & (o[:, 1] > 5.3)]
        o = o[np.argsort(o[:, 1] - 3 * o[:, 0])]
        t = np.gradient(o, axis=0)
        n = np.column_stack([t[:, 1], -t[:, 0]]) / np.linalg.norm(t, axis=1)[:, None]
        if n[-1][1] > 0 or n[0][0] > 0:
            n = -n
        o = o + n * LAP
        k = np.argsort(o[:, 0])
        y = float(np.interp(x, o[k, 0], o[k, 1]))
    return y


EDGE = [1.235, 1.262, 1.284, 1.287, 1.2955, 1.298, 1.298]
XS = [0, .35, .66, .80, .885, 1.1] + EDGE
XF = [0, .35, .66, .80, .885, .96, 1.03, 1.10, 1.155, 1.20] + EDGE
RAIL = {1.235: 2.836, 1.262: 2.838, 1.284: 2.838, 1.287: 2.8445, 1.2955: 2.8455}


def skin_pt(X, i, y):
    x, k = X[i], len(X)
    if i == k - 1:
        return x, y, 2.830
    plain = rz(x, y) if i < k - 2 else 2.8315
    if y < -3.80:  # hidden under the shoulder piece
        return (x - (.022 if x > 1.23 else 0), y, plain - (.012 if x > .9 else 0))
    return x, y, RAIL.get(x, 2.8432 if i == k - 2 else plain)


both = lambda h: [(-a, b, c) for a, b, c in h[:0:-1]] + h
P = Part("Skin", 40)
for X, Y in ((XS, (-4.9475, -4.9455, -4.2, -3.801, -3.799, .7, 5.12)), (XF, (5.12, 5.40, TAIL_SEAM))):
    rows = []
    for y in Y:
        d = .008 if y == -4.9475 else 0
        rows.append(both([(a, b, c - d) for a, b, c in (skin_pt(X, i, y) for i in range(len(X)))]))
    P.grid(rows, PAINT, uv=[[(p[0], p[1]) for p in r] for r in rows])
XT = [0, .35, .66, .80, .885, .96, 1.03, 1.10, 1.155, 1.20, 1.235, 1.252, 1.261]
rows = []
for t in (0, .4, .8, 1.0):
    rows.append(both([(x, y, rz(x, y) - .004 * t ** 3) for x in XT for y in [lerp(TAIL_SEAM + .0005, tail_edge(x), t)]]))
rows.append([(a, b - .002, c - .012) for a, b, c in rows[-1]])
P.grid(rows, PAINT, uv=[[(p[0], p[1]) for p in r] for r in rows])
for k, fl in ((0, True), (-1, False)):  # side lips of the tail panel
    e = [r[k] for r in rows[:-1]]
    P.grid([e, [(a * .9985, b, c - .012) for a, b, c in e]], PAINT, flip=fl)
P.make()


# ---------------------------------------------------------------- pressed louvres, bolts
def louvre(P, a, b, at, z, mat, axis="x", w=.030, hood=.024, h=.010, face=1):
    """A pressed louvre: dark opening, sloped hood, closed ends. Long way on `axis` from a to b."""
    q = (lambda s, t, k: (s, at + face * t, z + k)) if axis == "x" else (lambda s, t, k: (at + face * t, s, z + k))
    fl = (axis == "x") != (face > 0)
    P.poly([q(a, 0, .0010), q(b, 0, .0010), q(b, w, .0010), q(a, w, .0010)], BLACK, flip=fl)
    lip = w - .005
    P.poly([q(a, lip, h), q(b, lip, h), q(b, w + hood, .0004), q(a, w + hood, .0004)], mat, flip=fl)
    P.poly([q(a, lip, h), q(a, w + hood, .0004), q(a, lip, .0004)], mat, flip=fl)
    P.poly([q(b, lip, h), q(b, lip, .0004), q(b, w + hood, .0004)], mat, flip=fl)


def bolt(P, x, y, z, r=.009, h=.006, mat=STEEL):
    P.lathe([(r * 1.12, -.001), (r, h)], (x, y, z), mat, 6)


def pieces(a, b, n, gap):
    s = (b - a - gap * (n - 1)) / n
    return [(a + i * (s + gap), a + i * (s + gap) + s) for i in range(n)]


# ---------------------------------------------------------------- air-conditioner unit
AX, AY = .666, (-4.32, -1.80)
FY = [-3.035, -2.690, -2.345, -2.000]
P = Part("AC_Unit", 30)
R4 = (.012, .012, .09, .09)
body = lambda i: rrect((-AX, AX), AY, R4, 3, i)
lp = lambda i, z: [(*p, z) for p in body(i)]
P.loops([lp(.004, 3.044), lp(0, 3.048), lp(0, 3.176), lp(.003, 3.179), lp(.016, 3.179)], UNIT, cap1=False)
P.loops([lp(.016, 3.178), lp(.016, 3.190)], BLACK, cap1=False)
lid = [lp(.012, 3.187), lp(-.003, 3.187), lp(-.006, 3.190), lp(-.006, 3.226), lp(-.004, 3.2305), lp(0, 3.232)]
P.loops(lid, UNIT, cap1=False)
# lid top with four real fan openings
bm = bmesh.new()
edges = []
RF, NF = .135, 15
circ = lambda y, r, z: [(r * math.cos(a), y + r * math.sin(a), z) for a in np.linspace(0, 2 * math.pi, NF, endpoint=False)]
for loop in [lid[-1]] + [circ(y, RF, 3.232) for y in FY]:
    vs = [bm.verts.new(p) for p in loop]
    edges += [bm.edges.new((vs[i], vs[(i + 1) % len(vs)])) for i in range(len(vs))]
bmesh.ops.triangle_fill(bm, use_beauty=True, edges=edges, normal=(0, 0, 1))
for f in bm.faces:
    c = f.calc_center_median()
    if any(math.hypot(c.x, c.y - y) < RF * .9 for y in FY):
        continue
    pts = [tuple(v.co) for v in f.verts]
    P.poly(pts, UNIT, flip=f.normal.z < 0)
bm.free()
for y in FY:
    P.grid([circ(y, RF, 3.232), circ(y, RF - .004, 3.226), circ(y, RF - .006, 3.180)], lambda i, j: UNIT if i == 0 else BLACK, close=True)
    P.poly(circ(y, RF - .006, 3.180), BLACK)
for y in np.linspace(-4.225, -3.345, 13):
    for a, b in pieces(-.53, .53, 3, .03):
        louvre(P, a, b, y - .02, 3.232, UNIT)
for x in (-.515, -.430, -.345, -.260, .240, .325, .410, .495):
    for a, b in pieces(-3.19, -1.93, 4, .03):
        louvre(P, a, b, x + .01, 3.232, UNIT, "y", face=-1)
for x, y in [(sx * .64, y) for sx in (-1, 1) for y in (-4.27, -3.30, -2.45)] + [(sx * .22, -4.293) for sx in (-1, 1)]:
    bolt(P, x, y, 3.232, .008, .008)
for x in (-.45, 0, .45):  # quarter-turn latches on the front face
    P.lathe([(.011, 0), (.011, .003), (.008, .005)], (x, AY[0] - 0, 3.158), STEEL, 8, (0, -1, 0))
for sx in (-1, 1):  # feet
    for y in (-4.1, -3.05, -2.05):
        P.box(sorted((sx * .655, sx * .715)), (y - .05, y + .05), (3.0, 3.052), DARK, .003, 0, 1)
P.make()

# one fan, used four times
P = Part("AC_Fan", 40)
P.lathe([(.040, 0), (.038, .024)], (0, 0, 0), BLACK, 10)
for k in range(6):
    a = k * math.pi / 3
    e = lambda r, t, z: (r * math.cos(a + t), r * math.sin(a + t), z)
    b = [e(.036, -.35, .004), e(.120, -.16, .003), e(.120, .30, .016), e(.036, .35, .020)]
    P.poly(b, DARK)
    P.poly([(x, y, z - .0012) for x, y, z in b], DARK, flip=True)
for r in (.066, .104):
    g = lambda q, z: [(q * math.cos(t), q * math.sin(t), z) for t in np.linspace(0, 2 * math.pi, 16, endpoint=False)]
    P.grid([g(r + .0025, .040), g(r - .0025, .040)], STEEL, close=True)
for k in range(4):
    a = k * math.pi / 2 + .5
    c, s = math.cos(a), math.sin(a)
    q = lambda r, w: (r * c - w * s, r * s + w * c, .0415)
    P.poly([q(.0, -.003), q(.134, -.003), q(.134, .003), q(.0, .003)], STEEL)
o = P.make()
o.location = (0, FY[0], 3.182)
for i, y in enumerate(FY[1:]):
    copy(o, f"AC_Fan_{i + 2}", (0, y, 3.182))

# covers between the unit and the fairings, with the antenna shelf on the street side
P = Part("Side_Covers", 32)
for sx, y0 in ((1, -4.395), (-1, -3.30)):
    X = sorted((sx * .676, sx * (XIN - .002)))
    lift = lambda x: .022 * (abs(x) - .676) / .207
    P.box(X, (y0, -1.72), (3.0, 3.186), UNIT, .004, .003, 1, tilt=lambda x, y, z: (x, y, z + (lift(x) if z > 3.1 else 0)))
    for y in np.linspace(y0 + .12, -1.85, 5):
        bolt(P, sx * .855, float(y), 3.186 + lift(.855), .007, .005)
P.make()

# ---------------------------------------------------------------- energy-storage cover, fan bay, louvred cover
P = Part("Battery_Cover", 30)
LX, LY = .690, (-1.30, 1.02)
o4 = lambda i, z: [(*p, z) for p in rrect((-LX, LX), LY, .035, 3, i)]
P.loops([o4(.010, 3.05), o4(.010, 3.188)], BLACK, cap1=False)
P.loops([o4(.006, 3.112), o4(0, 3.112), o4(0, 3.206), o4(.0022, 3.2125), o4(.007, 3.215)], WHITE)
for sx in (-1, 1):
    P.box(sorted((sx * .686, sx * (XIN - .002))), (-.58, .22), (3.02, 3.203), WHITE, .006, .003, 1)
    for y in (-.50, .14):
        bolt(P, sx * .845, y, 3.203, .008, .006)
for x in (-.655, .655):
    for y in np.linspace(-1.22, .94, 6):
        if not -.65 < y < .25:
            bolt(P, x, float(y), 3.215, .008, .005)
for y in (-1.262, .982):
    for x in (-.42, 0, .42):
        bolt(P, x, y, 3.215, .008, .005)
P.make()

P = Part("Lifting_Eye", 45)  # four lifting eyes on the cover
P.lathe([(.030, 0), (.028, .005), (.013, .014)], (0, 0, 0), DARK, 8)
P.tube([(0, .020 * math.cos(t), .034 + .020 * math.sin(t)) for t in np.linspace(-math.pi / 2, 1.5 * math.pi, 9)], .006, DARK, 4, False)
o = P.make()
o.location = (.53, -.78, 3.215)
for i, (x, y) in enumerate(((-.53, -.78), (.53, .48), (-.53, .48))):
    copy(o, f"Lifting_Eye_{i + 2}", (x, y, 3.215))

P = Part("Fan_Bay", 34)
P.box((-.882, .882), (1.035, 1.815), (3.0, 3.046), DARK, .002, 0, 1)
for sx in (-1, 1):  # bracing angles across the bay
    P.box(sorted((sx * .74, sx * .77)), (1.03, 1.82), (3.04, 3.165), DARK, .002, .001, 1)
P.box((-.76, .76), (1.44, 1.47), (3.10, 3.13), DARK, .002, .001, 1)
P.tube([(.84, 1.06, 3.07), (.80, 1.16, 3.13), (.66, 1.26, 3.17), (.58, 1.42, 3.15), (.62, 1.62, 3.10), (.80, 1.76, 3.07)], .017, RUBBER, 6)
P.tube([(-.84, 1.10, 3.07), (-.72, 1.18, 3.12), (-.60, 1.20, 3.15), (-.50, 1.27, 3.14)], .011, RUBBER, 5)
P.tube([(-.05, 1.06, 3.08), (.12, 1.10, 3.13), (.30, 1.16, 3.15), (.52, 1.20, 3.16), (.60, 1.32, 3.17)], .013, RUBBER, 5)
P.make()

P = Part("Cooling_Fan", 40)  # four electric fans seen from above in the 8851 photo and in profile in photo C
P.lathe([(.139, 0), (.139, .060), (.128, .064), (.126, .022)], (0, 0, 0), FAN, 15, cap1=False)
P.lathe([(.1265, .023), (.05, .024)], (0, 0, 0), BLACK, 15, cap1=False)
P.lathe([(.070, .022), (.069, .069), (.054, .073), (.053, .099), (.046, .104)], (0, 0, 0), FAN, 10)
for k in range(5):
    a = 2 * math.pi * k / 5
    e = lambda r, t, z: (r * math.cos(a + t), r * math.sin(a + t), z)
    b = [e(.066, -.22, .030), e(.125, .05, .028), e(.125, .62, .052), e(.066, .36, .056)]
    P.poly(b, FAN)
    P.poly([(x, y, z - .0015) for x, y, z in b], FAN, flip=True)
    if k % 2 == 0:
        c, n = math.cos(a - .3), math.sin(a - .3)
        q = lambda r, w, z: (r * c - w * n, r * n + w * c, z)
        P.grid([[q(.064, -.007, .054), q(.130, -.007, .054)], [q(.064, -.007, .066), q(.130, -.007, .063)], [q(.064, .007, .066), q(.130, .007, .063)], [q(.064, .007, .054), q(.130, .007, .054)]], FAN, flip=False)
o = P.make()
BAY = [(-.37, 1.30), (.10, 1.28), (-.24, 1.62), (.27, 1.60)]
o.location = (*BAY[0], 3.192)
for i, p in enumerate(BAY[1:]):
    copy(o, f"Cooling_Fan_{i + 2}", (*p, 3.192))
P = Part("Fan_Posts")
for x, y in BAY:
    P.box((x - .10, x + .10), (y - .10, y + .10), (3.04, 3.193), DARK, .01, 0, 1)
P.make()

P = Part("Louvred_Cover", 30)
P.box((-.881, .881), (1.82, 2.66), (3.0, 3.190), WHITE, .006, .004, 2)
for y in np.linspace(1.93, 2.50, 9):
    for a, b in pieces(-.52, .52, 3, .03):
        louvre(P, a, b, float(y) - .02, 3.190, WHITE)
for x in (-.84, -.62, .62, .84):
    for y in (1.86, 2.62):
        bolt(P, x, y, 3.190, .008, .005)
P.make()


# ---------------------------------------------------------------- hatches with walkway strips
def strip(P, a, b, w=.034, at=(0, 1), h=.0035):
    a, b = np.array(a, float), np.array(b, float)
    n = np.array([a[1] - b[1], b[0] - a[0]]) / np.linalg.norm(b - a) * w / 2
    L = []
    for t in at:
        p = a + (b - a) * t
        L.append([(*(p + k * n), cap_z(*(p + k * n)) + dz) for k, dz in ((-1, -.006), (-1, h), (1, h), (1, -.006))])
    P.grid(L, GRIP)
    P.poly(L[0], GRIP, flip=True)
    P.poly(L[-1], GRIP)


P = Part("Walkway_Strips", 30)
for x in (.42, .505, .59, .675):
    for sx in (-1, 1):
        strip(P, (sx * x, -5.33), (sx * x, -4.40), at=(0, .14, .28, .42, 1), h=.0055)
for y in (-4.70, -4.62, -4.54, -4.46):
    strip(P, (.36, y), (-.36, y), at=(0, .5, 1))
for x in (.42, .52, .62, .72, .82):
    for sx in (-1, 1):
        strip(P, (sx * x, 3.20 if x < .6 else 2.90), (sx * x, 4.47))
for y in (2.87, 2.945, 3.02, 3.095):
    strip(P, (.585, y), (-.585, y), at=(0, .5, 1))
rm = lambda i, h: [(x, y, rz(x, y) + h) for x, y in rrect((-.385, .385), (3.235, 3.60), .012, 1, i)]
P.loops([rm(0, -.004), rm(0, .0025), rm(.002, .0035)], MAT)
P.make()

HS = .29
P = Part("Hatch_Frame", 32)  # height 0 is the roof under the hatch centre
f = lambda h, z, r=.05: [(x, y, z) for x, y in rrect((-h, h), (-h, h), r, 3)]
P.loops([f(HS + .045, -.045, .06), f(HS + .045, .005, .06), f(HS + .010, .007), f(HS + .003, .040), f(HS - .001, .043), f(HS - .020, .043), f(HS - .022, .010)], PLASTIC, cap1=False)
P.poly(f(HS - .022, .010), BLACK)
for a in range(4):
    for t in (-.17, .17):
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][a]
        P.lathe([(.0075, -.001), (.0065, .004)], (c * (HS + .030) - s * t, s * (HS + .030) + c * t, .0055), STEEL, 5)
frame = P.make()
P = Part("Hatch_Lid", 32)
P.loops([f(HS + .006, .008, .06), f(HS + .017, .006, .065), f(HS + .019, -.019, .066), f(HS + .022, .006, .068), f(HS + .016, .021, .066), f(HS + .002, .029, .06), f(HS - .045, .033, .05), f(HS - .060, .041, .045)], PLASTIC)
P.poly(f(HS + .006, .008, .06), BLACK, flip=True)
P.box((-.07, .07), (-HS - .040, -HS - .016), (-.016, .008), BLACK, .004, .002, 1, base=True)
lidm = P.make()
FH, RH = (0, -5.03), (0, 3.92)
frame.location = (*RH, rz(*RH))
lidm.location = (*FH, rz(*FH) - .010)
P = Part("Hatch_Flange_Front", 32)
P.loops([[(FH[0] + x, FH[1] + y, rz(FH[0] + x, FH[1] + y) + z) for x, y, _ in f(h, 0, .06)] for h, z in ((HS + .055, -.006), (HS + .055, .004), (HS + .010, .005))], PLASTIC, cap1=False)
P.make()
copy(lidm, "Hatch_Lid_Rear", (*RH, rz(*RH) + .165))  # raised for air, as in photo C and the 8851 photo
P = Part("Hatch_Lift", 32)
z = rz(*RH)
for sx in (-1, 1):
    for sy in (-1, 1):
        P.tube([(RH[0] + sx * .20, RH[1] + sy * .255, z + .02), (RH[0] + sx * .20, RH[1] + sy * .235, z + .10), (RH[0] + sx * .20, RH[1] + sy * .255, z + .176)], .007, STEEL, 5)
P.make()

# ---------------------------------------------------------------- rear roof: access plate, engine-bay air outlet
P = Part("Rear_Plate", 30)
zz = lambda x, y: rz(x, y)
P.box((-.64, .64), (4.52, 5.27), (0, .006), ALU, .02, .0015, 2, tilt=lambda x, y, z: (x, y, zz(x, y) + (z if z > .003 else -.004)))
for x in (-.60, -.2, .2, .60):
    for y in (4.56, 5.23):
        bolt(P, x, y, zz(x, y) + .006, .007, .004)
P.make()

P = Part("Air_Outlet", 30)
O = (-.61, .61), (5.415, 5.775)
rr = lambda i, h: [(x, y, rz(x, y) + h) for x, y in rrect(*O, .025, 2, i)]
P.loops([rr(-.018, -.01), rr(-.018, .004), rr(-.002, .006), rr(.002, .027), rr(.006, .030), rr(.016, .030), rr(.018, .026), rr(.018, .002)], PAINT, cap1=False)
P.poly(rr(.018, .002), BLACK)
P.box((-.64, .64), (5.305, 5.392), (0, .014), PAINT, .004, .002, 1, tilt=lambda x, y, z: (x, y, rz(x, y) + (z if z > .003 else -.004)))
P.poly([(x, y, rz(x, y) + .0012) for x, y in ((-.63, 5.391), (.63, 5.391), (.63, 5.394), (-.63, 5.394))], BLACK)
for y in np.linspace(5.47, 5.705, 5):
    s = [(-.592, .592)]
    for a, b in s:
        q = [(x, y + dy, rz(x, y) + h) for x, dy, h in ((a, 0, .006), (b, 0, .006), (b, .030, .0245), (a, .030, .0245))]
        P.poly(q, BLACK)
        P.poly([(x, yy + .002, zq - .0015) for x, yy, zq in q], BLACK, flip=True)
for x in (-.2, .2):
    P.box((x - .004, x + .004), (5.435, 5.755), (0, .026), BLACK, .001, 0, 1, tilt=lambda a, b, c: (a, b, rz(a, b) + c))
P.make()

# ---------------------------------------------------------------- antennas on the street-side cover (three-photo fix)
P = Part("Antennas", 40)
sh = lambda x: 3.186 + .022 * (x - .676) / .207
X = .772
P.lathe([(.098, -.006), (.098, .006), (.092, .020), (.080, .062), (.072, .077), (.050, .086)], (X, -4.10, sh(X)), PLASTIC, 14)
P.lathe([(.056, -.006), (.056, .010), (.050, .022), (.036, .070), (.025, .099), (.010, .114)], (X, -3.06, sh(X)), PLASTIC, 12)
for y in (-2.565, -2.300):
    P.lathe([(.053, -.006), (.052, .008), (.049, .074), (.043, .087), (.030, .091)], (X, y, sh(X)), PLASTIC, 12)
P.tube([(X + .055, -4.02, sh(X) + .012), (X + .08, -3.80, sh(X) + .012), (X + .07, -3.40, sh(X) + .011), (X + .03, -3.12, sh(X) + .012)], .005, RUBBER, 4)
P.tube([(X - .02, -3.0, sh(X) + .009), (X - .055, -2.85, sh(X) + .007), (X - .03, -2.62, sh(X) + .009)], .005, RUBBER, 4)
P.make()

# ---------------------------------------------------------------- lamp and camera box on the cap (photo D)
P = Part("Camera_Box", 32)
cx, cy = .43, -5.655
P.box((cx - .092, cx + .092), (cy - .075, cy + .06), (2.76, 2.925), UNIT, .008, .003, 1)
for sx in (-1, 1):
    P.box((cx + sx * .079 - .003, cx + sx * .079 + .003), (cy - .035, cy - .005), (2.915, 2.985), BLACK, .001, 0, 1)
tl = lambda x, y, z: (x, cy - .02 + (y - cy + .02) * math.cos(.12) + (z - 3.0) * math.sin(.12), 2.972 - (y - cy + .02) * math.sin(.12) + (z - 3.0) * math.cos(.12))
P.box((cx - .074, cx + .074), (cy - .055, cy + .025), (2.960, 3.052), BLACK, .010, .008, 1, base=True, tilt=tl)
fq = lambda i, d: [tl(cx + a, cy - .055 - d, 3.006 + b) for a, b in ((-.064 + i, -.034 + i), (.064 - i, -.034 + i), (.064 - i, .034 - i), (-.064 + i, .034 - i))]
P.grid([fq(0, 0), fq(0, .006), fq(.008, .006), fq(.012, .002)], BLACK, close=True)
P.poly(fq(.012, .002), mats.get("VehicleLampReflector"))
P.poly(fq(.0085, .0045), LENS)
P.make()

# ---------------------------------------------------------------- exhaust outlet, street-side tail (photos C and E)
P = Part("Exhaust", 40)
ex, ey = 1.03, 5.752
z0 = rz(ex, ey)
P.lathe([(.090, -.03), (.088, .004), (.060, .006), (.053, .020)], (ex, ey, z0), RUBBER, 14, cap1=False)
d = np.array([.89, .456])
cen, rad = [], []
for t in np.linspace(0, 1, 8):
    a = math.radians(80 * smooth(.0, .9, t))
    cen.append((t, a))
EL = .150
pts, s = [], np.array([0., 0.])
prev = 0
for t, a in cen:
    s = s + (t - prev) * EL * np.array([math.sin(a), math.cos(a)])
    prev = t
    pts.append(s.copy())
loops_o, loops_i = [], []
for k, ((t, a), (u, h)) in enumerate(zip(cen, pts)):
    r = lerp(.041, .047, t)
    cut = max(0, t - .55) / .45  # mouth cut back underneath, so the upper edge overhangs like a rain lip
    lo, li = [], []
    for b in np.linspace(0, 2 * math.pi, 14, endpoint=False):
        for rr2, L in ((r, lo), (r - .0025, li)):
            up, lat = rr2 * math.cos(b), rr2 * math.sin(b)
            back = cut * (.040 * (1 - math.cos(b)) - .012)
            uu = u - up * math.cos(a) - back * math.sin(a)
            hh = h + up * math.sin(a) - back * math.cos(a)
            L.append((ex + d[0] * uu - d[1] * lat, ey + d[1] * uu + d[0] * lat, z0 - .015 + hh))
    loops_o.append(lo)
    loops_i.append(li)
P.grid(loops_o, PIPE, close=True)
P.grid([loops_o[-1], loops_i[-1]], PIPE, close=True)
P.grid(loops_i[:3:-1], SOOT, close=True)
P.poly(loops_i[4], SOOT)
P.make()

dg = bpy.context.evaluated_depsgraph_get()
for o in COL.objects:
    o.data.calc_loop_triangles()
    print("TRI", len(o.data.loop_triangles), o.name)

args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
stage.save_part("roof")
OUT = ROOT / "renders/roof"
if args:
    others = [p.stem for p in (ROOT / "parts").glob("*.blend") if p.stem != "roof"] if "full" in args else []
    if others:
        stage.load(*others)
SH = {
    "top": ((-.5, -1.2, 16), (0, 0, 3), 13.2, (1900, 520)),
    "drone": ((7.6, -11.5, 10.5), (.1, -.4, 3.0), 10.5, (1600, 1100)),
    "well": ((2.6, -8.2, 5.2), (.1, -3.6, 3.1), 3.6, (1600, 1100)),
    "bay": ((2.2, -1.6, 5.0), (0, 1.3, 3.1), 3.0, (1600, 1100)),
    "rear": ((-2.6, 8.6, 5.0), (0, 4.9, 3.0), 3.4, (1600, 1100)),
    "sh": ((3.2, -7.0, 3.6), (1.1, -4.6, 3.05), 2.4, (1600, 1000)),
    "gap": ((2.6, -4.6, 2.9), (1.29, -3.6, 2.9), 1.0, (1600, 1000)),
    "horn": ((3.0, 7.4, 3.5), (1.1, 5.6, 3.02), 1.2, (1600, 1000)),
    "hatch": ((1.5, 2.6, 4.2), (0, 3.9, 3.1), 1.7, (1600, 1000)),
}
for a in args:
    if a in "ABCDE":
        stage.photo(a, OUT / f"_{a}.png", samples=24)
    elif a in SH:
        stage.street(-48, 40)
        e, t, w, res = SH[a]
        stage.look(OUT / f"_{a}.png", e, t, w, 32, res)
