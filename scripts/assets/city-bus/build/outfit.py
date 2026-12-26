"""outfit: the bolt-on equipment. Folded bike rack, both outside mirrors, camera pod, speaker, band lamps, small hardware, plate.

  Blender -b --factory-startup --python build/outfit.py [-- shots]
Positions were measured in the solved photos (A 8628, B 8630, C 8846, D 8749); see reports/outfit.md for the pixels.
The bike rack is the wide-frame type of buses 8749 and 8846. The mirror angles are solved from the driver's eye, not typed in.
"""
import sys
from math import atan2, cos, degrees, pi, radians, sin
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

stage.new()
COL = bpy.data.collections.new("outfit")
bpy.context.scene.collection.children.link(COL)
A = np.array
X, Y, Z = A([1.0, 0, 0]), A([0, 1.0, 0]), A([0.0, 0, 1])


def unit(v):
    v = A(v, float)
    return v / np.linalg.norm(v)


# ---------------------------------------------------------------- mesh kit
class Kit:
    """Collects pieces of one mesh. Every piece brings its UV islands in metres; finish() packs them at one density."""

    def __init__(s, name):
        s.name, s.v, s.f, s.uv, s.isl, s.mi, s.grp, s.mats, s.n, s.g = name, [], [], [], [], [], [], [], 0, 0

    def add(s, verts, faces, uvs, isl, grp, mat, flip=None):
        """verts Nx3; faces index lists; uvs per face corner; isl and grp are per-face local ids."""
        verts = A(verts, float)
        if flip is None:  # outward by signed volume
            c = verts.mean(0)
            vol = 0.0
            for f in faces:
                p = verts[list(f)] - c
                for i in range(1, len(f) - 1):
                    vol += p[0] @ np.cross(p[i], p[i + 1])
            flip = vol < 0
        if mat not in s.mats:
            s.mats.append(mat)
        o = len(s.v)
        s.v += verts.tolist()
        for f, u, i, g in zip(faces, uvs, isl, grp):
            f, u = list(f), [tuple(map(float, q)) for q in u]
            if flip:
                f, u = f[::-1], u[::-1]
            s.f.append([o + k for k in f])
            s.uv.append(u)
            s.isl.append(s.n + i)
            s.grp.append(s.g + g)
            s.mi.append(s.mats.index(mat))
        s.n += max(isl) + 1
        s.g += max(grp) + 1

    def loft(s, rings, mat, close=True, cap0=None, cap1=None, loop=False, flat=None, sharp_caps=True, cut=.5, sharp=False, flip=None):
        """Skin through rings of equal length. cap0 and cap1: 'n' for a flat end. flat: {band: (u axis, v axis)} for planar islands."""
        R = [A(r, float) for r in rings]
        n, m = len(R[0]), len(R)
        verts = np.vstack(R)
        per = np.mean([np.r_[0, np.cumsum(np.linalg.norm(np.roll(r, -1, 0) - r, axis=1))] for r in R], 0)
        faces, uvs, isl, grp = [], [], [], []
        run, k, planar = 0.0, 0, {}
        for j in range(m if loop else m - 1):
            q, r = R[j], R[(j + 1) % m]
            d = np.linalg.norm(r - q, axis=1).mean()
            if run + d > cut and run > 0:
                run, k = 0.0, k + 1
            for i in range(n if close else n - 1):
                a, b = i, (i + 1) % n
                faces.append((j * n + a, j * n + b, (j + 1) % m * n + b, (j + 1) % m * n + a))
                if flat and j in flat:
                    ax, ay = flat[j]
                    uvs.append([(p @ ax, p @ ay) for p in (q[a], q[b], r[b], r[a])])
                    isl.append(("p", id(ax)))
                else:
                    uvs.append([(run, per[i]), (run, per[i + 1]), (run + d, per[i + 1]), (run + d, per[i])])
                    isl.append(("s", k, i if sharp else 0))
                grp.append(1 + i if sharp else 0)
            run += d
        for cap, r, o in ((cap0, R[0], 0), (cap1, R[-1], (m - 1) * n)):
            if cap is None:
                continue
            e = unit(r[1] - r[0])
            nn = unit(sum(np.cross(r[i] - r[0], r[i + 1] - r[0]) for i in range(1, n - 1)))
            w = np.cross(nn, e)
            f = list(range(o, o + n))
            faces.append(f[::-1] if o == 0 else f)
            key = ("c", o)
            if flat and ((o == 0 and 0 in flat) or (o and m - 2 in flat)):
                ax, ay = flat[0 if o == 0 else m - 2]
                e, w, key = ax, ay, ("p", id(ax))
            uvs.append([(verts[i] @ e, verts[i] @ w) for i in faces[-1]])
            isl.append(key)
            grp.append((1000 + (o > 0)) if sharp_caps else 0)
        ids = {q: i for i, q in enumerate(dict.fromkeys(isl))}
        gs = {q: i for i, q in enumerate(dict.fromkeys(grp))}
        s.add(verts, faces, uvs, [ids[q] for q in isl], [gs[q] for q in grp], mat, flip)

    def sweep(s, path, section, mat, ref=None, loop=False, caps=True, scale=None, cut=.5, sharp=False):
        """Section (list of (a, b)) along a path. ref fixes the section's a direction; without it the frame is carried along."""
        P = A(path, float)
        n = len(P)
        t = np.array([unit((P[(i + 1) % n] - P[i - 1]) if loop or 0 < i < n - 1 else (P[1] - P[0] if i == 0 else P[-1] - P[-2])) for i in range(n)])
        rings, a = [], None
        for i in range(n):
            if ref is not None:
                a = unit(A(ref, float) - t[i] * (t[i] @ A(ref, float)))
            elif a is None:
                a = unit(np.cross(t[i], [0, 0, 1] if abs(t[i][2]) < .9 else [0, 1, 0]))
            else:
                a = unit(a - t[i] * (a @ t[i]))
            b = np.cross(t[i], a)
            k = 1.0 if scale is None else scale[i]
            # keep the width true where the path turns
            rings.append([P[i] + k * (p * a + q * b) for p, q in section])
        s.loft(rings, mat, loop=loop, cap0="n" if caps and not loop else None, cap1="n" if caps and not loop else None, cut=cut, sharp=sharp)

    def tube(s, path, r, mat, sides=8, **k):
        s.sweep(path, circle(r, sides), mat, **k)

    def plate(s, poly, origin, u, v, thick, mat, bevel=.0015, base=False, back=False):
        """Polygon in (u, v) extruded by thick along u x v, chamfered. base: sits on a wall, so no back face or back chamfer."""
        u, v = unit(u), unit(v)
        w, o, p = np.cross(u, v), A(origin, float), A(poly, float)
        if np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1]) < 0:
            p = p[::-1]
        ins = inset(p, bevel) if bevel else p
        at = lambda q, d: o + q[:, :1] * u + q[:, 1:] * v + d * w  # noqa: E731
        if bevel:
            rings = ([] if base or back else [at(ins, 0)]) + [at(p, 0 if base or back else bevel), at(p, thick - bevel), at(ins, thick)]
        else:
            rings = [at(p, 0), at(p, thick)]
        s.loft(rings, mat, cap0=None if base else "n", cap1="n", sharp_caps=not bevel, sharp=not bevel, flip=False)

    def lathe(s, prof, n, origin, axis, mat, ref=None, cap0=False, cap1=True, phase=0.0, sharp=False, sharp_caps=True):
        """Profile [(radius, along)] turned about an axis."""
        w = unit(axis)
        ref = (Z if abs(w[2]) < .8 else X) if ref is None else A(ref, float)
        a = unit(ref - w * (w @ ref))
        b = np.cross(w, a)
        n = n if n < 9 else round(n * 1.5)          # small nuts keep their flats
        an = phase + np.arange(n) * 2 * pi / n
        rings = [A(origin) + w * h + r * (np.cos(an)[:, None] * a + np.sin(an)[:, None] * b) for r, h in prof]
        s.loft(rings, mat, cap0="n" if cap0 else None, cap1="n" if cap1 else None, sharp=sharp, sharp_caps=sharp_caps, flip=False)

    def bolt(s, at, axis, r=.007, h=.005, mat=None):
        s.lathe([(r, -.001), (r * .88, h)], 6, at, axis, mat or STEEL)

    def finish(s, shared=False):
        # shelf packing of the islands, tall ones first
        box = {}
        for i, u in zip(s.isl, s.uv):
            q = A(u)
            lo, hi = box.get(i, (A([9e9, 9e9]), A([-9e9, -9e9])))
            box[i] = (np.minimum(lo, q.min(0)), np.maximum(hi, q.max(0)))
        items, gap = [], .004
        for i, (lo, hi) in box.items():
            w, h = hi - lo
            items.append((min(w, h), max(w, h), i, w < h))
        items.sort(reverse=True)
        area = sum((a + gap) * (b + gap) for a, b, *_ in items)
        W = max(area ** .5 * 1.08, max(b for _, b, *_ in items) + 2 * gap)
        pos, x, y, row = {}, gap, gap, 0.0
        for h, w, i, rot in items:
            if x + w + gap > W:
                x, y, row = gap, y + row + gap, 0.0
            pos[i] = (x, y, rot)
            x += w + gap
            row = max(row, h)
        S = max(W, y + row + gap)
        me = bpy.data.meshes.new(s.name)
        me.from_pydata(s.v, [], s.f)
        lay = me.uv_layers.new(name="UVMap")
        k = 0
        for u, i in zip(s.uv, s.isl):
            px, py, rot = pos[i]
            lo = box[i][0]
            for q in u:
                a, b = q[0] - lo[0], q[1] - lo[1]
                if rot:  # turn a quarter, keeping the hand
                    a, b = box[i][1][1] - lo[1] - b, a
                lay.data[k].uv = ((px + a) / S, (py + b) / S)
                k += 1
        for m in s.mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", s.mi)
        me.polygons.foreach_set("use_smooth", [True] * len(s.f))
        ed = {}
        for f, g in zip(s.f, s.grp):
            for a, b in zip(f, f[1:] + f[:1]):
                ed.setdefault((min(a, b), max(a, b)), set()).add(g)
        for e in me.edges:
            e.use_edge_sharp = len(ed[tuple(sorted(e.vertices))]) > 1
        me.validate(verbose=False)
        ob = bpy.data.objects.new(s.name, me)
        COL.objects.link(ob)
        mod = ob.modifiers.new("wn", "WEIGHTED_NORMAL")
        mod.keep_sharp, mod.weight = True, 100
        bpy.context.view_layer.objects.active = ob
        ob.select_set(True)
        bpy.ops.object.modifier_apply(modifier=mod.name)
        ob.select_set(False)
        return ob


def circle(r, n, phase=None):
    t = np.arange(n) * 2 * pi / n + (pi / n if phase is None else phase)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def rrect(w, h, r, k=3):
    out = []
    for cx, cy, a in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for t in np.linspace(a, a + 90, k + 1) if r else [a]:
            out.append((cx + r * cos(radians(t)), cy + r * sin(radians(t))))
    return A(out)


def rect(w, h):
    return A([(w / 2, h / 2), (-w / 2, h / 2), (-w / 2, -h / 2), (w / 2, -h / 2)])


def inset(p, d):
    """Move every edge of a counter-clockwise polygon inwards by d."""
    e = np.roll(p, -1, 0) - p
    n = np.column_stack([-e[:, 1], e[:, 0]]) / np.linalg.norm(e, axis=1)[:, None]
    m = np.roll(n, 1, 0)
    return p + (n + m) * (d / (1 + (n * m).sum(1)))[:, None]


def fillet(pts, r, seg=4):
    """Round the corners of a polyline; r is one radius or one per inner corner."""
    seg += 2
    P = [A(p, float) for p in pts]
    rs = [r] * (len(P) - 2) if np.isscalar(r) else r
    out = [P[0]]
    for i in range(1, len(P) - 1):
        a, b = unit(P[i - 1] - P[i]), unit(P[i + 1] - P[i])
        half = np.arccos(np.clip(a @ b, -1, 1)) / 2
        d = min(rs[i - 1] / np.tan(half), .49 * np.linalg.norm(P[i - 1] - P[i]) if i > 1 else 9, .49 * np.linalg.norm(P[i + 1] - P[i]) if i < len(P) - 2 else 9)
        rr = d * np.tan(half)
        c = P[i] + unit(a + b) * rr / np.sin(half)
        s, e = P[i] + a * d - c, P[i] + b * d - c
        ang = np.arccos(np.clip(unit(s) @ unit(e), -1, 1))
        for k in range(seg + 1):
            t = k / seg
            out.append(c + (np.sin((1 - t) * ang) * s + np.sin(t * ang) * e) / np.sin(ang))
    out.append(P[-1])
    return A(out)


def inst(ob, name, matrix):
    o = bpy.data.objects.new(name, ob.data)
    COL.objects.link(o)
    o.matrix_world = matrix
    return o


# ---------------------------------------------------------------- materials
PAINT = mats.paint()
RACK = mats.get("VehicleTrimSatin | rack powder coat", base=(.017, .017, .019), rough=.44)
ZINC = mats.get("VehicleSteel | zinc plated arm", base=(.55, .52, .45), rough=.46)
STEEL = mats.get("VehicleSteel")
DARK = mats.get("VehicleMetalDark | latch strap", base=(.10, .11, .13), rough=.24)
RUBBER = mats.get("VehicleRubberSeal")
SHELL = mats.get("VehicleTrimBlack | mirror shell", base=(.028, .029, .032), rough=.52)
ARM = mats.get("VehicleTrimSatin | mirror arm", base=(.03, .031, .035), rough=.38)
MIRROR = mats.get("VehicleMirror")
AMBER_LENS, AMBER = mats.get("VehicleIndicatorLens"), mats.get("VehicleIndicator")
REFLECT = mats.get("VehicleLampReflector")
HOLE = mats.get("VehicleSpeaker")
GLOSS = mats.get("VehicleTrimGloss")
PLATE = mats.get("VehicleLiveryWhite | plate blank", base=(.78, .78, .76), rough=.35)
YELLOW = mats.get("VehicleLiveryYellow | rack label")
BUTTON = mats.get("VehicleBrushed | door switch", base=(.50, .51, .52), rough=.36)

# ---------------------------------------------------------------- bike rack
UP = (-.324, .316)            # upright centres
YF, YB = -6.425, -6.391       # upright front and back
YT, RT = -6.312, .0095        # tray tubes: 19 mm
TOP, LOW, HALF = 1.130, .6915, .0425  # tray centre heights, half the tube spacing
YA = -6.277                   # support arms run between the trays and the hood
BASE = (-.346, .338)

k = Kit("BikeRack_Frame")
for x in UP:
    k.plate(A(rrect(.022, YB - YF, .004, 1)), (x, (YF + YB) / 2, .470), X, Y, 1.178 - .470, RACK, bevel=.003)
ui = (UP[0] + .0105, UP[1] - .0105)
k.plate(rect(ui[1] - ui[0], .038), (sum(ui) / 2, YF + .020, 1.157), X, Z, .016, RACK, bevel=.003)      # top cross plate
k.plate(rect(ui[1] - ui[0], .030), (sum(ui) / 2, YB - .004, .606), X, Z, .026, RACK, bevel=.003)       # lower cross member
# pivot base: a folded channel, cheeks round each upright, plate on the bumper, brackets under it
sec = A([(-6.512, .4045), (-6.512, .458), (-6.506, .458), (-6.506, .409), (-6.258, .409), (-6.258, .4025), (-6.510, .4025)])
k.plate(sec, (BASE[0] + .0062, 0, 0), Y, Z, BASE[1] - BASE[0] - .0124, RACK, bevel=0)
cheek = A([(-6.5135, .401), (-6.5135, .452), (-6.500, .463), (-6.440, .527), (-6.375, .527), (-6.310, .470), (-6.259, .470), (-6.259, .401)])
for x in (BASE[0], BASE[1] - .006, UP[0] + .0135, UP[1] - .0195):
    c = cheek if x in (BASE[0], BASE[1] - .006) else A([(-6.470, .4095), (-6.440, .527), (-6.375, .527), (-6.330, .4095)])
    k.plate(c, (x, 0, 0), Y, Z, .006, RACK, bevel=.0012 if c is cheek else 0)
k.plate(rrect(.712, .182, .012, 1), (-.004, -6.234, .459), X, Z, .0275, RACK, bevel=.003)              # bumper plate, 1 cm into the bumper face
for x in (-.165, .175):
    k.plate(A([(-6.263, .4095), (-6.263, .532), (-6.285, .532), (-6.440, .4095)]), (x, 0, 0), Y, Z, .006, RACK, bevel=0)
for x in (-.372, .356):
    k.plate(A([(-6.300, .335), (-6.335, .400), (-6.335, .470), (-6.300, .505), (-6.225, .505), (-6.225, .335)]), (x, 0, 0), Y, Z, .008, RACK, bevel=.0015)
    k.bolt((x + (.008 if x > 0 else 0), -6.300, .452), X * np.sign(x), .0085, .006)
for x, s in ((BASE[0], -1), (BASE[1], 1)):                                                            # pivot bolts
    k.lathe([(.0145, 0), (.0145, .0025)], 9, (x, -6.407, .497), X * s, STEEL, ref=Y)
    k.lathe([(.0095, .0025), (.0088, .0115)], 6, (x, -6.407, .497), X * s, STEEL, ref=Y)
for x in (-.285, .250):                                                                               # star knobs under the channel
    star = [(r * cos(t), r * sin(t)) for i in range(4) for r, t in ((.026, i * pi / 2 - .16), (.026, i * pi / 2 + .16), (.0105, i * pi / 2 + pi / 4))]
    k.plate(star, (x, -6.362, .383), X, Z, .010, STEEL, bevel=0)
    k.lathe([(.005, 0), (.005, .030)], 6, (x, -6.362, .383), Y, STEEL, cap1=False)
    k.plate(A([(-.019, .4025), (-.019, .366), (-.011, .357), (.011, .357), (.019, .366), (.019, .4025)]), (x, -6.334, 0), X, Z, .006, RACK, bevel=0)
# latch: rod, ferrule, cheeks, release arc, safety pin, D handle
RX, RY = -.009, -6.432
for x in (RX - .028, RX + .022):
    k.plate(A([(-6.449, .470), (-6.449, .560), (-6.435, .597), (-6.392, .597), (-6.378, .560), (-6.378, .470), (-6.395, .4095), (-6.430, .4095)]), (x, 0, 0), Y, Z, .006, RACK, bevel=0)
k.lathe([(.006, 0), (.006, .044)], 6, (RX - .022, -6.413, .497), X, STEEL, cap1=False)
k.lathe([(.0105, .617), (.0105, .638), (.0085, .644)], 8, (RX, RY, 0), Z, STEEL, sharp_caps=False)
k.plate(rect(.022, .018), (RX, RY, .580), X, Y, .038, RACK, bevel=0)                                  # block between the cheeks
k.lathe([(.0062, .640), (.0062, .996)], 8, (RX, RY, 0), Z, STEEL, cap1=False)
arc = fillet([(RX + .012, -6.438, .604), (RX + .008, -6.500, .600), (RX + .002, -6.5165, .424)], .075, 5)
k.sweep(arc, rect(.004, .011), DARK, ref=-Y + .3 * Z, sharp=False)
k.lathe([(.0085, 0), (.0085, .004), (.005, .0075)], 8, (RX + .002, -6.5180, .433), -Y, STEEL, sharp_caps=False)
k.tube(fillet([(.036, -6.452, .550), (.036, -6.452, .603), (.058, -6.452, .603)], .006, 2), .0028, STEEL, sides=5)
k.plate(rect(.026, .048), (.036, -6.439, .568), X, Y, .005, RACK, bevel=0)                             # lug that holds the pin
hx = .0555
yoke = fillet([(RX - hx, RY, 1.128), (RX - hx, RY, 1.062), (RX - .004, RY, 1.016)], .042, 4)
for s in (1, -1):
    k.tube([(RX + s * (p[0] - RX), p[1], p[2]) for p in yoke], .0064, RACK, sides=6, caps=False)
k.tube([(RX - hx - .006, RY, 1.127), (RX - .02, RY, 1.131), (RX + .02, RY, 1.131), (RX + hx + .006, RY, 1.127)], .0088, RACK, sides=8)
k.lathe([(.0098, .984), (.0108, .990), (.0150, 1.022), (.0120, 1.036)], 8, (RX, RY, 0), Z, RACK, cap0=True, sharp_caps=False)
k.plate(rect(.050, .021), (.153, -6.512, .431), X, Z, .0012, YELLOW, bevel=0, base=True)
k.finish()


def tray(name, x0, x1, zc, up, mid):
    """One wheel tray: a tube loop, bent straps that carry the trough, trough halves, straps to the uprights. up is +1 or -1."""
    k = Kit(name)
    a, b = x0 + RT + HALF, x1 - RT - HALF
    P = []
    for cx, t0 in ((b, -90), (a, 90)):
        P += [(cx + HALF * cos(radians(t)), YT, zc + HALF * sin(radians(t))) for t in np.linspace(t0, t0 + 180, 9)]
        P.append(((a + b) / 2, YT, zc + (HALF if t0 < 0 else -HALF)))
    k.tube(P, RT, RACK, loop=True, cut=.7, sides=7)
    yb = YT - .043
    for x in (x0 + .253, mid, x1 - .253):
        path = fillet([(x, YT - .002, zc + HALF - .004), (x, yb, zc + .022), (x, yb, zc - .022), (x, YT - .002, zc - HALF + .004)], .012, 1)
        k.sweep(path, rect(.004, .022), RACK, ref=Y, sharp=False)
    lip = [(-.0135, .009), (-.0135, .0015), (-.0115, 0), (.0115, 0), (.0135, .0015), (.0135, .009), (.0105, .0035), (-.0105, .0035)]
    for xa, xb, s in ((x0, UP[0] + .004, 1), (UP[1] - .004, x1, -1)):
        far, near = (xa, xb) if s > 0 else (xb, xa)
        # from the upright out to the loop end, where the trough curls back up into the bend
        path = [(near, yb - .0035, zc), (far + s * .080, yb - .0035, zc), (far + s * .016, YT - .012, zc)]
        k.sweep(path, [(q[1] - .004, q[0]) for q in lip], RACK, ref=Y, scale=[1, 1, .85], sharp=False, cut=.7)
    for x, s in ((UP[0], -1), (UP[1], 1)):
        for dz in (HALF, -HALF):
            path = [(x + s * .062, YT - RT + .004, zc + dz), (x + s * .046, YT - RT, zc + dz), (x + s * .004, YB - .0015, zc + dz)]
            k.sweep(path, rect(.0045, .020), RACK, ref=Y, sharp=True)
    return k.finish()


tray("BikeRack_TrayUpper", -.843, .785, TOP, 1, .232)
tray("BikeRack_TrayLower", -.807, .821, LOW, 1, .055)

# support arm, drawn from the tray's end (x inwards, z up from the tray centre); the upper tray's arm is the same part turned over
k = Kit("BikeRack_ArmLower")
za = .1215
k.tube(fillet([(.112, 0, za), (.086, 0, za), (-.017, 0, .022), (-.017, 0, -.045), (.056, 0, -.045)], [.022, .034, .034], 3), .0115, RUBBER, sides=7)
k.lathe([(.0078, .100), (.0078, .150)], 7, (0, 0, za), X, STEEL, cap1=False)
k.lathe([(.0112, .134), (.0115, .455)], 9, (0, 0, za), X, ZINC, cap0=True, cap1=False)
k.plate(rect(.034, .046), (.452, 0, za), Y, Z, .032, ZINC, bevel=.003)
k.lathe([(.0088, .484), (.0088, .588)], 8, (0, 0, za), X, ZINC, cap1=False)
k.lathe([(.0112, .586), (.0112, .600), (.009, .602)], 8, (0, 0, za), X, RACK, sharp_caps=False)
kx = .206
k.lathe([(.0275, .0085), (.0268, .0185)], 16, (kx, 0, za), -Y, ZINC)
link = [(kx + .0115 * cos(t), za + .0115 * sin(t)) for t in np.linspace(0, pi, 5)] + [(kx - .0155, HALF - .002), (kx + .0075, HALF - .002)]
k.plate(link, (0, -.0190, 0), X, Z, .0062, RACK, bevel=.001, back=True)
k.lathe([(.0090, 0), (.0072, .0062)], 7, (kx, -.0251, za), -Y, STEEL)
arm = k.finish()
arm.matrix_world = Matrix.Translation((-.807, YA, LOW))
inst(arm, "BikeRack_ArmUpper", Matrix.Translation((.785, YA, TOP)) @ Matrix.Rotation(pi, 4, "Y"))

# ---------------------------------------------------------------- mirrors
EYE = A([.62, -4.98, 1.72])
W, H, RC = .184, .368, .038           # head size
FW, FH, FV = .154, .204, .0555        # flat glass: width, height, centre height
CW, CH, CV, CR = .154, .108, -.1115, .30  # convex glass and its ball radius
SHAFT = A([0, .177, -.066])           # where the arm enters the head


def frame(yaw, pitch):
    """Head axes: n out of the glass, v up, u = v x n. yaw from straight back towards +X, pitch down."""
    n = A([sin(yaw) * cos(pitch), cos(yaw) * cos(pitch), -sin(pitch)])
    v = unit(Z - n * n[2])
    return np.cross(v, n), v, n


def bounce(p, n):
    d = unit(p - EYE)
    return d - 2 * (d @ n) * n


def aim(centre, side):
    """Turn the head so that the bus fills the inner fifth of the flat glass (its edge there is the tail corner, y 5.59)
    and the horizon lies 30 percent down from the top of the flat glass. centre is the middle of the head's body."""
    def miss(q):
        u, v, n = frame(*q)
        g = centre + .048 * n + FV * v
        inner = u if side > 0 else -u     # street: u points at the bus; curb: away from it
        p = g + inner * FW * .30          # a fifth in from the inner edge
        r = bounce(p, n)
        x = p[0] + r[0] * (5.59 - p[1]) / r[1]
        h = bounce(g + v * FH * .20, n)
        return A([x - side * 1.298, h[2] * 10])
    q = A([radians(-28 if side > 0 else 28), radians(7)])
    for _ in range(30):
        f = miss(q)
        J = np.column_stack([(miss(q + d) - f) / 1e-5 for d in (A([1e-5, 0]), A([0, 1e-5]))])
        q = q - np.linalg.solve(J, f)
    return q, miss(q)


HEADS = {"Curb": (A([-1.375, -6.290, 2.243]), -1), "Street": (A([1.436, -5.675, 2.078]), 1)}
POSE = {}
for name, (c, side) in HEADS.items():
    q, err = aim(c, side)
    u, v, n = frame(*q)
    o = c + .048 * n
    m = Matrix(np.vstack([np.column_stack([u, v, n, o]), [0, 0, 0, 1]]).tolist())
    POSE[name] = (m, u, v, n, o)
    g = o + FV * v
    a = g + bounce(g, n) * ((0 - g[2]) / bounce(g, n)[2]) if bounce(g, n)[2] < 0 else g + 50 * bounce(g, n)
    cg = o + CV * v
    r = bounce(cg, n)
    cgr = cg + r * (-cg[2] / r[2]) if r[2] < 0 else None
    print(f"AIM {name}: yaw {degrees(q[0]):.2f} deg from straight back towards +X, pitch {degrees(q[1]):.2f} deg down, residual {err.round(6).tolist()}, "
          f"glass centre {g.round(3).tolist()}, centre ray meets the ground at {a.round(2).tolist()}, convex centre ray at {None if cgr is None else cgr.round(2).tolist()}, "
          f"arm enters at {(o + SHAFT[0] * u + SHAFT[1] * v + SHAFT[2] * n).round(3).tolist()}", flush=True)


def outline(d=0.0):
    """Head outline: a barrel with round corners, inset by d. Extra points at the top middle take the arm socket."""
    w, h, r, out = W / 2 - d, H / 2 - d, max(RC - d, .010), []

    def corner(sx, sy, a0):
        for t in np.linspace(a0, a0 + 90, 6):
            out.append((sx * (w - r) + r * cos(radians(t)), sy * (h - r) + r * sin(radians(t))))
    out.append((w, 0))
    corner(1, 1, 0)
    out.extend([(.021, h), (0, h), (-.021, h)])
    corner(-1, 1, 90)
    out.append((-w, 0))
    corner(-1, -1, 180)
    out.append((0, -h))
    corner(1, -1, 270)
    p = A(out)
    return p + np.column_stack([np.sign(p[:, 0]) * .0055 * (1 - (p[:, 1] / h) ** 2), np.sign(p[:, 1]) * .0030 * (1 - (p[:, 0] / w) ** 2)])


k = Kit("Mirror_Curb_Head")
prof = [(.0110, -.0075), (.0085, .0025), (0, -.0012), (.0004, -.048), (.0055, -.066), (.0155, -.0815), (.0300, -.0915), (.0560, -.0970)]
rings = []
for j, (d, n) in enumerate(prof):
    p = outline(d)
    r = np.column_stack([p, np.full(len(p), n)])
    if n < -.05:  # the V-shaped socket where the arm goes in
        i = int(np.argmax((np.abs(p[:, 0]) < 1e-6) & (p[:, 1] > 0)))
        dip = {4: (.010, .010), 5: (.030, .024), 6: (.026, .026), 7: (.004, .010)}[j]
        r[i, 1] -= dip[0]
        r[i, 2] += dip[1]
    rings.append(r)
ax = (A([1.0, 0, 0]), A([0, 1.0, 0]))
k.loft(rings, SHELL, cap0="n", cap1="n", flat={4: ax, 5: ax, 6: ax}, sharp_caps=False)
for vv in (.052, -.030):                                                       # two screws in the back
    k.lathe([(.0062, 0), (.0048, .0030)], 7, (.004, vv, -.0966), (0, 0, -1), RACK, ref=(1, 0, 0), sharp_caps=False)
k.plate(rrect(.158, .0075, .002, 1), (0, -.0523, -.0080), X, Y, .0075, SHELL, bevel=.0015)  # bar between the two glasses
head = k.finish()
head.matrix_world = POSE["Curb"][0]
inst(head, "Mirror_Street_Head", POSE["Street"][0])

k = Kit("Mirror_Curb_Glass")
k.plate(rrect(FW, FH, .016, 3), (0, FV, -.0065), X, Y, .0045, MIRROR, bevel=.0012, base=True)
g = k.finish()
g.matrix_world = POSE["Curb"][0]
inst(g, "Mirror_Street_Glass", POSE["Street"][0])
k = Kit("Mirror_Curb_Convex")
p = rrect(CW, CH, .016, 2)
ball = lambda q: np.sqrt(CR ** 2 - (q ** 2).sum(-1)) - np.sqrt(CR ** 2 - (CW / 2) ** 2 - (CH / 2) ** 2)  # noqa: E731
rr = [np.column_stack([p, np.full(len(p), -.0065)])] + [np.column_stack([p * f, -.0060 + ball(p * f)]) for f in (1, .66, .30)]
axc = (A([1.0, 0, 0]), A([0, 1.0, 0]))
k.loft([r + A([0, CV, 0]) for r in rr], MIRROR, cap1="n", sharp_caps=False, flat={1: axc, 2: axc}, flip=False)
g = k.finish()
# exact ball normals, so the picture in the glass has no kinks at the mesh edges
me, mid = g.data, A([0, CV, -.0060 - np.sqrt(CR ** 2 - (CW / 2) ** 2 - (CH / 2) ** 2)])
ln = [tuple(q.vector) for q in me.corner_normals]
for f in me.polygons:
    if f.normal.z > .5:
        for i in f.loop_indices:
            ln[i] = tuple(unit(A(me.vertices[me.loops[i].vertex_index].co) - mid))
me.normals_split_custom_set(ln)
g.matrix_world = POSE["Curb"][0]
inst(g, "Mirror_Street_Convex", POSE["Street"][0])

# amber turn repeater on the outer edge: a clear amber bar over a lit strip in a bright tray
k = Kit("Mirror_Curb_Repeater")
vs = A([-.151, -.146, -.120, -.060, 0, .060, .120, .146, .151])


def edge(vv, n):
    """Outward position of the head's side at height vv and depth n."""
    d = np.interp(-n, [-q for _, q in prof[2:]], [q for q, _ in prof[2:]])
    o = outline(d)
    r = o[(o[:, 0] > 0)]
    i = np.argsort(r[:, 1])
    return float(np.interp(vv, r[i, 1], r[i, 0]))


def bar(ns, hs, shrink):
    out = []
    for vv in vs:
        e = .35 if abs(vv) > .15 else (.85 if abs(vv) > .14 else 1)
        vq = vv * shrink
        mid = (ns[0] + ns[-1]) / 2
        out.append([(edge(vq, mid + (n - mid) * e) + h * e, vq, mid + (n - mid) * e) for n, h in zip(ns, hs)])
    return out


k.loft(bar([-.0080, -.0105, -.0300, -.0500, -.0530], [-.0015, .0042, .0062, .0046, -.0015], 1), AMBER_LENS, close=False, cut=.7, flip=False)
k.loft(bar([-.0102, -.0500], [.0010, .0010], .99), REFLECT, close=False, cut=.7, flip=False)
k.loft(bar([-.0150, -.0300, -.0455], [.0022, .0036, .0022], .97), AMBER, close=False, cut=.7, flip=False)
rep = k.finish()
rep.matrix_world = POSE["Curb"][0]
inst(rep, "Mirror_Street_Repeater", POSE["Street"][0] @ Matrix.Rotation(pi, 4, "Z"))


def at(name, p):
    m, u, v, n, o = POSE[name]
    return o + p[0] * u + p[1] * v + p[2] * n


# curb arm: moulded pod on the band, plate, tube truss
k = Kit("Mirror_Curb_Arm")
YP = -5.829
st = [(-5.322, .003, .89), (-5.331, .012, .64), (-5.352, .020, .355), (-5.387, .030, .11), (-5.445, .038, 0), (-5.640, .063, 0), (-5.745, .078, 0), (-5.8225, .092, 0)]
rings = []
for y, out, sq in st:
    # the section is a D on the wall; it grows outwards and downwards towards the plate and its inner side follows the nose corner
    zt = np.interp(-y, [5.326, 5.50, 5.8225], [2.592, 2.586, 2.582])
    zb = np.interp(-y, [5.326, 5.52, 5.66, 5.745, 5.8225], [2.498, 2.482, 2.472, 2.452, 2.426])
    xb = np.interp(-y, [5.64, 5.745, 5.8225], [-1.2950, -1.2830, -1.2560])
    xt = np.interp(-y, [5.64, 5.745, 5.8225], [-1.2920, -1.2180, -1.3000])
    zm, hh = (zt + zb) / 2, (zt - zb) / 2 * (1 - sq * .9)
    e, ring = .62, []
    for a in np.linspace(-pi / 2, pi / 2, 9):
        z = zm + hh * np.sign(sin(a)) * abs(sin(a)) ** e
        xi = xb + (xt - xb) * (z - zb) / (zt - zb)
        ring.append((xi + (-1.298 - out - xi) * abs(cos(a)) ** e, y, z))
    rings.append(ring)
k.loft(rings, SHELL, cap1="n", cut=.7)
pl = A([(-1.392, 2.640), (-1.392, 2.470), (-1.384, 2.446), (-1.360, 2.428), (-1.312, 2.428), (-1.312, 2.622), (-1.326, 2.640)])
k.plate(pl, (0, -5.8215, 0), X, Z, .0075, ARM, bevel=.0012)
for x, z in ((-1.380, 2.628), (-1.330, 2.606), (-1.380, 2.548), (-1.326, 2.540), (-1.374, 2.456)):
    k.bolt((x, YP - .0003, z), -Y, .0065, .005, STEEL if z > 2.5 else ARM)
end = at("Curb", SHAFT - A([0, .058, 0]))
top_in = at("Curb", SHAFT + A([0, .070, 0]))
bend = A([-1.3930, -6.290, 2.541])
top = fillet([(-1.360, YP + .002, 2.613), (-1.3675, -5.955, 2.618), bend, end], [.10, .036], 4)
k.tube(top, .0105, ARM, sides=8, cut=.7)
low = fillet([(-1.360, YP + .002, 2.492), (-1.3805, -6.135, 2.486), (-1.3890, -6.222, 2.557)], .030, 3)
k.tube(low, .0088, ARM, sides=7, cut=.7)
for y, zl, zh in ((-5.925, 2.491, 2.616), (-6.057, 2.489, 2.594)):
    x = float(np.interp(-y, [5.829, 6.135], [-1.360, -1.3805]))
    k.tube([(x, y, zl), (x, y, zh)], .0056, ARM, sides=5, caps=False)
    k.lathe([(.0055, 0), (.0040, .003)], 6, (x, y, zl - .0092), -Z, STEEL, ref=X, sharp_caps=False)
k.lathe([(.0155, 0), (.0145, .014), (.0108, .030)], 10, at("Curb", SHAFT + A([0, -.016, 0])), unit(top_in - end), ARM, ref=X, cap1=False)
# heater and lamp cable from the arm to the nose corner
k.tube(fillet([(-1.367, -5.935, 2.484), (-1.338, -5.868, 2.402), (-1.312, -5.800, 2.366), (-1.286, -5.757, 2.386)], [.05, .025], 2), .0045, RUBBER, sides=5)
k.finish()

# street arm: folded bracket on the band, two tubes and a brace, clamp sleeve
k = Kit("Mirror_Street_Arm")
pl = A([(1.2965, 2.628), (1.372, 2.628), (1.377, 2.616), (1.377, 2.540), (1.352, 2.500), (1.326, 2.450), (1.2965, 2.446)])
k.plate(pl, (0, -5.6095, 0), X, Z, .0065, ARM, bevel=.0012)
k.plate(rrect(.086, .182, .006, 1), (1.2975, -5.5665, 2.537), Y, Z, .0055, ARM, bevel=.0012, base=True)
for y in (-5.545, -5.585):
    for z in (2.470, 2.604):
        k.bolt((1.303, y, z), X, .0070, .005)
for x, z in ((1.315, 2.590), (1.352, 2.588), (1.318, 2.500), (1.338, 2.528)):
    k.bolt((x, -5.6158, z), -Y, .0055, .0045)
e2 = at("Street", SHAFT - A([0, .058, 0]))
e1 = at("Street", SHAFT + A([0, .150, 0]))
yt = -5.6255
vert = unit(e1 - e2)
corner = A([1.4405, -5.648, 2.622])
k.tube(fillet([(1.306, yt, 2.612), (1.372, yt, 2.614), corner, e1, e2], [.05, .026, .10], 3), .0112, ARM, sides=8, cut=.7)
on = lambda z: corner + (e1 - corner) * (corner[2] - z) / (corner[2] - e1[2])  # noqa: E731
k.tube([(1.308, yt, 2.558), (1.380, yt, 2.558), on(2.552)], .0080, ARM, sides=7)
k.tube([(1.345, yt + .001, 2.522), (1.372, yt, 2.522), on(2.432)], .0065, ARM, sides=6)
s0 = at("Street", SHAFT + A([0, -.004, 0]))
k.lathe([(.0175, 0), (.0200, .004), (.0200, .118), (.0118, .124)], 11, s0, vert, ARM, ref=X, cap0=True, cap1=False, sharp_caps=False)
k.bolt(s0 + vert * .050 + unit(np.cross(vert, X)) * -.0195 * np.sign(np.cross(vert, X)[1]), (0, -1, 0), .0060, .006)
k.finish()

# ---------------------------------------------------------------- side hardware
k = Kit("CameraPod_Curb")
# corners triangulated from A, B and D: 8 cm out, front face leaning back, underside falling to the rear
body = {"wall": [(-1.2962, -4.602, 2.556), (-1.2962, -4.514, 2.515), (-1.2962, -4.486, 2.632), (-1.2962, -4.563, 2.636)],
        "out": [(-1.375, -4.612, 2.558), (-1.378, -4.532, 2.520), (-1.378, -4.503, 2.636), (-1.375, -4.568, 2.639)]}
w, o = A(body["wall"]), A(body["out"])


def cut_corners(q, c):
    out = []
    for i in range(4):
        out += [q[i] + unit(q[i - 1] - q[i]) * c, q[i] + unit(q[(i + 1) % 4] - q[i]) * c]
    return A(out)


r1 = cut_corners(o, .0035)
k.loft([cut_corners(w, .0035), r1 + (cut_corners(w, .0035) - r1) * .04, cut_corners(o + (o.mean(0) - o) * .05, .0035) - X * .0005], PAINT, cap1="n", sharp_caps=False)
rear = [w[1] + (o[1] - w[1]) * f + (w[2] - w[1]) * 0 for f in (.25, .85)]
fr = unit(np.cross(o[1] - w[1], w[2] - w[1]))
fr = fr if fr[1] > 0 else -fr
mid = (w[1] + w[2] + o[1] + o[2]) / 4
k.lathe([(.0240, -.002), (.0232, .0055), (.0185, .0020)], 16, mid, fr, RACK, cap1=False)
k.lathe([(.0190, .0015), (.0105, .0058)], 16, mid, fr, GLOSS, sharp_caps=False)
k.bolt((w[0] + o[0] + w[3] + o[3]) / 4 + A([-.012, -.0003, .010]), unit(np.cross(w[0] - o[0], o[3] - o[0]) * (-1 if np.cross(w[0] - o[0], o[3] - o[0])[1] > 0 else 1)), .0045, .003)
k.finish()

k = Kit("SpeakerGrille_Curb")
k.plate(rect(.166, .118), (-1.2962, -4.860, 2.634), -Y, Z, .0118, PAINT, bevel=.004, base=True)
for ring, m in ((0, 1), (.0135, 6), (.027, 12), (.0395, 18)):
    for i in range(m):
        t = 2 * pi * i / m + ring * 7
        k.lathe([(.0027, .0008)], 5, (-1.308, -4.860 + ring * cos(t), 2.632 + ring * sin(t)), -X, HOLE, ref=Y)
for y in (-4.934, -4.786):
    for z in (2.586, 2.682):
        k.lathe([(.0036, .0012)], 6, (-1.308, y, z), -X, STEEL, ref=Y)
k.finish()

k = Kit("BandLamp_Curb_Front")
# local: x along the bus, y up, z out of the wall
k.plate(rrect(.108, .043, .004, 1), (0, 0, -.0008), X, Y, .0178, AMBER_LENS, bevel=.0026, base=True)
k.plate(rect(.099, .034), (0, 0, -.0005), X, Y, .0020, REFLECT, bevel=0, base=True)
k.plate(rect(.095, .031), (0, 0, .0015), X, Y, .0080, AMBER, bevel=.004, base=True)
for x in (-.043, .043):
    k.lathe([(.0048, .0165), (.0036, .0187)], 6, (x, 0, 0), Z, STEEL, ref=X, sharp_caps=False)
lamp = k.finish()


def on_side(side, y, z, x=1.298):
    """Matrix for a part drawn flat (z out) and hung on a side wall."""
    ax = A([0, -side, 0]) * -1
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = ax, Z, np.cross(ax, Z), (side * x, y, z)
    return Matrix(m.tolist())


lamp.matrix_world = on_side(-1, -5.362, 2.658)
inst(lamp, "BandLamp_Curb_Mid", on_side(-1, -.205, 2.668, 1.2943))
inst(lamp, "BandLamp_Street_Front", on_side(1, -5.410, 2.666))
inst(lamp, "BandLamp_Street_Mid", on_side(1, -.235, 2.664, 1.2943))

k = Kit("KneelLamp_Curb")
p0 = A([-1.298, -4.468, 1.086])
k.lathe([(.0490, -.001), (.0475, .0085), (.0345, .0108), (.0335, .0020)], 22, p0, -X, RUBBER, cap1=False)
k.lathe([(.0333, .0050), (.0265, .0160)], 22, p0, -X, AMBER_LENS, sharp_caps=False)
k.lathe([(.0330, .0025)], 16, p0, -X, REFLECT)
k.lathe([(.0200, .0035), (.0170, .0100)], 10, p0, -X, AMBER, sharp_caps=False)
k.finish()

k = Kit("DoorSwitch_Curb_Aft")
k.lathe([(.0420, -.001), (.0405, .0085), (.0275, .0140), (.0235, .0095)], 18, (0, 0, 0), Z, BUTTON, ref=X, cap1=False)
k.lathe([(.0215, .0085), (.0205, .0180)], 12, (0, 0, 0), Z, BUTTON, ref=X, sharp_caps=False)
k.lathe([(.0240, .0090)], 12, (0, 0, 0), Z, RUBBER, ref=X)
sw = k.finish()
sw.matrix_world = on_side(-1, 1.872, 1.003)
inst(sw, "DoorSwitch_Curb_Fore", on_side(-1, .185, 1.001))

k = Kit("RoundCover_Curb")
p0 = A([-1.298, 2.170, .604])
k.lathe([(.1010, -.001), (.1000, .0050), (.0960, .0085), (.0800, .0105)], 24, p0, -X, PAINT, sharp_caps=False)
t = radians(35)  # the grip bar leans: top to the rear, as in B
gu, gv = A([0, sin(t), cos(t)]), A([0, cos(t), -sin(t)])
grip = A([(-.080, .0090), (.080, .0090), (.060, .0340), (.046, .0390), (-.046, .0390), (-.060, .0340)])
k.plate(grip, p0 + gv * .008, gu, -X, .016, PAINT, bevel=.004)
k.plate(rrect(.128, .010, .004, 1), p0 - gv * .0165 - X * .0100, gu, gv, .0010, HOLE, bevel=0, base=True)
k.finish()

# ---------------------------------------------------------------- licence plate
px, pz = .473, .909
out = unit([.0769 * 3.42 * px ** 2.42, -1, 0])
c = A([px, float(skin.front_y(px, pz)), pz])
u = np.cross(out, Z) * -1
k = Kit("LicencePlate_Front")
k.plate(rrect(.294, .141, .010, 1), c - out * .002, u, Z, .0115, RUBBER, bevel=0, base=True)
k.plate(rrect(.3048, .1524, .013, 3), c + out * .0096, u, Z, .0022, PLATE, bevel=.0007, back=True)
for x in (-.0889, .0889):
    for z in (-.0603, .0603):
        k.lathe([(.0070, 0), (.0056, .0030)], 7, c + out * .0118 + u * x + Z * z, out, STEEL, sharp_caps=False)
k.finish()
e = bpy.data.objects.new("Plate_Front", None)
e.empty_display_size = .08
COL.objects.link(e)
m = np.eye(4)
m[:3, 1], m[:3, 2], m[:3, 3] = out, Z, c + out * .0118
m[:3, 0] = np.cross(m[:3, 1], m[:3, 2])
e.matrix_world = Matrix(m.tolist())

for o in COL.objects:
    if o.type == "MESH":
        o.data.calc_loop_triangles()
        print(f"  {o.name:28s} {len(o.data.loop_triangles):5d} tris", flush=True)
stage.save_part("outfit")
