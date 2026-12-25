"""Front and rear passenger doors: leaves, glass, seals, rails, jambs, headers with operators, thresholds, ramp.

Leaves are built flat in leaf space (d = depth inboard from the outer face, s = along the leaf from its jamb edge to the
free edge, z = up), cut at the bend heights, then put on the bus by Leaf.put(). The front leaves have a bend at z 1.62 and the
foremost one follows the leaning nose seam. Doors are slide-glide: the pivot empties sit on the real turning axis.
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

L = skin.L
SIDE = -skin.HW
F_OPEN, R_OPEN = L["doors"]["front"]["opening_y"], L["doors"]["rear"]["opening_y"]
F_TOP, R_TOP = L["doors"]["front"]["z"][1], L["doors"]["rear"]["z"][1]

stage.new()
COL = bpy.data.collections.new("doors")
bpy.context.scene.collection.children.link(COL)

PAINT = mats.paint()
INNER = mats.get("VehicleTrimSatin | door inner face", rough=.38)
RUB = mats.get("VehicleRubberSeal")
BLACK = mats.get("VehicleTrimBlack")
DARK = mats.get("VehicleMetalDark")
STEEL = mats.get("VehicleSteel")
ALU = mats.get("VehicleBrushed | door post", base=(.50, .51, .52), rough=.42, metal=.45)
RAMPALU = mats.get("VehicleBrushed | ramp aluminium", base=(.46, .45, .43), rough=.62, metal=.55)
YEL = mats.get("VehicleLiveryYellow | rail")
NOSE = mats.get("VehicleLiveryYellow | step nosing", rough=.6)
MAT = mats.get("VehicleFloor | ramp mat", base=(.075, .082, .09), rough=.85)
GLASS = mats.get("VehicleGlass")
COVER = mats.get("VehicleInterior | door operator cover", base=(.045, .047, .05), rough=.5)
LAMP, LENS = mats.get("VehicleReverse | door lamp", base=(.95, .95, .9)), mats.get("VehicleHeadlampLens")
GREEN = mats.get("VehicleReverse | door release lamp", base=(.03, .45, .12))

# ---------------------------------------------------------------- measured curves
_seam = skin._mono([0.30, 1.45, 1.60, 1.87, 2.00, 2.11, 2.23, 2.36, 2.44], [-5.832, -5.832, -5.818, -5.790, -5.775, -5.758, -5.735, -5.706, -5.680])
seam = lambda z: float(_seam(z))
BEND = 1.62


def front_lean(z):
    """Outer face of the front leaves behind the side plane: tucked in below, out at the bend, leaning in above it."""
    lo, hi, r = .0563 - .0240 * (z - .4), .0270 + .0586 * (z - BEND), .05
    if abs(z - BEND) >= r:
        return lo if z < BEND else hi
    t = (z - BEND + r) / (2 * r)
    a, m, b = .0563 - .0240 * (BEND - r - .4), .0270, .0270 + .0586 * r
    return a * (1 - t) ** 2 + 2 * m * t * (1 - t) + b * t * t


rear_lean = lambda z: .0400 + .0062 * (z - .4)


# ---------------------------------------------------------------- mesh helpers
def cells(ss, zs, solid, d0, d1):
    """Closed solid from the cells of a grid: ss, zs cut positions, solid(i, j) says which cells are metal."""
    bm, V = bmesh.new(), {}

    def v(i, j, k):
        if (i, j, k) not in V:
            V[i, j, k] = bm.verts.new((d1 if k else d0, ss[i], zs[j]))
        return V[i, j, k]

    ok = lambda i, j: 0 <= i < len(ss) - 1 and 0 <= j < len(zs) - 1 and solid(i, j)
    for i in range(len(ss) - 1):
        for j in range(len(zs) - 1):
            if not ok(i, j):
                continue
            for k in (0, 1):
                bm.faces.new([v(i, j, k), v(i + 1, j, k), v(i + 1, j + 1, k), v(i, j + 1, k)])
            for a, b, n in (((i, j), (i + 1, j), (i, j - 1)), ((i, j + 1), (i + 1, j + 1), (i, j + 1)), ((i, j), (i, j + 1), (i - 1, j)), ((i + 1, j), (i + 1, j + 1), (i + 1, j))):
                if not ok(*n):
                    bm.faces.new([v(*a, 0), v(*b, 0), v(*b, 1), v(*a, 1)])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def sharp(bm, deg=30):
    return [e for e in bm.edges if len(e.link_faces) == 2 and e.calc_face_angle(0) > math.radians(deg)]


def bevel(bm, edges, w, seg=2):
    if edges:
        bmesh.ops.bevel(bm, geom=edges, offset=w, segments=seg, profile=.5, affect="EDGES", clamp_overlap=True)


def prism(pts, a, b, axis=1, bev=0, seg=1):
    """Closed outline (2D, in the two axes that are not `axis`) extruded from a to b along axis."""
    bm = bmesh.new()

    def p3(p, t):
        q = list(p)
        q.insert(axis, t)
        return q

    A, B = [bm.verts.new(p3(p, a)) for p in pts], [bm.verts.new(p3(p, b)) for p in pts]
    n = len(pts)
    bm.faces.new(A)
    bm.faces.new(B)
    for i in range(n):
        bm.faces.new([A[i], A[(i + 1) % n], B[(i + 1) % n], B[i]])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    if bev:
        bevel(bm, sharp(bm), bev, seg)
    return bm


def box(x, y, z, bev=0, seg=1):
    return prism([(x[0], z[0]), (x[1], z[0]), (x[1], z[1]), (x[0], z[1])], y[0], y[1], 1, bev, seg)


def loft(rings, closed_path=False):
    """Skin between equal rings of points; ends capped unless the path closes."""
    bm = bmesh.new()
    R = [[bm.verts.new(p) for p in r] for r in rings]
    n, m = len(R[0]), len(R)
    for i in range(m if closed_path else m - 1):
        a, b = R[i], R[(i + 1) % m]
        for j in range(n):
            bm.faces.new([a[j], a[(j + 1) % n], b[(j + 1) % n], b[j]])
    if not closed_path:
        bm.faces.new(R[0])
        bm.faces.new(R[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return bm


def round_path(pts, radii, n=5):
    """Polyline with its inner corners turned into arcs (a quadratic is close enough at these sizes)."""
    P = [Vector(p) for p in pts]
    out = [P[0]]
    for i in range(1, len(P) - 1):
        r = radii[i - 1]
        u, w = P[i - 1] - P[i], P[i + 1] - P[i]
        half = math.pi / 2 - u.angle(w) / 2
        k = min(r * math.tan(half), u.length * .49, w.length * .49)
        a, b = P[i] + u.normalized() * k, P[i] + w.normalized() * k
        for j in range(n + 1):
            t = j / n
            out.append(a * (1 - t) ** 2 + P[i] * 2 * t * (1 - t) + b * t * t)
    return out + [P[-1]]


def tube(path, r, sides=10):
    path = [Vector(p) for p in path]
    T = [(path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized() for i in range(len(path))]
    N = T[0].orthogonal().normalized()
    rings = []
    for p, t in zip(path, T):
        N = (N - t * N.dot(t)).normalized()
        B = t.cross(N)
        rings.append([p + (N * math.cos(a) + B * math.sin(a)) * r for a in (2 * math.pi * k / sides for k in range(sides))])
    return loft(rings)


def turned(prof, c, axis, sides=12):
    """Solid of revolution: prof = [(along, radius), ...] from the point c along the axis vector."""
    ax = Vector(axis).normalized()
    u = ax.orthogonal().normalized()
    w = ax.cross(u)
    c = Vector(c)
    return loft([[c + ax * h + (u * math.cos(a) + w * math.sin(a)) * r for a in (2 * math.pi * k / sides for k in range(sides))] for h, r in prof])


def screw(c, axis, r=.0055, h=.0025, sides=6):
    return turned([(-.0005, r), (h, r * .66)], c, axis, sides)


def nut(c, axis, r=.010, h=.008):
    """Hexagon with a stud end showing."""
    return [turned([(-.001, r), (h * .85, r), (h, r * .86)], c, axis, 6), turned([(h - .001, r * .5), (h + .0055, r * .42)], c, axis, 6)]


class Part:
    """Collects solids with their materials, then becomes one object."""

    def __init__(self, name):
        self.name, self.bm, self.mats = name, bmesh.new(), []

    def add(self, bm, mat, inner=None):
        """inner: material for the inboard part of a leaf frame."""
        def slot(m):
            if m not in self.mats:
                self.mats.append(m)
            return self.mats.index(m)

        k = slot(mat)
        q = slot(inner) if inner else k
        if inner:
            bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(.0125, 0, 0), plane_no=(1, 0, 0), dist=1e-5)
        for f in bm.faces:
            f.material_index = q if inner and f.calc_center_median().x > .0125 else k
            f.smooth = True
        me = bpy.data.meshes.new("tmp")
        bm.to_mesh(me)
        bm.free()
        self.bm.from_mesh(me)
        bpy.data.meshes.remove(me)
        return self

    def many(self, bms, mat):
        for b in bms:
            self.add(b, mat)
        return self

    def done(self, leaf=None, parent=None, crease=32):
        bm = self.bm
        if leaf:
            for z in leaf.cuts:
                bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, z), plane_no=(0, 0, 1), dist=1e-5)
            for v in bm.verts:
                v.co = leaf.put(*v.co)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=2e-5)
        bmesh.ops.dissolve_degenerate(bm, edges=bm.edges, dist=2e-5)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
        loose = [v for v in bm.verts if not v.link_faces]
        bmesh.ops.delete(bm, geom=loose, context="VERTS")
        me = bpy.data.meshes.new(self.name)
        bm.to_mesh(me)
        bm.free()
        for m in self.mats:
            me.materials.append(m)
        me.set_sharp_from_angle(angle=math.radians(crease))
        o = bpy.data.objects.new(self.name, me)
        COL.objects.link(o)
        if parent:
            o.parent = parent
            me.transform(Matrix.Translation(-parent.location))
        return o


# ---------------------------------------------------------------- the leaves
SUB = .0535     # half of the rubber between the two free edges
T = .033        # leaf thickness


class Leaf:
    def __init__(self, name, jamb, sig, w, lean, bottom, top, park, cuts, follow=None):
        """jamb: y of the leaf's jamb edge; sig: +1 when the free edge is aft of it; park: gap from jamb edge to the open leaf."""
        self.name, self.jamb, self.sig, self.w, self.lean, self.z0, self.z1, self.follow = name, jamb, sig, w, lean, bottom, top, follow
        self.cuts = [z for z in cuts]
        A, B = (w - park) / 2, (w + park) / 2
        self.pivot = Vector((SIDE + .0435 + A, jamb + sig * B, 0))
        e = bpy.data.objects.new(name, None)
        e.empty_display_size = .12
        e.location = self.pivot
        e["axis"], e["open_deg"] = "Z", 85.0 * sig
        COL.objects.link(e)
        self.empty = e

    def put(self, d, s, z):
        y = self.jamb + self.sig * s
        if self.follow:
            k = 1 if s <= .063 else max(0, 1 - (s - .063) / (self.w - .126))
            y += self.follow(z) * k
        return Vector((SIDE + self.lean(z) + d, y, z))


def rounded(s0, s1, z0, z1, r, n=4):
    out = []
    for cs, cz, a0 in ((s1 - r, z0 + r, -90), (s1 - r, z1 - r, 0), (s0 + r, z1 - r, 90), (s0 + r, z0 + r, 180)):
        for k in range(n + 1):
            a = math.radians(a0 + 90 * k / n)
            out.append((cs + r * math.cos(a), cz + r * math.sin(a)))
    return out


def build_leaf(lf, sill, head, slot, notch, bars, seal_foot, corner_r, hub_top):
    """slot = (z0, z1, length) of the pocket near the bottom, notch the same at the top corner or None."""
    w, st, z0, z1 = lf.w, .063, lf.z0, lf.z1
    gap = .0016
    ss = sorted({0, st, slot[2], w - st - gap, w - st, w} | ({notch[2]} if notch else set()))
    zs = sorted({z0, slot[0], slot[1], sill, head, z1} | ({notch[0]} if notch else set()))

    def solid(i, j):
        s, z = (ss[i] + ss[i + 1]) / 2, (zs[j] + zs[j + 1]) / 2
        if st < s < w - st and sill < z < head:
            return False
        if s < slot[2] and slot[0] < z < slot[1]:
            return False
        if notch and s < notch[2] and z > notch[0]:
            return False
        return not (z < sill and w - st - gap < s < w - st)

    fr = Part(lf.name + "_Frame")
    bm = cells(ss, zs, solid, 0, T)
    at = lambda e, s, z: all(abs(v.co.y - s) < 1e-5 and abs(v.co.z - z) < 1e-5 for v in e.verts)
    pick = lambda pts, tol=1e-5: [e for e in bm.edges if any(at(e, *p) for p in pts)]
    bevel(bm, pick([(s, z) for s in (st, w - st) for z in (sill, head)]), .007, 2)
    if corner_r and not notch:
        bevel(bm, pick([(0, z1)]), corner_r, 5)
    bevel(bm, pick([(slot[2], slot[0]), (slot[2], slot[1])]), .005, 2)
    if notch:
        bevel(bm, pick([(notch[2], notch[0])]), .006, 2)
    E = sharp(bm, 40)
    seamed = [e for e in E if all(w - st - gap - 1e-4 < v.co.y < w - st + 1e-4 and v.co.z < sill + 1e-4 for v in e.verts)]
    bevel(bm, [e for e in E if e not in seamed], .003, 1)
    fr.add(bm, PAINT, INNER)
    fr.add(box((.0014, .004), (w - st - gap - .001, w - st + .001), (z0 + .004, sill - .004)), PAINT)
    fr.done(lf, lf.empty)

    # glass, bent with the frame, held in a rubber channel
    o = .006
    g = prism(rounded(st + o - .001, w - st - o + .001, sill + o - .001, head - o + .001, .006, 2), .0165, .0215, 0)
    Part(lf.name + "_Glass").add(g, GLASS).done(lf, lf.empty)
    prof = [(-.0025, .0112), (.0032, .0096), (.0078, .0126), (.0086, .0158), (.0086, .0225), (.0070, .0262), (-.0025, .0272)]
    rings = []
    for i, p in enumerate(rounded(st, w - st, sill, head, .0095, 2)):
        ring = []
        for off, d in prof:
            q = rounded(st + off, w - st - off, sill + off, head - off, max(.0095 - off, .0012), 2)[i]
            ring.append((d, *q))
        rings.append(ring)
    Part(lf.name + "_Gasket").add(loft(rings, True), RUB).done(lf, lf.empty)

    # rubber on the free edge: a soft bulb with two flutes; the aft leaf carries the lip that covers the joint
    male = lf.sig > 0
    tip = SUB - .002
    P = [(-.0025, .004), (0, -.0005), (.006, -.0022), (.0105, -.0026), (.0118, -.0008), (.0131, -.0027), (.022, -.0034), (.0305, -.0028), (.0318, -.0008), (.0331, -.0026),
         (.042, .0004), (.0485, .0046), (tip, .0098), (tip, .0175)]
    P += [(.0480, .0196), (.0390, .0212), (.0345, .0262)] if male else [(tip - .001, .0225), (tip + .013, .0240), (tip + .0135, .0272), (.0460, .0282)]
    P += [(.022, .0322), (.004, .0326), (-.0025, .0300)]
    sl = Part(lf.name + "_Seal")
    zz = [z0 - .003, z0 + .5, z1 - .001]
    sl.add(loft([[(d, w + s, z) for s, d in P] for z in zz]), RUB)
    foot = [(.003, .0015), (.0118, .0005), (.0305, .0005), (.0465, .0052), (tip - .001, .0100), (tip - .001, .0160), (.040, .0185), (.003, .0185)]
    sl.add(loft([[(d, w + s, z) for s, d in foot] for z in (seal_foot, z0 - .0025)]), RUB)
    # wiper under the leaf: aluminium carrier with a rubber blade
    sl.add(box((.009, .025), (.006, w - .004), (z0 - .0022, z0 + .001)), DARK)
    sl.add(box((.0145, .0195), (.006, w - .004), (.4035, z0 - .0020)), RUB)
    lip = [(.0060, .0262), (.0060, .0318), (.0005, .0318), (-.0060, .0308), (-.0100, .0296), (-.0102, .0284), (-.0060, .0276), (.0005, .0262)]
    top = z1 - (corner_r or .006) - .002 if not notch else notch[0] - .006
    sl.add(loft([[(d, s, z) for s, d in lip] for z in (z0 + .002, top)]), RUB)
    a = (corner_r + .004 if corner_r else .006) if not notch else notch[2] + .006
    sl.add(box((.0105, .0215), (a, w - .004), (z1 - .001, z1 + .0022)), DARK)
    sl.add(box((.0140, .0180), (a, w - .004), (z1 + .0018, z1 + (.0082 if not notch else .0066))), RUB)
    sl.done(lf, lf.empty)

    # grab rail or push bar on the inner face
    ra = Part(lf.name + "_Rail")
    pts, radii = bars
    ra.add(tube(round_path(pts, radii, 3 if len(pts) < 6 else 4), .0142, 10), YEL)
    for p in (pts[0], pts[-1]):
        c = (T, p[1], p[2])
        ra.add(turned([(-.0005, .025), (.0040, .025), (.0068, .0175)], c, (1, 0, 0), 12), YEL)
        for a in (90, 270):
            ra.add(screw((T + .0036, p[1] + .0205 * math.cos(math.radians(a)), p[2] + .0205 * math.sin(math.radians(a))), (1, 0, 0), .0034, .0022, 5), STEEL)
    ra.done(lf, lf.empty)

    # pocket plates, drive bars, bolts, inner kick cover and screws
    ft = Part(lf.name + "_Fittings")

    def pocket(a, b, ln, top=False):
        ft.add(box((.0215, .0242), (.002, ln + .004), (a - .004, b + (.004 if not top else -.004))), BLACK)
        m = (a + b) / 2
        ft.add(prism(rounded(.004, ln - .030, m - .0125, m + .0125, .010, 2), .0115, .0185, 0, .0012), DARK)
        ft.add(box((.0085, .0118), (.050, .138), (m - .0155, m + .0155), .0012), BLACK)
        ft.many(nut((.0085, .070, m), (-1, 0, 0), .0085, .0055) + nut((.0085, .116, m), (-1, 0, 0), .0085, .0055), STEEL)
        ft.add(turned([(0, .008), (.004, .008), (.005, .006)], (.0115, ln - .055, m), (-1, 0, 0), 10), STEEL)

    pocket(*slot)
    if notch:
        pocket(notch[0], z1, notch[2], True)
        ft.add(box((.0215, .0242), (.004, notch[2] + .008), (z1 - .0045, z1 + .0066)), RUB)      # closes the top edge under the header
        ft.add(box((.0020, .0220), (.0006, .0030), (notch[0] - .003, z1 - .001)), BLACK)      # and the end towards the jamb
    ft.add(prism(rounded(.016, w - .016, z0 + .014, sill - .016, .008, 2), T - .0005, T + .0022, 0, .0010), INNER)
    n = 4
    for k in range(n):
        s = .030 + (w - .060) * k / (n - 1)
        for z in (z0 + .026, sill - .028):
            ft.add(screw((T + .0022, s, z), (1, 0, 0)), DARK)
    zz = np.linspace(sill + .10, head - .02, 5)
    for z in zz:
        for s in (.018, w - .018):
            if all(abs(z - p[2]) > .035 for p in (pts[0], pts[-1])):
                ft.add(screw((T, s, float(z)), (1, 0, 0), .0045), DARK)
    ft.done(lf, lf.empty)

    # overhead drive arm: hub under the operator box, bar to the top rail. World space, turns with the leaf.
    arm = Part(lf.name + "_Arm")
    P0, za = lf.pivot, 2.300
    face = SIDE + lf.lean(za) + T
    arm.add(turned([(2.2730, .0190), (2.3270, .0190), (2.3275, .0150), (hub_top, .0150)], (P0.x, P0.y, 0), (0, 0, 1), 12), DARK)
    bar = [(P0.x + .024 * math.cos(a), P0.y + .024 * math.sin(a)) for a in np.radians(np.linspace(-75, 75, 5))] + [(face + .010, P0.y + .016), (face + .010, P0.y - .016)]
    arm.add(prism(bar, za - .0055, za + .0055, 2, .0015), DARK)
    arm.add(box((face + .0005, face + .0055), (P0.y - .045, P0.y + .045), (za - .021, za + .021), .0015), DARK)
    arm.add(box((face + .005, face + .018), (P0.y - .0165, P0.y + .0165), (za - .010, za + .010), .0015), DARK)
    for dy in (-.032, .032):
        arm.many(nut((face + .0055, P0.y + dy, za), (1, 0, 0), .0075, .005), STEEL)
    arm.add(turned([(-.001, .0085), (.006, .0085)], (P0.x, P0.y, 2.2730), (0, 0, -1), 6), STEEL)
    arm.done(None, lf.empty)


bend_cuts = [BEND - .05, BEND, BEND + .05]
nose_cuts = [1.45, 1.80, 1.96, 2.11, 2.24]
F_LEAD = -5.732                    # jamb edge of the forward front leaf (photo A and B, seen 46 mm behind the side plane)
F_MID = -5.2500
R_MID = sum(R_OPEN) / 2
GAP = .030                         # opening edge to leaf edge: 20 mm of jamb and seal, 10 mm of air
F_Z0, F_Z1, R_Z0, R_Z1 = .4095, 2.350, .4095, 2.343
follow = lambda z: seam(z) - seam(.4)
F1 = Leaf("Door_F1", F_LEAD, 1, F_MID - SUB - F_LEAD, front_lean, F_Z0, F_Z1, .076, bend_cuts + nose_cuts, follow)
F2 = Leaf("Door_F2", F_OPEN[1] - GAP, -1, F_OPEN[1] - GAP - F_MID - SUB, front_lean, F_Z0, F_Z1, .042, bend_cuts)
R1 = Leaf("Door_R1", R_OPEN[0] + GAP, 1, R_MID - SUB - R_OPEN[0] - GAP, rear_lean, R_Z0, R_Z1, .070, [])
R2 = Leaf("Door_R2", R_OPEN[1] - GAP, -1, R_MID - SUB - R_OPEN[0] - GAP, rear_lean, R_Z0, R_Z1, .070, [])
for lf in (F1, F2):
    d = T + .037
    bar = [(T - .002, .034, 1.470), (d, .034, 1.470), (d, lf.w - .034, .845), (T - .002, lf.w - .034, .845)]
    build_leaf(lf, .552, 2.216, (.4500, .4910, .262), None, (bar, (.026, .026)), .3715, .038 if lf is F2 else .014, 2.3625)
for lf in (R1, R2):
    d, m = T + .046, T + .098
    bar = [(T - .002, .034, 1.725), (d, .034, 1.725), (m, .205, 1.490), (m, .205, 1.075), (d, .034, .845), (T - .002, .034, .845)]
    build_leaf(lf, .541, 2.213, (.4320, .4800, .390), (2.2750, R_Z1, .432), (bar, (.028, .13, .13, .028)), .3715, 0, 2.3565)


# ---------------------------------------------------------------- fixed parts round the leaves
def curve_strip(section, zs):
    """section(z) gives a closed outline [(x, y), ...]; lofted upwards."""
    return loft([[(x, y, z) for x, y in section(z)] for z in zs])


def jamb(part, edge, sig, lean, z0, z1, cuts):
    """Black jamb with a rubber bulb. sig: +1 when the opening lies aft of the edge."""
    zs = sorted({z0, z1, *[c for c in cuts if z0 < c < z1]})
    y = lambda v: edge + sig * v
    part.add(curve_strip(lambda z: [(-1.2925, y(.0015)), (-1.2925, y(.0125)), (-1.2905, y(.0145)), (-1.2700, y(.0145)), (-1.2700, y(.0045)), (-1.2400, y(.0045)), (-1.2400, y(.0015))], (z0, z1)), BLACK)

    def bulb(z):
        xi = SIDE + lean(z) + .0055
        a = -1.2695
        return [(a, y(.0050)), (a, y(.0155)), (a + (xi - a) * .25, y(.0200)), (a + (xi - a) * .6, y(.0210)), (a + (xi - a) * .92, y(.0180)), (xi, y(.0130)), (xi, y(.0050))]

    part.add(curve_strip(bulb, zs), RUB)

    def guard(z):
        """Rubber lip from the bulb over the 10 mm of air, resting outside the edge of the leaf."""
        xo = SIDE + lean(z)
        return [(xo + .0060, y(.0060)), (xo + .0060, y(.0125)), (xo - .0014, y(.0205)), (xo - .0014, y(.0345)), (xo - .0036, y(.0345)), (xo - .0044, y(.0185)), (xo + .0028, y(.0060))]

    part.add(curve_strip(guard, [z0 + .036, *[z for z in zs if z0 + .04 < z < z1 - .01], z1 - .004]), RUB)


def hinge_post(part, y, sig, slots, top):
    """Tube just inside the wall, with the collars and lugs that carry the drive bars. sig points into the opening."""
    x = -1.2110
    part.add(tube([(x, y, .4025), (x, y, top)], .0105, 10), DARK)
    part.add(turned([(.4022, .0128), (.4120, .0128)], (x, y, 0), (0, 0, 1), 12), DARK)
    for z in slots:
        part.add(turned([(z - .021, .0128), (z + .021, .0128)], (x, y, 0), (0, 0, 1), 12), BLACK)
        part.add(screw((x + .0122, y, z), (1, 0, 0), .0045, .004, 6), STEEL)


def operator(name, y0, y1, leaves, bottom, lamp, xi):
    """Cover box over the door with the drive visible from below: two cranks, tie rods, gearbox and motor."""
    p = Part(name)
    xw, top = -1.2370, 2.5630
    out = [(xw, top)]
    arc = lambda cx, cz, r, a0, a1, n: [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * k / n)), cz + r * math.sin(math.radians(a0 + (a1 - a0) * k / n))) for k in range(n + 1)]
    out += arc(xi - .028, top - .028, .028, 90, 0, 5) + arc(xi - .016, bottom + .016, .016, 0, -90, 4) + [(xi - .0175, bottom), (xi - .0175, bottom + .004)]
    out += arc(xi - .016, bottom + .016, .012, -90, 0, 3) + arc(xi - .028, top - .028, .024, 0, 90, 4) + [(xw, top - .004)]
    p.add(prism(out, y0, y1, 1), COVER)
    for y in (y0, y1 - .004):
        p.add(prism([(xw, bottom), (xi - .020, bottom), (xi - .005, bottom + .015), (xi - .005, top - .030), (xi - .030, top - .005), (xw, top - .005)], y, y + .004, 1), COVER)
    p.add(box((xw, -1.2080), (y0 + .004, y1 - .004), (bottom, bottom + .022), .002), COVER)
    p.add(box((xw, xi - .005), (y0 + .004, y1 - .004), (bottom + .046, bottom + .050)), DARK)
    # service lid on the inboard face, two quarter-turn locks, a hinge line on top
    lid = rounded(y0 + .060, y1 - .060, bottom + .034, top - .045, .012, 3)
    p.add(prism(lid, xi - .0008, xi + .0024, 0, .0010), COVER)
    for y in (y0 + .16, y1 - .16):
        p.add(turned([(0, .0135), (.0030, .0135), (.0042, .0115)], (xi + .0022, y, bottom + .058), (1, 0, 0), 10), STEEL)
        p.add(box((xi + .0060, xi + .0082), (y - .0085, y + .0085), (bottom + .0565, bottom + .0595)), DARK)
        p.add(tube([(xi + .0020, y - .045, top - .046), (xi + .0020, y + .045, top - .046)], .0042, 6), COVER)
    # drive
    mid = (y0 + y1) / 2
    zc = bottom + .024
    p.add(box((-1.125, -1.035), (mid - .070, mid + .070), (bottom + .010, bottom + .047), .004), DARK)
    p.add(turned([(-.150, .020), (-.146, .0245), (-.072, .0245), (-.072, .016), (-.060, .016)], (-1.165, mid + .10, bottom + .0265 - .001), (0, 1, 0), 12), DARK)
    for lf in leaves:
        c = lf.pivot
        s = 1 if c.y < mid else -1
        p.add(turned([(bottom + .0020, .0190), (bottom + .0020, .0270), (bottom + .0100, .0300), (bottom + .0100, .0200), (bottom + .0460, .0200)], (c.x, c.y, 0), (0, 0, 1), 12), DARK)
        crank = [(c.x + .026 * math.cos(a), c.y + .026 * math.sin(a)) for a in np.radians(np.linspace(-90, 90, 7))] + [(c.x - .062, c.y + .012), (c.x - .070, c.y), (c.x - .062, c.y - .012)]
        p.add(prism(crank, zc - .004, zc + .004, 2, .001), STEEL)
        p.add(tube([(c.x - .054, c.y, zc + .010), (-1.080, mid - s * .055, zc + .010)], .0055, 6), STEEL)
        p.add(turned([(zc + .003, .0095), (zc + .018, .0085)], (c.x - .054, c.y, 0), (0, 0, 1), 8), STEEL)
    if lamp:
        p.add(box((xi - .0005, xi + .0085), (y0 + .070, y0 + .118), (top - .036, top - .014), .002), BLACK)
        p.add(box((xi + .0080, xi + .0110), (y0 + .075, y0 + .113), (top - .032, top - .018), .0014), GREEN)
    p.done()


# --- front door frame
fx = Part("DoorFront_Frame")
jamb(fx, F_OPEN[1], -1, front_lean, .3665, 2.3590, bend_cuts)
zs = [.262, .3655, .3665, 1.45, 1.62, 1.80, 1.96, 2.11, 2.24, 2.3735]
surf = lambda y, z: -float(np.interp(y, *(lambda a: (a[:, 1], a[:, 0]))(skin._fillet(lambda x: skin.front_y(x, z), skin.FRONT_R, 1)[0])))


def post(z):
    """Flat aluminium strip, 21 mm, tight against the nose mask and flush with it (photo A: leaf, black seal, strip, mask)."""
    a, b = seam(z) + .0010, seam(z) + .0220
    xa, xb = surf(a, z), surf(b, z)
    return [(xa, a + .0016), (xa + .0012, a), (xa + .0105, a), (xb + .0105, b), (xb + .0012, b), (xb, b - .0016)]


fx.add(curve_strip(post, sorted({*zs, 1.53, 1.71, 1.88})), ALU)
zf = sorted({.3665, 2.3590, *bend_cuts, *nose_cuts})


def filler(z):
    """Black seal from the strip to the forward leaf: a full face sloping in from the skin and a thin lip that lies over
    the leaf's edge, 1 mm clear. The body stops 6.5 mm short of the leaf: its corner comes forward as it turns in."""
    xo, p = SIDE + front_lean(z), seam(z)
    e = F_LEAD + follow(z) - float(np.interp(z, (2.11, 2.24), (0, .017)))   # the lip stops short at the top: the open leaf's lean passes there
    xs = surf(p + .0220, z)
    return [(xs + .0100, p + .0040), (xs + .0100, p + .0215), (xs + .0022, p + .0232), (xs + .0018, p + .0330), (xo - .0100, e - .0240), (xo - .0046, e - .0070),
            (xo - .0034, e + .0060), (xo - .0018, e + .0070), (xo - .0012, e + .0050), (xo - .0012, e - .0040), (xo + .0035, e - .0065), (xo + .0060, e - .0130), (xo + .0060, p + .0040)]


fx.add(curve_strip(filler, zf), RUB)
fx.add(prism([(-1.2925, 2.3605), (-1.2905, 2.3595), (-1.2720, 2.3595), (-1.2700, 2.3605), (-1.2380, 2.3605), (-1.2380, 2.3735), (-1.2925, 2.3735)], seam(2.366) + .0230, F_OPEN[1] - .0015, 1), BLACK)
hinge_post(fx, F_OPEN[1] + .030, -1, (.470, 2.300), 2.3615)
fx.done()
operator("DoorFront_Operator", -5.700, F_OPEN[1] - .010, (F1, F2), 2.3620, False, -.9550)

# --- rear door frame
rx = Part("DoorRear_Frame")
jamb(rx, R_OPEN[0], 1, rear_lean, .3700, 2.3535, [])
jamb(rx, R_OPEN[1], -1, rear_lean, .3700, 2.3535, [])
rx.add(prism([(-1.2925, 2.3545), (-1.2905, 2.3535), (-1.2620, 2.3535), (-1.2600, 2.3565), (-1.2380, 2.3565), (-1.2380, 2.3685), (-1.2925, 2.3685)], R_OPEN[0] + .0015, R_OPEN[1] - .0015, 1), BLACK)
for y in (R_OPEN[0] + .16, R_OPEN[1] - .16):   # two small step lamps under the header
    rx.add(box((-1.2895, -1.2650), (y - .030, y + .030), (2.3518, 2.3540), .0008), BLACK)
    rx.add(box((-1.2865, -1.2680), (y - .025, y + .025), (2.3510, 2.3520), .0004), LAMP)
hinge_post(rx, R_OPEN[0] - .0225, 1, (.456, 2.309), 2.3555)
hinge_post(rx, R_OPEN[1] + .0225, -1, (.456, 2.309), 2.3555)
rx.done()
operator("DoorRear_Operator", R_OPEN[0] + .010, R_OPEN[1] - .010, (R1, R2), 2.3560, True, -.9770)


# --- thresholds
def ribbed(x0, x1, top, lip, back, ribs):
    """Step edge section (x, z): ribbed top from x0 to x1, rounded nose, lip hanging outside, closed underneath."""
    pts = [(x0 + .0035, lip), (x0, lip), (x0, top - .0040), (x0 + .0012, top - .0012), (x0 + .0040, top)]
    pitch = (x1 - x0 - .012) / ribs
    for k in range(ribs):
        a = x0 + .006 + pitch * k
        pts += [(a + pitch * .55, top), (a + pitch * .68, top - .0013), (a + pitch * .92, top - .0013), (a + pitch * 1.05, top)]
    return pts + [(x1, top), (x1, back), (x0 + .0035, back)]


th = Part("DoorRear_Threshold")
y0, y1 = R_OPEN[0] + .002, R_OPEN[1] - .002
th.add(prism(ribbed(-1.3035, -1.2580, .3650, .3370, .3612, 4), y0, y1, 1), NOSE)
th.add(prism(ribbed(-1.2572, -1.2440, .3690, .3664, .3662, 1), y0, y1, 1), RUB)
th.add(prism([(-1.2436, .3664), (-1.2436, .3690), (-1.2395, .3715), (-1.2390, .3985), (-1.2365, .4010), (-1.2320, .4020), (-1.2150, .4020), (-1.2140, .4007), (-1.2362, .4007), (-1.2362, .3664)], y0, y1, 1), RAMPALU)
lip = SIDE + rear_lean(.4) + .0020          # stands under the leaves, lower than their wiper, and stops the daylight
for a, b in ((y0 + .0140, R_MID - .078), (R_MID + .078, y1 - .0140)):       # the feet of the two leaves close the middle
    th.add(prism([(lip, .3645), (lip, .4014), (lip + .0008, .4024), (lip + .0024, .4024), (lip + .0032, .4014), (lip + .0044, .3645)], a, b, 1), RUB)
for k in range(9):
    th.add(screw((-1.2235, y0 + .06 + (y1 - y0 - .12) * k / 8, .4018), (0, 0, 1), .0042, .0012, 6), STEEL)
th.done()

ft = Part("DoorFront_Threshold")
y0, y1 = seam(.3) + .0225, F_OPEN[1] - .0025
ft.add(prism(ribbed(-1.3020, -1.2575, .3640, .3445, .3612, 4), y0 + .030, y1 - .012, 1), NOSE)
ft.add(prism(ribbed(-1.2568, -1.2095, .3690, .3664, .3662, 4), y0 + .030, y1 - .012, 1), RUB)
ft.add(box((-1.2088, -1.2045), (y0, y1), (.3664, .3905)), BLACK)
ft.add(box((-1.2110, -1.2086), (y0 + .035, y1 - .030), (.3712, .3860), .0008), RAMPALU)
ft.add(box((-1.2980, -1.2742), (y0 + .031, y1 - .013), (.3445, .3606)), DARK)
for a, b in ((y0, y0 + .0285), (y1 - .0105, y1)):
    ft.add(box((-1.2990, -1.2580), (a, b), (.3612, .3660), .0014), RAMPALU)

# silver ramp box under the opening: rolled plate, bolts, hinge barrel, end fins, bracket
r0, r1 = -5.700, -4.885
plate = [(-1.3180, .2620), (-1.3205, .2650), (-1.3205, .3300), (-1.3190, .3360), (-1.3150, .3405), (-1.3090, .3430), (-1.3026, .3430), (-1.3026, .3405), (-1.3085, .3395), (-1.3130, .3370), (-1.3160, .3315), (-1.3170, .3270), (-1.3170, .2655), (-1.3140, .2640), (-1.2600, .2640), (-1.2600, .2610)]
wob = lambda y, k: .0011 * math.sin(9.1 * y + k) + .0007 * math.sin(23.7 * y + 2.3 * k)
ft.add(loft([[(x + (wob(y, z * 40) if x < -1.312 else 0), y, z) for x, z in plate] for y in np.linspace(r0, r1, 8)]), RAMPALU)
n = 10
for k in range(n):
    ft.add(screw((-1.3204, r0 + .045 + (r1 - r0 - .09) * k / (n - 1), .3215), (-1, 0, 0), .0042, .0024, 6), DARK)
ft.add(turned([(0, .012), (.002, .0225), (.006, .0245), (.040, .0245), (.046, .012)], (-1.2990, r1 + .003, .3020), (0, 1, 0), 14), DARK)
fin = [(-1.3200, .2700), (-1.3215, .3290), (-1.3130, .3425), (-1.2745, .3425), (-1.2745, .2700)]
for y in (r1 + .052, r1 + .074, r1 + .096):
    ft.add(prism(fin, y, y + .005, 1, .0008), RAMPALU)
ft.add(tube([(-1.2980, r1 + .044, .3020), (-1.2980, r1 + .112, .3020)], .0085, 10), STEEL)
ft.add(prism([(-1.3270, .2560), (-1.3290, .2600), (-1.3290, .3400), (-1.3250, .3440), (-1.2800, .3440), (-1.2800, .2560)], r0 - .030, r0 - .024, 1, .0008), RAMPALU)
ft.add(prism([(-1.3270, .2560), (-1.3290, .2600), (-1.3290, .3400), (-1.3250, .3440), (-1.2800, .3440), (-1.2800, .2560)], r0 - .010, r0 - .004, 1, .0008), RAMPALU)
ft.add(box((-1.3180, -1.2800), (r0 - .0245, r0 - .0095), (.2700, .3380)), DARK)
ft.add(box((-1.3090, -1.2745), (y0 + .003, r0 - .0310), (.2700, .3420), .003), RAMPALU)
# strap from the jamb foot to the box
ft.add(prism([(y1 - .002, .2850), (y1 - .024, .2850), (y1 - .036, .3480), (y1 - .024, .4000), (y1 - .010, .4000), (y1 - .012, .3500)], -1.2985, -1.2955, 0, .0007), RAMPALU)
ft.done()

# --- ramp folded flat in the floor, with its frame and tray
rw0, rw1 = -5.5550, -4.9150       # moving panel, between the rails of the open leaves
fr0, fr1 = -5.6550, -4.8450       # frame, fills the hole the cabin floor has for it
X0, X1 = -1.1985, -.4250
rh = Part("Ramp_Frame")
for a, b in ((fr0, rw0 - .003), (fr1, rw1 + .003)):      # outer edge, edge beside the panel
    k = 1 if b > a else -1
    rh.add(prism([(a, .3985), (a, .4005), (a + k * .003, .4020), (b - k * .0025, .4020), (b, .4005), (b, .3692), (b - k * .003, .3692), (b - k * .003, .3985)], X0, X1 + .030, 0), RAMPALU)
rh.add(prism([(X1 + .003, .3985), (X1 + .003, .4005), (X1 + .0055, .4020), (X1 + .0265, .4020), (X1 + .030, .4005), (X1 + .030, .3985)], rw0 - .003, rw1 + .003, 1), RAMPALU)
for k in range(7):
    x = X0 + .05 + (X1 - X0 - .07) * k / 6
    for y in ((fr0 + rw0) / 2, (fr1 + rw1) / 2):
        rh.add(screw((x, y, .4018), (0, 0, 1), .0048, .0012, 6), STEEL)
rh.add(box((X0, X1 + .004), (rw0 - .006, rw1 + .006), (.3662, .3686)), BLACK)
rh.done()

e = bpy.data.objects.new("Ramp", None)
e.empty_display_size = .12
e.location = (-1.2075, (rw0 + rw1) / 2, .3970)
e["axis"], e["open_deg"] = "Y", -195.5
COL.objects.link(e)
rp = Part("Ramp_Panel")
rp.add(box((X0, X1), (rw0, rw1), (.3760, .4000), .0015), RAMPALU)
rp.add(box((X0 + .032, X1 - .030), (rw0 + .024, rw1 - .024), (.3990, .4018), .0010), MAT)
rp.add(box((X0 + .030, X1 - .075), (rw0 + .024, rw1 - .024), (.3742, .3770), .0010), MAT)
rp.add(box((X1 - .070, X1 - .006), (rw0 + .006, rw1 - .006), (.3742, .3770), .0010), NOSE)
for y in (rw0 + .012, rw1 - .012):
    rp.add(box((X0 + .006, X1 - .080), (y - .005, y + .005), (.3725, .3770), .0012), NOSE)
# pull loop in the inboard edge
ym = (rw0 + rw1) / 2
rp.add(box((X1 - .0285, X1 - .0085), (ym - .060, ym + .060), (.3995, .4012)), BLACK)
rp.add(tube(round_path([(X1 - .0185, ym - .050, .3990), (X1 - .0185, ym - .046, .4030), (X1 - .0185, ym + .046, .4030), (X1 - .0185, ym + .050, .3990)], (.003, .003), 2), .0026, 6), STEEL)
for k in range(6):
    y = rw0 + .055 + (rw1 - rw0 - .11) * k / 5
    rp.add(screw((X0 + .015, y, .4014), (0, 0, 1), .0042, .0012, 6), STEEL)
    if abs(y - ym) > .08:
        rp.add(screw((X1 - .015, y, .3999), (0, 0, 1), .0042, .0012, 6), STEEL)
rp.add(tube([(-1.2075, rw0 + .004, .3970), (-1.2075, rw1 - .004, .3970)], .0041, 10), STEEL)
rp.add(box((-1.2075, X0 + .030), (rw0 + .004, rw1 - .004), (.4004, .4016)), STEEL)
rp.done(None, e)

# ---------------------------------------------------------------- normals and UVs, then save
bpy.context.view_layer.update()
bpy.ops.object.select_all(action="DESELECT")
for o in COL.objects:
    if o.type != "MESH":
        continue
    bpy.context.view_layer.objects.active = o
    o.select_set(True)
    m = o.modifiers.new("wn", "WEIGHTED_NORMAL")
    m.keep_sharp, m.weight, m.mode = True, 60, "FACE_AREA_WITH_ANGLE"
    bpy.ops.object.modifier_apply(modifier="wn")
    o.data.uv_layers.new(name="UVMap")
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60), island_margin=.003, scale_to_bounds=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    o.select_set(False)
for o in COL.objects:
    if o.type == "MESH":
        o.data.calc_loop_triangles()
        print("  ", o.name, len(o.data.loop_triangles))
stage.save_part("doors")
