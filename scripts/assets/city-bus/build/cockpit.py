"""The driver's area of the city bus: platform, seat, wheel, dash, dials, booth, fare box, header, blinds, mirrors.

Every position comes from CONTRACT.md, or from rays through photos A, B, C and D (see reports/cockpit.md).
CITYBUS_DRIVER=photo builds the driver, seat and wheel where the photos show them instead of where the contract puts them.
"""
import math
import os
import subprocess
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.geometry import tessellate_polygon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import mats  # noqa: E402
import skin  # noqa: E402
import stage  # noqa: E402

SHEET = ROOT / "parts/tex/cockpit/print.png"
SHEET.parent.mkdir(parents=True, exist_ok=True)
subprocess.run([str(ROOT / ".venv/bin/python"), "-I", str(ROOT / "build/cockpit_tex.py"), str(SHEET)], check=True)

PLACE = {
    "contract": dict(hip=(.62, -4.92, 1.02), eye=(.62, -4.98, 1.72), wheel=(.62, -5.38, 1.16), tilt=62, plat=.62),
    "photo": dict(hip=(.76, -4.90, 1.13), eye=(.76, -4.96, 1.83), wheel=(.76, -5.445, 1.61), tilt=61, plat=.73),
}[os.environ.get("CITYBUS_DRIVER", "contract")]
HIP, EYE, WHEEL, TILT, PLAT = Vector(PLACE["hip"]), Vector(PLACE["eye"]), Vector(PLACE["wheel"]), math.radians(PLACE["tilt"]), PLACE["plat"]
DX = HIP.x
FLOOR, WALL = .40, 1.235
STEP_X = .20  # aisle edge of the platform and the plane of the booth door
V = Vector


def fy(x, z):
    return float(skin.front_y(x, z))


def lerp(a, b, t):
    return a + (b - a) * t


def smooth(t):
    t = min(1, max(0, t))
    return t * t * (3 - 2 * t)


def frame(o, n, up=(0, 0, 1)):
    """Local z = n (toward the viewer), y = up, x = the viewer's right."""
    z = V(n).normalized()
    x = V(up).cross(z).normalized()
    y = z.cross(x)
    m = Matrix((x, y, z)).transposed().to_4x4()
    m.translation = V(o)
    return m


# ---------------------------------------------------------------- mesh kit
class Part:
    """One object being built: a bmesh, its materials, and an optional pivot matrix."""

    def __init__(self, name, *materials, pivot=None, parent=None):
        self.name, self.bm, self.mats, self.pivot, self.parent = name, bmesh.new(), list(materials), pivot, parent
        self.uv = self.bm.loops.layers.uv.new("UVMap")

    def m(self, name):
        if name not in self.mats:
            self.mats.append(name)
        return self.mats.index(name)

    def take(self, src, mat, M=None, solid=True):
        if solid:
            bmesh.ops.recalc_face_normals(src, faces=src.faces)
        if M is not None:
            src.transform(M)
            if M.determinant() < 0:
                bmesh.ops.reverse_faces(src, faces=src.faces)
        i, new = self.m(mat), {}
        for v in src.verts:
            new[v] = self.bm.verts.new(v.co)
        luv = src.loops.layers.uv.get("UVMap")
        for f in src.faces:
            g = self.bm.faces.new([new[v] for v in f.verts])
            g.material_index = i
            if luv:
                for a, b in zip(g.loops, f.loops):
                    a[self.uv].uv = b[luv].uv
        src.free()


def add_faces(verts, faces):
    b = bmesh.new()
    vs = [b.verts.new(v) for v in verts]
    for f in faces:
        b.faces.new([vs[i] for i in f])
    return b


def rbox(p, mat, size, M, r=.003, seg=1):
    b = bmesh.new()
    bmesh.ops.create_cube(b, size=1, matrix=Matrix.Diagonal((*size, 1)))
    r = min(r, .45 * min(size))
    if r > 0:
        bmesh.ops.bevel(b, geom=list(b.edges), offset=r, segments=seg, profile=.5, affect="EDGES")
    p.take(b, mat, M)


def at(x, y, z, rz=0, rx=0, ry=0):
    return Matrix.Translation((x, y, z)) @ Matrix.Rotation(rz, 4, "Z") @ Matrix.Rotation(ry, 4, "Y") @ Matrix.Rotation(rx, 4, "X")


def rr(w, h, r, n=3, cx=0, cy=0):
    """Rounded rectangle, counter-clockwise."""
    r = min(r, w / 2 - 1e-4, h / 2 - 1e-4)
    out = []
    for k, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for i in range(n + 1):
            a = math.pi / 2 * (k + i / n)
            out.append((cx + sx * (w / 2 - r) + r * math.cos(a), cy + sy * (h / 2 - r) + r * math.sin(a)))
    return out


def offset(poly, d):
    """Mitre offset of a closed counter-clockwise polygon; d > 0 shrinks it."""
    q, n = [V(a) for a in poly], len(poly)
    out = []
    for i in range(n):
        e0, e1 = (q[i] - q[i - 1]).normalized(), (q[(i + 1) % n] - q[i]).normalized()
        n0, n1 = V((-e0.y, e0.x)), V((-e1.y, e1.x))
        m = n0 + n1
        k = max(.35, 1 + n0.dot(n1))
        out.append(tuple(q[i] + m * (d / k)))
    return out


def inset(w, h, r, n, k):
    """rr() made k smaller on every side, with the same number of points."""
    return rr(w - 2 * k, h - 2 * k, max(.0012, r - k), n)


def plate(p, mat, outer, holes, t, M, b=.002, back=False, warp=None, hole_t=None):
    """A sheet with holes: its front face at local z 0 with bevelled edges, its body going to z = -t."""
    vs, fs, tris_loops = [], [], []

    def ring(loop, z):
        i0 = len(vs)
        vs.extend((x, y, z) for x, y in loop)
        return list(range(i0, i0 + len(loop)))

    def skirt(a, c):
        n = len(a)
        for i in range(n):
            fs.append((a[i], c[i], c[(i + 1) % n], a[(i + 1) % n]))

    backs = []
    for k, loop in enumerate([outer, *holes]):
        loop = list(loop)
        if k:
            loop = loop[::-1]  # holes run clockwise so the offset grows them
        f = ring(offset(loop, b) if b else loop, 0)
        tris_loops.append(f)
        last = f
        if b:
            m = ring(loop, -b)
            skirt(f, m)
            last = m
        e = ring(loop, -(t if not k or hole_t is None else hole_t))
        skirt(last, e)
        backs.append(e)
    flat = [i for l in tris_loops for i in l]
    for tri in tessellate_polygon([[V(vs[i]) for i in l] for l in tris_loops]):
        a, c, d = (flat[i] for i in tri)
        s = (vs[c][0] - vs[a][0]) * (vs[d][1] - vs[a][1]) - (vs[c][1] - vs[a][1]) * (vs[d][0] - vs[a][0])
        if abs(s) > 1e-12:
            fs.append((a, c, d) if s > 0 else (a, d, c))
    if back:
        flat = [i for l in backs for i in l]
        for tri in tessellate_polygon([[V(vs[i]) for i in l] for l in backs]):
            a, c, d = (flat[i] for i in tri)
            s = (vs[c][0] - vs[a][0]) * (vs[d][1] - vs[a][1]) - (vs[c][1] - vs[a][1]) * (vs[d][0] - vs[a][0])
            if abs(s) > 1e-12:
                fs.append((a, d, c) if s > 0 else (a, c, d))
    if warp:
        vs = [warp(*v) for v in vs]
    p.take(add_faces(vs, fs), mat, M, solid=False)


def lathe(p, mat, prof, M, n=24):
    """prof: (radius, z) pairs from the bottom of the outline up its outer side; radius 0 closes it."""
    vs, rings, fs = [], [], []
    for r, z in prof:
        if r < 1e-6:
            rings.append([len(vs)] * n)
            vs.append((0, 0, z))
        else:
            rings.append(list(range(len(vs), len(vs) + n)))
            vs += [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]
    for a, c in zip(rings, rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            f = []
            for q in (a[i], a[j], c[j], c[i]):
                if q not in f:
                    f.append(q)
            if len(f) > 2:
                fs.append(tuple(f))
    p.take(add_faces(vs, fs), mat, M, solid=False)


def grid(p, mat, rows, close=False, flip=False, caps=False):
    """Quads through rows of points; close joins the last column to the first."""
    n = len(rows[0])
    vs = [tuple(q) for r in rows for q in r]
    fs = []
    for i in range(len(rows) - 1):
        for j in range(n if close else n - 1):
            a, b = i * n + j, i * n + (j + 1) % n
            fs.append((a, b, b + n, a + n))
    if caps:
        fs += [tuple(range(n))[::-1], tuple(range((len(rows) - 1) * n, len(rows) * n))]
    if flip:
        fs = [f[::-1] for f in fs]
    b = add_faces(vs, fs)
    bmesh.ops.dissolve_degenerate(b, dist=1e-6, edges=b.edges)
    p.take(b, mat, None, solid=bool(caps))


def bend(pts, r, n=5):
    """Rounds the corners of a path."""
    pts = [V(q) for q in pts]
    out = [pts[0]]
    for a, b, c in zip(pts, pts[1:], pts[2:]):
        u, w = (a - b), (c - b)
        ang = u.angle(w)
        if ang > math.pi - .02:
            out.append(b)
            continue
        d = min(r / math.tan(ang / 2), .49 * u.length, .49 * w.length)
        s, e = b + u.normalized() * d, b + w.normalized() * d
        out += [(1 - t) ** 2 * s + 2 * t * (1 - t) * b + t * t * e for t in (i / n for i in range(n + 1))]
    return out + [pts[-1]]


def sweep(p, mat, path, section, up=(0, 0, 1), caps=True, scale=None):
    """A closed 2D section (x across, y up) along a path, held level to `up` where it can be."""
    path = [V(q) for q in path]
    rows, u = [], V(up)
    for i, q in enumerate(path):
        t = (path[min(i + 1, len(path) - 1)] - path[max(i - 1, 0)]).normalized()
        s = u.cross(t)
        s = s.normalized() if s.length > 1e-4 else V((1, 0, 0))
        w = t.cross(s).normalized()
        u = w  # carry the frame along, so it never flips
        k = scale[i] if scale else 1
        rows.append([q + s * (a * k) + w * (b * k) for a, b in section])
    grid(p, mat, rows, close=True, caps=caps)


def circle(r, n):
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n)) for i in range(n)]


def tube(p, mat, path, r, n=8, caps=True, up=(0, 0, 1), scale=None):
    sweep(p, mat, path, circle(r, n), up, caps, scale)


def pad(p, mat, rings, insert=None, span=None):
    """An upholstered block: closed rings with rounded ends, an insert material on columns `span`."""
    n = len(rings[0])
    b = add_faces([tuple(q) for r in rings for q in r],
                  [(i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j) for i in range(len(rings) - 1) for j in range(n)]
                  + [tuple(range(n))[::-1], tuple(range((len(rings) - 1) * n, len(rings) * n))])
    bmesh.ops.recalc_face_normals(b, faces=b.faces)
    k = p.m(insert) if insert else None
    b.faces.ensure_lookup_table()
    pick = {i * n + j for i in range(1, len(rings) - 2) for j in span} if insert else set()
    keep = [f.index for f in b.faces]
    n0 = len(p.bm.faces)
    p.take(b, mat, None, solid=False)
    p.bm.faces.ensure_lookup_table()
    for i in keep:
        if i in pick:
            p.bm.faces[n0 + i].material_index = k


def screw(p, M, r=.006, mat="VehicleSteel", n=7):
    lathe(p, mat, [(r, 0), (r * .82, r * .45), (0, r * .5)], M, n)


def cap(p, mat, size, M, b=.001):
    """A block standing on a surface: open underneath, chamfered on top. Local z 0 is the surface."""
    w, h, t = size[0] / 2, size[1] / 2, size[2]
    rings = [(w, h, 0)] + ([(w, h, t - b), (w - b, h - b, t)] if b else [(w, h, t)])
    vs = [(sx * a, sy * c, z) for a, c, z in rings for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    n = len(rings)
    fs = [(i * 4 + j, i * 4 + (j + 1) % 4, i * 4 + 4 + (j + 1) % 4, i * 4 + 4 + j) for i in range(n - 1) for j in range(4)] + [tuple(range(n * 4 - 4, n * 4))]
    p.take(add_faces(vs, fs), mat, M, solid=False)


def tent(p, mat, length, width, height, M):
    """A slat or fin: a ridge along local x, open behind."""
    a, b = length / 2, width / 2
    p.take(add_faces([(-a, -b, 0), (a, -b, 0), (a, 0, height), (-a, 0, height), (a, b, 0), (-a, b, 0)], [(0, 1, 2, 3), (3, 2, 4, 5)]), mat, M, solid=False)


COL = None


def finish(p, angle=50, unwrap=True):
    bm = p.bm
    for m in p.mats:
        if m not in bpy.data.materials:
            mats.get(m, *LOOK.get(m, ()))
    me = bpy.data.meshes.new(p.name)
    if p.pivot is not None:
        bm.transform(p.pivot.inverted())
    bm.to_mesh(me)
    bm.free()
    for m in p.mats:
        me.materials.append(bpy.data.materials[m])
    o = bpy.data.objects.new(p.name, me)
    COL.objects.link(o)
    me.shade_smooth()
    me.set_sharp_from_angle(angle=math.radians(angle))
    mod = o.modifiers.new("w", "WEIGHTED_NORMAL")
    mod.keep_sharp = True
    mod.weight = 60
    bpy.context.view_layer.update()
    new = bpy.data.meshes.new_from_object(o.evaluated_get(bpy.context.evaluated_depsgraph_get()))
    new.name = p.name
    o.modifiers.clear()
    o.data = new
    bpy.data.meshes.remove(me)
    if p.pivot is not None:
        o.matrix_world = p.pivot
    if unwrap:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=.002, area_weight=0, correct_aspect=True, scale_to_bounds=False)
        bpy.ops.object.mode_set(mode="OBJECT")
    if p.parent:
        o.parent = p.parent
        o.matrix_parent_inverse = Matrix()
        o.matrix_basis = p.parent.matrix_world.inverted() @ (p.pivot or Matrix())
    return o


def printed(p, mat, w, h, M, rect, z=0):
    """A small flat face that shows one rectangle (x, y, w, h in sheet pixels) of the print sheet."""
    b = add_faces([(-w / 2, -h / 2, z), (w / 2, -h / 2, z), (w / 2, h / 2, z), (-w / 2, h / 2, z)], [(0, 1, 2, 3)])
    uv = b.loops.layers.uv.new("UVMap")
    x, y, rw, rh = rect
    b.faces.ensure_lookup_table()
    for l, (a, c) in zip(b.faces[0].loops, ((0, 1), (1, 1), (1, 0), (0, 0))):
        l[uv].uv = ((x + a * rw) / 1024, 1 - (y + c * rh) / 1024)
    p.take(b, mat, M, solid=False)


def printed_disc(p, mat, r, M, rect, z=0, n=32):
    b = bmesh.new()
    uv = b.loops.layers.uv.new("UVMap")
    x, y, s, _ = rect
    ring = [b.verts.new((r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z)) for i in range(n)]
    f = b.faces.new(ring)
    for l in f.loops:
        c = l.vert.co
        l[uv].uv = ((x + s * (.5 + c.x / r * .5)) / 1024, 1 - (y + s * (.5 - c.y / r * .5)) / 1024)
    p.take(b, mat, M, solid=False)


# ---------------------------------------------------------------- colours
DASH, DASHTOP, LOWER = "VehicleInterior | dash", "VehicleInterior | dash top", "VehicleInterior | lower dash"
LINER, HEAD, PLASTIC = "VehicleInteriorTrim | driver wall", "VehicleInterior | sign housing", "VehicleTrimSatin | switchgear"
PALE, WHITE, PRINT = "VehicleInteriorTrim | equipment case", "VehicleLiveryWhite | camera case", "VehicleInterior | instrument print"
SEAT, INSERT, YELLOW = "VehicleSeatFabric | driver seat", "VehicleSeatInsert | driver seat", "VehicleLiveryYellow | rail"
CLEAR, SMOKE, FRAME = "VehicleInstrumentGlass | booth screen", "VehicleGlassTint", "VehicleTrimBlack | booth frame"
RUBBER, SCREEN, STEEL, BLACK = "VehicleRubberSeal", "VehicleScreen | dispatch", "VehicleBrushed", "VehicleTrimBlack"
LOOK = {
    DASH: ((.040, .043, .047), .62), DASHTOP: ((.021, .022, .024), .74), LOWER: ((.046, .049, .054), .66), LINER: ((.17, .175, .18), .60), HEAD: ((.030, .031, .034), .62),
    PLASTIC: ((.018, .018, .020), .45), PALE: ((.44, .46, .45), .50), WHITE: ((.70, .72, .71), .42), PRINT: ((.05, .05, .05), .45),
    SEAT: ((.030, .034, .042), .92), INSERT: ((.055, .066, .085), .90), FRAME: ((.020, .020, .022), .45), SCREEN: ((.02, .05, .06), .12),
    "VehicleInterior | needle": ((.85, .16, .04), .4), "VehicleInterior | paper": ((.78, .78, .74), .85), "VehicleInterior | rolled blind": ((.012, .012, .013), .8),
    "VehicleBelt | driver": ((.42, .10, .02), .75), "VehicleTrimSatin | park brake": ((.75, .52, .03), .4), "VehicleFloor | platform": ((.050, .052, .055), .8),
    "VehicleSteel | fare box": ((.40, .42, .44), .38, .85), "VehicleInteriorTrim | ceiling": ((.52, .52, .50), .7), CLEAR: ((.86, .90, .89), .04), "VehicleRubberSeal | bellows": ((.02, .02, .021), .8),
    "VehicleTrimSatin | red": ((.42, .02, .015), .4), "VehicleTrimSatin | green": ((.02, .22, .06), .4), "VehicleLiveryDark | card reader": ((.02, .045, .10), .4),
}


def textures():
    im = bpy.data.images.load(str(SHEET))
    im.name = "cockpit print"
    for name, emit in ((PRINT, 0), (SCREEN, .9)):
        m = mats.get(name, *LOOK[name])
        t = m.node_tree
        b = next(n for n in t.nodes if n.type == "BSDF_PRINCIPLED")
        i = t.nodes.new("ShaderNodeTexImage")
        i.image = im
        t.links.new(i.outputs["Color"], b.inputs["Base Color"])
        if emit:
            t.links.new(i.outputs["Color"], b.inputs["Emission Color"])
            b.inputs["Emission Strength"].default_value = emit


# ---------------------------------------------------------------- small hardware, in a local frame facing the user
def rocker(p, M, on=False):
    """A 22 x 40 mm rocker switch in its bezel."""
    cap(p, PLASTIC, (.0235, .042, .0034), M, 0)
    a, c = (.0085, .0045) if on else (.0045, .0085)
    y, w = .0175, .0088
    prof = [(-y, .003), (y, .003), (y, a), (0, .0052), (-y, c)]
    vs = [(s * w, q[0], q[1]) for s in (-1, 1) for q in prof]
    fs = [(0, 1, 2, 3, 4), (9, 8, 7, 6, 5), (6, 7, 2, 1), (7, 8, 3, 2), (8, 9, 4, 3)]
    p.take(add_faces(vs, fs), DASHTOP, M, solid=False)


def switches(p, q, M, n, row, on=(), pitch=.030):
    """A row of n rockers with its printed legend strip above (row 0 to 3 of the sheet)."""
    for i in range(n):
        rocker(p, M @ Matrix.Translation(((i - (n - 1) / 2) * pitch, 0, 0)), i in on)
    w = n * pitch
    cap(p, PLASTIC, (w, .0165, .002), M @ Matrix.Translation((0, .032, 0)), .0006)
    printed(q, PRINT, w - .002, .0145, M @ Matrix.Translation((0, .032, .0023)), (0, 512 + 36 * row + 2, 64 * n, 32))


def knob(p, M, r=.013, h=.016, mat=PLASTIC, mark=True):
    lathe(p, mat, [(r * 1.5, 0), (r * 1.5, .002), (r * 1.05, .003), (r, h * .85), (r * .86, h), (0, h)], M, 12)
    if mark:
        cap(p, "VehicleLiveryWhite", (.0022, r * .8, .0007), M @ Matrix.Translation((0, r * .45, h)), 0)


def vent(p, M, w=.13, h=.055, n=5):
    """A louvred air outlet: frame, dark back, tilted slats."""
    plate(p, PLASTIC, rr(w, h, .008, 2), [rr(w - .016, h - .016, .004, 1)], .012, M @ Matrix.Translation((0, 0, .006)), .0018, hole_t=.012)
    cap(p, "VehicleTrimBlack", (w - .012, h - .012, .001), M @ Matrix.Translation((0, 0, -.004)), 0)
    for i in range(n):
        y = (i - (n - 1) / 2) * (h - .018) / n
        tent(p, PLASTIC, w - .017, .0075, .0045, M @ Matrix.Translation((0, y, -.002)) @ Matrix.Rotation(math.radians(24), 4, "X"))
    for s in (-1, 1):
        tent(p, PLASTIC, h - .018, .003, .004, M @ Matrix.Translation((s * w * .17, 0, .0005)) @ Matrix.Rotation(math.pi / 2, 4, "Z"))


# ================================================================ build
def shelf(x):
    """The dash top under the windshield at this x: front y, front z, rear y, rear z."""
    zb = 1.29 + .055 * min(1, abs(x) / 1.15) ** 3
    k = smooth((x - .40) / .14)
    return fy(x, 1.29) + .05, zb - .012, lerp(lerp(-5.816, -5.776, smooth((x + .81) / .05)), -5.726, k), lerp(1.335, 1.292, k)


def dash_body():
    p = Part("Cockpit dash", DASH, DASHTOP, LOWER, PLASTIC)
    xs = [-1.222, -1.20, -1.12, -1.0, -.85, -.81, -.785, -.76, -.68, -.5, -.3, -.12, .05, .2, .34, .40, .44, .48, .52, .56, .66, .8, .95, 1.08, 1.17, 1.21, 1.23]
    rows = []
    for x in xs:
        yf, zf, yr, zr = shelf(x)
        r = .024
        arc = [(yr - r + r * math.sin(a), zr - r + r * math.cos(a)) for a in (0, .4, .8, 1.2, math.pi / 2)]
        low = 1.128 if x < .42 else 1.19
        rows.append([(x, y, z) for y, z in [(yf - .012, zf - .09), (yf - .006, zf - .012), (yf + .006, zf), (lerp(yf, yr, .35), lerp(zf, zr, .30) - .004), (lerp(yf, yr, .7), lerp(zf, zr, .72)), *arc, (yr + .004, lerp(zr, low, .5)), (yr, low + .012), (yr - .010, low), (yr - .07, low - .004)]])
    grid(p, DASHTOP, rows, flip=True)
    # the driver-side bulkhead behind the knees, down to the platform
    knee = lambda x: [(x, y, z) for y, z in ((-5.738, 1.235), (-5.752, 1.17), (-5.775, 1.05), (-5.80, .86), (-5.835, PLAT + .10), (-5.80, PLAT + .012), (-5.77, PLAT + .004))]  # noqa: E731
    grid(p, LOWER, [knee(x) for x in (.30, .5, .75, 1.0, 1.234)], flip=True)
    # curb-side bulkhead: a moulded sheet with a rounded access door and the heater grille (ramp photo)
    x0, x1, z0, z1 = -1.222, .10, FLOOR + .045, 1.124
    cx, cz = (x0 + x1) / 2, (z0 + z1) / 2
    M = frame((cx, -5.816, cz), (0, 1, 0))
    door = rr(.62, .50, .045, 3, cx - (-.47), .86 - cz)
    heat = rr(.25, .072, .008, 2, cx - (-1.055), .70 - cz)
    plate(p, LOWER, rr(x1 - x0, z1 - z0, .012, 2), [door, heat], .035, M, .004)
    plate(p, LOWER, offset(door, .007), [], .010, M @ Matrix.Translation((0, 0, -.003)), .004)
    sweep(p, RUBBER, [M @ V((a, b, -.001)) for a, b in offset(door, .0035)] + [M @ V((*offset(door, .0035)[0], -.001))], circle(.0050, 4), up=(0, 1, 0), caps=False)
    grille(p, M @ Matrix.Translation((cx + 1.055, .70 - cz, 0)), .25, .072)
    for a in (-.29, .29):  # quarter-turn latches of the access door
        lathe(p, STEEL, [(.011, 0), (.009, .0035), (0, .0035)], M @ Matrix.Translation((cx + .47 + a * .93, .86 - cz + .2, -.003)), 12)
        cap(p, BLACK, (.013, .0022, .0008), M @ Matrix.Translation((cx + .47 + a * .93, .86 - cz + .2, .0005)) @ Matrix.Rotation(.6, 4, "Z"), 0)
    # vinyl cove where the bulkhead meets the floor
    grid(p, "VehicleFloor | platform", [[(x, y, z) for y, z in ((-5.8145, .462), (-5.8125, .462), (-5.8115, .432), (-5.809, .408), (-5.802, .4025), (-5.752, .4012))] for x in (x0, x1 + .02)], flip=True)
    # filler between the shelf ends and the side walls, so no daylight shows at the pillar feet
    for s in (-1, 1):
        yf, zf, yr, zr = shelf(s * 1.2)
        yr = yr - .005 if s < 0 else yr + .025  # the leaf passes right behind the curb end
        rbox(p, DASHTOP, (.034, yr - yf + .025, .10), at(s * 1.226, (yf - .025 + yr) / 2, zr - .075), .006)
    finish(p)
    # defroster outlets along the glass
    p = Part("Cockpit defroster outlets", PLASTIC, BLACK)
    for x in (-.98, -.62, -.26, .10, .46, .98):
        yf, zf, yr, zr = shelf(x)
        d = .30
        slope = (shelf(x + .1)[0] - shelf(x - .1)[0]) / .2
        n = V((0, -(lerp(zf, zr, .3) - zf) / (.35 * (yr - yf)), 1))
        a = V((1, slope, (shelf(x + .1)[1] - shelf(x - .1)[1]) / .2)).normalized()
        n = (n - a * n.dot(a)).normalized()
        M = Matrix((a, n.cross(a), n)).transposed().to_4x4()
        M.translation = V((x, yf + .042, lerp(zf, zr, .3 * .042 / (.35 * (yr - yf))) + .0045))
        plate(p, PLASTIC, rr(d, .044, .009, 1), [rr(d - .014, .030, .005, 1)], .006, M, .0015, hole_t=.004)
        cap(p, BLACK, (d - .012, .032, .001), M @ Matrix.Translation((0, 0, -.0045)), 0)
        for i in range(10):
            tent(p, PLASTIC, .031, .0050, .0032, M @ Matrix.Translation(((i - 4.5) * .0275, 0, -.0037)) @ Matrix.Rotation(math.pi / 2, 4, "Z"))
    finish(p)


def grille(p, M, w, h):
    """Egg-crate heater grille in a recess."""
    cap(p, BLACK, (w, h, .001), M @ Matrix.Translation((0, 0, -.034)), 0)
    for i in range(1, 9):
        tent(p, STEEL, h - .001, .0028, .004, M @ Matrix.Translation((-w / 2 + w * i / 9, 0, -.011)) @ Matrix.Rotation(math.pi / 2, 4, "Z"))
    for i in range(1, 7):
        tent(p, STEEL, w - .001, .0026, .004, M @ Matrix.Translation((0, -h / 2 + h * i / 7, -.0095)))


# the binnacle hood: photos B, C and D put its crest at z 1.53 to 1.55 and its sides at x 0.48 and 1.10 at z 1.40
HC, HW, HB, HT, LIP = .79, .345, 1.282, 1.532, -5.640
LEAN = math.radians(16)
CN = V((0, math.cos(LEAN), math.sin(LEAN)))  # the dial panel's normal
CO = V((HC, -5.712, 1.2935))  # middle of the panel's lower edge


def arch(half, height, n=26, e=2.7):
    out = []
    for i in range(n + 1):
        a = math.pi * i / n
        c, s = math.cos(a), math.sin(a)
        out.append((half * math.copysign(abs(c) ** (2 / e), c), height * abs(s) ** (2 / e)))
    return out


def hood(t):
    """Section of the hood at t, 0 at the glass and 1 at the lip: y, half width, height."""
    y = lerp(-5.985, LIP, t)
    h = (HT - HB) * math.sin(math.pi / 2 * min(1, t / .66)) ** .82 + (.012 if t else .004)
    return y, HW * lerp(.74, 1, math.sin(math.pi / 2 * min(1, t / .7)) ** .8), h


def hood_z(x, y):
    t = (y - .088 * (abs(x - HC) / HW) ** 2 * .4 + 5.985) / (LIP + 5.985)
    _, w, h = hood(min(1, max(0, t)))
    return HB - .010 + h * max(0, 1 - (abs(x - HC) / w) ** 2.7) ** (1 / 2.7)


def binnacle():
    p = Part("Cockpit instrument hood", DASHTOP, DASH, PLASTIC)
    rows = []
    for t in (0, .08, .18, .3, .43, .57, .72, .87, 1):
        y, w, h = hood(t)
        rows.append([(HC + a, y + .088 * (abs(a) / HW) ** 2 * max(0, 1 - t / .6) ** 1.5, HB - .010 + b) for a, b in arch(w, h)])
    top = (HT - HB) + .012
    for dy, k in ((.004, .0015), (.0055, .005), (.004, .0085), (-.004, .0105)):  # rolled lip
        rows.append([(HC + a, LIP + dy, HB - .010 + b) for a, b in arch(HW - k, top - k)])
    inner = arch(HW - .0115, top - .0115)
    rows.append([(HC + a, LIP - .04, HB - .010 + b) for a, b in inner])
    low = lambda a, b: (HC + a, CO.y - .008 - b * math.tan(LEAN), HB - .010 + b * (1 - .030 / top))  # noqa: E731
    rows.append([low(a, b) for a, b in inner])
    grid(p, DASHTOP, rows, flip=True)
    # the dial panel closes the arch
    M = frame(CO, CN)
    outline = [(-a, (HB - .010 + b * (1 - .030 / top) - CO.z) / math.cos(LEAN)) for a, b in arch(HW - .012, top - .012)]
    outline = [(a, max(b, .001)) for a, b in outline]
    outline = [outline[0]] + [q for q, r in zip(outline[1:], outline) if (V(q) - V(r)).length > .004]
    area = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(outline, outline[1:] + outline[:1]))
    plate(p, DASH, outline if area > 0 else outline[::-1], [], .012, M, .003)
    # padded lower lip in front of the panel, under the dials
    lip = [(-5.745, 1.248), (-5.715, 1.221), (-5.674, 1.213), (-5.646, 1.226), (-5.635, 1.248), (-5.640, 1.270), (-5.657, 1.285), (-5.688, 1.2915), (-5.722, 1.2925)]
    cy, cz = -5.690, 1.250
    ends = ((0, .0), (.003, .55), (.010, .85), (.022, 1))
    st = [(HC - HW - .010 + d, k) for d, k in ends] + [(HC, 1)] + [(HC + HW + .010 - d, k) for d, k in ends[::-1]]
    grid(p, DASH, [[(x, lerp(cy, y, k), lerp(cz, z, k)) for y, z in lip] for x, k in st])
    finish(p)


def cluster():
    """Four round gauges, the warning lamps, and the light switches beside them. Needles turn about local +X, which points
    away from the driver, so a positive angle is clockwise for him (instruments.rs)."""
    M = frame(CO, CN)
    lx = lambda X: CO.x - X  # noqa: E731  world x to the panel's own x (his right)
    big, small = .048, .026
    dials = [("Speedometer", lx(DX + .080), .1120, big, (0, 0, 400, 400), 0.0), ("RPM", lx(DX - .040), .1120, big, (400, 0, 400, 400), 0.0),
             ("Fuel", lx(DX + .1765), .1440, small, (800, 0, 224, 224), .71), ("Temperature", lx(DX + .1765), .0750, small, (800, 224, 224, 224), .46)]
    X = -CN
    R = Matrix((X, V((1, 0, 0)), X.cross(V((1, 0, 0))))).transposed()
    piv = R.to_4x4()
    piv.translation = M @ V((lx(DX), .11, .004))
    root = bpy.data.objects.new("DashboardControls", None)
    root.empty_display_size = .05
    COL.objects.link(root)
    root.matrix_world = piv
    bpy.context.view_layer.update()
    p, q = Part("Cockpit cluster", PLASTIC, BLACK), Part("Cockpit dial faces", PRINT)
    g = Part("Cockpit cluster glass", "VehicleInstrumentGlass")
    # one moulded gauge carrier, a hair proud of the panel
    plate(p, PLASTIC, rr(.318, .168, .030, 4, lx(DX + .0605), .0945), [], .006, M @ Matrix.Translation((0, 0, .004)), .0025)
    for name, x, y, r, rect, reading in dials:
        D = M @ Matrix.Translation((x, y, .004))
        n = 26 if r > .04 else 18
        lathe(p, "VehicleTrimGloss", [(r + .0065, 0), (r + .0062, .0075), (r + .0040, .0095), (r + .0008, .0080), (r - .0012, .0012)], D, n)
        printed_disc(q, PRINT, r, D, rect, .0011, n)
        # the major marks again as solid bars over the print: the game files carry no pictures
        count, red = {"Speedometer": (9, ()), "RPM": (7, (5, 6)), "Fuel": (5, (0,)), "Temperature": (5, (4,))}[name]
        for i in range(count):
            a = math.radians(-132 + 264 * i / (count - 1))
            u, v = V((math.sin(a), math.cos(a), 0)), V((math.cos(a), -math.sin(a), 0))
            half = .0023  # 4.6 mm across on every dial, to outlast the cut
            vs = [D @ (u * r * k + v * h + V((0, 0, .0019))) for k, h in ((.68, -half), (.92, -half), (.92, half), (.68, half))]
            p.take(add_faces(vs, [(0, 3, 2, 1)]), "VehicleTrimSatin | red" if i in red else "VehicleLiveryWhite", None, solid=False)
        lathe(g, "VehicleInstrumentGlass", [(r - .0002, .0078), (0, .0078)], D, n)
        nd = Part("Needle_" + name, "VehicleInterior | needle", PLASTIC, parent=root)
        # drawn at reading 0, 132 degrees left of the top, in the pivot's own axes
        rot = root.matrix_world.to_3x3().to_4x4()
        rot.translation = D @ V((0, 0, .0045))
        L, wb, wt = r * .80, max(r * .062, .0024), .0022  # half widths: under 4 mm across, the game's cut drops the needle
        local = [(-L * .22, wb), (-L * .22, -wb), (L, -wt), (L, wt)]
        c, s = math.cos(math.radians(-132)), math.sin(math.radians(-132))
        spot = lambda a, b: (-(a * s + b * c), a * c - b * s)  # along the needle, across it -> local Y (his left), Z (up)  # noqa: E731
        # one face toward the driver: a thin solid is flattened to nothing by the game's cut
        nd.take(add_faces([(-.0008, *spot(a, b)) for a, b in local], [(3, 2, 1, 0)]), "VehicleInterior | needle", rot, solid=False)
        lathe(nd, PLASTIC, [(r * .15, -.0012), (r * .15, .0010), (r * .11, .0022), (0, .0022)], rot @ Matrix.Rotation(math.radians(-90), 4, "Y"), 10)
        nd.pivot = rot
        o = finish(nd)
        o.rotation_mode = "XYZ"
        o.rotation_euler = (math.radians(264 * reading), 0, 0)
    # warning lamp rows under the gauges
    W = M @ Matrix.Translation((lx(DX + .030), .0325, .004))
    cap(p, "VehicleTrimGloss", (.216, .032, .0016), W, .0007)
    printed(q, PRINT, .212, .0265, W, (0, 404, 800, 100), .0019)
    for X, y in ((DX - .083, .026), (DX + .205, .026), (DX + .205, .165)):
        screw(p, M @ Matrix.Translation((lx(X), y, .004)), .0038, BLACK)
    # light switches to his left
    x0 = DX + .228
    k = 4 if 1.072 - x0 > .15 else 3
    w = .030 * k + .024
    sx = lx(max(x0 + w / 2, .960))
    plate(p, PLASTIC, rr(w, .150, .012, 3, sx, .0925), [], .004, M @ Matrix.Translation((0, 0, .003)), .002)
    switches(p, q, M @ Matrix.Translation((sx, .046, .003)), k, 2, on=(1,))
    switches(p, q, M @ Matrix.Translation((sx, .103, .003)), k, 0, on=(0,))
    knob(p, M @ Matrix.Translation((sx + .036, .151, .003)), .0125, .017)
    knob(p, M @ Matrix.Translation((sx - .034, .151, .003)), .009, .013)
    for i in range(3):
        lathe(p, ("VehicleTrimSatin | green", "VehicleIndicator", "VehicleTrimSatin | red")[i], [(.0045, 0), (.0045, .002), (0, .0042)], M @ Matrix.Translation((sx + .012 - .0115 * i, .153, .003)), 8)
    finish(p)
    finish(q, unwrap=False)
    finish(g)


def console():
    """The centre stack: a wedge on his right that turns to face him, with switches, transmission pad, heater knobs and vents."""
    n = V((.80, .60, 0))
    A, B, C, D = V((.215, -5.37, 0)), V((.45, -5.683, 0)), V((.45, -5.80, 0)), V((.043, -5.80, 0))
    A2 = V((.043, -5.499, 0))          # the aisle side runs square to the control face first, so the whole panel has the stack under it
    ztop = 1.045
    top = lambda q: ztop + .80 * (A - q).dot(n)  # noqa: E731
    p, q = Part("Cockpit centre stack", DASH, PLASTIC, LOWER), Part("Cockpit switch legends", PRINT)
    ZS = 1.317
    cut = (ZS - ztop) / .80
    dA, dC, d2 = (A - D).dot(n), (A - C).dot(n), (A - A2).dot(n)
    E1, G1 = A2.lerp(D, (cut - d2) / (dA - d2)), D.lerp(C, (dA - cut) / (dA - dC))
    base = [A, B, C, G1, D, E1, A2]
    vs = []
    for z0, k0 in ((FLOOR + .004, .012), (.99, .012), (1.010, 0)):
        for k, c in enumerate(base):
            pull = -n * k0 if k in (0, 1) else V((0, 0, 0))
            vs.append((c + pull).to_tuple()[:2] + (z0,))
    vs += [(c.x, c.y, min(ZS, top(c))) for c in base]
    m = len(base)
    fs = [(i * m + j, i * m + (j + 1) % m, i * m + m + (j + 1) % m, i * m + m + j) for i in range(3) for j in range(m)] + [(21, 22, 23, 24, 26, 27), (24, 25, 26)]
    b = add_faces(vs, fs)
    bmesh.ops.recalc_face_normals(b, faces=b.faces)
    if sum(f.normal.z for f in b.faces) < 0:
        bmesh.ops.reverse_faces(b, faces=b.faces)
    b.verts.ensure_lookup_table()
    keep = {(21, 22), (22, 23), (26, 27), (27, 21), (14, 21), (15, 22), (20, 27)}
    pick = [b.edges.get((b.verts[i], b.verts[j])) for i, j in keep]
    bmesh.ops.bevel(b, geom=[e for e in pick if e], offset=.011, segments=2, profile=.5, affect="EDGES")
    p.take(b, DASH, None, solid=False)
    # the sloped control face
    slope = V((n.x * .80, n.y * .80, 1)).normalized()
    mid = (A + B) / 2 - n * .118 + V((-.012, .016, 0))
    M = frame((mid.x, mid.y, top(mid) + .0002), slope)
    plate(p, PLASTIC, rr(.338, .214, .014, 3), [], .004, M @ Matrix.Translation((0, 0, .0022)), .002)
    F = M @ Matrix.Translation((0, 0, .0022))
    switches(p, q, F @ Matrix.Translation((-.008, -.076, 0)), 8, 1, on=(1, 4))
    switches(p, q, F @ Matrix.Translation((-.008, -.014, 0)), 8, 3, on=(2,))
    # transmission selector: six square keys under a small display
    for i in range(6):
        k = F @ Matrix.Translation((.022 + .026 * i - .0, .056, 0))
        cap(p, DASHTOP, (.022, .026, .006), k, .002)
    printed(q, PRINT, .152, .010, F @ Matrix.Translation((.087, .081, .0008)), (0, 512 + 2, 512, 32))
    cap(p, "VehicleTrimGloss", (.156, .014, .0006), F @ Matrix.Translation((.087, .081, 0)), 0)
    for i in range(3):
        knob(p, F @ Matrix.Translation((-.112 + .040 * i, .066, 0)), .0125, .017)
    # two louvred outlets on the upright face, turned to his legs, and the hazard-red stop button
    for i, s in enumerate((.10, .27)):
        c = A.lerp(B, s / (A - B).length * 1.0) - n * .0
        G = frame((c.x, c.y, .955), n)
        vent(p, G @ Matrix.Translation((0, 0, -.0055)), .135, .058)
    c = A.lerp(B, .5)
    G = frame((c.x - n.x * .0118, c.y - n.y * .0118, .74), n)
    plate(p, LOWER, rr(.30, .26, .02, 3), [], .004, G @ Matrix.Translation((0, 0, .0032)), .002)
    for sx in (-1, 1):
        for sy in (-1, 1):
            screw(p, G @ Matrix.Translation((sx * .137, sy * .117, .0032)), .005, BLACK, 8)
    finish(p)
    finish(q, unwrap=False)
    # radio handset on the stack's aisle side, with its coiled cord
    p = Part("Cockpit radio handset", PLASTIC, BLACK)
    side, h = V((-1, 0, 0)), A2.lerp(D, .62)
    G = frame((h.x, h.y, 1.02), side)
    rbox(p, BLACK, (.050, .085, .016), G @ Matrix.Translation((0, 0, .008)), .004)
    body = [[G @ V((sx * w, y, z)) for sx, z in ((-1, .017), (-1, .036), (-.6, .045), (.6, .045), (1, .036), (1, .017))] for y, w in ((-.055, .020), (-.045, .026), (.0, .026), (.045, .031), (.062, .027))]
    grid(p, PLASTIC, body, close=True, caps=True)
    for i in range(4):
        cap(p, BLACK, (.034, .0022, .001), G @ Matrix.Translation((0, .022 + .008 * i, .045)), 0)
    path = []
    for i in range(49):
        t = i / 48
        a = 2 * math.pi * 8 * t
        c = V((0, -.06 - .30 * math.sin(math.pi * t * .5) + .16 * smooth((t - .6) / .4), .026 + .012 * math.sin(math.pi * t))) + V((.075 * smooth((t - .35) / .65), 0, 0))
        r = .0072 * min(1, t * 12, (1 - t) * 12)
        path.append(G @ (c + V((r * math.cos(a), 0, r * math.sin(a)))))
    tube(p, BLACK, path, .0019, 3, caps=True)
    finish(p, angle=50)


def wheel_and_column():
    """The steering wheel turns about local +X, which runs down the column away from the driver (instruments.rs)."""
    ax = V((0, math.cos(TILT), math.sin(TILT)))  # up the column, toward him
    X = -ax
    Y = V((1, 0, 0))
    R = Matrix((X, Y, X.cross(Y))).transposed().to_4x4()
    R.translation = WHEEL
    F = frame(WHEEL, ax)  # local z toward him, y = top of the wheel
    p = Part("SteeringWheel_Rim", "VehicleLeather | wheel rim", PLASTIC, "VehicleMetalDark", pivot=R)
    LOOK["VehicleLeather | wheel rim"] = ((.016, .016, .017), .48)
    # rim: 0.46 m across, a 28 x 32 mm grip
    n, rings = 44, []
    for i in range(n):
        a = 2 * math.pi * i / n
        c = V((math.cos(a), math.sin(a), 0))
        rings.append([F @ (c * (.2155 + .0145 * math.cos(b)) + V((0, 0, .016 * math.sin(b)))) for b in (2 * math.pi * j / 8 for j in range(8))])
    grid(p, "VehicleLeather | wheel rim", rings + [rings[0]], close=True, flip=True)
    # four spokes in pairs, swept from the hub up to the rim
    for a in (12, 168, 218, 322):
        t = math.radians(a)
        u, w = V((math.cos(t), math.sin(t), 0)), V((-math.sin(t), math.cos(t), 0))
        rows = []
        for r, z, hw, th in ((.040, -.034, .024, .0075), (.075, -.030, .0205, .0068), (.120, -.019, .0165, .0058), (.170, -.0075, .0145, .0052), (.2075, -.001, .0165, .0055)):
            c = u * r + V((0, 0, z))
            rows.append([F @ (c + w * (hw * a_) + V((0, 0, th * b_))) for a_, b_ in ((-1, -.3), (-.72, -1), (.72, -1), (1, -.3), (1, .3), (.72, 1), (-.72, 1), (-1, .3))])
        grid(p, PLASTIC, rows, close=True, caps=True)
    lathe(p, PLASTIC, [(0, -.050), (.050, -.050), (.056, -.044), (.058, -.024), (.054, -.014), (.0425, -.0100)], F, 22)
    lathe(p, "VehicleLeather | wheel rim", [(.0435, -.0105), (.0425, -.006), (.034, -.0025), (0, -.0015)], F, 22)
    o = finish(p)
    # column, shroud, stalk, boot
    p = Part("Cockpit steering column", PLASTIC, RUBBER, "VehicleRubberSeal | bellows", "VehicleMetalDark")
    foot = WHEEL - ax * ((WHEEL.z - PLAT) / ax.z)
    lathe(p, "VehicleMetalDark", [(.024, -.16), (.024, -.0505)], F, 12)
    sec = rr(.098, .110, .030, 2)
    rows = [[F @ V((a * k, b * k - .004, z)) for a, b in sec] for z, k in ((-.060, .80), (-.064, .92), (-.074, 1), (-.16, 1), (-.235, .94), (-.243, .88), (-.246, .60))]
    grid(p, PLASTIC, rows, close=True, caps=True)
    F2 = frame(foot, ax)
    L = (WHEEL - foot).length
    lathe(p, "VehicleMetalDark", [(.034, .10), (.034, L - .235)], F2, 14)
    prof = [(.088, .034)]
    for i in range(5):  # bellows boot
        r = lerp(.076, .042, i / 4)
        prof += [(r + .006, .040 + .021 * i), (r - .004, .051 + .021 * i)]
    lathe(p, "VehicleRubberSeal | bellows", prof + [(.034, .150)], F2, 14)
    lathe(p, RUBBER, [(.112, -.001), (.110, .010), (.092, .032), (.086, .040)], frame((foot.x, foot.y + .012, PLAT + .0035), (0, .18, 1)), 16)
    # turn/dimmer stalk and tilt pedal
    s0 = F @ V((-.045, .01, -.10))
    tube(p, PLASTIC, bend([s0, F @ V((-.13, .025, -.095)), F @ V((-.175, .032, -.078))], .02, 3), .0062, 6, up=(0, 1, 0))
    rbox(p, PLASTIC, (.040, .017, .014), F @ Matrix.Translation((-.180, .033, -.076)) @ Matrix.Rotation(.2, 4, "Z"), .005)
    tube(p, "VehicleMetalDark", [F @ V((.045, -.02, -.19)), F @ V((.085, -.03, -.185))], .005, 6)
    rbox(p, BLACK, (.030, .016, .016), F @ Matrix.Translation((.094, -.032, -.184)), .005)
    finish(p)
    return o


def platform_and_pedals():
    p = Part("Cockpit platform", "VehicleFloor | platform", "VehicleBrushed", YELLOW, LOWER, RUBBER, PLASTIC)
    y0, y1 = -5.80, -4.556
    # deck and its aisle-side riser, one folded sheet
    prof = [(STEP_X, FLOOR + .004), (STEP_X, PLAT - .010), (STEP_X + .003, PLAT - .003), (STEP_X + .010, PLAT), (WALL - .002, PLAT)]
    grid(p, "VehicleFloor | platform", [[(x, y, z) for x, z in prof] for y in (-5.385, y1)])
    grid(p, "VehicleFloor | platform", [[(x, y, z) for x, z in ((STEP_X + .02, PLAT), (WALL - .002, PLAT))] for y in (y0, -5.385)])
    # nosing: aluminium angle with a yellow anti-slip insert
    nose = [(-.0035, -.040), (-.0035, .0035), (.052, .0035), (.052, .0005), (-.0005, .0005), (-.0005, -.040)]
    sweep(p, "VehicleBrushed", [(STEP_X, y, PLAT) for y in (-5.375, -4.60)], [(-a, b) for a, b in nose][::-1], caps=True)
    rbox(p, YELLOW, (.034, .755, .003), at(STEP_X + .027, -4.988, PLAT + .0042), .0008)
    # floor mat strip between the aisle floor and the riser
    rbox(p, "VehicleFloor | platform", (STEP_X + .246, 1.10, .0032), at((STEP_X - .25) / 2, -5.13, FLOOR + .0022), .001)
    # treadle pedals (his right foot)
    for x, w, h, ang, z in ((DX - .165, .082, .235, 42, .030), (DX - .055, .088, .150, 38, .085)):
        n = V((0, math.sin(math.radians(ang)), math.cos(math.radians(ang))))
        M = frame((x, -5.645, PLAT + z + h / 2 * math.sin(math.radians(ang))), n)
        M = frame((x, -5.640, PLAT + z + h / 2 * math.sin(math.radians(ang)) * .9), n, up=(0, -1, .3))
        rbox(p, "VehicleMetalDark", (w, h, .010), M, .003)
        rbox(p, RUBBER, (w - .006, h - .008, .008), M @ Matrix.Translation((0, 0, .008)), .003)
        for i in range(int(h / .021)):
            tent(p, RUBBER, w - .018, .013, .004, M @ Matrix.Translation((0, -h / 2 + .018 + .021 * i, .012)))
        foot = M @ V((0, -h / 2 + .012, -.006))
        rbox(p, "VehicleMetalDark", (w * .8, .05, max(.02, foot.z - PLAT + .012)), at(foot.x, foot.y, (foot.z + PLAT) / 2), .003)
        tube(p, "VehicleMetalDark", [M @ V((0, h * .22, -.005)), (x, -5.79, PLAT + .10)], .009, 8)
    # turn signal and high-beam foot switches on a raked rest (his left foot)
    R = frame((min(DX + .27, .93), -5.615, PLAT + .045), (0, .42, .9), up=(0, -1, .4))
    rbox(p, LOWER, (.215, .165, .012), R, .004)
    b = R @ V((0, -.075, 0)), R @ V((0, .075, 0))
    rbox(p, LOWER, (.200, .14, .052), at(R.translation.x, R.translation.y - .01, PLAT + .024), .004)
    for x, y in ((-.062, .018), (.018, .018), (.075, -.035)):
        lathe(p, "VehicleBrushed", [(.026, 0), (.026, .004), (.023, .007), (.020, .007)], R @ Matrix.Translation((x, y, .006)), 18)
        lathe(p, RUBBER, [(.020, .004), (.020, .017), (.017, .021), (0, .0225)], R @ Matrix.Translation((x, y, .006)), 18)
    finish(p)


def seat():
    """Air-suspended driver's seat. The hip point sits 0.09 above the loaded cushion."""
    hx, hy, hz = HIP
    p = Part("Cockpit driver seat", SEAT, INSERT, "VehicleRubberSeal | bellows", "VehicleMetalDark", PLASTIC, RUBBER)
    top = hz - .085

    def cushion_ring(y, w, z, th, bol, pinch=1):
        """Section across the cushion: raised side bolsters, a flatter middle, a seam groove between them."""
        pts = [(-1, -.55), (-1, .15), (-.94, .75), (-.80, 1.0), (-.66, .72), (-.61, .30), (-.56, .42), (-.28, .50), (0, .52), (.28, .50), (.56, .42), (.61, .30), (.66, .72), (.80, 1.0), (.94, .75), (1, .15), (1, -.55), (.88, -1), (-.88, -1)]
        return [V((hx + a * w, y, z + (b * bol if b > 0 else b * th) * pinch)) for a, b in pts]

    rows = []
    for t, w, dz, pin in ((0, .205, -.030, .35), (.02, .228, -.012, .72), (.07, .242, 0, .95), (.3, .248, .004, 1), (.55, .248, .006, 1), (.8, .246, .012, 1), (.93, .238, .008, .95), (.98, .222, -.008, .75), (1, .200, -.030, .38)):
        rows.append(cushion_ring(hy + .155 - .455 * t, w, top + dz - .025, .075, .055, pin))
    pad(p, SEAT, rows, INSERT, range(6, 10))
    # back: the same section stood up, reclined 14 degrees, waisted, with a lumbar swell
    rec = math.radians(14)
    o, up, out = V((hx, hy + .128, top + .035)), V((0, math.sin(rec), math.cos(rec))), V((0, -math.cos(rec), math.sin(rec)))
    rows = []
    H = .615
    for t, w, fwd, pin in ((0, .196, .006, .45), (.03, .214, .012, .8), (.10, .226, .020, 1), (.28, .232, .030, 1), (.5, .234, .018, 1), (.72, .226, .008, 1), (.90, .206, .004, .95), (.97, .186, .002, .75), (1, .160, -.004, .40)):
        c = o + up * (H * t) + out * fwd
        pts = [(-1, -.55), (-1, .15), (-.94, .75), (-.80, 1.0), (-.66, .72), (-.61, .30), (-.56, .42), (-.28, .50), (0, .52), (.28, .50), (.56, .42), (.61, .30), (.66, .72), (.80, 1.0), (.94, .75), (1, .15), (1, -.55), (.88, -1), (-.88, -1)]
        rows.append([c + V((a * w, 0, 0)) + out * ((b * .050 if b > 0 else b * .062) * pin) for a, b in pts])
    pad(p, SEAT, rows, INSERT, range(6, 10))
    # back shell and head rest
    shell = [[o + up * (H * t) + out * (-.066 - d) + V((a * w, 0, 0)) for a, d in ((-1, -.03), (-.98, .004), (-.8, .014), (0, .020), (.8, .014), (.98, .004), (1, -.03))] for t, w in ((.02, .19), (.06, .215), (.3, .222), (.6, .222), (.9, .195), (.985, .165))]
    grid(p, PLASTIC, shell, flip=True)
    c = o + up * (H + .115) + out * .018
    rows = []
    for t, w, d in ((-1, .098, .55), (-.9, .118, .8), (-.55, .130, 1), (0, .134, 1.04), (.55, .128, 1), (.9, .112, .8), (1, .092, .5)):
        rows.append([c + up * (.088 * t) + V((a * w, 0, 0)) + out * (b * .042 * d) for a, b in ((-1, -.6), (-1, .4), (-.86, .95), (-.4, .82), (0, .78), (.4, .82), (.86, .95), (1, .4), (1, -.6), (.8, -1), (-.8, -1))])
    pad(p, SEAT, rows, INSERT, range(3, 5))
    for s in (-1, 1):
        tube(p, "VehicleBrushed", [o + up * (H - .05) + V((s * .055, 0, 0)) + out * -.01, c - up * .06 + V((s * .055, 0, 0))], .006, 8)
    # pan, scissor frame behind a bellows skirt, slides, base plate
    rbox(p, "VehicleMetalDark", (.40, .41, .020), at(hx, hy - .055, top - .103), .004)
    z1, z0 = top - .113, PLAT + .040
    sec, rows = rr(.33, .36, .05, 2), []
    k = max(3, round((z1 - z0) / .032))
    for i in range(k + 1):
        z = lerp(z0, z1, i / k)
        rows.append([(hx + a, hy - .05 + b, z) for a, b in sec])
        if i < k:
            rows.append([(hx + a * .915, hy - .05 + b * .925, z + (z1 - z0) / k / 2) for a, b in sec])
    grid(p, "VehicleRubberSeal | bellows", rows, close=True)
    rbox(p, "VehicleMetalDark", (.36, .40, .016), at(hx, hy - .05, PLAT + .032), .004)
    for s in (-1, 1):
        rbox(p, "VehicleMetalDark", (.036, .44, .024), at(hx + s * .145, hy - .05, PLAT + .0125), .003)
        for y in (-.19, .19):
            lathe(p, "VehicleSteel", [(.0115, 0), (.0110, .009), (0, .010)], at(hx + s * .145, hy - .05 + y, PLAT + .0245), 6)
    # adjuster knobs, slide lever, arm rest on the aisle side
    for i in range(3):
        lathe(p, PLASTIC, [(.016, 0), (.016, .018), (.012, .022), (0, .022)], frame((hx - .247, hy + .05 - .075 * i, top - .065), (-1, 0, 0)), 9)
    rbox(p, PLASTIC, (.012, .26, .060), at(hx - .242, hy - .03, top - .065), .005)
    tube(p, "VehicleMetalDark", bend([(hx - .13, hy - .16, top - .118), (hx - .13, hy - .285, top - .125), (hx + .13, hy - .285, top - .125), (hx + .13, hy - .16, top - .118)], .03, 3), .006, 6)
    a0 = o + up * .235 + V((-.262, 0, 0))
    arm = [a0 + V((0, .012, 0)), a0 + V((0, -.03, .004)), a0 + V((0, -.16, .012)), a0 + V((0, -.27, .014)), a0 + V((0, -.302, .010))]
    sweep(p, SEAT, arm, rr(.052, .044, .018, 2), scale=[.7, 1, 1, .95, .6])
    lathe(p, PLASTIC, [(.024, -.002), (.024, .010), (.018, .014), (0, .014)], frame(a0 + V((-.022, 0, 0)), (-1, 0, 0)), 14)
    finish(p, angle=40)
    # belt: shoulder reel at the seat top, parked across the back edge to the outboard anchor, tongue and buckle
    p = Part("Cockpit driver belt", "VehicleBelt | driver", PLASTIC, STEEL)
    s = V((hx + .205, 0, 0)) - V((hx, 0, 0))
    a = o + up * (H - .035) + s * .72 + out * .062
    m1, m2 = o + up * .38 + s * 1.0 + out * .072, o + up * .12 + s * 1.12 + out * .068
    b = V((hx + .252, hy + .075, top - .055))
    path = bend([a + up * .012 - out * .10, a + up * .016, a, m1, m2, b], .04, 2)
    strap = [(-.0235, -.0008), (.0235, -.0008), (.0235, .0008), (-.0235, .0008)]
    rows = []
    for i, c in enumerate(path):
        rows.append([c + V((1, 0, 0)) * u + (out if i else up) * w for u, w in strap])
    grid(p, "VehicleBelt | driver", rows, close=True, caps=True)
    rbox(p, PLASTIC, (.075, .052, .040), frame(a - out * .075, out, up), .006)
    t = m2.lerp(b, .35)
    rbox(p, STEEL, (.056, .030, .0045), frame(t + out * .002, out + V((.35, 0, 0)), up), .002)
    rbox(p, PLASTIC, (.058, .020, .012), frame(t + out * .003 + up * .016, out + V((.35, 0, 0)), up), .003)
    rbox(p, PLASTIC, (.044, .018, .070), at(hx + .254, hy + .070, top - .066), .005)
    tube(p, STEEL, [(hx - .262, hy + .10, top - .10), (hx - .268, hy + .055, top - .01)], .006, 6)
    rbox(p, PLASTIC, (.022, .046, .070), at(hx - .270, hy + .040, top + .020, rx=.35), .005)
    rbox(p, "VehicleTrimSatin | red", (.013, .020, .004), at(hx - .270, hy + .028, top + .0545, rx=.35), .001)
    finish(p)
    e = bpy.data.objects.new("Seat_FL", None)
    e.empty_display_size = .08
    e.location = HIP
    COL.objects.link(e)


def side_wall():
    """Driver's window wall, sill, and the left console with the door control."""
    p = Part("Cockpit driver wall", LINER, DASH, PLASTIC, BLACK, STEEL)
    yc, zc = -5.183, (PLAT + 2.42) / 2
    M = frame((WALL, yc, zc), (-1, 0, 0))  # its x runs toward -Y? see below
    # frame() gives x = up x n = (0, 0, 1) x (-1, 0, 0) = (0, -1, 0): local x is forward
    outer = [(-(-4.557 - yc), PLAT + .003 - zc), (-(-5.812 - yc), PLAT + .003 - zc), (-(-5.812 - yc), 2.42 - zc), (-(-4.557 - yc), 2.42 - zc)]
    # the `sides` window tunnel ends at x 1.236 on this outline; the opening is 3 mm inside it
    loop = [(yc - y, z - zc) for y, z in ((-5.7475, 1.360), (-5.6535, 2.319), (-4.821, 2.319), (-4.821, 1.360))]
    mid = [tuple((V(loop[3]) + V(loop[0])) / 2)]
    hole = [tuple(q.to_2d()) for q in bend([(*a, 0) for a in mid + loop + mid], .084, 4)[:-1]]
    if sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(hole, hole[1:] + hole[:1])) < 0:
        hole = hole[::-1]
    plate(p, LINER, outer, [hole], .004, M, .003)
    # black gasket round the opening
    ring = offset(hole, -.004)
    sweep(p, RUBBER, [M @ V((a, b, .001)) for a, b in ring] + [M @ V((*ring[0], .001))], circle(.0058, 5), up=(-1, 0, 0), caps=False)
    for y in (-5.70, -5.2, -4.66):
        for z in (1.24, 2.385):
            screw(p, frame((WALL - .0002, y, z), (-1, 0, 0)), .006, PLASTIC, 8)
    # left console: arm-rest height beside him, rising into the dash
    q = Part("Cockpit left switch legends", PRINT)
    x0, base = 1.035, PLAT + .43
    zt = lambda y: base + .215 * smooth((-5.22 - y) / .42)  # noqa: E731
    rows = []
    for y in (-4.80, -4.808, -4.95, -5.1, -5.22, -5.29, -5.36, -5.43, -5.5, -5.57, -5.66, -5.70):
        z = zt(y) - (.010 if y == -4.80 else 0)
        rows.append([(x0 + .012, y, PLAT + .02), (x0 + .012, y, z - .055), (x0, y, z - .040), (x0, y, z - .012), (x0 + .004, y, z - .003), (x0 + .013, y, z), (1.2335, y, z + .012)])
    grid(p, DASH, rows, flip=True)
    e = rows[0]
    p.take(add_faces([*e, (1.2335, -4.80, PLAT + .02)], [tuple(range(8))[::-1]]), DASH, None, solid=False)
    # door controller: slotted quadrant plate and a cranked lever with a grip
    y = -5.02
    P = frame((1.13, y, zt(y) + .0072), (-.06, 0, 1), up=(0, -1, 0))
    plate(p, PLASTIC, rr(.118, .215, .012, 3), [], .004, P @ Matrix.Translation((0, 0, .002)), .002)
    cap(p, BLACK, (.013, .165, .0008), P @ Matrix.Translation((0, 0, .002)), 0)
    for i in range(5):
        cap(p, "VehicleLiveryWhite", (.014, .0022, .0004), P @ Matrix.Translation((.026, -.066 + .033 * i, .002)), 0)
    tube(p, STEEL, bend([P @ V((0, .035, .001)), P @ V((0, .040, .055)), P @ V((-.012, .058, .098))], .02, 3), .0062, 8)
    lathe(p, BLACK, [(0, -.018), (.012, -.016), (.0165, -.004), (.018, .012), (.0155, .026), (.008, .034), (0, .0355)], frame(P @ V((-.013, .060, .102)), P.to_3x3() @ V((-.25, .4, 1))), 14)
    # parking brake valve on the rise: a square yellow button
    y = -5.40
    n = V((-.06, .215 / .42 * 1.35, 1))
    P = frame((1.165, y, zt(y) + .009), n, up=(0, -1, .5))
    lathe(p, PLASTIC, [(.027, 0), (.027, .010), (.022, .014), (.012, .014), (.012, .034)], P, 18)
    rbox(p, "VehicleTrimSatin | park brake", (.050, .050, .022), P @ Matrix.Translation((0, 0, .044)) @ Matrix.Rotation(math.pi / 4, 4, "Z"), .005, 2)
    P = frame((1.088, y + .005, zt(y + .005) + .0065), n, up=(0, -1, .5))
    switches(p, q, P @ Matrix.Rotation(math.pi / 2, 4, "Z") @ Matrix.Translation((0, 0, .002)), 4, 2)
    # mirror joystick and cup well
    y = -4.88
    P = frame((1.13, y, zt(y) + .0072), (-.06, 0, 1), up=(0, -1, 0))
    lathe(p, PLASTIC, [(.036, 0), (.036, .004), (.031, .006), (.029, .002), (.027, -.004)], P, 18)
    lathe(p, BLACK, [(.027, -.003), (0, -.004)], P, 18)
    # heater louvres low on the left panel, facing his feet
    vent(p, frame((x0 + .0115, -5.40, PLAT + .20), (-1, 0, 0)) @ Matrix.Translation((0, 0, -.0055)), .20, .070, 6)
    finish(p)
    finish(q, unwrap=False)


CEIL = lambda x: 2.62 - .20 * min(1, max(0, (abs(x) - .50) / .735)) ** 2  # noqa: E731


def pillars():
    """Inside covers of both windshield corner posts, from the glass edge back to the side wall and the door."""
    p = Part("Cockpit pillar covers", LINER)
    half = lambda z: float(np.interp(z, [1.30, 1.36, 1.45, 1.6, 1.85, 2.2, 2.38, 2.42], [1.13, 1.165, 1.205, 1.235, 1.250, 1.248, 1.240, 1.238]))  # noqa: E731
    lean = lambda z: float(np.interp(z, [1.45, 1.60, 1.87, 2.00, 2.11, 2.23, 2.36, 2.44], [-5.832, -5.818, -5.790, -5.775, -5.758, -5.735, -5.706, -5.680]))  # noqa: E731
    for s in (-1, 1):
        rows = []
        for z in (1.27, 1.33, 1.38, 1.45, 1.55, 1.7, 1.87, 2.0, 2.11, 2.23, 2.36, 2.42):
            h = half(z) - .010
            a = V((h, fy(h, z) + .022))
            b = V((WALL, -5.809 if s > 0 else lean(z) + .012))
            m = (a + b) / 2 + V((-.016, .012))
            q = [a + V((.006, -.010)), a, a.lerp(m, .3) + V((-.002, .003)), m, m.lerp(b, .5) + V((-.0015, .002)), b, b + V((.012, -.002))]
            rows.append([(s * c.x, c.y, z) for c in q])
        grid(p, LINER, rows, close=True, flip=s > 0)
    finish(p, angle=50)


def header():
    """The sign housing above the windshield, seen from the seats and from outside under the sign glass."""
    p = Part("Cockpit sign housing", HEAD, PLASTIC, STEEL, BLACK, "VehicleSpeaker")
    rows = []
    xs = (-1.232, -1.2, -1.12, -.98, -.944, -.942, -.80, -.798, -.7, -.35, 0, .35, .7, .98, 1.12, 1.2, 1.232)
    for x in xs:
        y = fy(x, 2.36) + .012
        z = 2.262 + .016 * (abs(x) / 1.232) ** 2
        prof = [(y + .004, 2.375), (y, 2.352), (y + .010, 2.343), (max(y + .06, -5.80), 2.300), (max(y + .08, -5.755), z + .008), (-5.70, z), (-5.605, z), (-5.584, z + .006), (-5.572, z + .020), (-5.566, z + .045), (-5.530, 2.44), (-5.520, 2.52), (-5.512, CEIL(x) + .004)]
        lip = [(y + .004, 2.396), (y, 2.388), (y + .010, 2.381)]
        if x < -.943:
            prof = lip + [(lerp(y + .030, -5.745, t), 2.379) for t in (0, .35, .7, 1)] + [(-5.735, 2.380), (-5.725, 2.383), (-5.718, 2.390), (-5.714, 2.44), (-5.711, 2.52), (-5.708, CEIL(x) + .004)]
        elif x < -.799:
            prof = lip + [(prof[3][0], 2.379), (prof[4][0], 2.379), (-5.70, 2.379), (-5.605, 2.379), (-5.584, 2.3815), (-5.572, 2.387), (-5.566, 2.396)] + prof[10:]
        rows.append([(x, a, min(b, CEIL(x) + .004)) for a, b in prof])
    grid(p, HEAD, rows)
    for r, k in ((rows[0], 1), (rows[-1], -1)):  # closed ends, seen through his window
        q = r[:10] + r[-1:]
        p.take(add_faces(q, [tuple(range(len(q)))[::k]]), HEAD, None, solid=False)
    # two service doors in the rear face, with seams, hinges and quarter-turn latches
    n = V((0, .9725, -.2)).normalized()
    for x, w in ((-.545, .48), (.70, .80)):
        z = 2.375
        M = frame((x, -5.5455 - .0, z), n)
        plate(p, HEAD, rr(w, .125, .012, 3), [], .008, M @ Matrix.Translation((0, 0, .004)), .0025)
        for s in (-1, 1):
            L = M @ Matrix.Translation((s * w * .41, -.040, .004))
            lathe(p, STEEL, [(.011, 0), (.009, .0035), (0, .0035)], L, 12)
            cap(p, BLACK, (.013, .0022, .0006), L @ Matrix.Translation((0, 0, .0036)) @ Matrix.Rotation(.5 * s, 4, "Z"), 0)
            cap(p, HEAD, (.060, .016, .007), M @ Matrix.Translation((s * w * .31, .064, .0)), .002)
    # passenger message board, unlit
    M = frame((0, -5.5455, 2.375), n)
    plate(p, PLASTIC, rr(.50, .105, .008, 2), [rr(.470, .075, .004, 2)], .012, M @ Matrix.Translation((0, 0, .012)), .002, hole_t=.004)
    q = Part("Cockpit message board", PRINT)
    printed(q, PRINT, .472, .077, M, (0, 664, 480, 80), .0085)
    finish(q, unwrap=False)
    # driver's speaker and dome lamp in the underside
    D = frame((DX, -5.655, 2.2622), (0, 0, -1), up=(0, 1, 0))
    lathe(p, "VehicleSpeaker", [(.046, -.004), (.046, .004), (.040, .006), (0, .0075)], D @ Matrix.Translation((.22, 0, 0)), 16)
    plate(p, PLASTIC, rr(.20, .060, .012, 3), [rr(.176, .038, .008, 3)], .010, D @ Matrix.Translation((-.02, 0, .008)), .002, hole_t=.006)
    rbox(p, "VehicleHeadliner", (.180, .042, .004), D @ Matrix.Translation((-.02, 0, .0035)), .001)
    finish(p)
    # ceiling between the housing and the booth panel, on his side
    p = Part("Cockpit driver ceiling", "VehicleInteriorTrim | ceiling", PLASTIC)
    xs = (-.25, 0, .25, .5, .62, .74, .86, .98, 1.10, 1.18, 1.234)
    grid(p, "VehicleInteriorTrim | ceiling", [[(x, y, CEIL(x)) for x in xs] for y in (-5.53, -4.556)], flip=True)
    M = frame((.55, -4.95, CEIL(.55) - .001), (-.03, 0, -1), up=(0, 1, 0))
    plate(p, PLASTIC, rr(.22, .22, .02, 3), [rr(.19, .19, .012, 3)], .012, M @ Matrix.Translation((0, 0, .008)), .003, hole_t=.008)
    for i in range(8):
        tent(p, PLASTIC, .191, .015, .007, M @ Matrix.Translation((0, -.084 + .024 * i, -.001)) @ Matrix.Rotation(.35, 4, "X"))
    finish(p)


def blinds():
    """Roller blinds, rolled up: one for the driver's half of the windshield, one over his window."""
    p = Part("Cockpit roller blinds", "VehicleInterior | rolled blind", PLASTIC, STEEL, RUBBER)
    x0, x1 = .06, 1.135
    pts = [(x, fy(x, 2.25) + .062, 2.262) for x in (x0, .35, .65, .9, x1)]
    A, B = V((x0, fy(.5, 2.25) + .066, 2.262)), V((x1, fy(1.0, 2.25) + .082, 2.262))
    d = (B - A).normalized()
    R = frame(A, d, up=(0, 0, 1))
    L = (B - A).length
    lathe(p, "VehicleInterior | rolled blind", [(0, .012), (.0235, .012), (.0245, .02), (.0245, L - .02), (.0235, L - .012), (0, L - .012)], R, 14)
    for q in (A, B):
        z1 = 2.330
        rbox(p, PLASTIC, (.010, .058, z1 - 2.226), at(q.x, q.y + .006, (z1 + 2.226) / 2), .003)
    # the free edge of the cloth with its pull bar
    n = V((d.y, -d.x, 0))
    c0, c1 = A + d * .02 + n * .0225, B - d * .02 + n * .0225
    grid(p, "VehicleInterior | rolled blind", [[c0 + V((0, 0, -.005)), c1 + V((0, 0, -.005)), c1 + V((0, 0, -.052)), c0 + V((0, 0, -.052))], [c0 - n * .0012 + V((0, 0, -.005)), c1 - n * .0012 + V((0, 0, -.005)), c1 - n * .0012 + V((0, 0, -.052)), c0 - n * .0012 + V((0, 0, -.052))]], close=True, caps=True)
    sweep(p, PLASTIC, [c0 + V((0, 0, -.054)), c1 + V((0, 0, -.054))], rr(.011, .014, .004, 1))
    m = (c0 + c1) / 2
    tube(p, RUBBER, [m + V((0, 0, -.058)), m + V((.002, .002, -.085)), m + V((0, .003, -.108))], .0014, 5)
    lathe(p, PLASTIC, [(0, -.012), (.006, -.009), (.007, .004), (.003, .010), (0, .010)], Matrix.Translation(m + V((0, .003, -.114))), 10)
    # side window
    A, B = V((1.203, -5.745, 2.353)), V((1.203, -4.83, 2.353))
    R = frame(A, (0, 1, 0), up=(0, 0, 1))
    L = (B - A).length
    lathe(p, "VehicleInterior | rolled blind", [(0, .012), (.021, .012), (.022, .02), (.022, L - .02), (.021, L - .012), (0, L - .012)], R, 12)
    for q in (A, B):
        rbox(p, PLASTIC, (.054, .012, .054), Matrix.Translation(q + V((.004, 0, .004))), .004)
    sweep(p, PLASTIC, [A + V((.017, .03, -.030)), B + V((.017, -.03, -.030))], rr(.010, .014, .004, 1))
    finish(p)


def mirrors_and_cameras():
    # cabin mirror: photos of 8629 and 8852 put it at x -0.08 to -0.12, z 2.18 to 2.24, 0.27 x 0.15
    p = Part("Cockpit cabin mirror", PLASTIC, "VehicleMirror", "VehicleMetalDark")
    c = V((-.10, -5.812, 2.182))
    n = ((EYE - c).normalized() + V((-.05, 1.0, -.10)).normalized()).normalized()
    M = frame(c, n)
    sec = lambda k: inset(.275, .155, .035, 3, k)  # noqa: E731
    rows = [[M @ V((a, b, z)) for a, b in sec(k)] for k, z in ((.0065, .0008), (.0040, .0028), (.0008, .0026), (0, -.012), (.006, -.022), (.030, -.031))]
    grid(p, PLASTIC, rows, close=True, flip=True)
    p.take(add_faces(rows[-1], [tuple(range(len(rows[-1])))[::-1]]), PLASTIC, None, solid=False)
    p.take(add_faces([M @ V((a, b, .0014)) for a, b in sec(.0050)], [tuple(range(len(rows[0])))]), "VehicleMirror", None, solid=False)
    h = M @ V((0, .02, -.036))
    tube(p, "VehicleMetalDark", bend([h, h + V((0, -.004, .030)), V((-.10, -5.775, 2.275))], .015, 3), .0075, 7, up=(0, 1, 0))
    lathe(p, PLASTIC, [(0, -.013), (.010, -.009), (.013, 0), (.010, .009), (0, .013)], Matrix.Translation(h), 8)
    rbox(p, PLASTIC, (.055, .045, .010), at(-.10, -5.770, 2.272), .003)
    # round convex mirror over the front door, for the step
    c = V((-.900, -5.822, 2.226))
    M = frame(c, ((EYE - c).normalized() + V((-.55, .75, -.35)).normalized()).normalized())
    r = .083
    lathe(p, PLASTIC, [(.010, -.052), (.034, -.048), (.064, -.033), (r, 0), (r + .001, .004), (r - .002, .0065), (r - .0045, .005)], M, 26)
    lathe(p, "VehicleMirror", [(r - .0045, .005), (.055, .0105), (.028, .0140), (0, .0152)], M, 26)
    h = M @ V((0, 0, -.052))
    lathe(p, PLASTIC, [(0, -.012), (.0125, -.006), (.0135, .002), (.010, .008), (0, .010)], M @ Matrix.Translation((0, 0, -.052)), 8)
    tube(p, "VehicleMetalDark", bend([h, h + V((-.012, .012, .035)), V((-.93, -5.735, 2.284))], .02, 3), .0065, 7, up=(0, 1, 0))
    rbox(p, PLASTIC, (.046, .046, .009), at(-.93, -5.735, 2.282), .003)
    finish(p)
    # forward road camera on the glass: photos A, B and D meet at x -0.41, z 2.25 within 2 cm
    p = Part("Cockpit road camera", WHITE, BLACK, "VehicleInstrumentGlass")
    c = V((-.408, -5.892, 2.246))
    M = frame(c, (0, -1, -.02))
    rows = [[M @ V((a, b, z)) for a, b in inset(.106, .084, .024, 3, k)] for k, z in ((.010, .0215), (.003, .020), (0, .013), (0, -.024), (.012, -.034))]
    grid(p, WHITE, rows, close=True, flip=True)
    for k, f in ((0, 1), (-1, -1)):
        p.take(add_faces(rows[k], [tuple(range(len(rows[0])))[::f]]), WHITE, None, solid=False)
    lathe(p, BLACK, [(.030, .0214), (.029, .0275), (.0225, .0285), (.0212, .0250)], M, 18)
    lathe(p, "VehicleInstrumentGlass", [(.0218, .0258), (.012, .0280), (0, .0288)], M, 14)
    rbox(p, WHITE, (.128, .050, .010), at(-.402, -5.872, 2.199), .003)
    rbox(p, WHITE, (.050, .012, .012), at(-.402, -5.888, 2.2045), .002)
    rbox(p, BLACK, (.030, .050, .040), at(-.408, -5.838, 2.262), .004)
    tube(p, BLACK, bend([(-.408, -5.85, 2.262), (-.40, -5.81, 2.258), (-.37, -5.79, 2.288)], .015, 3), .004, 6)
    # interior camera domes under the housing and over his shoulder
    for x, y, z, s in ((-.52, -5.655, 2.262, 1), (.30, -4.78, CEIL(.30), 1)):
        D = frame((x, y, z), (0, 0, -1), up=(0, 1, 0))
        lathe(p, WHITE, [(.054, -.002), (.054, .010), (.049, .018), (.039, .020)], D, 18)
        lathe(p, "VehicleTrimGloss", [(.040, .019), (.036, .034), (.022, .048), (0, .055)], D, 18)
    finish(p)


def screens():
    """What stands on the dash: the dispatch terminal, the run-number board, two sheets of paper."""
    # terminal: photos A to D meet at x 0.13 to 0.34, z 1.435 to 1.545, y -5.94: a pale box with a rim, its back to the glass
    p = Part("Cockpit dispatch terminal", PALE, PLASTIC, BLACK)
    c = V((.235, -5.918, 1.488))
    n = V((.20, 1, .26)).normalized()
    M = frame(c, n)
    sec = rr(.214, .126, .014, 2)
    rows = [[M @ V((a, b, z)) for a, b in inset(.214, .126, .014, 2, k)] for k, z in ((.003, .024), (0, .021), (0, .004), (.003, .001), (.008, .001), (.012, -.030), (.030, -.055))]
    grid(p, PALE, rows, close=True, flip=True)
    p.take(add_faces(rows[-1], [tuple(range(len(sec)))[::-1]]), PALE, None, solid=False)
    plate(p, PLASTIC, offset(sec, .0035), [rr(.176, .094, .004, 2, 0, .004)], .004, M @ Matrix.Translation((0, 0, .0245)), .0015, hole_t=.003)
    # the screen's header, route and buttons as solid tiles too (sheet pixels of the 512 x 320 screen)
    def tile(mat, pts):
        vs = [M @ V(((a / 512 - .5) * .178, .004 + (.5 - b / 320) * .096, .0222)) for a, b in pts]
        p.take(add_faces(vs, [tuple(range(len(vs)))[::-1]]), mat, None, solid=False)

    box = lambda x0, y0, x1, y1: [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]  # noqa: E731
    tile("VehicleLiveryDark | card reader", box(0, 0, 512, 40))
    for j, mat in enumerate(("VehicleLiveryDark | card reader", "VehicleLiveryDark | card reader", "VehicleTrimSatin | green", "VehicleTrimSatin | red")):
        tile(mat, box(384, 54 + 64 * j, 498, 108 + 64 * j))
    route = [V(a) for a in ((30, 250), (90, 236), (130, 190), (196, 184), (232, 128), (300, 112), (340, 74))]
    for a, b in zip(route, route[1:]):
        t = (b - a).normalized() * 7
        o = V((-t.y, t.x))
        tile("VehicleTrimSatin | green", [a - o, b - o, b + o, a + o])
    for a, b in route:
        tile("VehicleLiveryWhite", box(a - 9, b - 9, a + 9, b + 9))
    q = Part("Cockpit dispatch screen", SCREEN)
    printed(q, SCREEN, .178, .096, M @ Matrix.Translation((0, .004, .0218)), (512, 512, 512, 320))
    finish(q, unwrap=False)
    for i in range(4):  # cooling slots and a socket in the back
        cap(p, BLACK, (.070, .0035, .0006), M @ Matrix.Translation((.020, .024 - .009 * i, -.055)) @ Matrix.Rotation(math.pi, 4, "Y"), 0)
    rbox(p, BLACK, (.046, .018, .010), M @ Matrix.Translation((-.030, -.024, -.054)), .003)
    yf, zf, yr, zr = shelf(.235)
    zs = 1.312
    tube(p, PLASTIC, bend([M @ V((-.02, -.045, -.030)), M @ V((-.02, -.075, -.034)), (.255, -5.885, zs + .02), (.255, -5.880, zs)], .02, 3), .011, 8)
    lathe(p, PLASTIC, [(.036, -.006), (.036, .004), (.030, .008), (.010, .012)], at(.255, -5.880, zs), 14)
    tube(p, BLACK, bend([M @ V((-.030, -.024, -.058)), M @ V((-.034, -.05, -.080)), (.315, -5.95, 1.330), (.35, -5.90, 1.312), (.36, -5.82, 1.30)], .03, 3), .0036, 5)
    finish(p)
    # run-number board in the lower curb corner: x -1.07 to -0.68, z 1.38 to 1.53
    p, q = Part("Cockpit run board", PLASTIC, BLACK), Part("Cockpit run board dots", PRINT)
    c = V((-.878, -5.925, 1.458))
    M = frame(c, V((-.17, -1, .03)))
    sec = rr(.400, .172, .008, 2)
    rows = [[M @ V((a, b, z)) for a, b in inset(.400, .172, .008, 2, k)] for k, z in ((.002, .021), (0, .019), (0, -.026), (.003, -.029))]
    grid(p, PLASTIC, rows, close=True, flip=True)
    p.take(add_faces(rows[-1], [tuple(range(len(sec)))[::-1]]), PLASTIC, None, solid=False)
    plate(p, PLASTIC, offset(sec, .0015), [rr(.366, .138, .003, 1)], .005, M @ Matrix.Translation((0, 0, .0215)), .0012, hole_t=.005)
    printed(q, PRINT, .368, .140, M, (0, 664, 480, 183), .0168)
    for s in (-1, 1):
        a = M @ V((s * .13, -.070, -.012))
        rbox(p, PLASTIC, (.026, .040, .080), at(a.x, a.y + .02, 1.338), .003)
    rbox(p, PLASTIC, (.30, .060, .006), at(-.878, c.y + .022, 1.309), .002)
    tube(p, BLACK, bend([M @ V((-.12, -.05, -.03)), M @ V((-.12, -.08, -.06)), (-.70, -5.80, 1.334)], .02, 3), .004, 5)
    finish(p)
    finish(q, unwrap=False)
    # a folded run sheet and a loose page against the glass (photos C and D both show paper here)
    p = Part("Cockpit papers", "VehicleInterior | paper")
    page = []
    for i in range(6):  # a loose page lying on the hood, one corner lifting
        u = i / 5
        page.append([(lerp(.80, 1.015, u) + .02 * v, lerp(-5.905, -5.775, v) + .012 * u, 0) for v in (0, .34, .67, 1)])
    page = [[(x, y, max(hood_z(x, y), hood_z(x, y + .012) - .004) + .0022 + .010 * max(0, i / 5 - .7)) for x, y, _ in r] for i, r in enumerate(page)]
    lean_ = [[(x + .010 * v, lerp(-5.925, -6.040, v) + .010 * math.sin(math.pi * u), lerp(1.316, 1.462, v) - .004 * u) for v in (0, .34, .67, 1)] for u, x in ((k / 5, lerp(.335, .440, k / 5)) for k in range(6))]
    for rows in (page, lean_):
        under = [[(x, y + .0002, z - .0007) for x, y, z in r] for r in rows]
        grid(p, "VehicleInterior | paper", [[*a, *b[::-1]] for a, b in zip(rows, under)], close=True, caps=True)
    finish(p)


def fare_box():
    """Fare box on its pedestal (photos A and B meet at x -0.15, y -5.42, z 1.31 to 1.48), then the card reader on its pole."""
    FB = "VehicleSteel | fare box"
    p, q = Part("Cockpit fare box", FB, BLACK, PALE, STEEL, CLEAR), Part("Cockpit fare prints", PRINT)
    cx, cy = -.150, -5.440
    z0 = FLOOR + .0042
    rbox(p, BLACK, (.250, .240, .030), at(cx, cy, z0 + .015), .004)
    rbox(p, FB, (.232, .222, .560), at(cx, cy, z0 + .309), .006)
    rbox(p, FB, (.250, .240, .200), at(cx, cy, z0 + .690), .006)
    # vault door on the passenger side: seam, lock, handle
    S = frame((cx - .1162, cy, z0 + .32), (-1, 0, 0))
    plate(p, FB, rr(.180, .420, .010, 3), [], .004, S @ Matrix.Translation((0, 0, .0032)), .002)
    lathe(p, STEEL, [(.015, 0), (.014, .007), (.006, .008), (.0055, .004), (0, .004)], S @ Matrix.Translation((.060, .06, .0032)), 14)
    cap(p, BLACK, (.020, .095, .012), S @ Matrix.Translation((.058, -.05, .0032)), .004)
    # head: clear coin window over a dark throat, sloped top with coin cup, bill slot and keypad
    zt = z0 + .790
    w, d, h = .118, .113, .205
    rbox(p, PALE, (.150, .206, .184), at(cx + .036, cy, zt + .094), .003)
    K = frame((cx - .040, cy, zt + .075), (-1, 0, .75))
    cap(p, STEEL, (.200, .115, .004), K, .001)  # coin plate behind the window
    for sy in (-.045, .045):
        cap(p, BLACK, (.004, .100, .012), K @ Matrix.Translation((sy, 0, .004)), 0)
    prof = [(-w, zt), (-w, zt + .175), (-w + .055, zt + h + .078), (w - .030, zt + h + .083), (w, zt + h + .055), (w, zt)]
    for y0, y1 in ((cy - d, cy - d + .007), (cy + d - .007, cy + d)):
        grid(p, PALE, [[(cx + a, y0, b) for a, b in prof], [(cx + a, y1, b) for a, b in prof]], close=True, caps=True)
    tent(p, BLACK, .235, .0035, .0008, frame((cx + .004, cy - d - .0002, zt + .125), (0, -1, 0)) @ Matrix.Rotation(math.pi / 2, 4, "Z"))
    cap(p, FB, (.170, .040, .003), frame((cx, cy - d, zt + .030), (0, -1, 0)), .001)
    rbox(p, CLEAR, (.004, .206, .165), at(cx - w + .004, cy, zt + .090), .0012)
    cap(p, PALE, (.206, .165, .004), frame((cx + w - .005, cy, zt + .090), (1, 0, 0)), .0012)
    a, b = V((cx - w + .001, cy, zt + .176)), V((cx - w + .055, cy, zt + h + .078))
    n = V((-(b.z - a.z), 0, b.x - a.x)).normalized()
    T = frame((a + b) / 2 - n * .004, n)
    rbox(p, FB, (.2125, (b - a).length, .012), T, .003)
    K = T @ Matrix.Translation((0, 0, .006))
    printed(q, PRINT, .062, .062, K @ Matrix.Translation((.058, 0, .0005)), (512, 840, 180, 180))
    lathe(p, "VehicleMetalCast", [(.031, 0), (.031, .004), (.027, .006), (.020, .0015), (.013, .0008)], K @ Matrix.Translation((-.052, -.012, 0)), 20)
    lathe(p, BLACK, [(.0132, .0009), (0, .0006)], K @ Matrix.Translation((-.052, -.012, 0)), 20)
    cap(p, BLACK, (.090, .013, .004), K @ Matrix.Translation((-.050, .042, 0)), .0015)
    cap(p, "VehicleTrimGloss", (.074, .003, .0006), K @ Matrix.Translation((-.050, .042, .004)), 0)
    top = [(cx - w + .055, zt + h + .078), (cx + w - .030, zt + h + .083)]
    rbox(p, PALE, (.1535, .2125, .012), at((top[0][0] + top[1][0]) / 2, cy, (top[0][1] + top[1][1]) / 2 - .0055, ry=-.032), .003)
    rbox(p, PALE, (.044, .2125, .010), at(cx + w - .0165, cy, zt + h + .0665, ry=.77), .003)
    rbox(p, FB, (.008, .2125, .070), at(cx + w - .005, cy, zt + h + .020), .002)
    # driver's display on the stack side
    E = frame((cx + w - .0005, cy + .02, zt + h + .022), (1, 0, .0))
    cap(p, "VehicleTrimGloss", (.095, .036, .003), E, .001)
    # foot bolts
    for sx in (-1, 1):
        for sy in (-1, 1):
            lathe(p, STEEL, [(.010, 0), (.0095, .008), (0, .009)], at(cx + sx * .112, cy + sy * .107, z0 + .030), 6)
    finish(p)
    finish(q, unwrap=False)
    # card reader: a grey pole just ahead of the booth door, its target turned to the front door
    p, q = Part("Cockpit card reader", STEEL, PLASTIC, "VehicleLiveryDark | card reader", BLACK), Part("Cockpit card target", PRINT)
    px, py = .135, -5.235
    tube(p, STEEL, [(px, py, FLOOR + .004), (px, py, 1.395)], .019, 12, caps=False)
    lathe(p, STEEL, [(.046, 0), (.046, .006), (.030, .012), (.024, .030), (.019, .032)], at(px, py, FLOOR + .0038), 14)
    lathe(p, BLACK, [(.0198, -.004), (.0195, .006), (0, .010)], at(px, py, 1.395), 12)
    for i in range(3):
        a = 2.1 * i + .4
        screw(p, at(px + .036 * math.cos(a), py + .036 * math.sin(a), FLOOR + .0118), .0048)
    n = V((-1, .28, .52)).normalized()
    M = frame((px - .066, py + .015, 1.315), n)
    rbox(p, PLASTIC, (.060, .090, .055), M @ Matrix.Translation((0, -.006, -.046)), .006)
    sec = rr(.150, .205, .020, 3)
    rows = [[M @ V((a, b, z)) for a, b in inset(.150, .205, .020, 3, k)] for k, z in ((.006, .006), (.002, .0045), (0, 0), (0, -.022), (.006, -.028))]
    grid(p, "VehicleLiveryDark | card reader", rows, close=True, flip=True)
    p.take(add_faces(rows[0], [tuple(range(len(sec)))]), "VehicleLiveryDark | card reader", None, solid=False)
    p.take(add_faces(rows[-1], [tuple(range(len(sec)))[::-1]]), "VehicleLiveryDark | card reader", None, solid=False)
    printed(q, PRINT, .104, .104, M @ Matrix.Translation((0, -.030, 0)), (702, 842, 176, 176), .0066)
    cap(p, "VehicleTrimGloss", (.112, .050, .0014), M @ Matrix.Translation((0, .060, .006)), .0006)
    finish(p)
    finish(q, unwrap=False)
    # yellow grab rail over the curb-side dash (photo C: top at z 1.42, x -0.5 to -0.2)
    p = Part("Cockpit dash grab rail", YELLOW, YELLOW)
    y = -5.690
    path = bend([(-.755, -5.774, 1.215), (-.755, y, 1.215), (-.755, y, 1.415), (-.315, y, 1.415), (-.315, y, 1.215), (-.315, -5.774, 1.215)], .055, 3)
    tube(p, YELLOW, path, .0158, 9, caps=False)
    for x in (-.755, -.315):
        lathe(p, YELLOW, [(.034, 0), (.033, .006), (.0158, .012)], frame((x, -5.7705, 1.215), (0, 1, 0)), 14)
        for a in (.6, 2.7, 4.8):
            screw(p, frame((x + .025 * math.cos(a), -5.763, 1.215 + .025 * math.sin(a)), (0, 1, 0)), .0042, n=8)
    finish(p)


def booth():
    """The panel behind him and the clear shield door on the aisle side."""
    p, g = Part("Cockpit booth panel", FRAME, LINER, RUBBER, STEEL), Part("Cockpit booth glazing", CLEAR, SMOKE)
    y, x0, x1 = -4.568, STEP_X + .004, WALL - .003
    zt = 1.42
    M = frame(((x0 + x1) / 2, y - .010, 0), (0, -1, 0))  # its front faces him
    w = x1 - x0
    # solid lower panel, both faces, with a stiffening swage
    rbox(p, LINER, (w - .030, .016, zt - PLAT - .012), at((x0 + x1) / 2, y, (zt + PLAT) / 2 + .004), .003)
    for s in (-1, 1):
        rbox(p, LINER, (w - .20, .004, zt - PLAT - .22), at((x0 + x1) / 2, y + s * .0095, (zt + PLAT) / 2 + .01), .0015)
    # frame: posts and rails
    rail = rr(.030, .034, .008, 1)
    zc = lambda x: CEIL(x) - .002  # noqa: E731
    sweep(p, FRAME, [(x0 + .013, y, FLOOR + .0045), (x0 + .013, y, zc(x0))], rail, up=(0, 1, 0))
    sweep(p, FRAME, [(x1 - .015, y, PLAT + .002), (x1 - .015, y, zc(x1) + .002)], rail, up=(0, 1, 0))
    sweep(p, FRAME, [(x0 + .02, y, zt), (x1 - .02, y, zt)], rail)
    sweep(p, FRAME, [(x, y, CEIL(x) - .020) for x in (x0 + .02, .5, .62, .74, .86, .98, 1.10, 1.18, x1 - .02)], rail)
    # smoked window above, in a rubber channel
    top = [(x, CEIL(x) - .036) for x in (x1 - .028, 1.10, .98, .86, .74, .62, .5, x0 + .026)]
    pane = [(x0 + .026, zt + .016), (x1 - .028, zt + .016), *top]
    P = frame((0, y + .003, 0), (0, 1, 0))
    plate(g, SMOKE, [(-a, b) for a, b in pane][::-1], [], .006, P, .001, back=True)
    ring = [V((a, y, b)) for a, b in pane]
    sweep(p, RUBBER, ring + [ring[0]], rr(.010, .014, .003, 1)[::2], up=(0, 1, 0), caps=False)
    # coat hook, and a small mesh net pocket below it
    H = frame((.33, y - .016, zt - .0), (0, -1, 0))
    rbox(p, STEEL, (.028, .052, .004), H @ Matrix.Translation((0, 0, .003)), .001)
    tube(p, STEEL, bend([H @ V((0, .012, .004)), H @ V((0, .010, .034)), H @ V((0, .034, .046))], .012, 3), .0036, 6)
    tube(p, STEEL, bend([H @ V((0, -.012, .004)), H @ V((0, -.020, .026)), H @ V((0, -.004, .034))], .010, 3), .0036, 6)
    for s in (-1, 1):
        screw(p, H @ Matrix.Translation((0, s * .020, .005)), .003, n=8)
    # shield door: dark tube frame, solid kick panel, clear upper pane, closed along the platform edge
    X = STEP_X - .021
    y0, y1, zb, zm, zh = -5.200, y - .028, PLAT + .045, PLAT + .50, PLAT + 1.00
    path = [(X, y1, zb + .3), *[q for q in bend([(X, y1, zb + .3), (X, y1, zh), (X, y0, zh), (X, y0, zb), (X, y1, zb), (X, y1, zb + .3)], .06, 4)][1:]]
    sweep(p, FRAME, path, rr(.026, .030, .009, 1), up=(1, 0, 0), caps=False)
    sweep(p, FRAME, [(X, y0 + .012, zm), (X, y1 - .012, zm)], rr(.022, .030, .006, 1))
    ym, wd = (y0 + y1) / 2, y1 - y0
    F = frame((X, ym, 0), (-1, 0, 0))
    lo, hi = (zb + zm) / 2, (zm + zh) / 2
    rbox(p, LINER, (.010, wd - .024, zm - zb - .024), at(X, ym, lo), .002)
    plate(g, CLEAR, rr(wd - .020, zh - zm - .024, .048, 4, 0, hi), [], .006, F @ Matrix.Translation((0, 0, .003)), .001, back=True)
    for z in (zb + .12, zh - .16):  # hinges on the booth post
        lathe(p, STEEL, [(0, 0), (.0075, .0005), (.0075, .0595), (0, .060)], at(X, y1 + .017, z), 10)
        rbox(p, STEEL, (.006, .034, .052), at(X - .001, y1 + .012, z + .030), .001)
    # latch box, pull and inside grab bar
    rbox(p, PLASTIC, (.034, .050, .095), at(X, y0 + .040, zm + .062), .005)
    lathe(p, STEEL, [(.011, 0), (.011, .012), (.015, .020), (.012, .026), (0, .027)], frame((X - .016, y0 + .040, zm + .066), (-1, 0, 0)), 14)
    tube(p, STEEL, bend([(X + .014, y0 + .13, zm + .004), (X + .050, y0 + .13, zm + .004), (X + .050, y1 - .14, zm + .004), (X + .014, y1 - .14, zm + .004)], .02, 3), .008, 8)
    # the strike post at the free end stands on the platform edge
    finish(p)
    finish(g)


def build():
    global COL
    stage.new()
    COL = bpy.data.collections.new("cockpit")
    bpy.context.scene.collection.children.link(COL)
    textures()
    for f in (dash_body, binnacle, cluster, console, wheel_and_column, platform_and_pedals, seat, side_wall, pillars, header, blinds, mirrors_and_cameras, screens, fare_box, booth):
        n0 = {o.name for o in COL.objects}
        f()
        t = sum(sum(len(q.vertices) - 2 for q in o.data.polygons) for o in COL.objects if o.type == "MESH" and o.name not in n0)
        print(f"  {f.__name__:22s} {t:6d} triangles", flush=True)
    for o in COL.objects:
        o.select_set(False)


build()
stage.save_part("cockpit")
