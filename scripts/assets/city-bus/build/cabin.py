"""The passenger cabin. Sizes come from layout.json and from the cabin photo's solved camera (reports/cabin.md)."""
import math
import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "build")]
import mats  # noqa: E402
import stage  # noqa: E402
from cabin_kit import Part, circle, fillet, offset, put, rrect, spline, unit  # noqa: E402

import json  # noqa: E402

L = json.loads((ROOT / "layout.json").read_text())
stage.new()
col = bpy.data.collections.new("cabin")
bpy.context.scene.collection.children.link(col)

# ---------- materials ----------
g = mats.get
FLOOR = g("VehicleFloor")
FLOOR2 = g("VehicleFloor | weld", base=(.030, .031, .033), rough=.6)
YSTEP = g("VehicleLiveryYellow | step", base=(.78, .52, .015), rough=.55)
YRAIL = g("VehicleLiveryYellow | rail", base=(.80, .47, .012), rough=.36)
YCORD = g("VehicleLiveryYellow | cord", base=(.80, .52, .02), rough=.55)
STEEL = g("VehicleBrushed | cabin rail", base=(.56, .55, .53), rough=.27)
ALU = g("VehicleBrushed | cabin trim", base=(.60, .60, .60), rough=.38)
LOOP = g("VehicleInteriorTrim | grab loop", base=(.20, .21, .225), rough=.42)
CLAMP = g("VehicleInteriorTrim | clamp", base=(.25, .26, .28), rough=.42)
SHELL = g("VehicleInteriorTrim | seat shell", base=(.135, .145, .16), rough=.5)
INSERT = g("VehicleSeatInsert | vinyl", base=(.030, .037, .050), rough=.46)
DIVID = g("VehicleInteriorTrim | seat divider", base=(.27, .23, .195), rough=.5)
PADG = g("VehicleInteriorTrim | bay pad", base=(.070, .076, .086), rough=.5)
FRAME = g("VehicleMetalDark | seat frame", base=(.16, .165, .17), rough=.45, metal=.6)
LINING = g("VehicleInterior | lining", base=(.060, .063, .069), rough=.55)
PILLAR = g("VehicleInteriorTrim | pillar", base=(.52, .50, .465), rough=.5)
REVEAL = g("VehicleTrimBlack")
MOULD = g("VehicleInterior | moulding", base=(.034, .037, .043), rough=.48)
CREAM = g("VehicleHeadliner")
COVE = g("VehicleHeadliner | cove", base=(.175, .165, .15), rough=.62)
SOFFIT = g("VehicleHeadliner | soffit", base=(.29, .28, .26), rough=.6)
BRONZE = g("VehicleTrimSatin | joint", base=(.05, .042, .034), rough=.4)
SLOT = g("VehicleVent | slot", base=(.007, .007, .007), rough=.8)
LIGHT = g("VehicleInteriorTrim | light strip", base=(.90, .93, .96), rough=.3)
STRAP = g("VehicleTrimBlack | strap", base=(.012, .012, .013), rough=.5)
SCREW = g("VehicleSteel")
RED = g("VehicleInteriorTrim | emergency red", base=(.55, .012, .012), rough=.4)
WHITE = g("VehicleInteriorTrim | white", base=(.78, .78, .76), rough=.45)
BLUE = g("VehicleInteriorTrim | sign blue", base=(.012, .035, .22), rough=.45)
BLACK = g("VehicleTrimSatin")
SCREEN = g("VehicleInterior | next stop", base=(.010, .010, .011), rough=.25)
GUARD = g("VehicleGlassTint | guard")
BELT = g("VehicleBelt | wheelchair", base=(.10, .092, .082), rough=.8)
MIRROR = g("VehicleChrome | convex mirror")

# ---------- fixed sizes ----------
W = 1.235  # inner wall face
ZF, ZT, ZP = .40, .63, .86  # floor, tread, rear platform
Y_FRONT, Y_BOX, Y_RISER, Y_PLAT, Y_REAR = -4.546, -3.36, 1.95, 1.70, 5.55
AISLE = .365  # seat edge to centre line
Z_HEAD = 2.352
XR, ZR = .3925, 2.330  # overhead rail
SW, BENCH = .398, (.478, 5.405, .96)  # seat width; bench pitch, y, base height
CEIL = [(0, 2.772), (.16, 2.771), (.32, 2.766), (.47, 2.757)]
COVEP = [(.566, 2.742), (.612, 2.722), (.655, 2.694), (.697, 2.655), (.735, 2.606), (.764, 2.550), (.785, 2.492), (.797, 2.440)]
SOFP = [(.972, 2.425), (1.165, 2.399)]
HEADP = [(1.165, 2.396), (1.198, 2.390), (1.222, 2.374), (1.234, 2.350)]
FR = lambda o, u, v, n: (o, u, v, n)
total = {}


def keep(part, at=(0, 0, 0), rot=0.0, name=None, **k):
    me = part.mesh(**{"angle": 65, **k})
    total[part.name] = [part.tris, 1]
    return put(col, me, name, at, rot)


def again(me, name, at, rot=0.0):
    total[me.name][1] += 1
    return put(col, me, name, at, rot)


def screw(p, at, n, r=.0055, t=.0025, m=None):
    p.disc(at, n, r, t, m or SCREW, 6)


# ---------------------------------------------------------------- floor, step, platform
def coving(p, path, top, z0, r=.022, m=FLOOR):
    """Vinyl turned up a wall. path: 2D (x, y) line with the wall on its left; top: height of the cove."""
    P = np.asarray(path, float)
    rows = []
    for i in range(len(P)):
        a = unit(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)])
        if 0 < i < len(P) - 1:
            b, c = unit(P[i] - P[i - 1]), unit(P[i + 1] - P[i])
            n = np.array([b[1], -b[0]]) + np.array([c[1], -c[0]])
            n = n / (unit(n) @ np.array([b[1], -b[0]])) / np.linalg.norm(n)
        else:
            n = np.array([a[1], -a[0]])
        prof = [(r + .012, .0012), (r + .002, .002), (.35 * r + .002, .30 * r), (.004, r), (.003, top - .003), (.0, top)]
        rows.append([(*(P[i] + n * d), z0 + h) for d, h in prof])
    p.grid(rows, m, want=None if len(rows) < 2 else (*(-(P[1] - P[0]) @ np.array([[0, 1], [-1, 0]])), .6 * np.linalg.norm(P[1] - P[0])))


def build_floor():
    p = Part("cabin_floor")
    x0 = -1.2030  # the front door's threshold ends here
    ramp = [(-1.2005, -5.656, ZF), (-.394, -5.656, ZF), (-.394, -4.844, ZF), (-1.2005, -4.844, ZF)]  # the doors part fills this opening
    p.poly([(x0, -5.76, ZF), (-.25, -5.76, ZF), (-.25, Y_FRONT, ZF), (.62, Y_FRONT, ZF), (.62, Y_BOX - .02, ZF), (W, Y_BOX - .02, ZF), (W, Y_PLAT, ZF), (.39, Y_PLAT, ZF), (.39, Y_RISER, ZF), (-.39, Y_RISER, ZF), (-.39, Y_PLAT, ZF), (-W, Y_PLAT, ZF), (-W, Y_BOX - .02, ZF), (-.62, Y_BOX - .02, ZF), (-.62, -4.605, ZF), (-W, -4.605, ZF), (-W, -4.735, ZF), (x0, -4.735, ZF)], FLOOR, (0, 0, 1), [ramp])
    # welded joints between the vinyl sheets
    for y, x0, x1 in ((-3.34, -.70, .70), (-.02, -1.21, 1.21)):
        p.grid([[(x, y - .004, ZF + .0004), (x, y - .002, ZF + .0016), (x, y + .002, ZF + .0016), (x, y + .004, ZF + .0004)] for x in (x0, x1)], FLOOR2, want=(0, 0, 1))
    # rear platform
    p.poly([(.39, Y_PLAT, ZP), (W, Y_PLAT, ZP), (W, 2.62, ZP), (.592, 2.62, ZP), (.592, 3.78, ZP), (W, 3.78, ZP), (W, Y_REAR, ZP), (-W, Y_REAR, ZP), (-W, 3.78, ZP), (-.592, 3.78, ZP), (-.592, 2.62, ZP), (-W, 2.62, ZP), (-W, Y_PLAT, ZP), (-.39, Y_PLAT, ZP), (-.39, Y_RISER, ZP), (.39, Y_RISER, ZP)], FLOOR, (0, 0, 1))
    # joint cover with screws across the rear aisle, as in the cabin photo
    p.grid([[(x, 4.285, ZP + .0006), (x, 4.291, ZP + .0035), (x, 4.329, ZP + .0035), (x, 4.335, ZP + .0006)] for x in (-1.2, 1.2)], BLACK, want=(0, 0, 1))
    for x in (-.93, -.62, -.31, 0, .31, .62, .93):
        screw(p, (x, 4.31, ZP + .0034), (0, 0, 1), .006, .0015)
    for y, x0, x1 in ((2.05, -1.2, 1.2),):
        p.grid([[(x, y - .004, ZP + .0004), (x, y - .002, ZP + .0016), (x, y + .002, ZP + .0016), (x, y + .004, ZP + .0004)] for x in (x0, x1)], FLOOR2, want=(0, 0, 1))
    for s in (1, -1):
        # platform front behind the modesty panel
        p.poly([(s * .39, Y_PLAT, ZF), (s * W, Y_PLAT, ZF), (s * W, Y_PLAT, ZP), (s * .39, Y_PLAT, ZP)], LINING, (0, -1, 0))
        # cheek of the stair well above the tread is part of the yellow step
    # wheel boxes
    for s, y0, y1, x0, z0, z1 in ((1, -4.540, Y_BOX, .60, ZF, 1.05), (-1, -4.625, Y_BOX, .60, ZF, 1.05), (1, 2.60, 3.80, .572, ZP, 1.05), (-1, 2.60, 3.80, .572, ZP, 1.05)):
        r = .035
        plan = fillet([(s * W, y0), (s * x0, y0), (s * x0, y1), (s * W, y1)], .05, 3, closed=False)
        rows = []
        for i, q in enumerate(plan):
            a, b = plan[max(i - 1, 0)], plan[min(i + 1, len(plan) - 1)]
            t = unit(b - a)
            n = np.array([t[1], -t[0]]) * (1 if s > 0 else -1)  # points into the box
            n = -n if (n @ (np.array([s * W, (y0 + y1) / 2]) - q)) < 0 else n
            pro = [(0, z0 + .001), (0, z1 - r), (.10 * r, z1 - .62 * r), (.293 * r, z1 - .293 * r), (.62 * r, z1 - .10 * r), (r, z1)]
            rows.append([(*(q + n * d), z) for d, z in pro])
        p.grid(np.array(rows), FLOOR if z0 == ZP else LINING, want=(-s, 0, .3))
        top = [r_[-1] for r_ in rows]
        p.poly(top, FLOOR if z0 == ZP else LINING, (0, 0, 1))
        if z0 == ZF:  # kick strip along the aisle face
            p.box((s * (x0 - .003), y0 + .07, z0 + .02), (s * (x0 + .002), y1 - .06, z0 + .14), ALU, .0015)
    keep(p)


def build_step():
    """Moulded yellow step: wedge-shaped first tread, second riser, cheeks and nosing."""
    p = Part("cabin_step")
    out = fillet([(-.387, Y_RISER - .002), (-.387, 1.665), (-.17, 1.585), (.165, 1.135), (.387, 1.125), (.387, Y_RISER - .002)], [0, .05, .10, .09, .05, 0], 4)
    # body of the first tread, soft top edge
    k = len(out)
    lay = [(0, ZF + .001), (0, ZF + .012), (.004, ZF + .02), (.010, ZT - .024), (.0135, ZT - .010), (.022, ZT - .002), (.034, ZT)]
    rows = []
    for d, z in lay:
        q = offset(out, d)
        q[0], q[-1] = (out[0][0] + d, out[0][1]), (out[-1][0] - d, out[-1][1])
        rows.append([(*a, z) for a in q])
    R = np.array(rows)[:, :, :]
    p.grid(R[::-1], YSTEP, want=(0, -1, .5))
    p.poly(R[-1], YSTEP, (0, 0, 1))
    # grey tread pad let into the yellow top
    pad = fillet([(-.30, 1.868), (-.30, 1.735), (-.125, 1.665), (.205, 1.225), (.30, 1.215), (.30, 1.868)], [.03, .03, .05, .05, .03, .03], 3)
    p.slab(pad, FR((0, 0, ZT - .0005), (1, 0, 0), (0, 1, 0), (0, 0, 1)), .0035, FLOOR, .0015, back=False)
    # second riser with a rolled nosing over the platform edge
    pro = [(Y_RISER - .004, ZT - .001), (Y_RISER - .013, ZT + .010), (Y_RISER - .015, ZT + .03), (Y_RISER - .015, ZP - .022), (Y_RISER - .012, ZP - .006), (Y_RISER - .002, ZP + .003), (Y_RISER + .010, ZP + .0045), (Y_RISER + .050, ZP + .004), (Y_RISER + .054, ZP + .0005)]
    p.grid([[(x, y, z) for y, z in pro] for x in (-.374, .374)], YSTEP, want=(0, -1, .6))
    # cheeks: a rounded kerb on each side, from the floor up past the platform edge
    for s in (1, -1):
        prof = fillet([(1.690, ZF + .002), (Y_RISER + .02, ZF + .002), (Y_RISER + .02, ZP + .030), (1.705, ZP + .030)], [.0, .0, .02, .06], 4)
        p.slab(prof, FR((s * .392, 0, 0), (0, 1, 0), (0, 0, 1), (-s, 0, 0)), .020, YSTEP, .006)
    # red notice on the riser
    y = Y_RISER - .0155
    p.box((-.165, y - .0015, .718), (.165, y + .002, .792), RED, .0006)
    f = lambda z: FR((0, y - .0015, z), (1, 0, 0), (0, 0, 1), (0, -1, 0))
    p.text("WATCH YOUR STEP", .034, f(.765), WHITE, .0012, squeeze=.98)
    p.box((-.12, y - .0024, .733), (.12, y - .001, .7345), WHITE, 0)
    keep(p)


# ---------------------------------------------------------------- walls
def win_outline(w):
    y0, y1 = w["y"]
    z0, z1 = w["z"]
    if "slant_from_z" in w:
        return np.array([(y0, z0), (w["slant_bottom_y"], z0), (y1, w["slant_from_z"]), (y1, z1), (y0, z1)])
    return np.array([(y0, z0), (y1, z0), (y1, z1), (y0, z1)])


def rounded(w, d, n=5):
    """Window outline moved in by d (minus: out), corners as in the layout."""
    q = offset(win_outline(w), d)
    r = max(.03, .11 - d)
    if len(q) == 5:
        return fillet(q, [r, r * .9, r * 1.6, r, r], n)
    return fillet(q, r, n)


def ring3(q, x):
    return [(x, a, b) for a, b in q]


BEAD = .028  # width of the bead about each window opening


def build_reveal(w, s, name):
    """Black inner frame of a window: one moulded plate with two openings (the cross rail is part of it), a thick round bead
    about each opening, large rounded corners and a red release handle."""
    p = Part(name)
    zt0, zt1 = 1.944, 2.0245
    lay = [(-.034, W - .0005), (-.0325, W - .0065), (-.027, W - .0090)]
    rows = [ring3(rounded(w, d, 3), s * x) for d, x in lay]
    p.grid(np.array(rows), REVEAL, cu=True, want=(-s, 0, 0), maxlen=9)
    y0, y1, z0, z1 = *w["y"], *w["z"]
    d = .0500
    up = fillet([(y0 + d, zt1), (y1 - d, zt1), (y1 - d, z1 - d), (y0 + d, z1 - d)], [.050, .050, .085, .085], 4)
    if "slant_from_z" in w:
        o = offset(win_outline(w), d)
        f = (zt0 - o[2][1]) / 1.0
        low = fillet([o[0], o[1], o[2], (o[2][0], zt0), (o[0][0], zt0)], [.100, .085, .08, .050, .050], 4)
    else:
        low = fillet([(y0 + d, z0 + d), (y1 - d, z0 + d), (y1 - d, zt0), (y0 + d, zt0)], [.100, .100, .050, .050], 4)
    face = W - .0090
    holes = [ring3(offset(q, -BEAD), s * face) for q in (up, low)]
    p.poly(rows[-1], REVEAL, (-s, 0, 0), holes)
    for q in (up, low):
        c = q.mean(0)
        # the bead stands 10 mm proud of the plate and rolls into the opening
        R = np.array([ring3(offset(q, -BEAD), s * face), ring3(offset(q, -.020), s * (face - .0100)), ring3(offset(q, -.004), s * (face - .0085)), ring3(q, s * (W + .0024))])
        # faces look into the opening
        ref = np.array([0., 0., 0.])
        p.rim(R, REVEAL, (s * W, *c))
    # the frame's own top corners are large and round too: pale wall over the black plate's corners
    r, za, zb = .115, 2.366, 2.372
    for ya, k in ((y0 - .036, 1), (y1 + .036, -1)):
        arc = [(ya + k * r * (1 - math.sin(a)), za - r * (1 - math.cos(a))) for a in np.linspace(0, math.pi / 2, 7)]
        p.poly(ring3([(ya, zb), *arc[::-1], (ya + k * r, zb)], s * (face - .0008)), PILLAR, (-s, 0, 0))
    # groove along the cross rail
    p.box((s * (face - .0022), y0 + .06, 1.979), (s * (face + .001), y1 - .06, 1.989), SLOT, 0)
    # release handle: short red pull in a black seat at the foot of the rear side
    if "slant_from_z" in w:
        yh = w["slant_bottom_y"] - .17
        p.box((s * (face - .0045), yh - .062, z0 + .020), (s * (face + .001), yh + .062, z0 + .046), BLACK, 0)
        p.box((s * (face - .0185), yh - .050, z0 + .026), (s * (face - .0035), yh + .050, z0 + .040), RED, .004)
    else:
        yh, zh = y1 - .0215, 1.615
        p.box((s * (face - .0045), yh - .0135, zh - .062), (s * (face + .001), yh + .0135, zh + .062), BLACK, 0)
        p.box((s * (face - .0165), yh - .0075, zh - .050), (s * (face - .0035), yh + .0075, zh + .050), RED, .004)
    return p


def build_walls():
    for s, side in ((1, "street"), (-1, "curb")):
        p = Part(f"cabin_wall_{side}")
        n = (-s, 0, 0)
        wins = [w for w in L["windows"][side] if not w.get("driver")]
        spans = [(-4.625, Y_REAR)] if s > 0 else [(-4.705, .292), (1.622, Y_REAR)]
        for a, b in spans:
            ws = [w for w in wins if a < w["y"][0] < b]
            # upper wall: pale moulding with a hole for each window
            zlow = lambda y: 1.205 if y < 1.68 else 1.395
            cuts = [a] + [c for c in (1.68,) if a < c < b - .5] + [b]
            for c, d in zip(cuts, cuts[1:]):
                zl = 1.205 if d <= 1.69 else 1.395
                hs = [ring3(rounded(w, -.016), s * W) for w in ws if c - .1 < w["y"][0] < d and w["y"][1] < d + .1]
                p.poly([(s * W, c, zl), (s * W, d, zl), (s * W, d, Z_HEAD), (s * W, c, Z_HEAD)], PILLAR, n, hs)
                # capping between the lining and the upper wall
                p.run([(s * (W - .001), zl - .016), (s * (W - .008), zl - .013), (s * (W - .011), zl), (s * (W - .008), zl + .008), (s * (W - .001), zl + .011)], c + .002, d - .002, BLACK, n)
            # lining: separate panels with open joints over a dark backing; both stop above the wheel boxes
            low = [(a, -4.625, ZF), (-4.625, Y_BOX, 1.052), (Y_BOX, 1.68, ZF), (1.68, 2.60, ZP), (2.60, 3.80, 1.052), (3.80, b, ZP)]
            for c, d, zb in [(max(a, c), min(b, d), z) for c, d, z in low]:
                if d - c < .012:
                    continue
                zl = 1.205 if d <= 1.69 else 1.395
                p.poly([(s * (W + .004), c, zb), (s * (W + .004), d, zb), (s * (W + .004), d, zl), (s * (W + .004), c, zl)], SLOT, n)
                m = max(1, round((d - c) / 1.55))
                for i in range(m):
                    y0, y1 = c + (d - c) * i / m + .002, c + (d - c) * (i + 1) / m - .002
                    p.box((s * (W + .003), y0, zb + (.004 if zb < 1 else 0)), (s * (W - .003), y1, zl - .006), LINING, .002, skip=("+x",) if s > 0 else ("-x",))
        # moulded covers on the window pillars, two screws each
        edges = sorted([w["y"] for w in wins])
        for (_, b), (c, _) in zip(edges, edges[1:]):
            if c - b > .2:
                continue
            m, hw = (b + c) / 2, max(.012, (c - b) / 2 - .038)
            zl = 1.22 if m < 1.6 else 1.41
            p.run([], 0, 0, PILLAR, n) if False else None
            pro = [(-hw, 0), (-hw + .003, .007), (hw - .003, .007), (hw, 0)]
            p.grid([[(s * (W - h), m + a, z) for a, h in pro] for z in (zl, Z_HEAD - .004)], PILLAR, want=n)
            for z in (zl + .05, 2.27):
                screw(p, (s * (W - .0068), m, z), n, .0045, .002)
        # seat rail along the wall
        for a, b, z in ((Y_BOX + .02, .27 if s < 0 else 1.62, ZF + .30), (1.76, 4.90, ZP + .30)):
            p.run([(s * (W - .003), z - .035), (s * (W - .013), z - .035), (s * (W - .015), z - .032), (s * (W - .015), z - .008), (s * (W - .008), z - .005), (s * (W - .008), z + .005), (s * (W - .015), z + .008), (s * (W - .015), z + .032), (s * (W - .013), z + .035), (s * (W - .003), z + .035)], a, b, ALU, n)
        # coved base
        run = [(s * (W - .003), Y_BOX + .002), (s * (W - .003), .285 if s < 0 else 1.695)]
        coving(p, run if s < 0 else run[::-1], .10, ZF)
        for y0, y1 in ((1.705, 2.60), (3.80, 5.0)):
            run = [(s * (W - .003), y0), (s * (W - .003), y1)]
            coving(p, run if s < 0 else run[::-1], .10, ZP)
        if s < 0:
            # dark edge trims at both doors
            for y, d in ((-4.705, -1), (.292, 1), (1.622, -1)):
                zb = ZP if y > 1.6 else ZF
                p.box((s * (W - .010), y, ZF + .002 if y < 1.6 else ZF + .002), (s * (W + .024), y + d * .012, Z_HEAD - .002), BLACK, .003)
        keep(p)
    # window surrounds: one mesh for a street window and the same curb window turned half round
    for i, w in enumerate([w for w in L["windows"]["street"] if not w.get("driver")]):
        nm = f"cabin_reveal_{w['id']}"
        o = keep(build_reveal(w, 1, nm))
    for w in L["windows"]["curb"]:
        keep(build_reveal(w, -1, f"cabin_reveal_{w['id']}"))


# ---------------------------------------------------------------- ceiling
JOINTS = [-3.70, -2.10, -.50, 1.10, 2.70, 4.40]
RIBS = [-4.62, -3.40, -1.69, .02, 1.70, 3.39, 5.02]


def build_ceiling():
    y0, y1 = Y_FRONT + .018, 5.262
    p = Part("cabin_ceiling")
    half = CEIL
    prof = [(-x, z) for x, z in half[:0:-1]] + list(half)
    ys = [y0, 3.60, 4.24, 4.56]
    hx = .30  # hatch opening half width
    # panels, with a hole for the roof hatch
    p.run(prof, ys[0], ys[1], CREAM, (0, 0, -1))
    p.run(prof, ys[2], ys[3], CREAM, (0, 0, -1))
    for s in (1, -1):
        p.run([(s * hx, 2.7668)] + [(s * x, z) for x, z in half[2:]], ys[1], ys[2], CREAM, (0, 0, -1))
    for y in JOINTS:
        w = .0065
        p.grid([[(x, y - w, z - .0005), (x, y - .003, z - .0035), (x, y + .003, z - .0035), (x, y + w, z - .0005)] for x, z in prof], BRONZE, want=(0, 0, -1))
    keep(p)

    for s in (1, -1):
        p = Part("cabin_cove_" + ("street" if s > 0 else "curb"))
        fy = y0
        # aluminium carrier with a dark air slot between the ceiling and the cove
        p.run([(s * a, b) for a, b in ((.462, 2.7575), (.465, 2.750), (.471, 2.748), (.478, 2.7485), (.481, 2.753), (.486, 2.753), (.489, 2.7475), (.497, 2.747), (.500, 2.756))], y0, y1, ALU, (0, 0, -1))
        p.run([(s * .4995, 2.756), (s * .502, 2.762), (s * .546, 2.760), (s * .5485, 2.750)], y0, y1, COVE, (0, 0, -1))
        p.run([(s * a, b) for a, b in ((.548, 2.752), (.550, 2.7415), (.557, 2.7395), (.564, 2.7405), (.567, 2.744))], y0, y1, ALU, (0, 0, -1))
        q = []
        y = y0 + .05
        while y < y1 - .2:
            for a, b in ((.508, .521), (.527, .540)):
                za, zb = (2.7608 - (t - .502) * .0455 for t in (a, b))
                q.append([(s * a, y, za), (s * a, y + .15, za), (s * b, y + .15, zb), (s * b, y, zb)])
            y += .165
        p.quads(q, SLOT, (0, 0, -1))
        # concave panel
        p.run([(s * a, b) for a, b in COVEP], fy, y1, COVE, (-s, 0, -.8), closed=False)
        P = np.array(COVEP)
        T = np.gradient(P, axis=0)
        N = np.array([unit((-t[1], t[0])) for t in T])  # toward the cabin
        N = np.array([n if n @ np.array([-1, -.6]) > 0 else -n for n in N])
        for y in RIBS:
            if not fy + .02 < y < y1 - .02:
                continue
            row = [[(s * (a + n[0] * h), y + d, b + n[1] * h) for d, h in ((-.011, .0005), (-.009, .005), (.009, .005), (.011, .0005))] for (a, b), n in zip(P, N)]
            p.grid(row, SOFFIT, want=(-s, 0, -.8))
        # slotted vents in the lower part of the cove: four rows
        dens = []
        seg = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))])
        at = lambda d: (np.interp(d, seg, P[:, 0]), np.interp(d, seg, P[:, 1]))
        nat = lambda d: (np.interp(d, seg, N[:, 0]), np.interp(d, seg, N[:, 1]))
        q = []
        for a, b in zip([fy] + [r for r in RIBS if fy < r < y1], [r for r in RIBS if fy < r < y1] + [y1]):
            y = a + .10
            k = 0
            while y + .075 < b - .06:
                if k % 5 != 4:
                    for i in range(4):
                        d0 = seg[-1] - .032 - i * .0255
                        d1 = d0 - .0095
                        A0, A1, n0 = at(d0), at(d1), nat((d0 + d1) / 2)
                        h = .0016
                        q.append([(s * (A0[0] + n0[0] * h), y, A0[1] + n0[1] * h), (s * (A0[0] + n0[0] * h), y + .064, A0[1] + n0[1] * h), (s * (A1[0] + n0[0] * h), y + .064, A1[1] + n0[1] * h), (s * (A1[0] + n0[0] * h), y, A1[1] + n0[1] * h)])
                y += .078 if k % 5 != 4 else .045
                k += 1
        p.quads(q, SLOT, (-s, 0, -.5))
        # light strip: lens lengths with dark joints, between two bright lips
        p.run([(s * a, b) for a, b in ((.796, 2.4405), (.7985, 2.433), (.804, 2.432), (.8065, 2.436), (.8065, 2.446))], fy, y1, ALU, (0, 0, -1))
        p.run([(s * a, b) for a, b in ((.9635, 2.442), (.9635, 2.428), (.966, 2.4235), (.971, 2.4225), (.9735, 2.426))], fy, y1, ALU, (0, 0, -1))
        p.run([(s * .806, 2.4445), (s * .964, 2.4415)], fy, y1, SLOT, (0, 0, -1))
        lens = [(.8075, 2.440), (.812, 2.4315), (.835, 2.4262), (.870, 2.4235), (.905, 2.4225), (.938, 2.4240), (.957, 2.4275), (.9625, 2.436)]
        cuts = [fy + .02, *[r for r in RIBS if fy + .3 < r < y1 - .3], y1 - .02]
        for a, b in zip(cuts, cuts[1:]):
            p.grid([[(s * x, y, z) for x, z in lens] for y in (a + .004, b - .004)], LIGHT, want=(0, 0, -1), caps=False)
        # soffit over the windows, louvre groups, joints; on the curb side the rear door's drive box fills the gap
        zones = [(fy, y1)] if s > 0 else [(fy, .3325), (1.5825, y1)]
        sl = (SOFP[1][1] - SOFP[0][1]) / (SOFP[1][0] - SOFP[0][0])
        zs = lambda x: SOFP[0][1] + (x - SOFP[0][0]) * sl
        q = []
        for z0, z1 in zones:
            p.run([(s * a, b) for a, b in SOFP], z0, z1, SOFFIT, (0, 0, -1))
            y = z0 + .10
            while y < z1 - .20:
                if all(abs(y + .07 - r) > .14 for r in RIBS) and all(abs(y + .07 - c) > .16 for c in SPK[s]):
                    for i in range(6):
                        x0 = .998 + i * .0205
                        q.append([(s * x0, y, zs(x0) - .0013), (s * x0, y + .135, zs(x0) - .0013), (s * (x0 + .0085), y + .135, zs(x0 + .0085) - .0013), (s * (x0 + .0085), y, zs(x0 + .0085) - .0013)])
                y += .195
            for y in RIBS:
                if z0 + .02 < y < z1 - .02:
                    p.grid([[(s * x, y + d, zs(x) - h) for d, h in ((-.010, .0003), (-.008, .0035), (.008, .0035), (.010, .0003))] for x in (.976, 1.163)], SOFFIT, want=(0, 0, -1))
            # head trim: pale, so that each black frame keeps its own round top corners
            p.run([(s * x, z) for x, z in HEADP], z0, z1, PILLAR, (-s, 0, -.8))
        p.quads(q, SLOT, (0, 0, -1))
        # round speakers in the soffit
        for y in SPK[s]:
            c = (s * 1.069, y, zs(1.069) - .001)
            p.disc(c, (0, 0, -1), .083, .006, BLACK, 16, .003)
            p.disc((c[0], c[1], c[2] - .006), (0, 0, -1), .066, .0035, g("VehicleSpeaker"), 14, .003)
            for r in (.026, .048):
                a = np.array([(math.cos(t), math.sin(t)) for t in np.arange(13) / 12 * 2 * math.pi])
                p.grid([[(c[0] + u * rr, c[1] + v * rr, c[2] - .0112) for u, v in a] for rr in (r, r + .006)], SLOT, want=(0, 0, -1))
        keep(p)


SPK = {1: (-2.55, -.62, 2.55), -1: (-2.55, -.62, 2.55)}


def build_front_end():
    """Where the cabin ceiling meets the lower ceiling of the entrance and the driver's place: drop, end caps, trim, entrance ceiling."""
    p = Part("cabin_front_end")
    y = Y_FRONT + .017
    zc = lambda x: 2.62 - .20 * min(1, max(0, (abs(x) - .50) / .735)) ** 2  # the cockpit part's ceiling line
    mine = CEIL[1:] + [(.500, 2.756), (.548, 2.752)] + COVEP
    k = next(i for i, (x, z) in enumerate(mine) if z < zc(x))
    (xa, za), (xb, zb) = mine[k - 1], mine[k]
    f = (za - zc(xa)) / ((za - zc(xa)) - (zb - zc(xb)))
    X0 = xa + (xb - xa) * f
    top = [(0, CEIL[0][1])] + mine[:k] + [(X0, zc(X0))]
    low = [(x, zc(x)) for x in (.68, .60, .50)]
    half = top + low
    p.poly([(x, y, z) for x, z in half] + [(-x, y, z) for x, z in half[:0:-1]], CREAM, (0, 1, 0))
    for s in (1, -1):
        out = [(X0, zc(X0))] + mine[k:] + SOFP + HEADP + [(1.234, zc(1.234))] + [(x, zc(x)) for x in (1.10, .98, .86)]
        p.poly([(s * x, y, z) for x, z in out], MOULD, (0, -1, 0))
    xs = (-1.232, -1.10, -.98, -.86, -.74, -.62, -.50, 0, .50, .62, .74, .86, .98, 1.10, 1.232)
    p.sweep([(x, Y_FRONT + .0035, zc(x) - .0055) for x in xs], [(-.0155, -.004), (.0155, -.004), (.0155, .003), (-.0155, .003)], BRONZE)
    xs = (-1.234, -1.10, -.98, -.86, -.74, -.62, -.50, -.2515)
    p.grid([[(x, b, zc(x)) for x in xs] for b in (-5.522, Y_FRONT + .001)], CREAM, want=(0, 0, -1), maxlen=2)
    p.box((-.262, -5.520, 2.6150), (-.241, Y_FRONT - .013, 2.6225), BRONZE, 0)
    keep(p)


def build_hatch():
    """Roof hatch: moulded white frame, deep rim, padded lid, red knob, plain EXIT label."""
    p = Part("cabin_roof_hatch")
    c = (0, 3.92)
    z = 2.757
    loops = [(.70, .70, .020, z + .008), (.70, .70, .020, z - .010), (.694, .694, .020, z - .0145), (.612, .612, .075, z - .0165), (.590, .590, .085, z - .0105), (.584, .584, .085, z + .002), (.576, .576, .08, z + .075)]
    rows = [[(c[0] + a, c[1] + b, h) for a, b in rrect(w, d, r, 3)] for w, d, r, h in loops]
    p.grid(np.array(rows), WHITE, cu=True, want=(0, 0, -1), maxlen=9)
    lid = rrect(.545, .545, .07, 3, c)
    p.slab(lid[:, [0, 1]], FR((0, 0, z + .078), (1, 0, 0), (0, 1, 0), (0, 0, -1)), .022, WHITE, .008, back=False)
    # gap behind the lid
    p.poly([(c[0] + a, c[1] + b, z + .0745) for a, b in rrect(.58, .58, .08, 3)], SLOT, (0, 0, -1))
    # knob plate, knob
    zz = z + .056
    pl = [(math.cos(t) * .098, math.sin(t) * .098) for t in np.linspace(math.pi * .02, math.pi * .98, 9)]
    p.slab([(a, b + 3.678) for a, b in pl], FR((0, 0, zz), (1, 0, 0), (0, 1, 0), (0, 0, -1)), .005, WHITE, .002, back=False)
    p.disc((0, 3.712, zz - .005), (0, 0, -1), .026, .006, BLACK, 14, .002)
    p.slab(fillet([(-.008, -.016), (.008, -.016), (.013, .046), (-.013, .046)], .006, 3), FR((0, 3.712, zz - .010), (1, 0, 0), (0, 1, 0), (0, 0, -1)), .018, RED, .003)
    p.slab(rrect(.23, .040, .002, 1), FR((0, 3.96, zz), (1, 0, 0), (0, 1, 0), (0, 0, -1)), .001, ALU, 0, back=False)
    p.text("EMERGENCY EXIT", .031, FR((0, 3.96, zz - .001), (-1, 0, 0), (0, 1, 0), (0, 0, -1)), BLACK, .0012)
    for a in (-.31, -.105, .105, .31):
        for b in (-.327, .327):
            screw(p, (a, c[1] + b, z - .0145), (0, 0, -1), .0042, .002)
            screw(p, (b, c[1] + a, z - .0145), (0, 0, -1), .0042, .002)
    keep(p)


def build_rear():
    """Cream bulkhead over the last seats, dark header, rear wall with the service panel and grille, bench base."""
    p = Part("cabin_rear")
    y1 = 5.262
    # ceiling runs down into the bulkhead
    pro = [(4.555, 0, 0), (4.70, .003, .06), (4.82, .013, .30), (4.92, .032, .62), (5.00, .060, .85), (5.06, .095, .95), (5.10, .135, 1.), (5.125, .180, 1.), (5.13, .196, 1.), (5.145, .2075, 1.), (5.17, .211, 1.), (5.262, .211, 1.)]
    xs = [-.47, -.455, -.40, -.20, 0, .20, .40, .455, .47]
    zc = lambda x: np.interp(abs(x), [q[0] for q in CEIL], [q[1] for q in CEIL])
    rows = [[(x, y, zc(x) * (1 - k) + 2.766 * k - d) for x in xs] for y, d, k in pro]
    p.grid(rows, CREAM, want=(0, -.6, -1))
    # closers from the bulkhead to the carrier rail
    for s in (1, -1):
        p.poly([(s * .4705, y, zc(.47) * (1 - k) + 2.766 * k - d) for y, d, k in pro] + [(s * .4705, 5.262, 2.757)], CREAM, (s, 0, 0))
    # lens panel and camera on the bulkhead
    def on(y):
        d = np.interp(y, [q[0] for q in pro], [q[1] for q in pro])
        return 2.766 - d
    a, b = np.array([0, 4.80, on(4.80) - .001]), np.array([0, 4.99, on(4.99) - .001])
    v = unit(b - a)
    n = np.array([0, v[2], -v[1]])
    fr = FR((a + b) / 2, (1, 0, 0), v, n)
    p.slab(rrect(.46, .15, .012, 2), fr, .010, WHITE, .004, back=False)
    p.slab(rrect(.40, .092, .006, 2), FR((a + b) / 2 + n * .010, (1, 0, 0), v, n), .0025, LIGHT, .001, back=False)
    # the near-upright face carries the round pictograms and two plain yellow notices
    a, b = np.array([0, 5.095, 2.766 - .130]), np.array([0, 5.124, 2.766 - .178])
    a, b = np.array([0, 5.06, 2.766 - .095]), np.array([0, 5.125, 2.766 - .180])
    v = unit(a - b)
    n = np.array([0, -v[2], v[1]])
    mid = (a + b) / 2 + n * .009
    U = np.array([1, 0, 0.])
    for i, x in enumerate((-.105, 0, .105)):
        o = mid + U * x
        p.disc(o, n, .041, .0012, RED, 16)
        p.poly([o + n * .0022 + (U * math.cos(t) + v * math.sin(t)) * .034 for t in np.arange(14) / 14 * 2 * math.pi], BLUE, n)
        s1 = [[(-.020, -.004), (.020, -.004), (.020, .005), (-.020, .005)], [(-.014, -.018), (.008, -.018), (.008, .015), (-.014, .015)], [(-.018, -.013), (.018, -.013), (.018, .012), (-.018, .012)]][i]
        p.poly([o + n * .0034 + U * q + v * w for q, w in s1], WHITE, n)
        c, s_ = math.cos(.78), math.sin(.78)
        p.poly([o + n * .0046 + U * (q * c - w * s_) + v * (q * s_ + w * c) for q, w in ((-.034, -.0035), (.034, -.0035), (.034, .0035), (-.034, .0035))], RED, n)
    for x in (-.27, .27):
        o = mid + U * x
        p.slab(rrect(.105, .085, .002, 1), FR(o, U, v, n), .0012, YRAIL, 0, back=False)
        for k, (w, h) in enumerate(((.075, .010), (.085, .003), (.085, .003), (.085, .003), (.06, .003))):
            z = .028 - (0 if k == 0 else .014 + .010 * k)
            p.poly([o + n * .0024 + U * q + v * r for q, r in ((-w / 2, z - h / 2), (w / 2, z - h / 2), (w / 2, z + h / 2), (-w / 2, z + h / 2))], BLACK, n)
        p.disc(mid + U * (x * 1.42) + v * .03 - n * .008, n, .010, .010, BLACK, 10, .001)
    # dark header across the bus, cut to the cove line
    yh = 5.26
    half = [(0, 2.556)] + [(.4695, 2.556), (.4695, 2.750), (.546, 2.750)] + COVEP + [(.80, 2.43), (.97, 2.424)] + SOFP[1:] + HEADP[1:] + [(W, 2.345), (W, 2.40 - .01)]
    half = [q for q in half if q[1] > 2.392 or q[0] < 1.2]
    half += [(W, 2.37), (W, 2.30), (0, 2.30)]
    pts = [(x, yh, z) for x, z in half] + [(-x, yh, z) for x, z in half[-2:0:-1]]
    p.poly(pts, MOULD, (0, -1, 0))
    p.run_x = None
    p.grid([[(x, yh, 2.302), (x, yh + .004, 2.296), (x, yh + .012, 2.294), (x, Y_REAR, 2.294)] for x in (-W, W)], MOULD, want=(0, -.2, -1))
    p.box((-.60, yh - .010, 2.309), (.60, yh - .001, 2.323), ALU, .003)
    # rear wall
    yr = Y_REAR
    p.poly([(-W, yr, ZP), (W, yr, ZP), (W, yr, 2.30), (-W, yr, 2.30)], MOULD, (0, -1, 0))
    for s in (1, -1):
        # moulded corner panels with a shallow raised field
        p.slab(rrect(.50, .40, .05, 2, (s * .93, 2.085)), FR((0, yr, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0)), .016, MOULD, .008, back=False)
        p.slab(rrect(.36, .22, .03, 2, (s * .93, 2.09)), FR((0, yr - .0155, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0)), .006, MOULD, .004, back=False)
        for x in (.74, 1.12):
            screw(p, (s * x, yr - .0158, 2.245), (0, -1, 0), .006)
            screw(p, (s * x, yr - .0158, 1.925), (0, -1, 0), .006)
    # return-air grille in a frame
    out, inn = rrect(1.26, .40, .04, 3, (0, 2.088)), rrect(1.16, .30, .03, 3, (0, 2.088))
    rows = [[(a, yr - h, b) for a, b in q] for q, h in ((out, 0), (offset(out, .001), .014), (offset(out, .005), .018), (offset(inn, -.005), .018), (inn, .014), (offset(inn, .001), .002))]
    p.grid(np.array(rows), BLACK, cu=True, want=(0, -1, 0), maxlen=9)
    p.poly([(a, yr - .0015, b) for a, b in inn], SLOT, (0, -1, 0))
    for i in range(10):
        z = 1.953 + i * .0295
        p.grid([[(x, yr - .0025, z + .016), (x, yr - .013, z), (x, yr - .012, z - .004), (x, yr - .0025, z - .002)] for x in (-.57, .57)], g("VehicleGrille"), want=(0, -1, .4))
    for x in (-.29, 0, .29):
        p.box((x - .006, yr - .0165, 1.940), (x + .006, yr - .010, 2.236), BLACK, 0)
    # bench base: dark riser with an aluminium edge, strips and a black roll between the five seats
    zb = BENCH[2] + .366
    p.poly([(-W, 5.0, ZP), (W, 5.0, ZP), (W, 5.0, zb), (-W, 5.0, zb)], LINING, (0, -1, 0))
    p.poly([(-W, 5.0, zb), (W, 5.0, zb), (W, yr, zb), (-W, yr, zb)], MOULD, (0, 0, 1))
    p.grid([[(x, 5.0005, zb - .032), (x, 4.996, zb - .031), (x, 4.994, zb - .027), (x, 4.994, zb - .001), (x, 4.998, zb + .004), (x, 5.03, zb + .0045), (x, 5.032, zb + .0005)] for x in (-W + .002, W - .002)], ALU, want=(0, -1, .5))
    for i in range(4):
        divider(p, lambda q, i=i: ((i - 1.5) * BENCH[0] + q[0], BENCH[1] + q[1], BENCH[2] + q[2]), 6, 10, .0395, False)
    p.box((-.42, 4.990, .95), (.42, 5.001, 1.24), LINING, .003, skip=("+y",))
    for x in (-.39, .39):
        for z in (.975, 1.215):
            screw(p, (x, 4.990, z), (0, -1, 0), .006)
    keep(p)


# ---------------------------------------------------------------- seats
# side view of the sitting face: y back, z up, from the front lip to the head end. The seat's origin is under the back.
SEAT = np.array([(-.440, .372), (-.4565, .392), (-.450, .420), (-.415, .432), (-.22, .419), (-.055, .409), (.006, .440), (.029, .520), (.060, .690), (.0935, .868), (.1075, .908)])
HALF = [.172, .188, .196, .199, .199, .198, .197, .1985, .199, .1985, .189]
PAD = [0, .15, .75, 1, 1, .9, .12, .9, 1, 1, .8]
LIP = [.4, .75, 1, 1, 1, 1, 1, 1, 1, 1, .55]


def prof_frames(P):
    T = np.array([unit(P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]) for i in range(len(P))])
    N = np.column_stack([-T[:, 1], T[:, 0]])  # toward the sitter: up from the cushion, forward from the back
    return T, np.array([n if (n @ np.array([-.5, .8])) > 0 else -n for n in N])


SEAT_T, SEAT_N = prof_frames(SEAT)


def one_seat(p, cx, M=lambda q: q):
    """One moulded shell with its padded insert and the black roll on the head end. M maps local (x, y, z) to the part."""
    shell, pad = [], []
    for q, n, h, k, r in zip(SEAT, SEAT_N, HALF, PAD, LIP):
        at = lambda a, b: M((cx + a, *(q + n * b)))
        shell.append([at(a, b) for a, b in ((-h + .0125, .0035), (-h + .0050, .0125 * r), (-h, .0080 * r), (-h + .0045, -.0085), (h - .0045, -.0085), (h, .0080 * r), (h - .0050, .0125 * r), (h - .0125, .0035))])
        pad.append([at(a, .0035 + b * k) for a, b in ((-h + .0125, 0), (-h + .0150, .0105), (-h + .031, .0175), (0, .0205), (h - .031, .0175), (h - .0150, .0105), (h - .0125, 0))])
    p.grid(np.array(shell), SHELL, want=(0, 1, -1), maxlen=2)
    p.grid(np.array(pad), INSERT, want=(0, -1, 1), maxlen=2)
    for i, d in ((0, -1), (-1, 1)):
        p.poly(shell[i], SHELL, (0, *(SEAT_T[i] * d)))
    q, n, t = SEAT[-1], SEAT_N[-1], SEAT_T[-1]
    c = q + n * .0055 + t * .0005
    p.sweep([M((cx + a, *c)) for a in (-.1885, -.181, .181, .1885)], [(-.013, -.010), (.010, -.010), (.0135, 0), (.008, .0105), (-.009, .0105), (-.0155, 0)], STRAP, up=(0, 0, 1), scale=[.72, 1, 1, .72])


def divider(p, M, i0=6, i1=10, w=.020, rear=True):
    """Tan strip with bright edges that closes the gap between two backs."""
    P, N = SEAT[i0:i1 + 1], SEAT_N[i0:i1 + 1]
    p.grid([[M((a, *(q + n * h))) for a, h in ((-w - .003, -.006), (-w, .0015), (w, .0015), (w + .003, -.006))] for q, n in zip(P, N)], DIVID, want=(0, -1, .2))
    if rear:
        p.grid([[M((a, *(q - n * .0095))) for a in (-w - .004, w + .004)] for q, n in zip(P, N)], DIVID, want=(0, 1, 0))


def build_pair(s):
    """Two forward-facing seats on a cantilever frame. Local x runs from the aisle edge to the wall."""
    p = Part("cabin_seat_pair_" + ("street" if s > 0 else "curb"))
    X = lambda x: s * (AISLE + x)
    M = lambda q: (X(q[0]), q[1], q[2])
    c1, c2 = SW / 2, SW / 2 + SW + .040
    for c in (c1, c2):
        one_seat(p, c, M)
        # raised field on the back of the shell
        a, b = np.array([.0445, .60]), np.array([.0835, .815])
        v = unit(np.array([0, *(b - a)]))
        n = np.array([0, v[2], -v[1]])
        o = np.array([X(c), *((a + b) / 2)]) + n * .0085
        p.slab(rrect(.315, .25, .025, 1), FR(o, (1, 0, 0), v, n), .0045, SHELL, .003, back=False)
    mid = SW + .020
    divider(p, lambda q: M((mid + q[0], q[1], q[2])))
    # grab loops: one per seat, the aisle one stands higher and carries the clamp
    for x0, x1, za, zb in ((.013, SW - .013, 1.066, 1.038), (SW + .053, 2 * SW + .027, 1.036, 1.036)):
        q = [M((x0, .112, .795)), M((x0, .137, za)), M((x1, .137, zb)), M((x1, .112, .795))]
        p.tube(fillet(q, .055, 6, closed=False), .0125, LOOP, 9)
        for x in (x0, x1):
            p.box(M((x - .016, .092, .812)), M((x + .016, .1115, .848)), LOOP, 0)
    # frame: two cross beams, side arms, diagonal struts, wall brackets
    xw = W - AISLE - .016
    for y, z in ((-.335, .385), (-.075, .366)):
        p.box(M((.045, y - .020, z - .034)), M((xw, y + .020, z)), FRAME, .004, skip=("+x",) if s > 0 else ("-x",))
    for x in (.055, .40, .78):
        p.box(M((x - .015, -.40, .384)), M((x + .015, -.05, .398)), FRAME, 0)
    for y in (-.335, -.075):
        p.sweep([M((xw - .01, y, .222)), M((xw - .08, y, .232)), M((.44, y, .352))], [(-.012, -.016), (.012, -.016), (.012, .016), (-.012, .016)], FRAME, caps=False)
        p.box(M((xw - .006, y - .045, .195)), M((xw + .0025, y + .045, .395)), FRAME, 0)
        for d in (-.030, .030):
            screw(p, M((xw - .006, y + d, .30)), (-s, 0, 0), .009, .006)
    return p


def wheelchair(p, P, n, mat):
    """Plain wheelchair pictogram. P maps the unit drawing (height 1) to 3D."""
    p.poly([P(*q) for q in circle(.070, 8, (-.045, .425))], mat, n)
    p.poly([P(*q) for q in ((-.085, .325), (.005, .325), (.018, .200), (.150, .200), (.150, .135), (.025, .135), (.036, .030), (-.050, .030))], mat, n)
    p.poly([P(*q) for q in ((-.050, .030), (.215, .030), (.330, -.305), (.415, -.275), (.440, -.345), (.285, -.400), (.160, -.050), (-.050, -.050))], mat, n)
    p.grid([[P(-.020 + math.cos(a) * r, -.170 + math.sin(a) * r) for r in (.215, .280)] for a in np.radians(np.linspace(118, 352, 9))], mat, want=n)


def build_side_row(s, ya, n):
    """Folded bank of side seats over a wheelchair bay: backs, rubber roll, stainless angle, latches, yellow pull bar. ya: rear end."""
    p = Part("cabin_side_row_" + ("street" if s > 0 else "curb"))
    pitch = .44
    y1, y0 = ya, ya - pitch * n
    X = lambda x: s * x
    want = (-s, 0, .4)
    # the backs, slightly hollow, each with a black top roll
    face = [(1.043, 1.196), (1.072, 1.222), (1.118, 1.290), (1.158, 1.360), (1.180, 1.404)]
    for i in range(n):
        c = y1 - pitch * (i + .5)
        rows = []
        for j, (a, z) in enumerate(face):
            w = .203 if j < 4 else .196
            rows.append([(X(a + h), c + w * t, z + h * .5) for t, h in ((-1, .008), (-.94, 0), (-.4, .0045), (.4, .0045), (.94, 0), (1, .008))])
        p.grid(rows, INSERT, want=want)
        p.sweep([(X(1.186), c + t, 1.4075) for t in (-.198, -.190, .190, .198)], [(-.011, -.012), (.011, -.012), (.013, .002), (.007, .0115), (-.007, .0115), (-.013, .002)], STRAP, scale=[.7, 1, 1, .7])
        fa = np.array(face)
        arc = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(fa, axis=0), axis=1))])
        on = lambda q, w: (X(np.interp(arc[2] + w * .130, arc, fa[:, 0]) + .0028), c - s * q * .130, np.interp(arc[2] + w * .130, arc, fa[:, 1]) + .0036)
        wheelchair(p, on, (-s, 0, .63), YCORD)
    # bright strips between the backs and at both ends
    for i in range(n + 1):
        c = y1 - pitch * i
        c = min(max(c, y0 + .0185), y1 - .0185)
        p.grid([[(X(a + .0075), c - .0185, z + .0037), (X(a - .002), c - .0095, z), (X(a - .002), c + .0095, z), (X(a + .0075), c + .0185, z + .0037)] for a, z in face], ALU, want=want)
    # back of the bank, seen through the window from outside
    p.grid([[(X(a), y, z) for a, z in ((1.196, 1.404), (1.202, 1.36), (1.214, 1.24), (1.216, 1.10))] for y in (y0, y1)], SHELL, want=(s, 0, 0))
    # rubber roll with paired hinge bolts
    p.tube([(X(1.028), y, 1.224) for y in (y0 + .004, y1 - .004)], .0115, STRAP, 7)
    for i in range(n + 1):
        c = min(max(y1 - pitch * i, y0 + .03), y1 - .03)
        for d in (-.017, .017):
            p.tube([(X(1.014), c + d, 1.216), (X(1.014), c + d, 1.238)], .0085, SCREW, 6)
    # stainless angle under the roll, dark face below, stainless kick panel, black rails
    p.run([(X(a), z) for a, z in ((1.040, 1.215), (1.030, 1.214), (1.0285, 1.137), (1.024, 1.1335), (.988, 1.1345), (.9845, 1.1315), (.9845, 1.1185), (.9875, 1.1165), (1.016, 1.1165))], y0, y1, ALU, (-s, 0, .6))
    p.run([(X(1.0145), 1.1165), (X(1.0145), .986)], y0, y1, MOULD, (-s, 0, 0))
    p.box((X(1.004), y0 + .10, .9735), (X(1.016), y1 - .22, .9865), YRAIL, .003)
    p.box((X(1.001), y0 + .075, .969), (X(1.018), y0 + .101, .991), BLACK, 0)
    p.run([(X(a), z) for a, z in ((1.0145, .986), (1.017, .968), (1.026, .915), (1.040, .850), (1.050, .790), (1.054, .735))], y0, y1, STEEL, (-s, 0, 0))
    p.box((X(.996), y0, .700), (X(1.06), y1, .735), BLACK, .005)
    p.run([(X(a), z) for a, z in ((1.052, .700), (1.052, .560), (1.030, .545), (1.030, .505), (1.095, .495), (1.10, ZF + .002))], y0, y1, LINING, (-s, 0, 0))
    end = [(1.180, 1.404), (1.158, 1.360), (1.118, 1.290), (1.072, 1.222), (1.040, 1.215), (1.030, 1.214), (1.0285, 1.1345), (.988, 1.1345), (.988, 1.1165), (1.0145, 1.1165), (1.0145, .986), (1.026, .915), (1.054, .735), (1.054, .560), (1.030, .545), (1.030, .505), (1.095, .495), (1.10, ZF + .002), (1.216, ZF + .002), (1.216, 1.10), (1.202, 1.36), (1.196, 1.404)]
    for y, d in ((y0, -1), (y1, 1)):
        p.poly([(X(a), y, z) for a, z in end], MOULD, (0, d, 0))
    for i in range(n):
        c = y1 - pitch * (i + .5)
        # latch plates and bolts on the angle
        for d in (-.10, .10):
            p.box((X(1.021), c + d - .014, 1.150), (X(1.030), c + d + .014, 1.190), ALU, .002, skip=("+x",) if s > 0 else ("-x",))
            p.disc((X(1.0212), c + d, 1.170), (-s, 0, 0), .0085, .009, SCREW, 6)
        # yellow release handle, bent rod lying on the ledge
        q = [(X(1.008), c + .165, 1.136), (X(1.004), c + .165, 1.158), (X(.978), c + .130, 1.158), (X(.998), c + .075, 1.150), (X(1.008), c + .070, 1.136)]
        p.tube(fillet(q, .012, 1, closed=False), .0058, YCORD, 5)
        # rubber bumper and a chrome stud on the dark face
        if i % 2 == 0:
            p.box((X(.972), c + .02, 1.022), (X(1.0145), c + .115, 1.092), BLACK, .014, skip=("+x",) if s > 0 else ("-x",))
        else:
            p.box((X(.996), c - .03, 1.035), (X(1.0145), c + .005, 1.070), SCREW, .004, skip=("+x",) if s > 0 else ("-x",))
            p.disc((X(.996), c - .0125, 1.046), (-s, 0, 0), .009, .008, SCREW, 7)
        for d in (-.18, .18):
            screw(p, (X(1.0145), c + d, 1.100), (-s, 0, 0), .005)
    keep(p)


# ---------------------------------------------------------------- wheelchair barrier, tower
def build_barrier(s):
    """Cross panel at the end of a wheelchair bay: aisle pedestal with a buckle plate, belts, reel band, low rail."""
    p = Part("cabin_barrier_" + ("street" if s > 0 else "curb"))
    U, V, N = (s, 0, 0), (0, 0, 1), (0, -1, 0)
    # local y 0 is the panel's front
    p.slab(fillet([(.520, .445), (1.09, .445), (1.09, 1.162), (.520, 1.162)], [0, .13, 0, 0], 4), FR((0, .024, 0), U, V, N), .022, MOULD, .003)
    ped = fillet([(.348, .425), (.546, .425), (.546, 1.216), (.348, 1.216)], [.075, .008, .045, .045], 4)
    p.slab(ped, FR((0, .036, 0), U, V, N), .074, MOULD, .009, back_bevel=.009)
    # thin joint line between the two halves of the pedestal
    p.sweep([(s * a, .006, b) for a, b in offset(ped, .0005)], [(-.0025, -.002), (.0025, -.002), (.0025, .002), (-.0025, .002)], SLOT, closed=True, up=(0, 1, 0), maxlen=9)
    # aluminium cap rail, corner plate and belt hanger
    p.box((s * .543, -.0045, 1.158), (s * .985, .030, 1.183), ALU, .003)
    p.box((s * .550, -.0025, 1.092), (s * .622, .003, 1.161), ALU, 0)
    for x in (.585, .955):
        screw(p, (s * x, -.0045, 1.1715), N, .006)
    p.box((s * .600, -.010, 1.178), (s * .795, .024, 1.198), BLACK, .004)
    # buckle plate
    o = (.4535, 1.036)
    p.slab(rrect(.140, .172, .024, 3, o), FR((0, -.0375, 0), U, V, N), .0075, CLAMP, .003, back=False)
    p.slab(rrect(.106, .128, .018, 2, (o[0], o[1] + .013)), FR((0, -.0449, 0), U, V, N), .0014, SLOT, 0, back=False)
    p.box((s * (o[0] - .043), -.059, o[1] - .012), (s * (o[0] + .043), -.0435, o[1] + .068), CLAMP, .006)
    p.box((s * (o[0] - .040), -.066, o[1] - .042), (s * (o[0] + .040), -.0435, o[1] - .016), CLAMP, .006)
    p.poly([(s * a, -.0597, b) for a, b in rrect(.036, .013, .006, 2, (o[0], o[1] + .042))], BLUE, N)
    p.poly([(s * a, -.0457, b) for a, b in circle(.0055, 7, (o[0], o[1] - .066))], SLOT, N)
    for a, b in ((-.056, -.073), (.056, -.073), (-.056, .073), (.056, .073)):
        screw(p, (s * (o[0] + a), -.0449, o[1] + b), N, .0045, .0018)
    # two belts from the hanger into the reel band, with white tags
    for x, x1 in ((.645, .612), (.745, .842)):
        zt = 1.188
        p.sweep(fillet([(s * x, .012, zt + .013), (s * x, -.021, zt + .010), (s * x, -.023, zt - .10)], .012, 1, closed=False), circle(.0065, 5), STRAP)
        p.box((s * (x - .021), -.032, zt - .150), (s * (x + .021), -.016, zt - .098), STRAP, .003)
        q = [(x, zt - .145, -.024), (x + (x1 - x) * .25, zt - .29, -.024), (x + (x1 - x) * .7, zt - .47, -.034), (x1, .578, -.052)]
        for d, w in ((0, N), (.0022, (0, 1, 0))):
            p.grid([[(s * (a - .023), y + d, z), (s * (a + .023), y + d - .002, z)] for a, z, y in q], BELT, want=w)
        a, z, y = np.array(q[0]) * .35 + np.array(q[1]) * .65
        p.poly([(s * (a + i), y - .0020, z + j) for i, j in ((-.0225, -.034), (.023, -.034), (.023, .034), (-.023, .034))], WHITE, N)
    # reel band across the foot: metal frame, two dark wells, housings, buckle
    p.slab(rrect(.600, .165, .018, 2, (.668, .5375)), FR((0, .000, 0), U, V, N), .052, FRAME, .005, back=False)
    for a, b in ((.462, .640), (.690, .900)):
        p.poly([(s * u, -.0535, w) for u, w in rrect(b - a, .122, .020, 2, ((a + b) / 2, .540))], SLOT, N)
    p.box((s * .490, -.070, .505), (s * .610, -.052, .575), BLACK, .008, skip=("+y",))
    p.box((s * .735, -.082, .490), (s * .885, -.052, .582), BLACK, .014, skip=("+y",))
    p.box((s * .600, -.066, .520), (s * .745, -.053, .562), STRAP, .004, skip=("+y",))
    p.box((s * .572, -.0725, .533), (s * .592, -.0695, .551), RED, 0)
    for x in (.392, .944):
        for z in (.480, .598):
            screw(p, (s * x, -.0518, z), N, .005, .002)
    # feet
    for x in (.45, .90):
        p.box((s * (x - .035), -.030, ZF + .0025), (s * (x + .035), .022, .460), FRAME, .004)
    # neck up to the joint clamp, stainless arm to the wall pad
    p.disc((s * .452, -.001, 1.2155), (0, 0, 1), .030, .005, LOOP, 10, .002)
    p.tube(spline([(s * .452, -.001, 1.219), (s * .452, -.001, 1.240), (s * .468, -.001, 1.268), (s * .473, -.001, 1.292)]), .0125, LOOP, 8, caps=False)
    p.tube(spline([(s * .492, -.004, 1.318), (s * .64, -.012, 1.350), (s * .80, -.020, 1.374), (s * .995, -.028, 1.386)]), .0150, STEEL, 8)
    # upright pad at the wall end: board, belt wedge, slot, buckle
    c = 1.055 if s > 0 else 1.090
    b = rrect(.150, 1.375, .036, 3, (c, 1.1375))
    p.slab(b, FR((0, .030, 0), U, V, N), .078, PADG, .010, back_bevel=.006)
    p.slab(rrect(.052, .215, .016, 2, (c, 1.575)), FR((0, -.0479, 0), U, V, N), .0014, SLOT, 0, back=False)
    pro = [(-.047, 1.545), (-.066, 1.520), (-.070, 1.470), (-.094, 1.330), (-.098, 1.235), (-.080, 1.215), (-.047, 1.215)]
    rows = [[(s * (c + d), y + (.006 if abs(d) > .03 else 0) * (y < -.05), z) for y, z in pro] for d in (-.034, -.028, .028, .034)]
    p.grid(rows, BLACK, cu=True, caps=True)
    p.grid([[(s * (c + d), y, z) for d in (-.021, .021)] for y, z in ((-.0495, 1.655), (-.052, 1.575), (-.0672, 1.518))], STRAP, want=(0, -1, .1))
    p.box((s * (c - .060), -.088, 1.196), (s * (c - .040), -.050, 1.240), BLACK, .004)
    return p


# ---------------------------------------------------------------- rails
def clamp_mesh():
    """Two-piece cast joint clamp with screws. Local z up, screws on +-y."""
    p = Part("cabin_clamp")
    out = fillet([(-.018, -.062), (.018, -.062), (.0275, -.034), (.0275, .038), (.020, .062), (-.020, .062), (-.0275, .038), (-.0275, -.034)], .012, 1)
    p.slab(out, FR((0, .0240, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0)), .048, CLAMP, .007, back_bevel=.007)
    for x, z in ((0, .036), (-.013, -.014), (.013, -.020)):
        for y, n in ((-.0238, -1), (.0238, 1)):
            p.disc((x, y, z), (0, n, 0), .0058, .0022, SCREW, 5)
    return p


def tee_mesh():
    """Sleeve that ties a post to the overhead rail (rail along y)."""
    p = Part("cabin_tee")
    p.tube([(0, -.034, 0), (0, .034, 0)], .0215, STEEL, 9)
    p.tube([(0, 0, -.027), (0, 0, .027)], .0235, STEEL, 9)
    return p


def flange_mesh():
    p = Part("cabin_flange")
    p.disc((0, 0, 0), (0, 0, -1), .034, .006, ALU, 12)
    for t in (.5, 3.64):
        screw(p, (math.cos(t) * .026, math.sin(t) * .026, -.0055), (0, 0, -1), .0045, .002)
    return p


def strap_mesh():
    """Black hanging strap: a loop of flat band, choked on the rail. Origin on the rail's axis."""
    p = Part("cabin_strap")
    L_ = [(0, -.030), (.008, -.070), (.021, -.165), (.034, -.275), (.0385, -.330), (.0375, -.360), (.031, -.386), (.0175, -.4035), (0, -.4095)]
    pts = L_ + [(-x, z) for x, z in L_[-2:0:-1]]
    p.sweep(spline([(0, a, b) for a, b in pts + pts[:1]])[:-1], [(-.0105, -.0022), (.0105, -.0022), (.0105, .0022), (-.0105, .0022)], STRAP, closed=True, up=(0, 1, 0), maxlen=9)
    # choke round the rail
    ring = [(math.cos(t) * .0205, math.sin(t) * .0205 - .001) for t in np.arange(8) / 8 * 2 * math.pi]
    p.sweep([(x, 0, z) for x, z in ring], [(-.013, -.0022), (.013, -.0022), (.013, .0022), (-.013, .0022)], STRAP, closed=True, up=(0, 0, 1), maxlen=9)
    p.box((-.013, -.011, -.052), (.013, .011, -.021), STRAP, 0)
    return p


def stop_button_mesh():
    """Stop request button that clips round a post. Post axis z; button faces -y."""
    p = Part("cabin_stop_button")
    p.slab(rrect(.046, .112, .012, 2), FR((0, .022, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0)), .052, BLACK, .005, back_bevel=.005)
    p.slab(rrect(.031, .040, .007, 2, (0, .010)), FR((0, -.0298, 0), (1, 0, 0), (0, 0, 1), (0, -1, 0)), .0045, RED, .0015, back=False)
    p.text("STOP", .0125, FR((0, -.0343, .010), (1, 0, 0), (0, 0, 1), (0, -1, 0)), WHITE, .0012)
    return p


POST = .0165
# top of every yellow post, measured on the cabin photo: straight up past the rail, then out to the slot beside the ceiling
HEAD = [(.385, 0, 2.20), (.390, -.008, 2.390), (.401, -.052, 2.478), (.418, -.130, 2.552), (.445, -.250, 2.620), (.482, -.420, 2.678), (.515, -.610, 2.718), (.538, -.780, 2.7465)]


def post_path(kind, y, z0):
    """Bent yellow posts, street side. kind: 'bay' with the inward jog, 'seat' and 'rear' from a grab loop, 'floor' upright, 'hang' from the rail."""
    low = {"bay": [(.473, z0), (.473, 1.640), (.468, 1.700), (.445, 1.785), (.410, 1.885), (.391, 1.955), (.384, 2.040)], "seat": [(.409, z0), (.402, 1.70), (.387, 2.00)], "rear": [(.409, z0), (.398, 2.10)],
           "floor": [(.4105, z0 + .003), (.4105, 1.20), (.398, 1.70), (.386, 2.00)], "hang": []}[kind]
    low = [(x, 0, z) for x, z in low]
    top = [(XR, 0, ZR)] + HEAD[1:] if kind == "hang" else HEAD
    return spline(np.array([(x, y + d, z) for x, d, z in low + top]))      # the points are measured, the bends between them round


def build_rails():
    meshes = {}
    for f in (clamp_mesh, tee_mesh, flange_mesh, strap_mesh, stop_button_mesh):
        q = f()
        meshes[q.name] = q.mesh()
        total[q.name] = [q.tris, 0]
    C, K, G, T, B = (meshes[k] for k in ("cabin_clamp", "cabin_tee", "cabin_flange", "cabin_strap", "cabin_stop_button"))
    count = [0]

    def drop(me, at, rot=0.0):
        count[0] += 1
        return again(me, f"{me.name}_{count[0]:02d}", at, rot)

    for s, side in ((1, "street"), (-1, "curb")):
        p = Part(f"cabin_posts_{side}")
        q = Part(f"cabin_rails_{side}")
        plan = PLAN[side]
        for kind, y, z0 in plan["posts"]:
            path = post_path(kind, y, z0) * [s, 1, 1]
            p.tube(path, POST, YRAIL, 10, up=(0, 1, 0))
            drop(G, (path[-1][0], path[-1][1], 2.7475))
            if RAIL[0] < y < RAIL[1] + .01:
                drop(K, (s * XR, y, ZR))
            if kind in ("seat", "rear", "bay"):
                drop(C, (path[0][0], y, z0 - (.052 if kind == "bay" else .030)))
            if kind == "floor":
                p.disc((path[0][0], y, ZF), (0, 0, 1), .031, .009, YRAIL, 10, .004)
        # overhead rail from the front bay to the step post, its front end turned up to the ceiling, hoop over the side seats
        yf = RAIL[0]
        rail = [(XR, RAIL[1], ZR), (XR, yf + .12, ZR), (XR + .003, yf, ZR + .012), (XR + .020, yf - .11, ZR + .070), (XR + .070, yf - .24, ZR + .205), (XR + .128, yf - .33, ZR + .345), (.541, yf - .35, 2.7465)]
        q.tube(spline(np.array(rail) * [s, 1, 1]), .0155, STEEL, 10, up=(0, 0, 1), maxlen=9)
        drop(G, (s * .541, yf - .35, 2.7475))
        a, b = HOOP
        half = [(XR, a, ZR), (.585, a + .255, ZR), (.768, a + .410, ZR), (.906, a + .452, ZR), (1.023, a + .405, ZR), (1.090, a + .27, ZR), (1.106, a + .08, ZR)]
        hoop = half + [(x, a + b - y, z) for x, y, z in half[::-1]]
        q.tube(spline(np.array(hoop) * [s, 1, 1]), .0155, STEEL, 8, up=(0, 0, 1), maxlen=9)
        for y in (a, b):
            q.tube([(s * XR, y - .030, ZR), (s * XR, y + .030, ZR)], .0205, STEEL, 9)
        for i, y in enumerate(plan["straps"]):
            drop(T, (s * XR, y, ZR), (.35, -.5, .15, .8, -.2, .5, -.75)[i % 7])
        for x, y, z, r in plan["buttons"]:
            drop(B, (s * x, y, z), r)
        # modesty panels: yellow frame, lugs, dark panel
        for spec in plan["panels"]:
            modesty(p, s, **spec)
        # red notice bands on the two step posts
        y = STEP_Y
        for z0, z1 in ((1.655, 2.005),):
            line = post_path("floor", 0, ZF)          # the post's own middle line: the band follows it, clear of the later cut
            c = lambda z: float(np.interp(z, line[:, 2], line[:, 0]))
            rows = [[(s * c(z) + math.cos(t) * (POST + .0019), y + math.sin(t) * (POST + .0019), z) for t in np.radians([-155, -122, -90, -58, -25])] for z in (z0, *[q for q in line[:, 2] if z0 + .01 < q < z1 - .01], z1)]
            p.grid(rows, RED, want=(0, -1, 0))
            for i, ch in enumerate("WATCH YOUR STEP"):
                z = z1 - .024 - i * .0216
                if ch != " ":
                    p.text(ch, .0225, FR((s * c(z), y - POST - .0022, z), (1, 0, 0), (0, 0, 1), (0, -1, 0)), WHITE, .0012, res=1)
        # yellow guard at the end of the front wheel box, rail along the box
        path = fillet([(s * .775, Y_BOX - .05, 1.052), (s * .775, Y_BOX - .05, 1.66), (s * 1.165, Y_BOX - .05, 1.66), (s * 1.165, Y_BOX - .05, 1.052)], .10, 4, closed=False)
        p.tube(path, .0145, YRAIL, 8, up=(0, 1, 0))
        for x in (.775, 1.165):
            p.disc((s * x, Y_BOX - .05, 1.0505), (0, 0, 1), .030, .008, YRAIL, 10, .003)
        path = fillet([(s * .765, Y_BOX - .05, 1.30), (s * .765, -4.42, 1.30), (s * .765, -4.42, 1.052)], .06, 3, closed=False)
        p.tube(path, .0125, YRAIL, 7, up=(1, 0, .01))
        p.disc((s * .765, -4.42, 1.0505), (0, 0, 1), .028, .008, YRAIL, 10, .003)
        keep(p)
        keep(q)


def modesty(p, s, y, x0, x1, bar, top, foot, glass=False, wall=True):
    """Panel across the bus between a post at x0 and the wall side at x1, hung from a yellow bar."""
    path = fillet([(s * x0, y, bar), (s * x1, y, bar), (s * x1, y, foot)], .11, 5, closed=False) if wall else [(s * x0, y, bar), (s * (x1 - .003), y, bar)]
    p.tube(path, .0140, YRAIL, 8, up=(0, 1, 0))
    if not wall:
        p.disc((s * (W - .0065), y, bar), (-s, 0, 0), .030, .012, YRAIL, 10, .003)
    else:
        p.disc((s * x1, y, foot - .001), (0, 0, 1), .028, .008, YRAIL, 10, .003)
    a, b = x0 + .030, x1 - (.028 if wall else .006)
    out = fillet([(a, foot + .035), (b, foot + .035), (b, top), (a, top)], [0, 0, .10 if wall else 0, 0], 4)
    p.slab(out, ((0, y + .006, 0), (s, 0, 0), (0, 0, 1), (0, -1, 0)), .010, GUARD if glass else MOULD, .003, back_bevel=.003)
    for x in (a + .10, b - (.20 if wall else .09)):
        for d in (-.0105, .0045):
            p.box((s * (x - .013), y + d, top - .038), (s * (x + .013), y + d + .008, bar - .004), YRAIL, 0)
        p.disc((s * x, y - .0104, top - .020), (0, -1, 0), .0075, .003, SCREW, 6)
        p.disc((s * x, y + .0124, top - .020), (0, 1, 0), .0075, .003, SCREW, 6)
    # side lugs on the post
    for z in (top - .12, foot + .16):
        p.box((s * (x0 + .008), y - .0085, z - .02), (s * (a + .020), y - .0025, z + .02), YRAIL, 0)


# ---------------------------------------------------------------- cords, cameras, sign, small parts
def build_cords():
    p = Part("cabin_pull_cords")
    zc = 1.992
    for s, side in ((1, "street"), (-1, "curb")):
        xw = W - .021
        wins = [w["y"] for w in L["windows"][side] if not w.get("driver")]
        pil = [wins[0][0] - .055] + [(a[1] + b[0]) / 2 for a, b in zip(wins, wins[1:])] + [wins[-1][1] + .055]
        if s < 0:  # the rear door breaks the line
            i = [k for k, (a, b) in enumerate(zip(wins, wins[1:])) if b[0] - a[1] > .5][0]
            runs = [pil[:i + 1] + [wins[i][1] + .060], [wins[i + 1][0] - .055] + pil[i + 2:]]
        else:
            runs = [pil]
        for r in runs:
            for a, b in zip(r, r[1:]):
                pts = [(s * (xw - .004 * math.sin(math.pi * t)), a + (b - a) * t, zc - .034 * math.sin(math.pi * t) ** .9) for t in (0, .14, .32, .5, .68, .86, 1)]
                p.tube(pts, .0029, YCORD, 4, up=(0, 0, 1), maxlen=2.4, caps=False)
            for k, y in enumerate(r):
                # ring guide on a small bracket
                p.box((s * (W - .001), y - .011, zc - .016), (s * (W - .012), y + .011, zc + .016), ALU, 0)
                p.box((s * (W - .010), y - .004, zc - .008), (s * (xw - .006), y + .004, zc + .006), ALU, 0)
                if 0 < k < len(r) - 1:
                    # slack loop with a crimp, and the drop cord to the lower grip
                    q = [(s * xw, y - .010, zc - .002), (s * xw, y - .019, zc - .04), (s * xw, y - .012, zc - .080), (s * xw, y, zc - .108), (s * xw, y + .012, zc - .080), (s * xw, y + .019, zc - .04), (s * xw, y + .010, zc - .002)]
                    p.tube(q, .0027, YCORD, 4, caps=False)
                    p.box((s * (xw - .005), y - .006, zc - .130), (s * (xw + .005), y + .006, zc - .098), ALU, 0)
                    zl = 1.25 if y < 1.6 else 1.44
                    p.tube([(s * xw, y, zc - .128), (s * (xw + .004), y + .001, zl + .06)], .0027, YCORD, 4, caps=False)
                    p.box((s * (W - .001), y - .008, zl + .035), (s * (xw - .004), y + .008, zl + .065), ALU, 0)
    keep(p)


def build_small():
    p = Part("cabin_fittings")
    sl = (SOFP[1][1] - SOFP[0][1]) / (SOFP[1][0] - SOFP[0][0])
    zs = lambda x: SOFP[0][1] + (x - SOFP[0][0]) * sl
    # dome cameras under the soffit: white base, smoked dome
    for x, y in ((1.07, 1.52), (1.07, 1.84), (-1.07, -3.95), (-1.07, 1.88)):
        z = zs(abs(x)) - .001
        p.disc((x, y, z), (0, 0, -1), .052, .030, WHITE, 14, .008)
        rows = [[(x + math.cos(t) * r, y + math.sin(t) * r, z - .030 - h) for t in np.arange(12) / 12 * 2 * math.pi] for r, h in ((.039, 0), (.037, .012), (.028, .026), (.012, .035))]
        p.grid(np.array(rows), g("VehicleTrimGloss"), cu=True, want=(0, 0, -1), maxlen=9)
        p.poly(rows[-1], g("VehicleTrimGloss"), (0, 0, -1))
    # next-stop sign: blank dark board in a hood on the front drop of the ceiling, facing aft
    z = 2.606
    p.box((-.36, -4.523, z - .075), (.36, -4.430, z + .075), BLACK, .008)
    p.box((-.335, -4.4305, z - .052), (.335, -4.4275, z + .052), SCREEN, .001, skip=("-y",))
    # convex mirror over the rear door
    c, n = np.array([-.735, 1.735, 2.33]), unit((.45, -.75, -.30))
    u = unit(np.cross(n, (0, 0, 1)))
    v = np.cross(u, n)
    R = .125
    ring = lambda r, h: [c + n * h + (u * math.cos(t) + v * math.sin(t)) * r for t in np.arange(20) / 20 * 2 * math.pi]
    rows = [ring(r, h) for r, h in ((R, 0), (R * .85, .018), (R * .60, .034), (R * .28, .045))]
    p.grid(np.array(rows), MIRROR, cu=True, want=n, maxlen=9)
    p.poly(rows[-1], MIRROR, n)
    rows = [ring(r, h) for r, h in ((R - .001, .0012), (R + .001, .003), (R + .007, .002), (R + .008, -.006), (R * .9, -.018), (R * .3, -.030))]
    p.grid(np.array(rows), BLACK, cu=True, want=-n, maxlen=9)
    p.poly(rows[-1], BLACK, -n)
    p.tube(spline([c - n * .028, c - n * .07 + np.array([-.02, 0, .03]), np.array([-.835, 1.835, 2.427])]), .009, BLACK, 7)
    keep(p)


def build_cabinet():
    """Equipment case on the street-side front wheel box, up to the window sill."""
    p = Part("cabin_equipment_case")
    y0, y1 = -4.535, -3.52
    p.box((.80, y0, 1.052), (1.226, y1, 1.215), MOULD, .008)
    for a, b in ((y0 + .03, (y0 + y1) / 2 - .006), ((y0 + y1) / 2 + .006, y1 - .03)):
        p.box((.7965, a, 1.070), (.803, b, 1.198), LINING, .003)
        p.box((.790, (a + b) / 2 - .022, 1.165), (.798, (a + b) / 2 + .022, 1.185), BLACK, .003)
        for y in (a + .02, b - .02):
            screw(p, (.7965, y, 1.085), (-1, 0, 0), .006)
    keep(p)


RAIL = (-3.30, 1.682)  # front bend and rear end of the overhead rails
HOOP = (-2.33, -3.20)  # where the hoop over the side seats leaves the rail
STEP_Y = 1.682
PLAN = {
    "street": {
        "row": (-1.500, 4), "barrier": -1.40, "pairs": [-.73, -.01, .71], "rear": [2.39, 3.15, 3.91],
        "posts": [("hang", -3.08, 0), ("hang", -2.45, 0), ("bay", -1.401, 1.372), ("seat", .127, 1.497), ("floor", STEP_Y, ZF), ("rear", 2.527, 1.957), ("rear", 4.047, 1.957)],
        "straps": [-1.98, -1.10, -.72, -.36, .42, .80, 1.22],
        "buttons": [(.4035, .127, 1.70, 0), (.4085, STEP_Y, 1.44, 0)],
        "panels": [dict(y=STEP_Y, x0=.4105, x1=1.185, bar=1.645, top=1.592, foot=ZF + .002), dict(y=4.50, x0=.74, x1=1.185, bar=1.72, top=1.668, foot=ZP + .002)],
    },
    "curb": {
        "row": (-1.850, 3), "barrier": -1.75, "pairs": [-.98, -.26], "rear": [2.39, 3.15, 3.91],
        "posts": [("floor", -4.648, ZF), ("hang", -3.08, 0), ("hang", -2.45, 0), ("bay", -1.751, 1.372), ("seat", -.843, 1.497), ("floor", .232, ZF), ("floor", STEP_Y, ZF), ("rear", 3.287, 1.957), ("rear", 4.047, 1.957)],
        "straps": [-2.08, -1.42, -.98, -.55, .62, 1.10],
        "buttons": [(.4085, .232, 1.44, 0), (.4085, STEP_Y, 1.44, 0)],
        "panels": [dict(y=-4.648, x0=.735, x1=1.20, bar=1.41, top=1.357, foot=ZF + .002), dict(y=.232, x0=.4105, x1=W, bar=1.872, top=1.82, foot=ZF + .10, glass=True, wall=False), dict(y=STEP_Y, x0=.4105, x1=1.185, bar=1.645, top=1.592, foot=ZF + .002)],
    },
}


def build_seats():
    for s, side in ((1, "street"), (-1, "curb")):
        me = build_pair(s)
        m = me.mesh(65)
        total[me.name] = [me.tris, 0]
        for i, y in enumerate(PLAN[side]["pairs"]):
            again(m, f"cabin_seat_{side}_low_{i + 1}", (0, y, ZF))
        for i, y in enumerate(PLAN[side]["rear"]):
            again(m, f"cabin_seat_{side}_rear_{i + 1}", (0, y, ZP))
        build_side_row(s, *PLAN[side]["row"])
        keep(build_barrier(s), (0, PLAN[side]["barrier"], 0))
    one = Part("cabin_seat_single")
    one_seat(one, 0)
    m = one.mesh(65)
    total[one.name] = [one.tris, 0]
    for i in range(5):
        again(m, f"cabin_bench_{i + 1}", ((i - 2) * BENCH[0], BENCH[1], BENCH[2]))


build_floor()
build_step()
build_walls()
build_ceiling()
build_front_end()
build_hatch()
build_rear()
build_cabinet()
build_seats()
build_rails()
build_cords()
build_small()
for k, (t, n) in sorted(total.items(), key=lambda q: -q[1][0] * q[1][1]):
    print(f"  {k:28s} {t:6d} x {n:2d} = {t * n}")
print("  sum", sum(t * n for t, n in total.values()))
stage.save_part("cabin")
