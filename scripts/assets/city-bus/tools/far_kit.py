"""Plain stand-ins for the farthest level: a cut-down seat or window frame of a thousand triangles falls apart into slivers,
a few flat faces in the right places do not. Everything is read off the full model or layout.json, in the game's axes
(+X the bus's left, Y up, +Z forward)."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
L = json.loads((ROOT / "layout.json").read_text())


class Kit:
    """Flat faces with a normal each. It looks like a cut piece to the file writer."""

    def __init__(self, name, part, mats):
        self.name, self.part, self.node, self.lit, self.mats = name, part, None, None, mats
        self.P, self.N, self.M, self.I = [], [], [], []

    def face(self, pts, mat, want=None):
        """A flat convex polygon; `want` is a direction on its bright side."""
        q = np.array(pts, float)
        n = np.zeros(3)
        for j in range(1, len(q) - 1):
            n += np.cross(q[j] - q[0], q[j + 1] - q[0])
        n /= np.linalg.norm(n)
        if want is not None and n @ np.array(want, float) < 0:
            q, n = q[::-1], -n
        at = len(self.P)
        self.P += list(q)
        self.N += [n] * len(q)
        self.M += [self.mats.index(mat)] * len(q)
        self.I += [i for j in range(1, len(q) - 1) for i in (at, at + j, at + j + 1)]

    def box(self, lo, hi, mat, skip="", lean=0.0):
        """Box from lo to hi; `lean` moves its top along z. skip: any of x X y Y z Z for the face at the low or high end."""
        (a, b, c), (d, e, f) = lo, hi
        v = {(i, j, k): (a if i == 0 else d, b if j == 0 else e, (c if k == 0 else f) + (lean if j else 0)) for i in (0, 1) for j in (0, 1) for k in (0, 1)}
        for key, pts, w in (("x", ((0, 0, 0), (0, 1, 0), (0, 1, 1), (0, 0, 1)), (-1, 0, 0)), ("X", ((1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)), (1, 0, 0)),
                            ("y", ((0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)), (0, -1, 0)), ("Y", ((0, 1, 0), (1, 1, 0), (1, 1, 1), (0, 1, 1)), (0, 1, 0)),
                            ("z", ((0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)), (0, 0, -1)), ("Z", ((0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)), (0, 0, 1))):
            if key not in skip:
                self.face([v[q] for q in pts], mat, w)

    def post(self, x, y0, y1, z, r, mat):
        a = [(x + r * np.cos(t), z + r * np.sin(t)) for t in np.radians((90, 210, 330))]
        for j in range(3):
            (x0, z0), (x1, z1) = a[j], a[(j + 1) % 3]
            self.face([(x0, y0, z0), (x1, y0, z1), (x1, y1, z1), (x0, y1, z0)], mat, ((x0 + x1) / 2 - x, 0, (z0 + z1) / 2 - z))

    def done(self):
        self.p, self.n = np.array(self.P, np.float32), np.array(self.N, np.float32)
        self.m = np.array(self.M)
        k = np.abs(self.n).argmax(1)             # one unit of UV to the metre, seen square on
        self.u = np.where((k == 0)[:, None], self.p[:, [2, 1]], np.where((k == 1)[:, None], self.p[:, [0, 2]], self.p[:, [0, 1]])).astype(np.float32)
        return self, np.array(self.I, np.uint32)


def bounds(J, Z, start):
    for k, p in enumerate(J["pieces"]):
        if p["name"].startswith(start):
            q = Z[f"p{k}"].reshape(-1, 3)
            yield p["name"], q.min(0), q.max(0)


def interior(J, Z):
    """Floor, walls, ceiling, seats, posts and the driver's booth, and the belly of the bus."""
    c = Kit("cabin_far", "cabin", J["materials"])
    FLOOR, WALL, SHELL, SEAT, RAIL, HEAD = "VehicleFloor", "VehicleInterior | lining", "VehicleInteriorTrim | seat shell", "VehicleSeatInsert | vinyl", "VehicleLiveryYellow | rail", "VehicleHeadliner"
    lo, hi, step, back, nose, w = .405, .865, -1.67, -5.53, 5.70, 1.205
    up = (0, 1, 0)
    c.face([(-w, lo, step), (w, lo, step), (w, lo, nose), (-w, lo, nose)], FLOOR, up)
    c.face([(-w, hi, back), (w, hi, back), (w, hi, step), (-w, hi, step)], FLOOR, up)
    c.face([(-w, lo, step), (w, lo, step), (w, hi, step), (-w, hi, step)], WALL, (0, 0, 1))
    c.face([(-w, hi, back), (w, hi, back), (w, 2.74, back), (-w, 2.74, back)], WALL, (0, 0, 1))
    c.face([(-1.15, .32, back - .4), (1.15, .32, back - .4), (1.15, .32, nose + .2), (-1.15, .32, nose + .2)], "VehicleUnderbody", (0, -1, 0))
    for s in (1, -1):
        doors = [(-L["doors"]["rear"]["opening_y"][1], -L["doors"]["rear"]["opening_y"][0]), (-L["doors"]["front"]["opening_y"][1], nose)] if s < 0 else []
        runs, at = [], step
        for a, b in doors:
            runs.append((at, a))
            at = b
        runs.append((at, nose))
        for a, b in runs:
            if b > a + .05:
                c.face([(s * w, lo, a), (s * w, lo, b), (s * w, 1.255, b), (s * w, 1.255, a)], WALL, (-s, 0, 0))
        c.face([(s * w, hi, back), (s * w, hi, step), (s * w, 1.44, step), (s * w, 1.44, back)], WALL, (-s, 0, 0))
        c.face([(s * w, 2.39, back), (s * w, 2.39, nose - .15), (s * .47, 2.745, nose - .15), (s * .47, 2.745, back)], "VehicleHeadliner | cove", (-s, -1, 0))
    c.face([(-.47, 2.745, back), (.47, 2.745, back), (.47, 2.745, nose - .15), (-.47, 2.745, nose - .15)], HEAD, (0, -1, 0))
    for _, a, b in bounds(J, Z, "cabin_seat_"):
        i, wall = ("x", "X") if a[0] > 0 else ("X", "x")         # the aisle end shows, the wall end does not
        c.box((a[0] + .01, a[1] + .20, a[2] + .10), (b[0] - .01, b[1] - .075, a[2] + .16), SHELL, "y" + wall, -.085)
        c.box((a[0] + .01, a[1] + .16, a[2] + .16), (b[0] - .01, a[1] + .24, b[2]), SEAT, "yz" + wall)
    q = [(a, b) for _, a, b in bounds(J, Z, "cabin_bench_")]
    a, b = np.min([x[0] for x in q], 0), np.max([x[1] for x in q], 0)
    c.box((a[0], a[1], a[2] + .10), (b[0], b[1], a[2] + .16), SHELL, "yzxX", -.085)
    c.box((a[0], hi, a[2] + .16), (b[0], a[1] + .09, b[2]), SEAT, "yzxX")
    for _, a, b in bounds(J, Z, "cabin_side_row_"):
        c.box((a[0], a[1] + .1, a[2]), (b[0], b[1], b[2]), SHELL, "yX" if a[0] > 0 else "yx")
    for _, a, b in bounds(J, Z, "cabin_barrier_"):
        z = (a[2] + b[2]) / 2
        c.face([(a[0], lo + .05, z), (b[0], lo + .05, z), (b[0], 1.36, z), (a[0], 1.36, z)], "VehicleInterior | moulding", (0, 0, 1))
    for s in (1, -1):
        c.face([(s * .41, lo, step), (s * 1.185, lo, step), (s * 1.185, 1.592, step), (s * .41, 1.592, step)], "VehicleInterior | moulding", (0, 0, 1))
    for s, z, y0 in ((1, 1.401, 1.372), (1, -.127, 1.497), (1, step, lo), (1, -2.527, 1.957), (1, -4.047, 1.957),
                     (-1, 4.648, lo), (-1, 1.751, 1.372), (-1, .843, 1.497), (-1, -.232, lo), (-1, step, lo), (-1, -3.287, 1.957)):
        c.post(s * .392, y0, 2.70, z, .019, RAIL)
    d = Kit("cockpit_far", "cockpit", J["materials"])
    TRIM = "VehicleInteriorTrim | driver wall"
    d.face([(.20, .62, 4.56), (w, .62, 4.56), (w, .62, nose), (.20, .62, nose)], "VehicleFloor | platform", up)
    d.face([(.20, lo, 4.56), (.20, .62, 4.56), (.20, .62, nose), (.20, lo, nose)], WALL, (-1, 0, 0))
    d.face([(.20, .62, 4.568), (w, .62, 4.568), (w, 1.42, 4.568), (.20, 1.42, 4.568)], TRIM, (0, 0, 1))
    d.face([(.18, .665, 4.60), (.18, .665, 5.20), (.18, 1.12, 5.20), (.18, 1.12, 4.60)], TRIM, (-1, 0, 0))
    SIGN = "VehicleInterior | sign housing"
    d.face([(-1.22, 2.27, 5.54), (1.22, 2.27, 5.54), (1.22, 2.27, 5.76), (-1.22, 2.27, 5.76)], SIGN, (0, -1, 0))
    d.face([(-1.22, 2.27, 5.54), (1.22, 2.27, 5.54), (1.22, 2.62, 5.51), (-1.22, 2.62, 5.51)], SIGN, (0, 0, -1))
    k = next(k for k, x in enumerate(J["pieces"]) if x["name"] == "Cockpit cabin mirror")
    for m in np.unique(Z[f"m{k}"]):
        if J["materials"][m].split(" | ")[0] == "VehicleMirror":           # the glass of the inside mirror, and its back
            q = Z[f"p{k}"][Z[f"m{k}"] == m].reshape(-1, 3)
            a, b = q.min(0), q.max(0)
            for z, name, way in ((a[2], J["materials"][m], -1), (a[2] + .02, "VehicleTrimBlack", 1)):
                c0 = a[0] + .75 * (b[0] - a[0])       # split nearer the middle of the bus, where the vehicle check looks for this mirror
                for x in (a[0], b[0]):
                    d.face([(c0, a[1], z), (c0, b[1], z), (x, b[1], z), (x, a[1], z)], name, (0, 0, way))
    _, a, b = next(bounds(J, Z, "Cockpit driver seat"))
    FAB = "VehicleSeatFabric | driver seat"
    x0, x1 = .39, .85
    d.box((x0, a[1] + .38, 4.72), (x1, b[1] - .02, 4.82), FAB, "y", -.10)
    d.box((x0, a[1] + .26, 4.80), (x1, a[1] + .40, b[2] - .02), FAB, "yz")
    d.box((x0 + .1, .62, 4.82), (x1 - .1, a[1] + .26, 5.06), "VehicleMetalDark", "yY")
    e = Kit("body_far", "roof", J["materials"])
    for s in (1, -1):                # behind the joint of roof and side, which opens a little when both are cut
        e.face([(s * 1.235, 2.68, -5.15), (s * 1.235, 2.68, 3.9), (s * 1.235, 2.92, 3.9), (s * 1.235, 2.92, -5.15)], "VehicleTrimBlack", (s, 0, 0))
    r = Kit("rack_far", "outfit", J["materials"])
    COAT = "VehicleTrimSatin | rack powder coat"
    for tray in ("BikeRack_TrayLower", "BikeRack_TrayUpper"):
        _, a, b = next(bounds(J, Z, tray))
        r.box((a[0], b[1] - .035, b[2] - .02), (b[0], b[1], b[2]), COAT, "zxX")
        r.face([(a[0], a[1], a[2]), (b[0], a[1], a[2]), (b[0], a[1] + .035, a[2]), (a[0], a[1] + .035, a[2])], COAT, (0, 0, 1))
    _, a, b = next(bounds(J, Z, "BikeRack_Frame"))
    for x in (a[0] + .02, b[0] - .02):
        r.face([(x - .02, a[1] + .1, b[2] - .14), (x + .02, a[1] + .1, b[2] - .14), (x + .02, b[1], b[2] - .14), (x - .02, b[1], b[2] - .14)], COAT, (0, 0, 1))
    r.box((a[0], a[1], b[2] - .22), (b[0], a[1] + .13, b[2] - .06), COAT, "zyxX")
    return [c.done(), d.done(), e.done(), r.done()]


def close(p, u, m, i, mats):
    """The holes of a skin filled in its own colour, with flat dark strips where the air slots are; the sign window and the outline stay open."""
    t = i.reshape(-1, 3)
    edge = {}
    for a, b, c in t:
        for x, y in ((a, b), (b, c), (c, a)):
            edge[(int(x), int(y))] = 1
    nxt = {}
    for x, y in edge:
        if (y, x) not in edge:
            nxt.setdefault(y, []).append(x)          # against the faces' sense, so that the filling turns the same way
    loops = []
    while nxt:
        first = next(iter(nxt))
        run, at = [first], first
        while at in nxt:
            to = nxt[at].pop()
            if not nxt[at]:
                del nxt[at]
            at = to
            if at == first:
                loops.append(run)
                break
            run.append(at)
    P, U, M, I = [p], [u], [m], [i]
    n = len(p)
    size = [np.linalg.norm(np.ptp(p[q], 0)) for q in loops]
    for q, s in zip(loops, size):
        if s == max(size) or len(q) < 3:
            continue
        c, w = p[q].mean(0), np.ptp(p[q], 0)
        if w[1] > .2 and w[0] > .4:              # the sign window
            continue
        P += [p[q], c[None]]
        U += [u[q], u[q].mean(0)[None]]
        M.append(np.full(len(q) + 1, m[q[0]]))
        fan = np.array([v for j in range(len(q)) for v in (j, (j + 1) % len(q), len(q))], np.uint32)
        I.append(fan + n)
        n += len(q) + 1
        if s < .30 or len(q) < 8 or min(w[1], np.hypot(w[0], w[2])) < .04:
            continue
        r = np.concatenate([p[q], c[None]])[fan.reshape(-1, 3)]
        out = np.cross(r[:, 1] - r[:, 0], r[:, 2] - r[:, 0]).sum(0)
        out /= np.linalg.norm(out)
        a = np.cross([0, 1, 0], out)             # along the slot field, and up
        a /= np.linalg.norm(a)
        e = (p[q] - c) @ a
        y = p[q][:, 1] - c[1]
        four = [p[q][np.argmax(i * e / np.ptp(e) + j * y / np.ptp(y))] for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        at = lambda i, j: (four[0] * (1 - i) + four[1] * i) * (1 - j) + (four[3] * (1 - i) + four[2] * i) * j + out * .006  # noqa: E731
        for i0, i1, j0, j1 in (((.02, .98, .06, .40),) if w[1] < .15 else ((.12, .25, .02, .98), (.62, .75, .02, .98))):
            P.append(np.array([at(i0, j0), at(i1, j0), at(i1, j1), at(i0, j1)], np.float32))
            U.append(np.zeros((4, 2), np.float32))
            M.append(np.full(4, mats.index("VehicleTrimBlack")))
            I.append(np.array([n, n + 1, n + 2, n, n + 2, n + 3], np.uint32))
            n += 4
    return np.concatenate(P).astype(np.float32), np.concatenate(U).astype(np.float32), np.concatenate(M), np.concatenate(I).astype(np.uint32), len(loops)


def behind(piece, i, name, wide, back, mat=None):
    """The same skin a little larger and further in: it shows through the joint round the piece in the piece's own colour, or in `mat`."""
    q = Kit(name, piece.part, None)
    v, inv = np.unique(i, return_inverse=True)
    p = piece.p[v].copy()
    c = (p.max(0) + p.min(0)) / 2
    p[:, :2] = c[:2] + (p[:, :2] - c[:2]) * (1 + 2 * wide / np.ptp(p, 0)[:2])
    p[:, 2] -= back
    q.p, q.n, q.u, q.m = p.astype(np.float32), piece.n[v], piece.u[v], piece.m[v] if mat is None else np.full(len(v), mat)
    return q, inv.astype(np.uint32)


def hull(q):
    q = np.unique(np.round(q, 4), axis=0)
    turn = lambda a, b, p: (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])  # noqa: E731
    out = []
    for run in (q, q[::-1]):
        part = []
        for p in run:
            while len(part) > 1 and turn(part[-2], part[-1], p) <= 0:
                part.pop()
            part.append(p)
        out += part[:-1]
    return np.array(out)


def fewer(q, n):
    """Leave out the corner that matters least until n are left."""
    q = list(q)
    while len(q) > n:
        a = [abs((q[j - 1][0] - q[j][0]) * (q[(j + 1) % len(q)][1] - q[j][1]) - (q[j - 1][1] - q[j][1]) * (q[(j + 1) % len(q)][0] - q[j][0])) for j in range(len(q))]
        q.pop(int(np.argmin(a)))
    return np.array(q)


def inward(q, d):
    """The convex outline moved in by d."""
    out = []
    for j in range(len(q)):
        a, b = q[j] - q[j - 1], q[(j + 1) % len(q)] - q[j]
        na, nb = np.array([-a[1], a[0]]) / np.linalg.norm(a), np.array([-b[1], b[0]]) / np.linalg.norm(b)
        out.append(q[j] + (na + nb) * d / (1 + na @ nb))
    return np.array(out)


def frames(J, Z):
    """Window frames: a flat ring, the bar across at 1.99 m and the stile between two sliding panes."""
    W = {w["id"]: w for s in ("curb", "street") for w in L["windows"][s]}
    ALU = "VehicleBrushed | window frame"
    out = []
    for k, p in enumerate(J["pieces"]):
        if not (p["name"].startswith("Window_") and p["name"].endswith("_Frame")):
            continue
        w = W[p["name"].split("_")[1]]
        q = Z[f"p{k}"].reshape(-1, 3)
        s = 1 if q[:, 0].mean() > 0 else -1
        c = Kit(p["name"], p["part"], J["materials"])
        a = fewer(hull(q[:, [2, 1]]), 12)
        b = inward(a, .054)
        ys = np.linspace(q[:, 1].min(), q[:, 1].max(), 9)        # the wall leans in: how far out the frame stands at each height
        ys = np.array([y for y in ys if (np.abs(q[:, 1] - y) < .06).any()])
        face = [np.abs(q[np.abs(q[:, 1] - y) < .06, 0]).max() for y in ys]
        X = lambda y, d=0.0: s * (np.interp(y, ys, face) - d)  # noqa: E731
        V = lambda r, d: [(X(y, d), y, z) for z, y in r]  # noqa: E731
        A, B = V(a, .008), V(b, .004)
        for j in range(len(A)):
            i = (j + 1) % len(A)
            c.face([A[j], A[i], B[i], B[j]], ALU, (s, 0, 0))
        y0, y1 = b[:, 1].min(), b[:, 1].max()

        def across(y):
            z = [b[j][0] + (b[(j + 1) % len(b)][0] - b[j][0]) * (y - b[j][1]) / (b[(j + 1) % len(b)][1] - b[j][1])
                 for j in range(len(b)) if (b[j][1] - y) * (b[(j + 1) % len(b)][1] - y) < 0]
            return min(z), max(z)
        if not w.get("driver"):
            (z0, z1), (z2, z3) = across(1.966), across(2.014)
            c.face([(X(1.966, .006), 1.966, z0), (X(1.966, .006), 1.966, z1), (X(2.014, .006), 2.014, z3), (X(2.014, .006), 2.014, z2)], ALU, (s, 0, 0))
        if w.get("driver") or w["slider"]:
            low = y0 if w.get("driver") else 2.014
            z0, z1 = across((low + y1) / 2)
            m = z1 - .575 * (z1 - z0) if w.get("driver") else (z0 + z1) / 2
            c.face([(X(low, .010), low, m - .017), (X(low, .010), low, m + .017), (X(y1, .010), y1, m + .017), (X(y1, .010), y1, m - .017)], ALU, (s, 0, 0))
        out.append(c.done())
    return out
