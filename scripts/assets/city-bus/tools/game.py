"""Three levels of detail for the game, from the arrays of tools/dump.py.

.venv/bin/python tools/game.py [0 1 2]        -> game/cityBus-lod0.glb, -lod1.glb, -lod2.glb and game/report.json

All pieces of a level share one error limit in metres, times how closely a player can look at that piece, so triangles stay
where they show. The limit is found by halving until the level fits its budget. Materials, seams between them and the
corners' own normals are kept. Paint carries no colour of its own beyond the plain base: the game's schemes colour it by place.
"""
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import meshoptimizer as mo
import numpy as np

# the package forgets to declare this call's argument types
from ctypes import POINTER, c_float, c_size_t, c_ubyte, c_uint
from meshoptimizer import simplifier as _s
_s.lib.meshopt_simplifyWithAttributes.argtypes = [POINTER(c_uint), POINTER(c_uint), c_size_t, POINTER(c_float), c_size_t, c_size_t, POINTER(c_float), c_size_t,
                                                  POINTER(c_float), c_size_t, POINTER(c_ubyte), c_size_t, c_float, c_uint, POINTER(c_float)]
_s.lib.meshopt_simplifyWithAttributes.restype = c_size_t
_s.lib.meshopt_simplify.argtypes = [POINTER(c_uint), POINTER(c_uint), c_size_t, POINTER(c_float), c_size_t, c_size_t, c_size_t, c_float, c_uint, POINTER(c_float)]
_s.lib.meshopt_simplify.restype = c_size_t

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import far_kit  # noqa: E402
import shade  # noqa: E402

J = json.loads((ROOT / "game/bus.json").read_text())
with np.load(ROOT / "game/bus.npz") as _z:
    Z = {k: _z[k] for k in _z.files}
BUDGET = (160_000, 21_800, 5_950)
NORMAL = (.010, .020, .035)        # metres of error that a normal turned by one unit counts for
SHEEN = float(os.environ.get("SHEEN", .5))       # the same for paint and glass, which show a turn of two degrees as a dent
FARSHEEN = [0, *map(float, os.environ.get("FARSHEEN", ".1,.05").split(","))]       # and in the two farther levels
REFIT = os.environ.get("REFIT", "1") == "1"
SHINY = {"VehiclePaint", "VehicleGlass", "VehicleGlassTint", "VehicleWindshield"}
INSIDE = ("cabin", "cockpit")
SKIN = ("Nose_Hood", "Nose_Skin", "Nose_Mask", "Nose_Panel", "Side_Skin", "Roof_Skin", "Roof_Fairing", "Roof_Rear", "tail_corner", "tail_door", "tail_header", "tail_bumper", "Bumper", "Window_", "Door_", "Windshield_L", "Windshield_R")
HOLED = ("tail_corner_upper_L", "tail_corner_upper_R", "tail_header")
OPENNESS = 7                       # of 90 ways out; below this a surface does not count from far away
LAMP = {"VehicleHeadlamp", "VehicleTaillamp", "VehicleBrakeLamp", "VehicleIndicator", "VehicleReverse"}      # the game lights these, at every level
LENS = {"VehicleHeadlampLens", "VehicleTaillampLens", "VehicleIndicatorLens", "VehicleReverseLens"}


LAMPS = tuple({q["name"] for k, q in enumerate(J["pieces"]) if {J["materials"][x].split(" | ")[0] for x in np.unique(Z[f"m{k}"])} & LAMP and q["part"] in ("front", "tail", "outfit", "sides", "roof")})


GLASS = [i for i, x in enumerate(J["materials"]) if x.split(" | ")[0] in ("VehicleGlass", "VehicleGlassTint", "VehicleWindshield")]
EMIT = [i for i, x in enumerate(J["materials"]) if x.split(" | ")[0] in LAMP]
# In normal play a part takes the standard colour of its role. These keep the one it has here: solid parts whose colour says
# what they are (a white ceiling, a yellow brake knob) and lies more than 0.05 off the standard in Oklab. The game reads
# "role | words@own": the finish comes last.
OWN = {f"{r} | {w}" for r, words in {
    "VehicleInterior": "paper, needle, side sign board, next stop, front sign housing, rolled blind, rear sign housing, front sign board, lining, dash top",
    "VehicleInteriorTrim": "light strip, white, ceiling, pillar, equipment case, clamp, emergency red, seat divider, grab loop, driver wall, sign blue, seat shell",
    "VehicleTrimSatin": "park brake, nut link, red, green, rear bumper, rack powder coat, switchgear, mirror arm, joint",
    "VehicleTrimBlack": "walkway mat, strap, air spring", "VehicleBelt": "driver, wheelchair", "VehicleHeadliner": "cove, soffit",
    "VehicleSeatInsert": "vinyl, driver seat", "VehicleFloor": "ramp mat, platform", "VehicleMetalDark": "hub, seat frame, wheel nut",
    "VehicleVent": "slot", "VehicleLeather": "wheel rim", "VehicleRubberSeal": "grey door seal"}.items() for w in words.split(", ")}
OWN |= {"VehicleInterior | sign board, diodes off", "VehicleFloor", "VehicleHeadliner", "VehicleCaliper"}
assert OWN <= set(J["materials"]), OWN - set(J["materials"])


def role(name):
    return name.split(" | ")[0]


def pane(name):
    """Window glass: the full model has an outer and an inner sheet, and the game counts on both at every level."""
    return name.endswith("_Glass") and name.startswith(("Window_", "Door_", "DestSign")) or name in ("Windshield_L", "Windshield_R")


def loose(piece, level):
    """How much more error this piece may have than the body skin."""
    n, part = piece["name"], piece["part"]
    if level == 2 and ("_Glass" in n or "cabin mirror" in n) and "irror" in n:
        return .25
    if level and n.startswith(LAMPS):
        return (0, .5, .8 if level == 2 and n.startswith("Lamp_") else .35)[level]
    if part == "cabin":
        if level == 0 and n.startswith(("cabin_posts", "cabin_rails")):       # thin round bars at eye height: a coarse cut bends them
            return .35
        if level == 0 and n.startswith("cabin_seat"):      # their grab loops
            return .8
        return (1.7, 3.5, 9.0)[level]
    if part == "cockpit":
        return (1.6, 3.5, 1.2)[level]
    if n in ("Underbody", "Axle_Front", "Axle_Rear") or n.startswith(("Mudflap", "Nose_Liner", "Nose_GapBacking", "AirSpring", "Knuckle", "TieRod")):
        return (2.2, 2.5, 2.5)[level]
    if "_Inner_" in n and part == "wheels":       # the inner wheel of a rear pair shows only at a slant
        return (2.6, 1.5, 1.5)[level]
    if n.startswith(("Arch_", "Tyre", "Rim")):
        return (1.0, .6, .6)[level]
    if n.startswith("Side_Skin"):
        return (1.0, .3, .5)[level]
    if level == 2 and n in ("Nose_Hood", "tail_door_lower", "tail_door_upper"):
        return .5
    if n.startswith(("Wiper", "BikeRack")) or n.startswith("Window_") and n.endswith("_Frame"):       # arms and bars thinner than the limit
        return (.5 if n.startswith("Window_") else 1.0, .4, 1.0)[level]
    if n.startswith(("tail_corner", "Engine_Grille")):
        return (1.0, .5, .5)[level]
    if n.startswith(("Headlamp", "Windshield", "DestSign", "Nose_Mask", "Bumper_Front", "Mirror")):
        return (.8, .8, .8)[level]
    return 1.0


def weld(k):
    """Indexed vertices of a piece: equal place, normal, UV and material become one."""
    p, n, u, m = Z[f"p{k}"].reshape(-1, 3), Z[f"n{k}"].reshape(-1, 3), Z[f"u{k}"].reshape(-1, 2), np.repeat(Z[f"m{k}"], 3)
    key = np.column_stack([np.round(p * 2e5), np.round(n * 200), np.round(u * 2e4), m]).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    q = np.round(p[first] * 2e5) / 2e5      # the same place is the same number, so seams are found
    return q.astype(np.float32), n[first].astype(np.float32), u[first].astype(np.float32), m[first], inv.ravel().astype(np.uint32)


def skin_only(k):
    """The triangles of a panel that lie in its broad surface: not its hole walls, returns and rolled edges."""
    q = Z[f"p{k}"].astype(float)
    g = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    a = np.linalg.norm(g, axis=1)
    n = g / np.maximum(a, 1e-12)[:, None]
    thin = a / np.maximum(np.linalg.norm(q - np.roll(q, 1, 1), axis=2).max(1), 1e-9) < .009
    P, N, _ = shade.spread(q[Z[f"o{k}"] >= 38], np.repeat(n[Z[f"o{k}"] >= 38][:, None], 3, 1), .012, 120_000)
    c = q.mean(1)
    m = np.zeros_like(n)
    for j in range(0, len(c), 200):
        near = ((c[j:j + 200, None] - P[None]) ** 2).sum(2) < .07 ** 2
        m[j:j + 200] = near.astype(float) @ N
    m /= np.maximum(np.linalg.norm(m, axis=1, keepdims=True), 1e-9)
    turn = (m * n).sum(1)
    return turn > np.where(thin, math.cos(math.radians(7)), math.cos(math.radians(32)))


def shell(k, tol, level):
    """A far level's piece: only what shows from outside, one vertex per place (within tol) and material."""
    name = J["pieces"][k]["name"]
    s = Z[f"v{k}"].astype(bool)
    if name in LAMPS:                    # lit() draws the emitters
        s &= ~np.isin(Z[f"m{k}"], EMIT)
    if level == 2 and name in HOLED:      # only the skin itself, not the walls and rolled edges of its holes: close() fills them
        s &= skin_only(k)
    if not s.any():
        return None
    P = Z[f"p{k}"].reshape(-1, 3)
    if pane(name):
        q = Z[f"p{k}"]                   # only the outer sheet is cut, finish() adds the inner one: cut apart, the two would cross
        g = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
        s &= (g[:, 2] if name.startswith(("Windshield", "DestSign")) else g[:, 0] * (1 if "_L" in name else -1)) > .2 * np.linalg.norm(g, axis=1)
    _, at, place = np.unique(np.round(P / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    place = place.ravel()
    lit = np.zeros(len(at), bool)
    corners = place.reshape(-1, 3)
    if level == 2 and not name.startswith(SKIN):     # from far away: only what is well in the open, with the gaps between filled in
        far = (Z[f"o{k}"] >= OPENNESS) | np.isin(Z[f"m{k}"], [i for i, x in enumerate(J["materials"]) if role(x) == "VehicleMirror"])
        lit[corners[far].ravel()] = True
        s = far | (s & lit[corners].all(1))
    else:
        lit[corners[s].ravel()] = True
        if level == 1:
            s = lit[corners].any(1)
        if level == 2 and name.startswith("Window_") and "Frame" in name:        # a frame is its face, not its returns
            q = Z[f"p{k}"]
            g = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            s &= np.abs(g[:, 0]) > .6 * np.linalg.norm(g, axis=1)
    if not s.any():
        return None
    c = np.repeat(s, 3)
    p, u, m, place = P[at[place]][c], Z[f"u{k}"][s].reshape(-1, 2), np.repeat(Z[f"m{k}"][s], 3), place[c]
    _, first, inv = np.unique(np.column_stack([place, m]), axis=0, return_index=True, return_inverse=True)
    t = inv.reshape(-1, 3)
    t = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])]
    n = np.zeros((place.max() + 1, 3))        # one normal per place, only to tell the cut where the light turns
    np.add.at(n, place, Z[f"n{k}"].reshape(-1, 3)[c])
    n = n[place][first]
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    return p[first].astype(np.float32), u[first].astype(np.float32), m[first], t.astype(np.uint32).ravel(), n.astype(np.float32)


def lit(k, level):
    """The emitters of a lamp for a far level: one flat disc or bar for each cluster of light sources."""
    out = []
    for x in EMIT:
        s = (Z[f"m{k}"] == x) & Z[f"v{k}"].astype(bool)
        if not s.any():
            continue
        T, U = Z[f"p{k}"][s], Z[f"u{k}"][s]
        c, group = T.mean(1), np.full(len(T), -1)
        for j in range(len(T)):          # clusters: sources less than 45 mm apart
            if group[j] >= 0:
                continue
            group[j], todo = j, [j]
            while todo:
                near = (np.linalg.norm(c - c[todo.pop()], axis=1) < .045) & (group < 0)
                group[near] = j
                todo += list(np.nonzero(near)[0])
        for j in np.unique(group):
            q = T[group == j]
            g = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
            n = g.sum(0)
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            v = q.reshape(-1, 3)
            o = v.mean(0)
            flat = (v - o) - np.outer((v - o) @ n, n)
            a = np.linalg.svd(flat, full_matrices=False)[2][0]
            b = np.cross(n, a)
            ra, rb = flat @ a, flat @ b
            o = o + a * (ra.max() + ra.min()) / 2 + b * (rb.max() + rb.min()) / 2
            la, lb = (ra.max() - ra.min()) / 2, max((rb.max() - rb.min()) / 2, .004)
            if max(la, lb) < (0, .006, .012)[level]:
                continue
            o = o + n * (((v - o) @ n).max() + .0015 * len(out))        # two circuits in one lamp: the second lies on top, smaller
            shrink = .62 if out and any(np.linalg.norm(o - e[0]) < .03 for e in out) else 1
            if la > 2 * lb:
                ring = [a * i * la + b * w * lb for i, w in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
            else:
                N = (0, 12, 7)[level]
                ring = [a * la * math.cos(h) + b * lb * math.sin(h) for h in np.arange(N) * 2 * math.pi / N]
            out.append((o, n, np.array([o + r * shrink for r in ring], np.float32), U[group == j].reshape(-1, 2).mean(0), x))
    if not out:
        return None
    P = np.concatenate([e[2] for e in out])
    N = np.concatenate([np.repeat(e[1][None], len(e[2]), 0) for e in out]).astype(np.float32)
    V = np.concatenate([np.repeat(e[3][None], len(e[2]), 0) for e in out]).astype(np.float32)
    M = np.concatenate([np.full(len(e[2]), e[4]) for e in out])
    I, at = [], 0
    for e in out:
        I += [i for j in range(1, len(e[2]) - 1) for i in (at, at + j, at + j + 1)]
        at += len(e[2])
    return P, N, V, M, np.array(I, np.uint32)


def crease(p, u, m, i, angle):
    """New corner normals: area-weighted over the faces round a place that turn by less than `angle`."""
    t = i.reshape(-1, 3)
    n = np.cross(p[t[:, 1]] - p[t[:, 0]], p[t[:, 2]] - p[t[:, 0]]).astype(float)
    a = np.linalg.norm(n, axis=1)
    t, n, a = t[a > 1e-12], n[a > 1e-12], a[a > 1e-12]
    f = n / a[:, None]
    place = np.unique(np.round(p * 1e5).astype(np.int64), axis=0, return_inverse=True)[1].ravel()
    at = [[] for _ in range(place.max() + 1)]
    for j, q in enumerate(place[t]):
        for v in q:
            at[v].append(j)
    c = math.cos(math.radians(angle))
    N = np.zeros((len(t), 3, 3))
    for j, q in enumerate(place[t]):
        for h, v in enumerate(q):
            r = np.array(at[v])
            r = r[f[r] @ f[j] >= c]
            s = n[r].sum(0)
            N[j, h] = s / np.linalg.norm(s)
    v = t.ravel()
    N = N.reshape(-1, 3)
    key = np.column_stack([v, np.round(N * 400)]).astype(np.int64)
    _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
    return p[v[first]], N[first].astype(np.float32), u[v[first]], m[v[first]], inv.ravel().astype(np.uint32)


class Far:
    """The same piece for LOD1 and LOD2."""

    def __init__(self, k, level):
        self.__dict__.update(J["pieces"][k])
        self.k, self.memo = k, {}
        q = Z[f"p{k}"].reshape(-1, 3)
        self.size = float((q.max(0) - q.min(0)).max())
        self.roles = {role(J["materials"][x]) for x in np.unique(Z[f"m{k}"])}
        got = shell(k, (0, .0015, .006)[level], level)
        self.p, self.u, self.m, self.i, self.sn = got if got else (None, None, None, np.zeros(0, np.uint32), None)
        self.shiny = bool(self.roles & SHINY) and self.part not in INSIDE
        if level == 2 and self.name.startswith("Side_Hardware"):         # latches and hinges: only its lamps show
            self.p, self.u, self.m, self.i = None, None, None, np.zeros(0, np.uint32)
        if level == 2 and self.name in HOLED:       # louvres, unused lamp holes and air slits: open, they would show the sky
            *got, n = far_kit.close(self.p, self.u, self.m, self.i, J["materials"])
            self.p, self.u, self.m, self.i = got
            self.sn = None
        self.level = level
        self.lit = lit(k, level) if self.name in LAMPS else None

    def cut(self, err, level):
        """Indices of the cut shell; the lamp discs come on top."""
        key = round(math.log(err) * 200)
        if key not in self.memo:
            if not len(self.i):
                self.memo[key] = self.i
            else:
                dst = np.zeros(len(self.i), np.uint32)
                if self.shiny and self.sn is not None and len(self.sn) == len(self.p) and FARSHEEN[level]:
                    w = np.full(3, FARSHEEN[level] / max(self.size, 1e-4), np.float32)
                    c = mo.simplify_with_attributes(dst, self.i, self.p, self.sn, w, target_index_count=0, target_error=float(err), options=mo.SIMPLIFY_ERROR_ABSOLUTE | mo.SIMPLIFY_PRUNE)
                    self.memo[key] = dst[:c].copy()
                    return self.memo[key]
                c = _s.lib.meshopt_simplify(dst.ctypes.data_as(POINTER(c_uint)), self.i.ctypes.data_as(POINTER(c_uint)), len(self.i), self.p.ctypes.data_as(POINTER(c_float)),
                                            len(self.p), 12, 0, float(err), mo.SIMPLIFY_ERROR_ABSOLUTE | mo.SIMPLIFY_PRUNE, None)
                self.memo[key] = dst[:c].copy()
        return self.memo[key]

    def finish(self, i):
        q = Far.__new__(Far)
        q.__dict__.update(self.__dict__)
        if len(i):
            q.p, q.n, q.u, q.m, j = crease(self.p, self.u, self.m, i, 42)
            if self.shiny and REFIT:
                s = Z[f"v{self.k}"].astype(bool)
                if self.level == 2 and self.name in HOLED:
                    s &= skin_only(self.k)
                P, N, _ = shade.spread(Z[f"p{self.k}"][s], Z[f"n{self.k}"][s], (0, .012, .02)[self.level], 120_000)
                q.n = shade.refit(q.p, q.n, j, shade.Near(P, N, (0, .03, .06)[self.level]))
        if len(i) and pane(self.name):          # the inner sheet: the outer one again, 6 mm in and facing in
            t = j.reshape(-1, 3)
            t = t[np.isin(q.m[t[:, 0]], GLASS)]
            v, back = np.unique(t, return_inverse=True)
            j = np.concatenate([j, back.reshape(-1, 3)[:, ::-1].ravel() + len(q.p)]).astype(np.uint32)
            q.p, q.n, q.u, q.m = np.concatenate([q.p, q.p[v] - .006 * q.n[v]]), np.concatenate([q.n, -q.n[v]]), np.concatenate([q.u, q.u[v]]), np.concatenate([q.m, q.m[v]])
        if self.lit and not len(i):
            q.p, q.n, q.u, q.m, j = self.lit
        elif self.lit:
            P, N, V, M, I = self.lit
            j = np.concatenate([j, I + len(q.p)]).astype(np.uint32)
            q.p, q.n, q.u, q.m = np.concatenate([q.p, P]), np.concatenate([q.n, N]), np.concatenate([q.u, V]), np.concatenate([q.m, M])
        return q, j


class Piece:
    def __init__(self, k):
        self.__dict__.update(J["pieces"][k])
        self.p, self.n, self.u, self.m, self.i = weld(k)
        t = self.i.reshape(-1, 3)
        s = Z[f"w{k}"].astype(bool)       # leave out what nobody can see, but keep the ring round what shows
        _, place = np.unique(np.round(Z[f"p{k}"].reshape(-1, 3) * 2e4).astype(np.int64), axis=0, return_inverse=True)
        place = place.reshape(-1, 3)
        lit_ = np.zeros(place.max() + 1, bool)
        lit_[place[s].ravel()] = True
        t = t[lit_[place].any(1)]
        self.i = t[(t[:, 0] != t[:, 1]) & (t[:, 1] != t[:, 2]) & (t[:, 0] != t[:, 2])].ravel().copy()
        self.size = float((self.p.max(0) - self.p.min(0)).max())
        self.roles = {role(J["materials"][x]) for x in np.unique(self.m)}
        self.memo = {}
        self.lit = None

    def cut(self, err, level):
        """Indices with at most this error."""
        key = (round(math.log(err) * 200), level)
        if key not in self.memo:
            dst = np.zeros(len(self.i), np.uint32)
            shiny = self.roles & SHINY and self.part not in INSIDE
            w = np.full(3, (SHEEN if shiny else NORMAL[level]) / max(self.size, 1e-4), np.float32)
            opt = mo.SIMPLIFY_ERROR_ABSOLUTE | (mo.SIMPLIFY_PRUNE if level else 0)
            c = mo.simplify_with_attributes(dst, self.i, self.p, self.n, w, target_index_count=0, target_error=float(err), options=opt)
            self.memo[key] = dst[:c].copy()
        return self.memo[key]

    def finish(self, i):
        """The near level: corners that kept the lean of a rounded edge the cut removed are set right."""
        q = Piece.__new__(Piece)
        q.__dict__.update(self.__dict__)
        if REFIT and not (self.roles & SHINY and self.part not in INSIDE):
            q.p, q.n, q.u, q.m, i = shade.settle(self.p, self.n, self.u, self.m, i, Z[f"p{self.k}"], Z[f"n{self.k}"])
        return q, i


NEAR_GLASS = ("Cockpit dash", "Cockpit instrument hood", "Cockpit centre stack", "Cockpit fare box")      # inside, but close behind the windshield


def dropped(p, level):
    """Pieces a level leaves out whole."""
    if level == 0:
        return False
    if level == 2 and (p.part in INSIDE and p.name not in NEAR_GLASS or p.name.startswith("BikeRack_") or p.name.startswith("Window_") and p.name.endswith("_Frame")):
        return True                       # far_kit.py stands in for these
    small = (0, .05, .17)[level]
    if p.roles & LAMP and p.name in LAMPS and p.size > (0, .02, .06)[level]:
        return False
    if level == 2 and (p.name.endswith("_Housing") and "Headlamp" in p.name or p.name.startswith(("Hub", "Knuckle", "Axle", "AirSpring", "TieRod", "Side_Structure", "Nose_GapBacking", "cabin_cove", "cabin_ceiling", "cabin_wall", "cabin_roof", "cabin_rear", "cabin_front", "cabin_floor", "cabin_step", "Cockpit driver ceiling", "Roof_Exhaust", "Roof_Cooling_Fan", "Roof_Fan_Posts", "tail_grille_blades", "tail_corner_screen", "Side_Hardware", "Wiper", "Nose_Liner", "engine_bay"))):
        return True
    if p.roles & LENS or "VehicleMirror" in p.roles or p.name.startswith(("Wheel", "Tyre", "Rim")):
        return False
    if p.part in INSIDE:
        return p.size < (0, .30, .60)[level]
    return p.size < small


def build(level, pieces):
    keep = [p for p in pieces if not dropped(p, level)]
    lo, hi = 1e-5, .25
    kit = far_kit.interior(J, Z) + far_kit.frames(J, Z) if level == 2 else []
    extra = sum(len(p.lit[4]) // 3 for p in keep if p.lit) + sum(len(i) // 3 for _, i in kit) if level else 0

    def count(e):
        return extra + sum(len(p.cut(e * loose(J["pieces"][p.k], level), level)) // 3 * (2 if level and pane(p.name) else 1) for p in keep)

    for _ in range(18):
        mid = math.sqrt(lo * hi)
        lo, hi = (lo, mid) if count(mid) <= BUDGET[level] else (mid, hi)
    out = []
    for p in keep:
        i = p.cut(hi * loose(J["pieces"][p.k], level), level)
        if len(i) or level and p.lit:
            out.append(p.finish(i))
            if level == 2 and p.name == "Nose_Hood":
                kit.append(far_kit.behind(*out[-1], "hood_far", .035, .012))
            if level == 2 and p.name in ("Headlamp_L_Cover", "Headlamp_R_Cover"):        # its housing is left out: silver behind the lens, not a black hole
                kit.append(far_kit.behind(*out[-1], p.name.replace("Cover", "Silver"), -.004, .030, J["materials"].index("VehicleLampReflector")))
    return hi, out + kit


# ---------------------------------------------------------------- writing
def glb(path, chosen, level):
    blob, views, acc = bytearray(), [], []

    def put(a, target, comp, kind, bounds=False):
        while len(blob) % 4:
            blob.append(0)
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
        blob.extend(a.tobytes())
        d = {"bufferView": len(views) - 1, "componentType": comp, "count": len(a), "type": kind}
        if bounds:
            d["min"], d["max"] = [float(x) for x in a.min(0)], [float(x) for x in a.max(0)]
        acc.append(d)
        return len(acc) - 1

    used, mats_, meshes, nodes, index = {}, [], [], [], {}

    def material(k):
        name = J["materials"][k]
        if name not in used:
            t, r = J["table"][name], role(name)
            m = {"name": name + "@own" * (name in OWN), "pbrMetallicRoughness": {"baseColorFactor": [*[round(c, 5) for c in t["base"]], round(t["alpha"], 4)],
                                                        "metallicFactor": round(t["metal"], 4), "roughnessFactor": round(t["rough"], 4)}}
            if t["alpha"] < .999:
                m["alphaMode"] = "BLEND"
            top = max(t["emit"])
            if top > 0:
                m["emissiveFactor"] = [round(c / max(top, 1), 5) for c in t["emit"]]
                if top > 1:
                    m["extensions"] = {"KHR_materials_emissive_strength": {"emissiveStrength": round(top, 4)}}
            if t["coat"] > 0:
                m.setdefault("extensions", {})["KHR_materials_clearcoat"] = {"clearcoatFactor": round(t["coat"], 3), "clearcoatRoughnessFactor": .12}
            if r in OPEN:
                m["doubleSided"] = True
            used[name] = len(mats_)
            mats_.append(m)
        return used[name]

    def node(name):
        """The moving node and its parents."""
        if name in index:
            return index[name]
        d = J["nodes"][name]
        M = np.array(d["matrix"])
        if d["parent"]:
            M = np.linalg.inv(np.array(J["nodes"][d["parent"]]["matrix"])) @ M
        M[np.abs(M) < 1e-9] = 0
        q = {"name": name}
        if np.abs(M[:3, :3] - np.eye(3)).max() < 1e-7:
            q["translation"] = [float(x) for x in M[:3, 3]]
        else:
            q["matrix"] = [float(x) for x in M.T.ravel()]
        e = {}
        if name.startswith("Wheel_"):
            e = {"spinAxis": [1.0, 0.0, 0.0]} if name.endswith("_Spin") else {"steers": name in ("Wheel_FL", "Wheel_FR")}
        elif "open_deg" in d["extras"]:
            a = math.radians(d["extras"]["open_deg"])
            e = {"hingeAxis": {"Z": [0.0, 1.0, 0.0], "Y": [0.0, 0.0, -1.0]}[d["extras"]["axis"]], "openSign": math.copysign(1.0, a), "openLimitRadians": round(abs(a), 5)}
        if e:
            q["extras"] = e
        index[name] = len(nodes)
        nodes.append(q)
        if d["parent"]:
            nodes[node(d["parent"])].setdefault("children", []).append(index[name])
        return index[name]

    for name in J["nodes"]:
        node(name)
    for p, i in chosen:
        prims = []
        tri = i.reshape(-1, 3)
        tm = p.m[tri[:, 0]]
        for k in np.unique(tm):
            t = tri[tm == k].ravel()
            v, inv = np.unique(t, return_inverse=True)
            inv = inv.astype(np.uint32)
            opt = np.zeros_like(inv)
            mo.optimize_vertex_cache(opt, inv, len(inv), len(v))
            n = p.n[v] / np.maximum(np.linalg.norm(p.n[v], axis=1, keepdims=True), 1e-9)
            u = p.u[v].copy()
            u[:, 1] = 1 - u[:, 1]
            idx = opt.astype(np.uint16) if len(v) < 65535 else opt
            prims.append({"attributes": {"POSITION": put(p.p[v], 34962, 5126, "VEC3", True), "NORMAL": put(n.astype(np.float32), 34962, 5126, "VEC3"),
                                         "TEXCOORD_0": put(u.astype(np.float32), 34962, 5126, "VEC2")},
                          "indices": put(idx, 34963, 5123 if len(v) < 65535 else 5125, "SCALAR"), "material": material(int(k))})
        meshes.append({"name": p.name, "primitives": prims})
        if p.name in index:              # the piece is itself the moving node
            nodes[index[p.name]]["mesh"] = len(meshes) - 1
            continue
        nodes.append({"name": p.name, "mesh": len(meshes) - 1})
        if p.node:
            nodes[index[p.node]].setdefault("children", []).append(len(nodes) - 1)
    child = {c for n in nodes for c in n.get("children", [])}
    ext = sorted({e for m in mats_ for e in m.get("extensions", {})})
    doc = {"asset": {"version": "2.0", "generator": "Earth Online city bus build (hand-built in Blender)"}, "scene": 0,
           "scenes": [{"name": "cityBus", "nodes": [k for k in range(len(nodes)) if k not in child]}], "nodes": nodes, "meshes": meshes, "materials": mats_,
           "accessors": acc, "bufferViews": views, "buffers": [{"byteLength": len(blob)}]}
    if ext:
        doc["extensionsUsed"] = ext
    j = json.dumps(doc, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    while len(blob) % 4:
        blob.append(0)
    path.write_bytes(struct.pack("<4sII", b"glTF", 2, 28 + len(j) + len(blob)) + struct.pack("<I4s", len(j), b"JSON") + j + struct.pack("<I4s", len(blob), b"BIN\0") + blob)
    return len(mats_), len(nodes)


OPEN = {"VehicleRubberSeal", "VehicleBelt", "VehicleFloor", "VehicleInterior", "VehicleInteriorTrim", "VehicleHeadliner", "VehicleUnderbody"}

if __name__ == "__main__":
    t0 = time.time()
    pieces = []
    for k in range(len(J["pieces"])):
        p = Piece(k)
        p.k = k
        pieces.append(p)
    print(f"[{time.time() - t0:.0f} s] {len(pieces)} pieces {sum(len(p.i) for p in pieces) // 3} triangles", flush=True)
    report = {}
    for level in map(int, sys.argv[1:] or "012"):
        err, chosen = build(level, [Far(k, level) for k in range(len(pieces))] if level else pieces)
        f = ROOT / f"game/cityBus-lod{level}.glb"
        nm, nn = glb(f, chosen, level)
        by = {}
        for p, i in chosen:
            by[p.part] = by.get(p.part, 0) + len(i) // 3
        report[level] = {"triangles": sum(by.values()), "error_mm": round(err * 1000, 2), "pieces": len(chosen), "bytes": f.stat().st_size, "materials": nm, "nodes": nn, "parts": by}
        print(f"[{time.time() - t0:.0f} s] LOD{level}", report[level], flush=True)
    (ROOT / "game/report.json").write_text(json.dumps(report, indent=1))
