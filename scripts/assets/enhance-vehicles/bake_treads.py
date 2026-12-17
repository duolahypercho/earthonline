"""Bake one tyre type's 4096 x 4096 tread or sidewall maps, or measure the fleet's tyres (Blender 4.5.3 LTS, headless).

Docs/CAR-MATERIALS-PLAN.md step CM7. The patterns are original and generic: drawn here from
the sourced design figures in native/eo-agents/data/car-wheels.json (car/tread/<type>,
car/sidewall/<type>, car/tread/wear-bars), never traced from a maker's tread.

Maps (one type, one part a run):

  tread     a square tile, as long around the tyre as the tread is wide; columns run across
            the tread (left = inboard edge, right = outboard edge), rows run around the tyre
            (row 0 first in the direction the wheel's angle grows) and repeat top to bottom.
  sidewall  half the tyre's circumference at mid-sidewall (180 degrees, so twice around a
            tyre); columns run around the tyre (clockwise seen from outboard, so the size code
            reads left to right with the letters' tops toward the tread) and repeat left to
            right; rows run from the shoulder (row 0) to the bead (last row).

  <part>.normal.png  RGB, 8 bits: the tangent-space normal of the height field, x right
                     (+column), y up (-row, the OpenGL convention), z out, each as n * 0.5 + 0.5.
  <part>.hao.png     RGBA, 8 bits, linear:
                       R  height: tread 0 = the groove floor at new depth, 1 = the tread's top;
                          sidewall 0..1 over relief_range_mm (car/sidewall/<type>)
                       G  ambient occlusion of the map's own relief (Cycles, AO_SAMPLES x
                          AA_SAMPLES rays a texel), 1 open
                       B  tread: 1 in a void (deeper than VOID_BELOW_MM); sidewall: 1 on the
                          size code's letters
                       A  tread: 1 on a wear bar's footprint (the shader raises the bar on
                          car/tread/wear-bars count tiles only); sidewall: 1 on raised ribs
                          (rim protector, buttress)

The heights are worked out in numpy (signed distances of every groove, lug, notch and sipe,
with wall draft, floor radius and edge chamfer), the normals from the heights, and the
occlusion is baked by Cycles on the CPU from a 2048 x 2048 mesh of the same heights with the
neighbouring tiles beside it, at fixed samples, seed and thread count (two runs give the same
bytes).

Measure (--measure): every listed tyre GLB's wheels read byte for byte: each wheel's tyres
(duals split by the gap between their triangles' axial spans), outer and bead radius, the
tread band, the modelled circumferential grooves and whether the tread is ribbed,
patterned or slick. build_treads.py writes these into the pin.

Usage (repository root):
  Blender -b --factory-startup --python-exit-code 1 --python scripts/assets/enhance-vehicles/bake_treads.py -- \\
      --records native/eo-agents/data/car-wheels.json --type passenger --part tread \\
      --normal OUT.normal.png --hao OUT.hao.png --report OUT.json
  Blender -b --factory-startup --python-exit-code 1 --python scripts/assets/enhance-vehicles/bake_treads.py -- \\
      --measure LIST.json --out OUT.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import struct
import sys
import time
import zlib
from pathlib import Path

import numpy as np

SIZE = 4096
MESH = 2048              # the occlusion mesh's grid (each quad 2 x 2 texels; the deepest texel of four kept)
AA_SAMPLES = 16          # Cycles samples a texel
AO_SAMPLES = 16          # AO node rays a sample
SEED = 0
THREADS = 16             # fixed thread count
AO_TREAD_DEPTHS = 1.5    # tread occlusion distance, in new tread depths
AO_SIDEWALL_MM = 3.0     # sidewall occlusion distance
GUTTER_FILL_PX = 4       # texels the occlusion mesh leaves at the map's edges, filled from their neighbours
VOID_BELOW_MM = 0.5      # hao B on a tread: deeper than this under the top
SIDEWALL_ARC_DEG = 180.0
SIDEWALL_BASE_MM = 0.5   # the moulded sidewall surface, above the height range's floor
SIZE_CODES = {"passenger": "245/40R19", "light_truck": "LT245/65R17", "bus_truck": "275/70R22.5"}
# Layout (estimates, measured in CM7 with the records): fractions of the bead-to-shoulder span.
RIM_RIB_AT = 0.14
RIM_RIB_HALF_MM = 3.0
TEXT_AT = 0.50
SERRATION_BAND = (0.68, 0.82)
BUTTRESS_FROM = (0.86, 0.95)
BUTTRESS_EVERY_DEG = 3.0
BUTTRESS_WIDTH_MM = 4.0
LETTER_STROKE = 0.17     # of the letter height
LETTER_ADVANCE = 0.74    # of the letter height
LETTER_EDGE_MM = 0.25    # the letters' rounded shoulder
SIPE_WAVE_MM = 0.6       # sipes zig-zag this far either side of their line
# Measurement
TRIANGLE_STEPS = 6       # points sampled along each triangle edge (28 a triangle)
BIN_MM = 1.0             # the profile's bins across the tyre
LAND_WINDOW_MM = 30.0    # the land beside a point: the highest profile within this either side (fleet-v3's grooves are 44 mm wide)
BAND_DEPTH_MM = 3.0      # the tread band: the profile within this of the outer radius
GROOVE_MIN_MM = 2.0      # a modelled groove is at least this far under the land beside it
GROOVE_MIN_WIDTH_MM = 3.0
CUT_DEPTH_MM = 2.0       # a land bin with a radial-facing floor this far down is crossed by a lateral cut
PATTERN_SHARE = 0.2      # land crossed by lateral cuts above this share: a patterned tread
MAX_RIBBED_GROOVES = 6   # more dips across the tread than this: a modelled block pattern, not ribs
DUAL_GAP_M = 0.004       # tyres on one hub: their triangles' axial spans this far apart

COMP = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NCOMP = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}
WHEELS = ["Wheel_FL", "Wheel_FR", "Wheel_RL", "Wheel_RR"]
TYRE_SLOTS = {"VehicleTyre", "Tyre", "Tire", "Tire Rubber", "VehicleTire"}


def log(**kw):
    print("BAKE " + json.dumps(kw, sort_keys=True), flush=True)


# --------------------------------------------------------------------------------------------
# Records
# --------------------------------------------------------------------------------------------

def records(path: Path) -> dict:
    doc = json.loads(path.read_text())
    if doc.get("schema") != "eo-material-records/1":
        raise SystemExit(f"{path}: not an eo-material-records/1 table")
    out = {}
    for r in doc["records"]:
        out[r["id"]] = {k: (v["value"] if isinstance(v, dict) else v) for k, v in r.get("params", {}).items()}
    return out


# --------------------------------------------------------------------------------------------
# Signed distances and carving
# --------------------------------------------------------------------------------------------

def smin(a, b, k):
    if k <= 0:
        return np.minimum(a, b)
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def seg(p0, p1, hw):
    (ax, ay), (bx, by) = p0, p1
    dx, dy = bx - ax, by - ay
    l2 = max(dx * dx + dy * dy, 1e-12)

    def f(X, Y):
        t = np.clip(((X - ax) * dx + (Y - ay) * dy) / l2, 0.0, 1.0)
        return np.hypot(X - (ax + t * dx), Y - (ay + t * dy)) - hw
    return f, (min(ax, bx) - hw, max(ax, bx) + hw, min(ay, by) - hw, max(ay, by) + hw)


def poly(pts, hw):
    parts = [seg(pts[i], pts[i + 1], hw) for i in range(len(pts) - 1)]

    def f(X, Y):
        out = parts[0][0](X, Y)
        for g, _ in parts[1:]:
            out = np.minimum(out, g(X, Y))
        return out
    bb = [p[1] for p in parts]
    return f, (min(b[0] for b in bb), max(b[1] for b in bb), min(b[2] for b in bb), max(b[3] for b in bb))


def zigzag(p0, p1, amp, n=4):
    (ax, ay), (bx, by) = p0, p1
    ln = math.hypot(bx - ax, by - ay) or 1.0
    nx, ny = -(by - ay) / ln, (bx - ax) / ln
    pts = []
    for i in range(n + 1):
        t = i / n
        a = 0.0 if i in (0, n) else (amp if i % 2 else -amp)
        pts.append((ax + (bx - ax) * t + nx * a, ay + (by - ay) * t + ny * a))
    return pts


class Tread:
    """A tread tile: `cut` (mm below the top) on an n x n grid; columns x (mm, centred, outboard
    positive), rows y (mm around the tyre), rows periodic."""

    def __init__(self, n, width, depth):
        self.n, self.W, self.L, self.D = n, width, width, depth
        self.px = width / n
        self.xs = ((np.arange(n) + 0.5) * self.px - width / 2).astype(np.float64)
        self.ys = ((np.arange(n) + 0.5) * self.px).astype(np.float64)
        self.cut = np.zeros((n, n), np.float32)
        self.bars = np.zeros((n, n), np.float32)

    def windows(self, bb):
        x0, x1, y0, y1 = bb
        c0 = max(0, int(math.floor((x0 + self.W / 2) / self.px)) - 1)
        c1 = min(self.n, int(math.ceil((x1 + self.W / 2) / self.px)) + 1)
        if c1 <= c0:
            return
        for shift in (-self.L, 0.0, self.L):
            r0 = max(0, int(math.floor((y0 + shift) / self.px)) - 1)
            r1 = min(self.n, int(math.ceil((y1 + shift) / self.px)) + 1)
            if r1 <= r0:
                continue
            yield slice(r0, r1), slice(c0, c1), self.xs[c0:c1][None, :], self.ys[r0:r1][:, None] - shift

    def carve(self, shape, depth, wall_deg=0.0, bottom_r=0.0, chamfer=0.0):
        f, (x0, x1, y0, y1) = shape
        m = chamfer + 2 * self.px
        for rs, cs, X, Y in self.windows((x0 - m, x1 + m, y0 - m, y1 + m)):
            s = f(X, Y) + 0.0 * Y
            if wall_deg > 0:
                cw = -s / math.tan(math.radians(wall_deg))
            else:
                cw = np.clip(0.5 - s / self.px, 0.0, 1.0) * depth * 1e3
            c = smin(cw, np.full_like(cw, depth), bottom_r)
            if chamfer > 0:
                c = np.maximum(c, np.minimum(np.clip(chamfer - s, 0.0, None), depth))
            c = np.clip(c, 0.0, depth).astype(np.float32)
            np.maximum(self.cut[rs, cs], c, out=self.cut[rs, cs])

    def raise_floor(self, shape, height, edge=0.5):
        """A bump on a groove's floor (a stone ejector), `height` above the new-depth floor."""
        f, (x0, x1, y0, y1) = shape
        for rs, cs, X, Y in self.windows((x0 - edge, x1 + edge, y0 - edge, y1 + edge)):
            s = f(X, Y) + 0.0 * Y
            up = height * np.clip(-s / edge, 0.0, 1.0)
            lim = (self.D - up).astype(np.float32)
            np.minimum(self.cut[rs, cs], np.where(up > 0, lim, self.cut[rs, cs]), out=self.cut[rs, cs])

    def mark_bar(self, shape):
        f, bb = shape
        for rs, cs, X, Y in self.windows(bb):
            s = f(X, Y) + 0.0 * Y
            np.maximum(self.bars[rs, cs], np.clip(0.5 - s / self.px, 0.0, 1.0).astype(np.float32), out=self.bars[rs, cs])


def strip(c, hw, length):
    return (lambda X, Y: np.abs(X - c) - hw), (c - hw, c + hw, 0.0, length)


def rect(cx, cy, hx, hy, r=0.0):
    def f(X, Y):
        qx, qy = np.abs(X - cx) - hx + r, np.abs(Y - cy) - hy + r
        return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r
    return f, (cx - hx, cx + hx, cy - hy, cy + hy)


def pitches(lengths, sequence, total):
    raw = [lengths[int(i)] for i in sequence]
    k = total / sum(raw)
    out, y = [], 0.0
    for p in raw:
        out.append((y, p * k))
        y += p * k
    return out, k


def mirror(side, L, shift):
    """The outboard half as drawn; the inboard half by point symmetry, (x, y) -> (-x, L - y + shift),
    so the tread has no rolling direction."""
    if side > 0:
        return lambda pts: list(pts)
    return lambda pts: [(-x, L - y + shift) for x, y in pts]


# --------------------------------------------------------------------------------------------
# The three treads
# --------------------------------------------------------------------------------------------

def tread_passenger(R, n):
    D = R["new_depth_mm"]
    t = Tread(n, R["tread_width_mm"], D)
    W, L = t.W, t.L
    k, g, gw = int(R["main_grooves"]), R["main_groove_spacing_mm"], R["main_groove_width_mm"]
    wall, rb, ch = R["groove_wall_deg"], R["groove_bottom_radius_mm"], R["chamfer_mm"]
    centres = [(i - (k - 1) / 2) * g for i in range(k)]
    for c in centres:
        t.carve(strip(c, gw / 2, L), D, wall, rb, ch)
    outer, inner, middle = centres[-1] + gw / 2, centres[-1] - gw / 2, centres[-2] + gw / 2
    ps, scale = pitches(R["pitch_lengths_mm"], R["pitch_sequence"], L)
    pm = L / len(ps)
    tl, tn = math.tan(math.radians(R["lug_angle_deg"])), math.tan(math.radians(R["notch_angle_deg"]))
    for side in (1, -1):
        tf = mirror(side, L, pm / 2)
        for y0, p in ps:
            # Shoulder lug, open at the tread edge, stopping lug_gap short of the outer groove.
            xa, xb = W / 2 + 6.0, outer + R["lug_gap_mm"]
            t.carve(poly(tf([(xb, y0), (xa, y0 + (xa - xb) * tl)]), R["lug_width_mm"] / 2), D * R["lug_depth_ratio"], wall, rb)
            # Shoulder sipe half a pitch on, wavy, open at the edge.
            ym = y0 + p / 2
            s0, s1 = outer + 3.0, W / 2 + 2.0
            t.carve(poly(tf(zigzag((s0, ym), (s1, ym + (s1 - xb) * tl), SIPE_WAVE_MM)), R["sipe_width_mm"] / 2), D * R["sipe_depth_ratio"])
            # Centre rib: a blind notch from the outer groove, then a sipe on to the middle groove.
            yn = y0 + p * 0.25
            n0, n1 = inner + 1.0, inner - R["notch_length_mm"]
            pb = (n1, yn + (n0 - n1) * tn)
            t.carve(poly(tf([(n0, yn), pb]), R["notch_width_mm"] / 2), D * R["notch_depth_ratio"], wall, rb)
            pc = (middle - 1.0, pb[1] + (n1 - (middle - 1.0)) * tn)
            t.carve(poly(tf(zigzag(pb, pc, SIPE_WAVE_MM)), R["sipe_width_mm"] / 2), D * R["sipe_depth_ratio"])
    bars(t, centres, gw, ps)
    return t, dict(groove_centres_mm=centres, pitches_mm=[round(p, 3) for _, p in ps], pitch_scale=round(scale, 5))


def tread_light_truck(R, n):
    D = R["new_depth_mm"]
    t = Tread(n, R["tread_width_mm"], D)
    W, L = t.W, t.L
    k, g, gw = int(R["main_grooves"]), R["main_groove_spacing_mm"], R["main_groove_width_mm"]
    wall, rb, ch = R["groove_wall_deg"], R["groove_bottom_radius_mm"], R["chamfer_mm"]
    centres = [(i - (k - 1) / 2) * g for i in range(k)]
    for c in centres:
        t.carve(strip(c, gw / 2, L), D, wall, rb, ch)
    outer, inner, middle = centres[-1] + gw / 2, centres[-1] - gw / 2, centres[-2] + gw / 2
    ps, scale = pitches(R["pitch_lengths_mm"], R["pitch_sequence"], L)
    pm = L / len(ps)
    tl, tb = math.tan(math.radians(R["lug_angle_deg"])), math.tan(math.radians(R["block_groove_angle_deg"]))
    sw, sd = R["sipe_width_mm"] / 2, D * R["sipe_depth_ratio"]
    nsip = int(R["sipes_per_block"])
    for side in (1, -1):
        tf = mirror(side, L, pm / 2)
        for y0, p in ps:
            xa, xb = W / 2 + 6.0, outer + R["lug_gap_mm"]
            t.carve(poly(tf([(xb, y0), (xa, y0 + (xa - xb) * tl)]), R["lug_width_mm"] / 2), D * R["lug_depth_ratio"], wall, rb)
            for j in range(nsip):
                ym = y0 + p * (j + 1) / (nsip + 1)
                s0, s1 = outer + 3.0, W / 2 + 2.0
                t.carve(poly(tf(zigzag((s0, ym), (s1, ym + (s1 - xb) * tl), SIPE_WAVE_MM)), sw), sd)
            # Centre rib cut into blocks, groove to groove.
            yb = y0 + p * 0.5
            b0, b1 = inner + 1.0, middle - 1.0
            t.carve(poly(tf([(b0, yb), (b1, yb + (b0 - b1) * tb)]), R["block_groove_width_mm"] / 2), D * R["block_groove_depth_ratio"], wall, rb)
            for j in range(nsip):
                ys = yb + p * (j + 1) / (nsip + 1)
                c0, c1 = inner - 1.5, middle + 1.5
                t.carve(poly(tf(zigzag((c0, ys + (b0 - c0) * tb), (c1, ys + (b0 - c1) * tb), SIPE_WAVE_MM)), sw), sd)
    bars(t, centres, gw, ps)
    return t, dict(groove_centres_mm=centres, pitches_mm=[round(p, 3) for _, p in ps], pitch_scale=round(scale, 5))


def tread_bus_truck(R, n):
    D = R["new_depth_mm"]
    t = Tread(n, R["tread_width_mm"], D)
    W, L = t.W, t.L
    ribs, gw = R["rib_widths_mm"], R["main_groove_width_mm"]
    wall, rb, ch = R["groove_wall_deg"], R["groove_bottom_radius_mm"], R["chamfer_mm"]
    x = -W / 2
    centres, edges = [], []
    for i, r in enumerate(ribs):
        edges.append((x, x + r))
        x += r
        if i < len(ribs) - 1:
            centres.append(x + gw / 2)
            x += gw
    if abs(x - W / 2) > 1e-6:
        raise SystemExit(f"bus_truck: ribs and grooves span {x + W / 2} mm, the tread {W} mm")
    for c in centres:
        t.carve(strip(c, gw / 2, L), D, wall, rb, ch)
    inset, rw = R["shoulder_relief_inset_mm"], R["shoulder_relief_width_mm"]
    for side in (1, -1):
        t.carve(strip(side * (W / 2 - inset), rw / 2, L), D * R["shoulder_relief_depth_ratio"])
    p = R["pitch_mm"]
    ps = [(i * p, p) for i in range(int(round(L / p)))]
    sw, sd = R["edge_sipe_width_mm"] / 2, D * R["sipe_depth_ratio"]
    for y0, pp in ps:
        for i, (a, b) in enumerate(edges):
            ln = R["edge_sipe_length_ratio"] * (b - a)
            # Rib-edge sipes, open at the groove: the left edge a quarter pitch on, the right three quarters.
            if i > 0:
                t.carve(seg((a - 1.0, y0 + pp * 0.25), (a + ln, y0 + pp * 0.25), sw), sd)
            if i < len(edges) - 1:
                t.carve(seg((b + 1.0, y0 + pp * 0.75), (b - ln, y0 + pp * 0.75), sw), sd)
        for side in (1, -1):
            # Shoulder sipes, open at the tread edge.
            e = W / 2 + 2.0
            ln = R["edge_sipe_length_ratio"] * ribs[0]
            ys = y0 + pp * (0.5 if side > 0 else 0.0)
            t.carve(seg((side * e, ys), (side * (W / 2 - ln), ys), sw), sd)
        for c in centres:
            t.raise_floor(rect(c, y0 + pp * 0.5, 1.5, R["ejector_length_mm"] / 2, 1.0), R["ejector_height_mm"])
    bars(t, centres, gw, ps, at=0.08)
    return t, dict(groove_centres_mm=[round(c, 3) for c in centres], rib_edges_mm=edges, pitches_mm=[p] * len(ps), pitch_scale=1.0)


def bars(t: Tread, centres, gw, ps, at=0.05):
    """Each main groove's wear-bar footprint (hao A), a little past the start of the tile's middle pitch."""
    y0, p = ps[len(ps) // 2]
    yc = y0 + p * at + BAR_LENGTH_MM / 2
    for c in centres:
        t.mark_bar(rect(c, yc, gw / 2 + 0.5, BAR_LENGTH_MM / 2))


BAR_LENGTH_MM = 10.0  # replaced from car/tread/wear-bars at run time


# --------------------------------------------------------------------------------------------
# Sidewall
# --------------------------------------------------------------------------------------------

def arc(cx, cy, rx, ry, a0, a1, n=10):
    return [(cx + rx * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cy + ry * math.sin(math.radians(a0 + (a1 - a0) * i / n))) for i in range(n + 1)]


# A plain stroke font of our own: polylines in a box 0.6 wide and 1 high (y up), for the size code.
GLYPHS = {
    "0": [arc(0.3, 0.5, 0.25, 0.47, 0, 360, 24)],
    "1": [[(0.12, 0.78), (0.33, 0.98), (0.33, 0.02)]],
    "2": [arc(0.3, 0.72, 0.25, 0.25, 160, -20, 10) + [(0.06, 0.02), (0.56, 0.02)]],
    "3": [arc(0.29, 0.74, 0.24, 0.23, 150, -90, 12), arc(0.29, 0.27, 0.26, 0.25, 90, -150, 12)],
    "4": [[(0.44, 0.02), (0.44, 0.98), (0.04, 0.32), (0.58, 0.32)]],
    "5": [[(0.53, 0.98), (0.12, 0.98), (0.09, 0.56)] + arc(0.3, 0.33, 0.26, 0.29, 125, -150, 14)],
    "6": [arc(0.31, 0.5, 0.26, 0.47, 60, 180, 8)[:-1] + arc(0.31, 0.3, 0.26, 0.28, 180, 540, 24)],
    "7": [[(0.05, 0.98), (0.56, 0.98), (0.22, 0.02)]],
    "8": [arc(0.3, 0.75, 0.21, 0.22, -90, 270, 20), arc(0.3, 0.27, 0.26, 0.26, 90, 450, 22)],
    "9": [arc(0.29, 0.7, 0.26, 0.28, 0, 360, 24), arc(0.29, 0.5, 0.26, 0.47, 0, -120, 8)],
    "/": [[(0.06, 0.02), (0.54, 0.98)]],
    "R": [[(0.09, 0.02), (0.09, 0.98), (0.33, 0.98)] + arc(0.33, 0.745, 0.22, 0.235, 90, -90, 10) + [(0.09, 0.51)], [(0.3, 0.51), (0.55, 0.02)]],
    "L": [[(0.1, 0.98), (0.1, 0.02), (0.54, 0.02)]],
    "T": [[(0.03, 0.98), (0.57, 0.98)], [(0.3, 0.98), (0.3, 0.02)]],
    ".": [[(0.3, 0.03), (0.3, 0.05)]],
}


def sidewall(R, kind, n):
    span, ro = R["radial_span_mm"], R["outer_radius_mm"]
    length = math.pi * (ro - span / 2) * SIDEWALL_ARC_DEG / 180.0
    ps, pt = length / n, span / n
    xs = (np.arange(n) + 0.5) * ps
    v = 1.0 - (np.arange(n) + 0.5) / n          # rows: fraction from the bead (0) to the shoulder (1)
    vm = (v * span)[:, None]                    # mm above the bead
    H = np.full((n, n), SIDEWALL_BASE_MM, np.float32)
    ribs = np.zeros((n, n), np.float32)
    # Rim protector: a rounded rib near the bead.
    if R["rim_rib_height_mm"] > 0:
        d = np.clip(np.abs(vm - RIM_RIB_AT * span) / RIM_RIB_HALF_MM, 0, 1)
        prof = np.cos(d * math.pi / 2) ** 2
        H += (R["rim_rib_height_mm"] * prof).astype(np.float32)
        ribs = np.maximum(ribs, (prof > 0.05).astype(np.float32) * np.ones((1, n), np.float32))
    # Fine concentric serrations under the shoulder.
    lo, hi = SERRATION_BAND
    band = np.clip(np.minimum((v - lo) / 0.01, (hi - v) / 0.01), 0, 1)[:, None]
    H += (R["serration_height_mm"] * band * 0.5 * (1 + np.cos(2 * math.pi * vm / R["serration_pitch_mm"]))).astype(np.float32)
    # Buttress ribs, radial, rising into the shoulder.
    every = BUTTRESS_EVERY_DEG / SIDEWALL_ARC_DEG * length
    rise = np.clip((v - BUTTRESS_FROM[0]) / (BUTTRESS_FROM[1] - BUTTRESS_FROM[0]), 0, 1)[:, None]
    rise = rise * rise * (3 - 2 * rise)
    dx = np.abs(((xs + every / 2) % every) - every / 2)[None, :]
    rib = np.clip(1 - dx / (BUTTRESS_WIDTH_MM / 2), 0, 1)
    rib = rib * rib * (3 - 2 * rib)
    H += (R["buttress_rib_height_mm"] * rise * rib).astype(np.float32)
    ribs = np.maximum(ribs, ((rise * rib) > 0.05).astype(np.float32))
    # The size code, once a tile (twice around the tyre), centred.
    text = SIZE_CODES[kind]
    h = R["letter_height_mm"]
    adv = LETTER_ADVANCE * h
    x0 = length / 2 - adv * len(text) / 2
    base = TEXT_AT * span - h / 2
    letters = np.zeros((n, n), np.float32)
    sw = LETTER_STROKE * h / 2
    for i, ch in enumerate(text):
        if ch == " ":
            continue
        gx = x0 + i * adv + (adv - 0.6 * h) / 2
        for stroke in GLYPHS[ch]:
            pts = [(gx + px * h, base + py * h) for px, py in stroke]
            f, (bx0, bx1, by0, by1) = poly(pts, sw)
            c0, c1 = max(0, int((bx0 - 1) / ps)), min(n, int((bx1 + 1) / ps) + 2)
            # rows: mm above the bead -> row index (row 0 = shoulder)
            r0, r1 = max(0, int((span - by1 - 1) / pt)), min(n, int((span - by0 + 1) / pt) + 2)
            X = xs[c0:c1][None, :]
            Y = vm[r0:r1]
            s = f(X, Y)
            cov = np.clip(0.5 - s / LETTER_EDGE_MM, 0, 1)
            cov = cov * cov * (3 - 2 * cov)
            np.maximum(letters[r0:r1, c0:c1], cov.astype(np.float32), out=letters[r0:r1, c0:c1])
    H += (R["relief_mm"] * letters).astype(np.float32)
    rng = R["relief_range_mm"]
    if H.max() > rng + 1e-4:
        raise SystemExit(f"sidewall {kind}: relief reaches {H.max():.3f} mm, over relief_range_mm {rng}")
    return H, letters, ribs, dict(length_mm=round(length, 3), span_mm=span, mm_per_texel=[round(ps, 5), round(pt, 5)], size_code=text,
                                  letter_height_mm=h, relief_range_mm=rng)


# --------------------------------------------------------------------------------------------
# Normals, occlusion, files
# --------------------------------------------------------------------------------------------

def normals(H, ps, pt, wrap_rows):
    """Tangent-space normals of the height field H (mm), x along +column, y image up (-row)."""
    Hp = np.pad(H, 1, mode="edge")
    if wrap_rows:
        Hp[0, 1:-1], Hp[-1, 1:-1] = H[-1], H[0]
    else:
        Hp[1:-1, 0], Hp[1:-1, -1] = H[:, -1], H[:, 0]
    ds = (Hp[1:-1, 2:] - Hp[1:-1, :-2]) / (2 * ps)
    dt = (Hp[2:, 1:-1] - Hp[:-2, 1:-1]) / (2 * pt)
    n = np.stack([-ds, dt, np.ones_like(ds)], axis=-1)
    n /= np.linalg.norm(n, axis=-1, keepdims=True)
    return n


def to8(x):
    return np.clip(np.round(np.asarray(x, np.float64) * 255.0), 0, 255).astype(np.uint8)


def png_bytes(img: np.ndarray) -> bytes:
    """A deterministic 8-bit RGB or RGBA PNG (no metadata), each row's filter the one with the least
    absolute sum (None, Sub, Up, Paeth). As bake_masks.png_bytes, for 3 or 4 channels."""
    h, w, c = img.shape
    raw = img.reshape(h, w * c).astype(np.int16)
    left = np.zeros_like(raw)
    left[:, c:] = raw[:, :-c]
    up = np.zeros_like(raw)
    up[1:] = raw[:-1]
    ul = np.zeros_like(raw)
    ul[1:, c:] = raw[:-1, :-c]
    p = left + up - ul
    pa, pb, pc = np.abs(p - left), np.abs(p - up), np.abs(p - ul)
    paeth = np.where((pa <= pb) & (pa <= pc), left, np.where(pb <= pc, up, ul))
    cands = [(0, raw), (1, raw - left), (2, raw - up), (4, raw - paeth)]
    filtered = [((x & 0xFF).astype(np.uint8)) for _, x in cands]
    score = np.stack([np.abs(f.view(np.int8).astype(np.int32)).sum(axis=1) for f in filtered])
    best = np.argmin(score, axis=0)
    out = np.empty((h, w * c + 1), dtype=np.uint8)
    for k, (ftype, _) in enumerate(cands):
        rows = best == k
        out[rows, 0] = ftype
        out[rows, 1:] = filtered[k][rows]

    def chunk(tag, body):
        return struct.pack(">I", len(body)) + tag + body + struct.pack(">I", zlib.crc32(tag + body) & 0xFFFFFFFF)
    ihdr = struct.pack(">IIBBBBB", w, h, 8, {3: 2, 4: 6}[c], 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(out.tobytes(), 9)) + chunk(b"IEND", b"")


def grid_mesh(name, Z, x0, y0, dx, dy, uv=None):
    """A quad grid (rows down the image = -y) of heights Z, as one Blender mesh object."""
    import bpy
    r, c = Z.shape
    jj, ii = np.meshgrid(np.arange(c), np.arange(r))
    co = np.stack([x0 + jj * dx, y0 - ii * dy, Z], axis=-1).reshape(-1, 3).astype(np.float32)
    a = (ii[:-1, :-1] * c + jj[:-1, :-1]).ravel()
    quads = np.stack([a, a + c, a + c + 1, a + 1], axis=1).astype(np.int32)
    me = bpy.data.meshes.new(name)
    me.vertices.add(len(co))
    me.vertices.foreach_set("co", co.ravel())
    me.loops.add(quads.size)
    me.loops.foreach_set("vertex_index", quads.ravel())
    me.polygons.add(len(quads))
    me.polygons.foreach_set("loop_start", np.arange(0, quads.size, 4, dtype=np.int32))
    me.update(calc_edges=True)
    me.polygons.foreach_set("use_smooth", np.ones(len(quads), dtype=bool))
    if uv is not None:
        layer = me.uv_layers.new(name="UVMap")
        layer.data.foreach_set("uv", uv.reshape(-1, 2)[quads.ravel()].astype(np.float32).ravel())
    me.update()
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def bake_ao(H, ps, pt, wrap_rows, distance):
    """Cycles ambient occlusion of the height field H (mm) into a SIZE x SIZE array (row 0 = top),
    1 open; texels the mesh leaves at the edges filled from their neighbours."""
    import bpy
    bpy.ops.wm.read_factory_settings(use_empty=True)
    n = H.shape[0]
    f = n // MESH
    Z = H.reshape(MESH, f, MESH, f).min(axis=(1, 3))      # keep narrow sipes open
    dx, dy = ps * f, pt * f
    m = int(math.ceil(distance / (dy if wrap_rows else dx))) + 2
    jj, ii = np.meshgrid(np.arange(MESH), np.arange(MESH))
    uv = np.stack([(jj + 0.5) / MESH, 1.0 - (ii + 0.5) / MESH], axis=-1)
    x0, y0 = 0.5 * dx, -0.5 * dy
    core = grid_mesh("Core", Z, x0, y0, dx, dy, uv)
    if wrap_rows:   # the tiles above and below, each sharing its last or first row with the core
        grid_mesh("Above", np.concatenate([Z[-m:], Z[:1]]), x0, y0 + m * dy, dx, dy)
        grid_mesh("Below", np.concatenate([Z[-1:], Z[:m]]), x0, y0 - (MESH - 1) * dy, dx, dy)
    else:           # the tiles left and right
        grid_mesh("Left", np.concatenate([Z[:, -m:], Z[:, :1]], axis=1), x0 - m * dx, y0, dx, dy)
        grid_mesh("Right", np.concatenate([Z[:, -1:], Z[:, :m]], axis=1), x0 + (MESH - 1) * dx, y0, dx, dy)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    cy = sc.cycles
    cy.device = "CPU"
    cy.samples = AA_SAMPLES
    cy.use_adaptive_sampling = False
    cy.seed = SEED
    cy.use_animated_seed = False
    cy.use_denoising = False
    cy.sample_clamp_direct = 0.0
    cy.sample_clamp_indirect = 0.0
    sc.render.threads_mode = "FIXED"
    sc.render.threads = THREADS
    bk = sc.render.bake
    bk.target = "IMAGE_TEXTURES"
    bk.use_selected_to_active = False
    bk.use_clear = False
    bk.margin = 0
    image = bpy.data.images.new("AO", SIZE, SIZE, alpha=True, float_buffer=True)
    image.colorspace_settings.name = "Non-Color"
    mat = bpy.data.materials.new("AOBake")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = AO_SAMPLES
    ao.inside = False
    ao.only_local = False
    ao.inputs["Distance"].default_value = distance
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = image
    nt.nodes.active = tex
    nt.links.new(ao.outputs["AO"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    core.data.materials.append(mat)
    image.pixels.foreach_set(np.full(SIZE * SIZE * 4, -1.0, dtype=np.float32))
    for ob in bpy.context.scene.objects:
        ob.select_set(ob is core)
    bpy.context.view_layer.objects.active = core
    bpy.ops.object.bake(type="EMIT", margin=0, use_clear=False, target="IMAGE_TEXTURES")
    px = np.empty(SIZE * SIZE * 4, dtype=np.float32)
    image.pixels.foreach_get(px)
    a = px.reshape(SIZE, SIZE, 4)[::-1, :, 0].copy()       # row 0 = the top
    covered = a >= 0
    filled = fill(a, covered, GUTTER_FILL_PX)
    if (filled < 0).any():
        raise SystemExit(f"occlusion: {(filled < 0).sum()} texels left empty")
    return np.clip(soften(filled, wrap_rows), 0, 1), float(covered.mean())


def soften(a, wrap_rows):
    """A 3 x 3 binomial filter (the occlusion's sampling grain), wrapping along the repeating axis."""
    p = np.pad(a, ((1, 1), (0, 0)), mode="wrap" if wrap_rows else "edge")
    a = (p[:-2] + 2 * p[1:-1] + p[2:]) / 4
    p = np.pad(a, ((0, 0), (1, 1)), mode="edge" if wrap_rows else "wrap")
    return ((p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]) / 4).astype(np.float32)


def fill(img, covered, iters):
    img, mask = img.copy(), covered.copy()
    h, w = mask.shape
    for _ in range(iters):
        m = np.pad(mask, 1).astype(np.float32)
        v = np.pad(np.where(mask, img, 0), 1)
        s = np.zeros_like(img)
        k = np.zeros_like(img)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                if dy or dx:
                    s += v[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
                    k += m[1 + dy:1 + dy + h, 1 + dx:1 + dx + w]
        new = (~mask) & (k > 0)
        if not new.any():
            break
        img[new] = s[new] / k[new]
        mask |= new
    return img


def write(path: Path, data: bytes) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return dict(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())


def bake_maps(a):
    global BAR_LENGTH_MM
    t0 = time.time()
    recs = records(a.records)
    BAR_LENGTH_MM = float(recs["car/tread/wear-bars"]["length_mm"])
    rep = dict(type=a.type, part=a.part, size=SIZE, records_sha256=hashlib.sha256(a.records.read_bytes()).hexdigest())
    if a.part == "tread":
        R = recs[f"car/tread/{a.type}"]
        t, info = {"passenger": tread_passenger, "light_truck": tread_light_truck, "bus_truck": tread_bus_truck}[a.type](R, SIZE)
        H = (t.D - t.cut).astype(np.float32)
        ps = pt = t.px
        wrap_rows = True
        dist = AO_TREAD_DEPTHS * t.D
        height = H / t.D
        third = (t.cut > VOID_BELOW_MM).astype(np.float32)
        fourth = t.bars
        void = float(third.mean())
        rep.update(info, tread_width_mm=t.W, tile_length_mm=t.L, new_depth_mm=t.D, mm_per_texel=round(t.px, 6), void_ratio=round(void, 4),
                   land_ratio=round(1 - void, 4), wear_bar_texels=int((fourth > 0.5).sum()))
    else:
        R = dict(recs[f"car/sidewall/{a.type}"])
        H, letters, ribs, info = sidewall(R, a.type, SIZE)
        ps, pt = info["mm_per_texel"]
        wrap_rows = False
        dist = AO_SIDEWALL_MM
        height = H / R["relief_range_mm"]
        third, fourth = letters, ribs
        rep.update(info, letter_texels=int((letters > 0.5).sum()))
    log(stage="heights", seconds=round(time.time() - t0, 1))
    nrm = normals(H, ps, pt, wrap_rows)
    t1 = time.time()
    ao, covered = bake_ao(H, ps, pt, wrap_rows, dist)
    log(stage="occlusion", seconds=round(time.time() - t1, 1), covered=round(covered, 5))
    normal_png = png_bytes(to8(nrm * 0.5 + 0.5))
    hao_png = png_bytes(np.stack([to8(height), to8(ao), to8(third), to8(fourth)], axis=-1))
    rep["normal"] = write(a.normal, normal_png)
    rep["hao"] = write(a.hao, hao_png)
    rep.update(ao_distance_mm=round(dist, 3), ao_mean=round(float(ao.mean()), 4), ao_p01=round(float(np.percentile(ao, 1)), 4),
               ao_covered=round(covered, 5), height_mean=round(float(height.mean()), 4),
               normal_tilt_deg_p99=round(float(np.degrees(np.arccos(np.clip(np.percentile(nrm[..., 2], 1), -1, 1)))), 2),
               seconds=round(time.time() - t0, 1))
    a.report.write_text(json.dumps(rep, indent=1) + "\n")
    log(**{k: rep[k] for k in ("type", "part", "seconds")})


# --------------------------------------------------------------------------------------------
# Measuring the fleet's tyres
# --------------------------------------------------------------------------------------------

def slot(raw):
    stem = raw
    if "." in raw:
        nm, tail = raw.rsplit(".", 1)
        if len(tail) >= 3 and tail.isdigit():
            stem = nm
    return stem.split(":")[0].split("@")[0]


def read_glb(path):
    data = path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    doc = json.loads(data[20:20 + jlen])
    off = 20 + jlen
    blen = struct.unpack_from("<I", data, off)[0]
    return data, doc, data[off + 8: off + 8 + blen]


def accessor(doc, blob, i):
    acc = doc["accessors"][i]
    bv = doc["bufferViews"][acc["bufferView"]]
    dt = np.dtype(COMP[acc["componentType"]]).newbyteorder("<")
    k = NCOMP[acc["type"]]
    start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    stride = bv.get("byteStride", 0) or dt.itemsize * k
    count = acc["count"]
    rows = np.frombuffer(blob, dtype=np.uint8, count=stride * (count - 1) + dt.itemsize * k, offset=start)
    rows = np.lib.stride_tricks.as_strided(rows, shape=(count, dt.itemsize * k), strides=(stride, 1)).copy()
    out = rows.view(dt).reshape(count, k).astype(np.float64)
    if acc.get("normalized"):
        out = out / np.iinfo(COMP[acc["componentType"]]).max
    return out


def node_matrix(nd):
    if "matrix" in nd:
        return np.array(nd["matrix"], dtype=np.float64).reshape(4, 4).T
    t = np.array(nd.get("translation", [0.0, 0.0, 0.0]))
    x, y, z, w = (float(v) for v in nd.get("rotation", [0.0, 0.0, 0.0, 1.0]))
    s = np.array(nd.get("scale", [1.0, 1.0, 1.0]))
    r = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])
    m = np.eye(4)
    m[:3, :3] = r * s
    m[:3, 3] = t
    return m


def tyre_corners(path):
    """(the GLB's SHA-256, {wheel: (pivot, corner positions, corner normals, triangle count)}) of a body's tyres."""
    data, doc, blob = read_glb(path)
    scene = doc["scenes"][doc.get("scene", 0)]
    stack = [(i, np.eye(4), -1) for i in scene["nodes"]]
    pivots, parts = {}, {}
    while stack:
        i, parent, wheel = stack.pop()
        nd = doc["nodes"][i]
        world = parent @ node_matrix(nd)
        name = nd.get("name", "")
        if name in WHEELS:
            wheel = WHEELS.index(name)
            pivots[wheel] = world[:3, 3].copy()
        stack.extend((c, world, wheel) for c in nd.get("children", []))
        if "mesh" not in nd or wheel < 0 or abs(np.linalg.det(world[:3, :3])) < 1e-12:
            continue
        nm = np.linalg.inv(world[:3, :3]).T
        for p in doc["meshes"][nd["mesh"]]["primitives"]:
            mat = doc["materials"][p["material"]].get("name", "") if "material" in p else ""
            if slot(mat) not in TYRE_SLOTS:
                continue
            at = p["attributes"]
            v = accessor(doc, blob, at["POSITION"])
            idx = accessor(doc, blob, p["indices"]).reshape(-1).astype(np.int64) if "indices" in p else np.arange(len(v))
            wv = (np.c_[v, np.ones(len(v))] @ world.T)[:, :3]
            nr = accessor(doc, blob, at["NORMAL"]) @ nm.T if "NORMAL" in at else np.zeros_like(wv)
            d = parts.setdefault(wheel, ([], []))
            d[0].append(wv[idx])
            d[1].append(nr[idx])
    out = {}
    for w, (ps, ns) in parts.items():
        if w in pivots:
            out[w] = (pivots[w], np.concatenate(ps), np.concatenate(ns))
    return hashlib.sha256(data).hexdigest(), out


def spans(lo, hi, gap):
    """Merge intervals; the merged intervals separated by more than `gap`."""
    order = np.argsort(lo)
    out = []
    for i in order:
        if out and lo[i] <= out[-1][1] + gap:
            out[-1][1] = max(out[-1][1], hi[i])
        else:
            out.append([lo[i], hi[i]])
    return out


def rolling_max(p, k):
    out = p.copy()
    for s in range(1, k + 1):
        out[s:] = np.maximum(out[s:], p[:-s])
        out[:-s] = np.maximum(out[:-s], p[s:])
    return out


def runs(mask):
    """(first, last) index of each run of True."""
    d = np.diff(np.r_[0, mask.astype(np.int8), 0])
    return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0] - 1))


def measure_tyre(T, side):
    """One tyre's figures from its triangles T (n x 3 corners x 3, metres, from the wheel's pivot): the profile across it
    (per BIN_MM, the highest radius of points sampled on the triangles), the tread band, the modelled grooves (under the land
    beside them by GROOVE_MIN_MM or more) and how much of the land lateral cuts cross."""
    n = TRIANGLE_STEPS
    bary = np.array([(i / n, j / n) for i in range(n + 1) for j in range(n + 1 - i)])
    pts = T[:, 0, None] + bary[None, :, 0, None] * (T[:, 1] - T[:, 0])[:, None] + bary[None, :, 1, None] * (T[:, 2] - T[:, 0])[:, None]
    fn = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    fn /= np.maximum(np.linalg.norm(fn, axis=1, keepdims=True), 1e-15)
    c = T.mean(axis=1)
    rc = np.maximum(np.hypot(c[:, 1], c[:, 2]), 1e-9)
    radial = np.abs(fn[:, 1] * c[:, 1] + fn[:, 2] * c[:, 2]) / rc
    axial = np.abs(fn[:, 0])
    a = (pts[..., 0] * side * 1000.0).ravel()
    r = (np.hypot(pts[..., 1], pts[..., 2]) * 1000.0).ravel()
    rad = np.repeat(radial, pts.shape[1])
    ax = np.repeat(axial, pts.shape[1])
    R, rb = float(r.max()), float(r.min())
    a0 = float(np.floor(a.min()))
    idx = ((a - a0) / BIN_MM).astype(np.int64)
    nb = int(idx.max()) + 1
    P = np.full(nb, -np.inf)
    np.maximum.at(P, idx, r)
    have = np.isfinite(P)
    P[~have] = np.interp(np.nonzero(~have)[0], np.nonzero(have)[0], P[have])
    # The lowest radial-facing corner near the top, a bin (corners, not points inside the triangles: those sag below the
    # surface by up to R (1 - cos(pi / segments)), 2.3 mm on a 32-segment bus tyre).
    ca = (T[..., 0] * side * 1000.0).ravel()
    cr = (np.hypot(T[..., 1], T[..., 2]) * 1000.0).ravel()
    f = (np.repeat(radial, 3) > 0.9) & (cr > R - 25.0)
    floor_r = np.full(nb, np.inf)
    np.minimum.at(floor_r, np.clip(((ca[f] - a0) / BIN_MM).astype(np.int64), 0, nb - 1), cr[f])
    centre = lambda i: a0 + (i + 0.5) * BIN_MM
    env = rolling_max(P, int(round(LAND_WINDOW_MM / BIN_MM)))
    top = int(np.argmax(P))
    inside = env >= R - BAND_DEPTH_MM
    i0 = i1 = top
    while i0 > 0 and inside[i0 - 1]:
        i0 -= 1
    while i1 < nb - 1 and inside[i1 + 1]:
        i1 += 1
    land = P >= R - BAND_DEPTH_MM
    i0 = i0 + int(np.argmax(land[i0:i1 + 1]))
    i1 = i1 - int(np.argmax(land[i0:i1 + 1][::-1]))
    depth = env - P
    grooves = []
    for g0, g1 in runs((depth >= 1.0) & (np.arange(nb) > i0) & (np.arange(nb) < i1)):
        d = depth[g0:g1 + 1]
        if d.max() >= GROOVE_MIN_MM and (g1 - g0 + 1) * BIN_MM >= GROOVE_MIN_WIDTH_MM and g0 > i0 + 1 and g1 < i1 - 1:
            w = d / d.sum()
            grooves.append(dict(centre_mm=round(float((w * centre(np.arange(g0, g1 + 1))).sum()), 2),
                                width_mm=round((g1 - g0 + 1) * BIN_MM, 1), depth_mm=round(float(d.max()), 2)))
    near = np.zeros(nb, bool)
    for g in grooves:
        k = int(round((g["centre_mm"] - a0) / BIN_MM))
        h = int(np.ceil(g["width_mm"] / 2 / BIN_MM)) + 2
        near[max(0, k - h):k + h + 1] = True
    land_bins = (np.arange(nb) >= i0) & (np.arange(nb) <= i1) & (depth < 0.5) & ~near
    cut = land_bins & (P - floor_r >= CUT_DEPTH_MM)
    cut_share = float(cut.sum() / max(1, land_bins.sum()))
    look = "patterned" if cut_share > PATTERN_SHARE or len(grooves) > MAX_RIBBED_GROOVES else ("ribbed" if grooves else "slick")
    # The sidewalls' tops: the highest point on axial-facing triangles, each side of the band.
    sw = ax > 0.7
    mid_a = centre((i0 + i1) / 2)
    shoulders = []
    for keep in (a < mid_a, a >= mid_a):
        m = sw & keep
        shoulders.append(round(float(r[m].max()), 2) if m.any() else round(R, 2))
    return dict(axial_mm=[round(float(a.min()), 2), round(float(a.max()), 2)], band_mm=[round(centre(i0) - BIN_MM / 2, 2), round(centre(i1) + BIN_MM / 2, 2)],
                outer_radius_mm=round(R, 2), bead_radius_mm=round(rb, 2), shoulder_radius_mm=shoulders, grooves=grooves, tread=look,
                cut_share=round(cut_share, 3))


def measure_wheel(pivot, pos, nrm):
    side = 1.0 if pivot[0] >= 0 else -1.0
    tri = (pos - pivot).reshape(-1, 3, 3)
    ta = tri[..., 0] * side
    tyres = []
    for lo, hi in spans(ta.min(axis=1), ta.max(axis=1), DUAL_GAP_M):
        sel = (ta.min(axis=1) >= lo - 1e-9) & (ta.max(axis=1) <= hi + 1e-9)
        tyres.append(measure_tyre(tri[sel], side))
    return dict(pivot_m=[round(float(c), 5) for c in pivot], tyres=tyres)


def measure(a):
    todo = json.loads(a.measure.read_text())
    out = {}
    for e in todo:
        path = Path(e["path"])
        sha, wheels = tyre_corners(path)
        if sha != e["sha256"]:
            raise SystemExit(f"{path}: SHA-256 {sha}, the catalogue says {e['sha256']}")
        with np.errstate(all="ignore"):
            out[e["url"]] = {WHEELS[w][6:]: measure_wheel(*wheels[w]) for w in sorted(wheels)}
        log(measured=e["url"], wheels=len(wheels))
    a.out.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--records", type=Path)
    ap.add_argument("--type", choices=sorted(SIZE_CODES))
    ap.add_argument("--part", choices=["tread", "sidewall"])
    ap.add_argument("--normal", type=Path)
    ap.add_argument("--hao", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--measure", type=Path, help="a JSON list of {url, path, sha256} to measure")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--preview", type=int, help="bake at this size instead of SIZE (a look while designing; never shipped)")
    a = ap.parse_args(argv)
    if a.preview:
        global SIZE, MESH
        SIZE, MESH = a.preview, a.preview // 2
    if a.measure:
        if not a.out:
            ap.error("--measure needs --out")
        measure(a)
        return
    if not all([a.records, a.type, a.part, a.normal, a.hao, a.report]):
        ap.error("--records, --type, --part, --normal, --hao and --report are required to bake")
    bake_maps(a)


if __name__ == "__main__":
    main()
