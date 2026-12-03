"""Build the v1 Golden Gate Park & SF Landmark AAA Hero GLBs (Blender 5.1+ / Cycles).

Usage (headless):
  blender -b --factory-startup --python scripts/assets/build-park-heroes-v1.py -- [name ...] [--renders DIR] [--no-build]

Every hero model is procedurally sculpted in Blender from Golden Gate Park
landmark geometry (`park_buildings.rs`, `conservatory_interior.rs`) and real
botanical / Victorian architectural anatomy — zero imported meshes, zero
downloaded textures, zero external services.

Pipeline per hero:
  * Sculpted 3D mesh in glTF Y-up frame (`X` right, `Y` up, `Z` front;
    Blender receives `(x, -z, y)` so CCW outward winding is preserved on export).
  * Optional Blender Bevel pass for crisp 4K specular edge highlights on timber
    and forged metalwork.
  * Smart UV unwrap + island pack into a single 1024x1024 UV atlas in `[0, 1]`.
  * Cycles float32 bakes of paint ID, object position, normal, Ambient Occlusion
    (grounded or floating depending on hero), and a Bevel curvature edge mask.
  * Per-texel numpy PBR weathering synthesis generating:
      - Albedo (sRGB baseline JPEG)
      - Tangent-space Normal Map derived from per-material micro-height relief
        clamped strictly inside UV islands (Non-Color baseline JPEG)
      - ORM packed map: R = baked AO, G = roughness, B = metalness
        (Non-Color baseline JPEG, matching `eo-render/src/props_lib.rs`).
  * Single shared `body` PBR material so `props_lib.rs` and custom GLB loaders
    read all three maps cleanly on material index 0.
  * GLB re-read verification (valid glTF 2.0 header, baseline JPEG check, UV
    bounds, triangle count, exact `dimensionsM` & `boundsM`) + SHA-256 entry in
    `public/assets/park-heroes/park-heroes-v1.provenance.json`.
"""

import bpy
import hashlib
import json
import math
import os
import struct
import sys
import zlib

import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_DIR = os.path.join(ROOT, 'public', 'assets', 'park-heroes')
PROVENANCE_PATH = os.path.join(OUT_DIR, 'park-heroes-v1.provenance.json')

ATLAS_PX = 1024
JPEG_QUALITY = 90
BAKE_MARGIN = 8
SHARP_ANGLE = math.radians(42.0)
TAU = math.tau
PI = math.pi


# ============================================================================ paint palette
# sRGB hex base colour, roughness, metalness, and procedural PBR relief / weathering traits:
#   mottle  broad surface tone variation       grain   micro-fiber/grain relief (normal + tone)
#   wood    'radial'|'linear'|'ring' wood      fade    upward-facing sun/moisture bleach
#   wear    convex bevel edge-wear -> wear_col rust    oxidised rust/patina in crevices
#   grime   base-contact darkening             salt    terracotta mineral efflorescence rings
#   vein    botanical cellular/vein micro-bump hammer  forged hammered iron dimples
#   wet     subtle moisture/dew roughness drop
P = dict
PAINTS = {
    # --- Victoria amazonica giant lily pad & lotus blossom ---
    'lily_pad_top':     P(c='#4c7d2b', r=0.40, m=0.0, mottle=0.18, vein=0.65, wet=0.35, wear=0.18, wear_col='#6d973a'),
    'lily_pad_rib':     P(c='#578630', r=0.44, m=0.0, mottle=0.12, vein=0.45, wet=0.28, wear=0.16, wear_col='#6b993d'),
    'lily_rim_outer':   P(c='#612629', r=0.48, m=0.0, mottle=0.22, vein=0.55, wet=0.30, grime=0.25, wear=0.22, wear_col='#7f3e34'),
    'lily_rim_lip':     P(c='#754d2c', r=0.46, m=0.0, mottle=0.16, vein=0.40, wet=0.25),
    'lily_rim_inner':   P(c='#598431', r=0.38, m=0.0, mottle=0.15, vein=0.50, wet=0.35),
    'lily_under':       P(c='#4a2023', r=0.58, m=0.0, mottle=0.18, vein=0.40),
    'lotus_sepal':      P(c='#582d2a', r=0.46, m=0.0, mottle=0.16, vein=0.35, wet=0.25),
    'lotus_petal_out':  P(c='#f2e6df', r=0.44, m=0.0, mottle=0.08, vein=0.45, fade=0.15, wear=0.18, wear_col='#e8b9c6'),
    'lotus_petal_mid':  P(c='#f8f0ea', r=0.42, m=0.0, mottle=0.06, vein=0.40, wear=0.14, wear_col='#f2cdd8'),
    'lotus_petal_in':   P(c='#f4c6d5', r=0.40, m=0.0, mottle=0.08, vein=0.38),
    'lotus_stamen':     P(c='#eab834', r=0.58, m=0.0, mottle=0.14, vein=0.30),
    'lotus_pistil':     P(c='#cf9122', r=0.55, m=0.0, mottle=0.14),

    # --- Historic Dutch & Murphy Windmill oak crown gear & hammered forged-iron collars ---
    'oak_mill':         P(c='#6c4c2f', r=0.78, m=0.0, mottle=0.20, wood='linear', grain=0.75, wear=0.28, wear_col='#8d6b47', grime=0.22),
    'oak_mill_dark':    P(c='#503620', r=0.82, m=0.0, mottle=0.20, wood='linear', grain=0.78, wear=0.25, wear_col='#745437', grime=0.30),
    'oak_cog':          P(c='#87633e', r=0.66, m=0.0, mottle=0.18, wood='linear', grain=0.65, wear=0.38, wear_col='#a9855a'),
    'oak_trunnel':      P(c='#4a321e', r=0.80, m=0.0, mottle=0.15, wood='linear', grain=0.55),
    'forged_iron':      P(c='#2b2e31', r=0.52, m=0.82, mottle=0.16, hammer=0.82, rust=0.22, wear=0.42, wear_col='#7a8086', wear_metal=0.92),
    'forged_bolt':      P(c='#383c40', r=0.44, m=0.86, mottle=0.14, hammer=0.68, rust=0.18, wear=0.52, wear_col='#8f959b', wear_metal=0.95),

    # --- SF Victorian bench & lived-in Conservatory watering clutter ---
    'cast_iron_green':  P(c='#22302a', r=0.56, m=0.42, mottle=0.14, hammer=0.42, rust=0.12, grime=0.42, wear=0.38, wear_col='#5e6863', wear_metal=0.76),
    'redwood_slat':     P(c='#7b492d', r=0.72, m=0.0, mottle=0.18, wood='linear', grain=0.72, fade=0.20, wear=0.28, wear_col='#9c6c4a', grime=0.18),
    'brass_aged':       P(c='#b88b3f', r=0.34, m=0.88, mottle=0.16, hammer=0.25, grime=0.22, wear=0.42, wear_col='#dfc076', wear_metal=0.95),
    'brass_dark':       P(c='#7d5e2b', r=0.44, m=0.84, mottle=0.18, hammer=0.32, grime=0.35, wear=0.35, wear_col='#bd964c', wear_metal=0.92),
    'copper_can':       P(c='#a65a38', r=0.36, m=0.86, mottle=0.18, hammer=0.38, grime=0.28, wear=0.38, wear_col='#d68a62', wear_metal=0.94),
    'valve_red':        P(c='#8c2620', r=0.54, m=0.14, mottle=0.15, rust=0.10, wear=0.42, wear_col='#b89080', wear_metal=0.55),
    'hose_rubber':      P(c='#254732', r=0.64, m=0.0, mottle=0.14, grime=0.35, wet=0.25, wear=0.18, wear_col='#3c5c46'),
    'drain_well':       P(c='#121514', r=0.92, m=0.0, mottle=0.08),

    # --- Wheel-thrown terracotta orchid hero & highland sword-fern cluster ---
    'terracotta_pot':   P(c='#b55b38', r=0.80, m=0.0, mottle=0.18, salt=0.78, grain=0.45, grime=0.42, wear=0.20, wear_col='#cd7d5b'),
    'terracotta_saucer': P(c='#a34f30', r=0.82, m=0.0, mottle=0.18, salt=0.58, grain=0.45, grime=0.55),
    'orchid_bark':      P(c='#38271b', r=0.92, m=0.0, mottle=0.28, grain=0.85),
    'sphagnum_moss':    P(c='#4c6b27', r=0.88, m=0.0, mottle=0.25, vein=0.60),
    'aerial_root':      P(c='#8b9b76', r=0.76, m=0.0, mottle=0.16, grain=0.30),
    'orchid_leaf':      P(c='#2b5a25', r=0.34, m=0.0, mottle=0.14, vein=0.45, wet=0.32),
    'orchid_stem':      P(c='#3b6127', r=0.52, m=0.0, mottle=0.12),
    'bamboo_stake':     P(c='#8c794c', r=0.68, m=0.0, mottle=0.16, wood='linear', grain=0.45),
    'orchid_petal':     P(c='#f6eef3', r=0.38, m=0.0, mottle=0.06, vein=0.35, wear=0.12, wear_col='#ebd0df'),
    'orchid_sepal':     P(c='#f0e0ea', r=0.40, m=0.0, mottle=0.06, vein=0.35),
    'orchid_lip':       P(c='#b82664', r=0.36, m=0.0, mottle=0.10, vein=0.30, wear=0.18, wear_col='#de528b'),
    'orchid_throat':    P(c='#e8b338', r=0.42, m=0.0, mottle=0.14, vein=0.25),
    'orchid_bud':       P(c='#d69eb8', r=0.44, m=0.0, mottle=0.08),
    'plaque_face':      P(c='#473a25', r=0.48, m=0.72, mottle=0.16, hammer=0.22, wear=0.35, wear_col='#a98544', wear_metal=0.88),

    'fern_rhizome':     P(c='#3d2c1e', r=0.92, m=0.0, mottle=0.26, grain=0.80),
    'fern_rachis':      P(c='#365423', r=0.56, m=0.0, mottle=0.14, grain=0.30),
    'fern_young':       P(c='#679a33', r=0.46, m=0.0, mottle=0.14, vein=0.55, wet=0.25),
    'fern_mid':         P(c='#3c722a', r=0.48, m=0.0, mottle=0.16, vein=0.60, wet=0.28),
    'fern_outer':       P(c='#285222', r=0.52, m=0.0, mottle=0.18, vein=0.60, wet=0.24),
    'fern_fiddlehead':  P(c='#7cab3c', r=0.56, m=0.0, mottle=0.16, grain=0.35),
}


def lin(hexstr):
    h = hexstr.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c])


def to_srgb8(x):
    x = np.clip(x, 0.0, 1.0)
    s = np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)
    return np.clip(np.round(s * 255.0), 0, 255).astype(np.uint8)


# ============================================================================ modelling kit
# Works in glTF Y-up space (`X` right, `Y` up, `Z` front). Blender gets `(x, -z, y)`,
# which is a proper rotation (+1 determinant), preserving CCW outward winding.

def V3(x, y=None, z=None):
    return Vector(x) if y is None else Vector((x, y, z))


class Mesh:
    def __init__(self):
        self.v = []
        self.f = []
        self.p = []

    def vert(self, p):
        self.v.append((float(p[0]), float(p[1]), float(p[2])))
        return len(self.v) - 1

    def face(self, idx, paint):
        assert paint in PAINTS, f'unknown paint {paint}'
        self.f.append(tuple(idx))
        self.p.append(paint)

    def mark(self):
        return (len(self.v), len(self.f))

    def apply(self, mark, mat):
        for i in range(mark[0], len(self.v)):
            self.v[i] = tuple(mat @ Vector(self.v[i]))

    def place(self, mark, at=(0, 0, 0), axis=None, q=None, scale=None):
        m = Matrix.Identity(4)
        if scale is not None:
            m = Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        if axis is not None:
            m = Vector((0, 1, 0)).rotation_difference(Vector(axis).normalized()).to_matrix().to_4x4() @ m
        if q is not None:
            m = q.to_matrix().to_4x4() @ m
        m = Matrix.Translation(Vector(at)) @ m
        self.apply(mark, m)

    def newell(self, idx):
        n = Vector((0.0, 0.0, 0.0))
        for a, b in zip(idx, idx[1:] + idx[:1]):
            pa, pb = self.v[a], self.v[b]
            n.x += (pa[1] - pb[1]) * (pa[2] + pb[2])
            n.y += (pa[2] - pb[2]) * (pa[0] + pb[0])
            n.z += (pa[0] - pb[0]) * (pa[1] + pb[1])
        return n

    def centroid(self, idx):
        c = Vector((0.0, 0.0, 0.0))
        for i in idx:
            c += Vector(self.v[i])
        return c / len(idx)

    def reverse(self, fi):
        self.f[fi] = tuple(reversed(self.f[fi]))

    def orient_from(self, f0, inside):
        inside_v = Vector(inside)
        for fi in range(f0, len(self.f)):
            if self.newell(list(self.f[fi])).dot(self.centroid(self.f[fi]) - inside_v) < 0:
                self.reverse(fi)

    def orient_cap(self, fi, outward):
        if self.newell(list(self.f[fi])).dot(Vector(outward)) < 0:
            self.reverse(fi)


def _bridge(m, rings, centres, paint, closed=True):
    f0 = len(m.f)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        n = len(a)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            q = []
            for x in (a[i], b[i], b[j], a[j]):
                if x not in q:
                    q.append(x)
            if len(q) >= 3:
                m.face(q, paint)
    score = 0.0
    for fi in range(f0, len(m.f)):
        idx = m.f[fi]
        nrm = m.newell(list(idx))
        c = m.centroid(idx)
        k = min(range(len(centres)), key=lambda kk: (Vector(centres[kk]) - c).length)
        r = c - Vector(centres[k])
        if nrm.length > 1e-12 and r.length > 1e-9:
            score += nrm.normalized().dot(r.normalized()) * nrm.length
    if score < 0:
        for fi in range(f0, len(m.f)):
            m.reverse(fi)
    return f0


def lathe(m, prof, sides, paint, at=(0, 0, 0), axis=None, shape=None, phase=0.0, caps=(True, True), q=None):
    mk = m.mark()
    rings, centres = [], []
    for (r, y) in prof:
        if r <= 1e-7:
            i = m.vert((0.0, y, 0.0))
            rings.append([i] * sides)
        else:
            ring = []
            for s in range(sides):
                a = phase + TAU * s / sides
                f = shape(a) if shape else 1.0
                ring.append(m.vert((r * f * math.cos(a), y, r * f * math.sin(a))))
            rings.append(ring)
        centres.append((0.0, y, 0.0))
    _bridge(m, rings, centres, paint)
    if caps[0] and prof[0][0] > 1e-7:
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    if caps[1] and prof[-1][0] > 1e-7:
        m.face(list(rings[-1]), paint)
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
    m.place(mk, at=at, axis=axis, q=q)
    return mk


def sweep(m, pts, radii, sides, paint, caps=True, closed_loop=False, squash=None):
    pts = [Vector(p) for p in pts]
    n = len(pts)
    rad = lambda i: radii[min(i, len(radii) - 1)]

    def tan(i):
        if closed_loop:
            d = pts[(i + 1) % n] - pts[(i - 1) % n]
        else:
            d = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
        return d.normalized() if d.length > 1e-9 else Vector((0, 1, 0))

    t0 = tan(0)
    ref = Vector((0, 1, 0)) if abs(t0.y) < 0.9 else Vector((1, 0, 0))
    nrm = t0.cross(ref).normalized()
    prev = t0
    rings, centres = [], []
    for i in range(n):
        t = tan(i)
        nrm = (prev.rotation_difference(t) @ nrm).normalized()
        prev = t
        b = t.cross(nrm)
        ring = []
        for j in range(sides):
            a = TAU * j / sides
            d = nrm * (math.cos(a) * (squash or 1.0)) + b * math.sin(a)
            ring.append(m.vert(pts[i] + d * rad(i)))
        rings.append(ring)
        centres.append(tuple(pts[i]))
    if closed_loop:
        rings.append(rings[0])
        centres.append(centres[0])
    _bridge(m, rings, centres, paint)
    if caps and not closed_loop:
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, -tan(0))
        m.face(list(rings[n - 1]), paint)
        m.orient_cap(len(m.f) - 1, tan(n - 1))


def sweep_rect(m, pts, w, t, paint, caps=True, up_hint=(1, 0, 0)):
    """Sweep a chamfered rectangular bar (width `w` along `up_hint`, thickness `t`) along a 3D curve."""
    pts = [Vector(p) for p in pts]
    n = len(pts)
    up_v = Vector(up_hint).normalized()

    def tan(i):
        d = pts[min(i + 1, n - 1)] - pts[max(i - 1, 0)]
        return d.normalized() if d.length > 1e-9 else Vector((0, 1, 0))

    # Octagonal beveled rectangle cross section (8 verts) for crisp specular catch
    hw, ht = w * 0.5, t * 0.5
    c = min(hw, ht) * 0.24
    sec = [
        (hw - c, ht), (hw, ht - c), (hw, -ht + c), (hw - c, -ht),
        (-hw + c, -ht), (-hw, -ht + c), (-hw, ht - c), (-hw + c, ht),
    ]
    rings, centres = [], []
    for i in range(n):
        tg = tan(i)
        u = up_v - tg * up_v.dot(tg)
        if u.length < 1e-5:
            u = Vector((0, 0, 1)) - tg * tg.z
        u.normalize()
        v = tg.cross(u).normalized()
        rings.append([m.vert(pts[i] + u * sx + v * sy) for (sx, sy) in sec])
        centres.append(tuple(pts[i]))
    _bridge(m, rings, centres, paint)
    if caps:
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, -tan(0))
        m.face(list(rings[-1]), paint)
        m.orient_cap(len(m.f) - 1, tan(n - 1))


def box(m, mn, mx, paint, q=None, pivot=None):
    mn, mx = Vector(mn), Vector(mx)
    c = (mn + mx) / 2
    mk = m.mark()
    ids = [m.vert((mx.x if k & 1 else mn.x, mx.y if k & 2 else mn.y, mx.z if k & 4 else mn.z)) for k in range(8)]
    f0 = len(m.f)
    for quad in ((1, 3, 7, 5), (4, 6, 2, 0), (2, 6, 7, 3), (0, 1, 5, 4), (4, 5, 7, 6), (0, 2, 3, 1)):
        m.face([ids[i] for i in quad], paint)
    m.orient_from(f0, c)
    if q is not None:
        pv = Vector(pivot) if pivot is not None else c
        m.apply(mk, Matrix.Translation(pv) @ q.to_matrix().to_4x4() @ Matrix.Translation(-pv))
    return mk


def cube(m, c, size, paint, q=None):
    c, size = Vector(c), Vector(size)
    return box(m, c - size / 2, c + size / 2, paint, q=q, pivot=c)


def bar(m, p0, p1, w, t, paint):
    p0, p1 = Vector(p0), Vector(p1)
    d = p1 - p0
    L = d.length
    if L < 1e-6:
        return None
    mk = m.mark()
    box(m, (-w / 2, 0, -t / 2), (w / 2, L, t / 2), paint)
    q = Vector((0, 1, 0)).rotation_difference(d.normalized())
    m.place(mk, at=p0, q=q)
    return mk


def bez(p, k):
    p = [Vector(x) for x in p]
    out = []
    for i in range(k + 1):
        t = i / k
        u = 1.0 - t
        out.append(p[0] * (u ** 3) + p[1] * (3 * u * u * t) + p[2] * (3 * u * t * t) + p[3] * (t ** 3))
    return out


def hex_bolt(m, center, axis, head_r, head_h, paint, washer_r=None, washer_h=0.008):
    """Chamfered 6-sided forged hex bolt head + optional washer."""
    ax = Vector(axis).normalized()
    prof = [
        (head_r * 1.0, 0.0),
        (head_r * 1.0, head_h * 0.72),
        (head_r * 0.78, head_h),
    ]
    lathe(m, prof, 6, paint, at=center, axis=ax)
    if washer_r is not None:
        w_at = Vector(center) - ax * washer_h
        lathe(m, [(washer_r, 0.0), (washer_r, washer_h)], 8, paint, at=w_at, axis=ax)


def thick_blade(m, fn, nu, nv, half_thick, paint_top, paint_bot=None):
    """Build a solid 3D curved botanical leaf / petal blade with real thickness (no paper-thin culling!).
    `fn(u, v)` returns `(pos, normal)` for `u in [0,1]` (length) and `v in [-1,1]` (across width).
    Closes cleanly around the perimeter with zero degenerate edges."""
    if paint_bot is None:
        paint_bot = paint_top
    top = [[None] * (nv + 1) for _ in range(nu + 1)]
    bot = [[None] * (nv + 1) for _ in range(nu + 1)]
    for i in range(nu + 1):
        u = i / nu
        # Taper thickness softly toward base and tip
        tk_u = half_thick * (0.35 + 0.65 * math.sin(PI * min(max(u, 0.02), 0.98)) ** 0.5)
        for j in range(nv + 1):
            v = -1.0 + 2.0 * j / nv
            p, n = fn(u, v)
            p = Vector(p)
            n = Vector(n).normalized()
            # Pinch thickness slightly at margins for realistic leaf edge
            edge_k = 0.28 + 0.72 * (1.0 - v * v)
            off = n * (tk_u * edge_k)
            top[i][j] = m.vert(p + off)
            bot[i][j] = m.vert(p - off)
    for i in range(nu):
        for j in range(nv):
            p_m, n_m = fn((i + 0.5) / nu, -1.0 + 2.0 * (j + 0.5) / nv)
            n_m = Vector(n_m).normalized()
            m.face([top[i][j], top[i + 1][j], top[i + 1][j + 1], top[i][j + 1]], paint_top)
            m.orient_cap(len(m.f) - 1, n_m)
            m.face([bot[i][j], bot[i][j + 1], bot[i + 1][j + 1], bot[i + 1][j]], paint_bot)
            m.orient_cap(len(m.f) - 1, -n_m)
    # Stitch outer edges so the blade is a closed manifold solid
    for i in range(nu):
        m.face([bot[i][0], bot[i + 1][0], top[i + 1][0], top[i][0]], paint_top)
        m.face([top[i][nv], top[i + 1][nv], bot[i + 1][nv], bot[i][nv]], paint_top)
    for j in range(nv):
        m.face([bot[0][j], top[0][j], top[0][j + 1], bot[0][j + 1]], paint_top)
        m.face([top[nu][j], bot[nu][j], bot[nu][j + 1], top[nu][j + 1]], paint_top)


# ============================================================================ 1. VICTORIA LILY PAD

def build_victoria_lily_pad(m):
    """Sculpted organic Victoria amazonica giant platter (`~1.00 m` dia, pivot at waterline center).
    Features 48-sector undulating rim, 16 primary + forked radial ribs, quilted lamina cushions,
    crimson-bronze exterior rim wall, olive interior wall, rolled lip, and 2 opposing drainage notches."""
    n_az = 48
    n_rad = 6
    base_r = 0.495
    rim_h_base = 0.082
    rim_thick = 0.015

    def edge_radius(a):
        return base_r * (1.0 + 0.016 * math.sin(3.0 * a + 0.4) + 0.011 * math.cos(5.0 * a - 0.8) + 0.006 * math.sin(8.0 * a))

    def notch_factor(a):
        # Two authentic opposing rainwater drainage notches near a = 0 and a = PI
        d0 = abs(((a + PI) % TAU) - PI)
        d1 = abs(((a) % TAU) - PI)
        d = min(d0, d1)
        if d < 0.16:
            t = d / 0.16
            return 0.20 + 0.80 * (t * t * (3.0 - 2.0 * t))
        return 1.0

    def pad_y(r_frac, a):
        # Subtle radial dome + organic inter-vein quilted cushion puffing between the 16 primary ribs
        quilt = 0.0052 * (math.sin(8.0 * a) ** 2) * math.sin(PI * r_frac)
        wave = 0.0028 * math.sin(3.0 * a + 0.6) * r_frac
        hub = 0.0055 * (1.0 - r_frac) ** 2
        return 0.006 + hub + quilt + wave

    # Central top hub & radial concentric rings
    top_ctr = m.vert((0.0, pad_y(0.0, 0.0) + 0.004, 0.0))
    bot_ctr = m.vert((0.0, -0.014, 0.0))
    top_rings = []
    bot_rings = []
    for k in range(1, n_rad + 1):
        rf = k / n_rad
        tr, br = [], []
        for s in range(n_az):
            a = TAU * s / n_az
            r = edge_radius(a) * (0.978 if k == n_rad else rf * 0.978)
            x, z = r * math.cos(a), r * math.sin(a)
            tr.append(m.vert((x, pad_y(rf, a), z)))
            br.append(m.vert((x, -0.012 + 0.009 * rf, z)))
        top_rings.append(tr)
        bot_rings.append(br)

    # Top lamina faces
    for s in range(n_az):
        sn = (s + 1) % n_az
        m.face([top_ctr, top_rings[0][sn], top_rings[0][s]], 'lily_pad_top')
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
        m.face([bot_ctr, bot_rings[0][s], bot_rings[0][sn]], 'lily_under')
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    for k in range(n_rad - 1):
        for s in range(n_az):
            sn = (s + 1) % n_az
            m.face([top_rings[k][s], top_rings[k][sn], top_rings[k + 1][sn], top_rings[k + 1][s]], 'lily_pad_top')
            m.orient_cap(len(m.f) - 1, (0, 1, 0))
            m.face([bot_rings[k][s], bot_rings[k + 1][s], bot_rings[k + 1][sn], bot_rings[k][sn]], 'lily_under')
            m.orient_cap(len(m.f) - 1, (0, -1, 0))

    # Sculpted upturned two-tone platter rim wall (inner olive wall + rolled lip + fluted crimson exterior)
    in_bot = top_rings[-1]
    in_mid, in_top, lip_mid, out_top, out_mid, out_bot = [], [], [], [], [], []
    for s in range(n_az):
        a = TAU * s / n_az
        er = edge_radius(a)
        nf = notch_factor(a)
        rh = rim_h_base * (0.93 + 0.14 * math.sin(4.0 * a + 0.5) * 0.5 + 0.08 * math.cos(7.0 * a)) * nf
        y0 = pad_y(1.0, a)
        r_in = er * 0.978
        r_out = er + rim_thick * (0.85 + 0.25 * (math.sin(24.0 * a) * 0.5 + 0.5))
        cs, sn_a = math.cos(a), math.sin(a)
        in_mid.append(m.vert(((r_in + 0.002) * cs, y0 + rh * 0.55, (r_in + 0.002) * sn_a)))
        in_top.append(m.vert(((r_in + 0.004) * cs, y0 + rh * 0.94, (r_in + 0.004) * sn_a)))
        lip_mid.append(m.vert(((0.5 * (r_in + r_out) + 0.002) * cs, y0 + rh + 0.004, (0.5 * (r_in + r_out) + 0.002) * sn_a)))
        out_top.append(m.vert(((r_out + 0.004) * cs, y0 + rh * 0.92, (r_out + 0.004) * sn_a)))
        out_mid.append(m.vert(((r_out + 0.002) * cs, y0 + rh * 0.45, (r_out + 0.002) * sn_a)))
        out_bot.append(m.vert(((r_out - 0.003) * cs, -0.004, (r_out - 0.003) * sn_a)))

    for s in range(n_az):
        sn = (s + 1) % n_az
        a_mid = TAU * (s + 0.5) / n_az
        rad_out = (math.cos(a_mid), 0.0, math.sin(a_mid))
        rad_in = (-rad_out[0], 0.15, -rad_out[2])
        # Inner olive wall
        for r0, r1 in ((in_bot, in_mid), (in_mid, in_top)):
            m.face([r0[s], r0[sn], r1[sn], r1[s]], 'lily_rim_inner')
            m.orient_cap(len(m.f) - 1, rad_in)
        # Rolled top rim lip
        for r0, r1 in ((in_top, lip_mid), (lip_mid, out_top)):
            m.face([r0[s], r0[sn], r1[sn], r1[s]], 'lily_rim_lip')
            m.orient_cap(len(m.f) - 1, (0, 1, 0))
        # Crimson-bronze exterior wall
        for r0, r1 in ((out_top, out_mid), (out_mid, out_bot)):
            m.face([r0[s], r0[sn], r1[sn], r1[s]], 'lily_rim_outer')
            m.orient_cap(len(m.f) - 1, rad_out)
        # Join exterior base to underside ring
        m.face([out_bot[s], bot_rings[-1][s], bot_rings[-1][sn], out_bot[sn]], 'lily_under')
        m.orient_cap(len(m.f) - 1, (0, -1, 0))

    # 16 Delicate semi-recessed primary radial venation ribs + fine Y-forks + 2 concentric vein rings
    for r_idx in range(16):
        a = TAU * r_idx / 16.0
        er = edge_radius(a) * 0.968
        pts = []
        rads = []
        for k in range(7):
            rf = k / 6.0
            r = er * rf
            pts.append((r * math.cos(a), pad_y(rf, a) + 0.0014 * (1.0 - 0.45 * rf), r * math.sin(a)))
            rads.append(0.0038 * (1.0 - 0.62 * rf) + 0.0012)
        sweep(m, pts, rads, 5, 'lily_pad_rib', caps=True, squash=1.75)
        # Forked secondary vein branching organically at r = 0.54
        for side in (-1.0, 1.0):
            a_branch = a + side * (TAU / 44.0)
            f_pts = []
            f_rads = []
            for k in range(4):
                t = k / 3.0
                rf = 0.52 + 0.44 * t
                ang = a + (a_branch - a) * (t ** 0.85)
                r = edge_radius(ang) * 0.965 * rf
                f_pts.append((r * math.cos(ang), pad_y(rf, ang) + 0.0009 * (1.0 - 0.35 * t), r * math.sin(ang)))
                f_rads.append(0.0020 * (1.0 - 0.45 * t))
            sweep(m, f_pts, f_rads, 4, 'lily_pad_rib', caps=True, squash=1.6)

    for ring_rf, ring_r in ((0.42, 0.0016), (0.74, 0.0014)):
        c_pts = []
        for s in range(32):
            a = TAU * s / 32.0
            r = edge_radius(a) * 0.968 * ring_rf
            c_pts.append((r * math.cos(a), pad_y(ring_rf, a) + 0.0008, r * math.sin(a)))
        sweep(m, c_pts, [ring_r], 4, 'lily_pad_rib', caps=False, closed_loop=True, squash=1.6)


# ============================================================================ 2. VICTORIA LILY FLOWER

def build_victoria_lily_flower(m):
    """Sculpted layered tropical water-lily / Victoria amazonica blossom (`~0.24 m` dia, pivot at waterline)."""
    # Submerged rounded calyx base
    lathe(m, [(0.0, -0.008), (0.028, -0.002), (0.036, 0.014), (0.024, 0.026)], 14, 'lotus_sepal')

    def add_petal(ang, length, width, elev_start, elev_tip, cup, curl, y0, paint_top, paint_bot):
        cs, sn = math.cos(ang), math.sin(ang)
        rad_dir = Vector((cs, 0.0, sn))
        lat_dir = Vector((-sn, 0.0, cs))

        def pfn(u, v):
            # Lush rounded tropical lotus petal envelope (tapered base, broad cupped belly, soft oval tip)
            w_env = math.sin(PI * (u ** 0.68)) ** 0.68
            w_val = width * 0.5 * w_env * v
            # Arching longitudinal profile
            s_rad = length * u * math.cos(elev_start * (1.0 - u) + elev_tip * u)
            s_up = length * (math.sin(elev_start) * u + (math.sin(elev_tip) - math.sin(elev_start)) * (u * u * 0.85))
            # Cupping across petal width + subtle tip reflex curl
            s_cup = cup * (v * v) * w_env + curl * (u ** 3)
            pos = Vector((0.0, y0, 0.0)) + rad_dir * (0.015 + s_rad) + lat_dir * w_val + Vector((0.0, s_up + s_cup, 0.0))
            # Outward/upward petal normal
            nrm = Vector((-cs * math.sin(elev_start + 0.4 * u), math.cos(elev_start * 0.6), -sn * math.sin(elev_start + 0.4 * u))) + lat_dir * (-v * 0.35)
            return pos, nrm.normalized()

        thick_blade(m, pfn, 8, 4, 0.0022, paint_top, paint_bot)

    # 4 reflexed bronze-maroon outer sepals resting on waterline
    for k in range(4):
        a = k * TAU / 4.0 + 0.25
        add_petal(a, 0.112, 0.044, 0.12, -0.04, 0.006, -0.008, 0.006, 'lotus_sepal', 'lotus_sepal')

    # Tier 1: 12 broad open ivory-cream outer petals
    for k in range(12):
        a = k * TAU / 12.0 + 0.08 * math.sin(k * 2.1)
        add_petal(a, 0.110 + 0.006 * (k % 2), 0.042, 0.26, 0.14, 0.011, -0.005, 0.010, 'lotus_petal_out', 'lotus_petal_out')

    # Tier 2: 12 gracefully cupped mid petals rising at ~45 deg
    for k in range(12):
        a = (k + 0.5) * TAU / 12.0 + 0.06 * math.cos(k * 1.7)
        add_petal(a, 0.096, 0.038, 0.58, 0.48, 0.013, 0.003, 0.014, 'lotus_petal_mid', 'lotus_petal_out')

    # Tier 3: 10 upright blush-rose chalice inner petals curving inward around the stamen heart
    for k in range(10):
        a = k * TAU / 10.0 + 0.18
        add_petal(a, 0.076, 0.032, 0.94, 1.06, 0.012, 0.007, 0.018, 'lotus_petal_in', 'lotus_petal_mid')

    # Central ribbed golden-amber stigma dome + 40 delicate slender inward-curving stamen filaments!
    lathe(m, [
        (0.0, 0.016), (0.020, 0.022), (0.024, 0.036), (0.019, 0.045), (0.011, 0.043), (0.0, 0.041),
    ], 16, 'lotus_pistil')
    for k in range(40):
        tier = k % 2
        a = k * TAU / 40.0 + 0.11 * tier
        cs, sn = math.cos(a), math.sin(a)
        r0 = 0.015 + 0.007 * tier
        r_mid = 0.024 + 0.010 * tier
        r_tip = 0.016 + 0.007 * tier
        h = 0.046 + 0.008 * (1 - tier) + 0.004 * math.sin(k * 2.7)
        pts = bez([
            (r0 * cs, 0.022, r0 * sn),
            (r_mid * cs, 0.022 + h * 0.42, r_mid * sn),
            ((r_mid + 0.002) * cs, 0.022 + h * 0.80, (r_mid + 0.002) * sn),
            (r_tip * cs, 0.022 + h, r_tip * sn),
        ], 5)
        sweep(m, pts, [0.0012, 0.0010, 0.0009, 0.0011, 0.0014, 0.0007], 6, 'lotus_stamen', caps=True)


# ============================================================================ 3. WINDMILL CROWN GEAR

def build_windmill_crown_gear(m):
    """Chamfered historic oak 48-cog crown gearwheel (`r_gear = 1.24 m`, bore `r = 0.215 m`, pivot at center).
    Matches Dutch Windmill `park_buildings.rs` (`r_gear=1.24`, `r_shaft=0.22`) to the millimeter; Murphy scales XZ 0.8871."""
    r_bore = 0.215
    r_hub = 0.355
    r_in = 1.030
    r_out = 1.240
    rim_h = 0.195

    # 1. Octagonal mortised oak hub clasp around the drive shaft (`y in [-0.18, +0.18]`)
    hub_h = 0.36
    lathe(m, [
        (r_bore, -hub_h * 0.5),
        (r_hub * 0.90, -hub_h * 0.5),
        (r_hub, -hub_h * 0.42),
        (r_hub, hub_h * 0.42),
        (r_hub * 0.90, hub_h * 0.5),
        (r_bore, hub_h * 0.5),
    ], 8, 'oak_mill_dark', phase=PI / 8.0, caps=(False, False))
    # Twin forged-iron hub binding bands + clamping ears + hex bolts
    for by in (-0.125, 0.125):
        lathe(m, [
            (r_hub - 0.005, by - 0.026),
            (r_hub + 0.018, by - 0.022),
            (r_hub + 0.018, by + 0.022),
            (r_hub - 0.005, by + 0.026),
        ], 16, 'forged_iron', caps=(False, False))
        for side in (-1.0, 1.0):
            cube(m, (side * (r_hub + 0.032), by, 0.0), (0.048, 0.042, 0.042), 'forged_iron')
            hex_bolt(m, (side * (r_hub + 0.036), by, 0.024), (0, 0, 1), 0.014, 0.012, 'forged_bolt')
            hex_bolt(m, (side * (r_hub + 0.036), by, -0.024), (0, 0, -1), 0.014, 0.012, 'forged_bolt')

    # 2. Segmented chamfered circular oak felloe rim (48 smooth sectors, beveled top/bottom edges)
    n_seg = 48
    bev = 0.014
    hy = rim_h * 0.5
    prof_rim = [
        (r_in + bev, -hy),
        (r_out - bev, -hy),
        (r_out, -hy + bev),
        (r_out, hy - bev),
        (r_out - bev, hy),
        (r_in + bev, hy),
        (r_in, hy - bev),
        (r_in, -hy + bev),
    ]
    rings, centres = [], []
    for s in range(n_seg):
        a = TAU * s / n_seg
        cs, sn = math.cos(a), math.sin(a)
        # Subtle recessed scarf-joint shadow seam every 6 sectors (8 oak felloe segments)
        seam = 0.004 if (s % 6 == 0) else 0.0
        ring = []
        for (pr, py) in prof_rim:
            # Move slightly inward on seam rings for visible felloe joinery
            rr = pr + (seam if pr < 1.12 else -seam)
            yy = py * (1.0 - seam * 3.0)
            ring.append(m.vert((rr * cs, yy, rr * sn)))
        rings.append(ring)
        centres.append((1.135 * cs, 0.0, 1.135 * sn))
    rings.append(rings[0])
    centres.append(centres[0])
    # Bridge around loop (note: each ring is a closed cross-section, bridge consecutive stations)
    for s in range(n_seg):
        ra, rb = rings[s], rings[s + 1]
        a_mid = TAU * (s + 0.5) / n_seg
        c_mid = Vector((1.135 * math.cos(a_mid), 0.0, 1.135 * math.sin(a_mid)))
        f0 = len(m.f)
        for k in range(len(prof_rim)):
            kn = (k + 1) % len(prof_rim)
            m.face([ra[k], ra[kn], rb[kn], rb[k]], 'oak_mill')
        m.orient_from(f0, c_mid)

    # 3. Eight forged-iron splice plates w/ hex bolts straddling the 8 felloe segment joints
    for j in range(8):
        a = TAU * j / 8.0
        q = Quaternion(Vector((0, 1, 0)), -a)
        for sy in (-1.0, 1.0):
            # Curved-tangent splice bar centered on felloe joint
            mk = box(m, (1.055, sy * (hy + 0.008) - 0.007, -0.105),
                     (1.215, sy * (hy + 0.008) + 0.007, 0.105), 'forged_iron')
            m.place(mk, q=q)
            for bx in (1.095, 1.175):
                for bz in (-0.068, 0.068):
                    bp = q @ Vector((bx, sy * (hy + 0.015), bz))
                    hex_bolt(m, bp, (0, sy, 0), 0.013, 0.011, 'forged_bolt')

    # 4. Eight heavy chamfered radial oak compass arms/spokes + diagonal brace cheeks + wooden trunnels
    for k in range(8):
        a = (k + 0.5) * TAU / 8.0
        q = Quaternion(Vector((0, 1, 0)), -a)
        # Main spoke arm (`r = 0.31..1.045`, chamfered oct cross section via sweep_rect)
        mk = m.mark()
        sweep_rect(m, [(0.31, 0.0, 0.0), (1.045, 0.0, 0.0)], 0.115, 0.125, 'oak_mill', up_hint=(0, 1, 0))
        # Twin angled oak stiffening brackets where spoke meets rim felloe
        for side in (-1.0, 1.0):
            bar(m, (0.76, 0.0, side * 0.045), (1.03, 0.0, side * 0.18), 0.062, 0.072, 'oak_mill_dark')
        # Protruding oak mortise trunnel pegs locking spoke into hub & rim
        for tx in (0.38, 0.99):
            lathe(m, [(0.016, -0.088), (0.016, 0.088)], 8, 'oak_trunnel', at=(tx, 0.0, 0.0))
        m.place(mk, q=q)

    # 5. 48 Individually Sculpted Tapered Oak Crown/Spur Peg Cogs around outer rim!
    # Classic Dutch windmill face-and-spur cogs: tapered wooden drive teeth projecting radially
    # from the outer rim (`r = 1.23..1.345`) AND upper crown drive cogs projecting upward (`y = +0.095..+0.205`)!
    n_cogs = 48
    for i in range(n_cogs):
        a = (i + 0.5) * TAU / n_cogs
        q = Quaternion(Vector((0, 1, 0)), -a)
        # Sculpted tapered crown tooth rising from top of felloe rim (drives horizontal lantern pinion)
        mk = m.mark()
        # Base tenon collar seated into rim
        box(m, (1.105, hy - 0.005, -0.025), (1.175, hy + 0.016, 0.025), 'oak_mill_dark')
        # Tapered involute-profile wooden cog tooth (narrower at crest with beveled shoulder)
        b_ring = [m.vert((x, hy + 0.014, z)) for (x, z) in [(1.108, -0.024), (1.172, -0.024), (1.172, 0.024), (1.108, 0.024)]]
        m_ring = [m.vert((x, hy + 0.072, z)) for (x, z) in [(1.112, -0.021), (1.168, -0.021), (1.168, 0.021), (1.112, 0.021)]]
        t_ring = [m.vert((x, hy + 0.116, z)) for (x, z) in [(1.120, -0.012), (1.160, -0.012), (1.160, 0.012), (1.120, 0.012)]]
        _bridge(m, [b_ring, m_ring, t_ring], [(1.14, hy + 0.014, 0), (1.14, hy + 0.072, 0), (1.14, hy + 0.116, 0)], 'oak_cog')
        m.face(list(t_ring), 'oak_cog')
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
        # Protruding square wooden shank & iron pin under the felloe rim (authentic mortised cog!)
        box(m, (1.122, -hy - 0.032, -0.015), (1.158, -hy + 0.005, 0.015), 'oak_trunnel')
        # Subtle outer spur cog lug projecting radially on outer rim for bold dramatic 3D gear silhouette
        if i % 2 == 0:
            sb = [m.vert((r_out - 0.004, y, z)) for (y, z) in [(-0.044, -0.024), (0.044, -0.024), (0.044, 0.024), (-0.044, 0.024)]]
            st = [m.vert((r_out + 0.068, y, z)) for (y, z) in [(-0.034, -0.014), (0.034, -0.014), (0.034, 0.014), (-0.034, 0.014)]]
            _bridge(m, [sb, st], [(r_out, 0, 0), (r_out + 0.068, 0, 0)], 'oak_cog')
            m.face(list(st), 'oak_cog')
            m.orient_cap(len(m.f) - 1, (1, 0, 0))
        m.place(mk, q=q)


# ============================================================================ 4. WINDMILL IRON COLLAR

def build_windmill_iron_collar(m):
    """Forged hammered-iron split-ring shaft binding collar (`r_in=0.218`, `r_out=0.252`, `h=0.13`, pivot at center).
    Fits directly around Dutch & Murphy Windmill vertical oak drive shaft (`r_shaft = 0.22 m`)."""
    r_in = 0.218
    r_out = 0.252
    hh = 0.062
    bev = 0.010

    # Two forged semi-circular half-bands with beveled forging edges and split gap along +/-X
    prof = [
        (r_in, -hh + 0.005),
        (r_in + 0.005, -hh),
        (r_out - bev, -hh),
        (r_out, -hh + bev),
        (r_out, hh - bev),
        (r_out - bev, hh),
        (r_in + 0.005, hh),
        (r_in, hh - 0.005),
    ]
    gap_ang = 0.045
    for half in (0, 1):
        a0 = gap_ang + half * PI
        a1 = PI - gap_ang + half * PI
        segs = 18
        rings, centres = [], []
        for s in range(segs + 1):
            a = a0 + (a1 - a0) * s / segs
            cs, sn = math.cos(a), math.sin(a)
            rings.append([m.vert((pr * cs, py, pr * sn)) for (pr, py) in prof])
            centres.append(((r_in + r_out) * 0.5 * cs, 0.0, (r_in + r_out) * 0.5 * sn))
        for s in range(segs):
            ra, rb = rings[s], rings[s + 1]
            am = a0 + (a1 - a0) * (s + 0.5) / segs
            cm = Vector(((r_in + r_out) * 0.5 * math.cos(am), 0.0, (r_in + r_out) * 0.5 * math.sin(am)))
            f0 = len(m.f)
            for k in range(len(prof)):
                kn = (k + 1) % len(prof)
                m.face([ra[k], ra[kn], rb[kn], rb[k]], 'forged_iron')
            m.orient_from(f0, cm)
        # End caps on split halves
        m.face(list(rings[0]), 'forged_iron')
        m.orient_cap(len(m.f) - 1, (math.sin(a0), 0, -math.cos(a0)))
        m.face(list(rings[-1]), 'forged_iron')
        m.orient_cap(len(m.f) - 1, (-math.sin(a1), 0, math.cos(a1)))

    # Forged overlapping clamping lugs/ears on +X and -X sides + heavy transverse hex bolts, washers & nuts!
    for sx in (-1.0, 1.0):
        for sz in (-1.0, 1.0):
            # Thickened clamping ear flange projecting radially outward
            ear_x0 = sx * (r_out - 0.016)
            ear_x1 = sx * (r_out + 0.072)
            x_lo, x_hi = min(ear_x0, ear_x1), max(ear_x0, ear_x1)
            z0 = sz * 0.011
            z1 = sz * 0.037
            z_lo, z_hi = min(z0, z1), max(z0, z1)
            box(m, (x_lo, -hh * 0.88, z_lo), (x_hi, hh * 0.88, z_hi), 'forged_iron')
        # Transverse forged hex clamp bolt passing through both ears
        bx = sx * (r_out + 0.042)
        lathe(m, [(0.012, -0.068), (0.012, 0.068)], 10, 'forged_bolt', at=(bx, 0.0, 0.0), axis=(0, 0, 1))
        # Forged square washer + chamfered hex head on +Z, square washer + hex nut on -Z
        cube(m, (bx, 0.0, 0.041), (0.044, 0.044, 0.008), 'forged_iron')
        hex_bolt(m, (bx, 0.0, 0.045), (0, 0, 1), 0.022, 0.020, 'forged_bolt')
        cube(m, (bx, 0.0, -0.041), (0.044, 0.044, 0.008), 'forged_iron')
        hex_bolt(m, (bx, 0.0, -0.045), (0, 0, -1), 0.022, 0.018, 'forged_bolt')

    # 8 Hand-hammered domed forged-iron rivet studs around the band circumference
    for k in range(8):
        a = (k + 0.5) * TAU / 8.0
        if abs(math.sin(a)) < 0.25:
            continue
        cs, sn = math.cos(a), math.sin(a)
        lathe(m, [
            (0.016, 0.0), (0.015, 0.006), (0.012, 0.013), (0.006, 0.017), (0.0, 0.018),
        ], 10, 'forged_bolt', at=((r_out - 0.002) * cs, 0.0, (r_out - 0.002) * sn), axis=(cs, 0, sn), caps=(False, False))


# ============================================================================ 5. CONSERVATORY VICTORIAN BENCH

def build_conservatory_victorian_bench(m):
    """Ornate 1879 SF Victorian scrolled cast-iron & curved California redwood slat bench
    (`1.52 m W x 0.88 m H x 0.62 m D`, pivot at floor center, long axis +X, front +Z, seat y=0.45 m)."""
    bench_w = 1.52
    frame_xs = (-0.63, 0.63)

    # Ergonomic contoured seat + backrest curve in (z, y) — front faces +Z!
    seat_slats = [
        (0.245, 0.422, -0.22),   # rolled front waterfall slat
        (0.165, 0.448, -0.06),
        (0.080, 0.450, 0.02),
        (-0.005, 0.444, 0.05),
        (-0.090, 0.436, 0.08),
    ]
    back_slats = [
        (-0.155, 0.555, 1.32),
        (-0.185, 0.642, 1.30),
        (-0.214, 0.728, 1.28),
        (-0.242, 0.816, 1.26),
    ]

    # 1. Left & right ornate S-scroll cast-iron end frames
    for fx in frame_xs:
        # Sweeping cabriole front leg (paw foot at y=0 -> curves up to seat front -> curls up into scrolled armrest!)
        front_leg = bez([
            (fx, 0.015, 0.255),
            (fx, 0.16, 0.205),
            (fx, 0.34, 0.265),
            (fx, 0.445, 0.245),
        ], 12)
        sweep_rect(m, front_leg, 0.036, 0.026, 'cast_iron_green', up_hint=(1, 0, 0))
        # Cast flared foot pad on front & rear legs
        lathe(m, [(0.032, 0.0), (0.032, 0.014), (0.020, 0.026)], 10, 'cast_iron_green', at=(fx, 0.0, 0.255))
        lathe(m, [(0.032, 0.0), (0.032, 0.014), (0.020, 0.026)], 10, 'cast_iron_green', at=(fx, 0.0, -0.235))

        # Sweeping rear leg rising seamlessly up into reclined Victorian backrest stile
        rear_leg = bez([
            (fx, 0.015, -0.235),
            (fx, 0.18, -0.175),
            (fx, 0.34, -0.140),
            (fx, 0.430, -0.125),
        ], 10)
        sweep_rect(m, rear_leg, 0.036, 0.026, 'cast_iron_green', up_hint=(1, 0, 0))
        back_stile = bez([
            (fx, 0.425, -0.125),
            (fx, 0.56, -0.172),
            (fx, 0.72, -0.228),
            (fx, 0.865, -0.270),
        ], 10)
        sweep_rect(m, back_stile, 0.034, 0.026, 'cast_iron_green', up_hint=(1, 0, 0))
        # Finial scroll curl at top of backrest stile
        lathe(m, [(0.022, -0.018), (0.024, 0.0), (0.022, 0.018)], 10, 'cast_iron_green', at=(fx, 0.868, -0.272), axis=(1, 0, 0))

        # Contoured seat rail connecting front leg to rear stile
        seat_rail = bez([
            (fx, 0.435, 0.242),
            (fx, 0.435, 0.12),
            (fx, 0.425, -0.02),
            (fx, 0.422, -0.128),
        ], 10)
        sweep_rect(m, seat_rail, 0.034, 0.028, 'cast_iron_green', up_hint=(1, 0, 0))

        # Sculpted Victorian looped armrest curling into a front volute scroll!
        arm_curve = bez([
            (fx, 0.635, -0.195),
            (fx, 0.648, -0.02),
            (fx, 0.635, 0.18),
            (fx, 0.595, 0.258),
        ], 12)
        sweep_rect(m, arm_curve, 0.044, 0.020, 'cast_iron_green', up_hint=(1, 0, 0))
        # Front armrest support post dropping down to seat rail
        arm_post = bez([
            (fx, 0.595, 0.242),
            (fx, 0.555, 0.278),
            (fx, 0.495, 0.268),
            (fx, 0.440, 0.238),
        ], 10)
        sweep_rect(m, arm_post, 0.030, 0.020, 'cast_iron_green', up_hint=(1, 0, 0))
        # Decorative scrolled volute rosette at front tip of armrest
        lathe(m, [(0.026, -0.022), (0.028, 0.0), (0.026, 0.022)], 12, 'cast_iron_green', at=(fx, 0.588, 0.252), axis=(1, 0, 0))

        # Ornate Victorian scrollwork arch + central cast ring medallion inside each side frame!
        arch_scroll = bez([
            (fx, 0.145, 0.215),
            (fx, 0.365, 0.14),
            (fx, 0.365, -0.08),
            (fx, 0.155, -0.185),
        ], 14)
        sweep_rect(m, arch_scroll, 0.022, 0.018, 'cast_iron_green', up_hint=(1, 0, 0))
        # Lower horizontal stretcher tie bar between front & rear legs
        bar(m, (fx, 0.15, -0.185), (fx, 0.15, 0.215), 0.020, 0.022, 'cast_iron_green')
        # Central cast-iron decorative medallion ring inside the frame arch
        med_pts = [(fx, 0.295 + 0.072 * math.sin(TAU * k / 18), 0.025 + 0.072 * math.cos(TAU * k / 18)) for k in range(18)]
        sweep(m, med_pts, [0.011], 6, 'cast_iron_green', caps=False, closed_loop=True)
        # Inner scroll C-bracket under armrest
        arm_scroll = bez([
            (fx, 0.435, 0.08),
            (fx, 0.56, 0.14),
            (fx, 0.625, 0.02),
            (fx, 0.56, -0.11),
        ], 12)
        sweep(m, arm_scroll, [0.010], 6, 'cast_iron_green', caps=True)

    # 2. Central cast-iron support rib (`x = 0`) + diagonal wrought-iron under-seat X-braces
    mid_seat = bez([(0.0, 0.432, 0.238), (0.0, 0.432, 0.12), (0.0, 0.422, -0.02), (0.0, 0.418, -0.126)], 8)
    sweep_rect(m, mid_seat, 0.024, 0.022, 'cast_iron_green', up_hint=(1, 0, 0))
    mid_back = bez([(0.0, 0.420, -0.126), (0.0, 0.56, -0.172), (0.0, 0.72, -0.228), (0.0, 0.840, -0.264)], 8)
    sweep_rect(m, mid_back, 0.022, 0.020, 'cast_iron_green', up_hint=(1, 0, 0))
    # Under-seat diagonal wrought-iron bracing straps
    bar(m, (-0.62, 0.16, -0.04), (0.0, 0.415, 0.05), 0.016, 0.016, 'cast_iron_green')
    bar(m, (0.62, 0.16, -0.04), (0.0, 0.415, 0.05), 0.016, 0.016, 'cast_iron_green')
    bar(m, (-0.62, 0.415, -0.09), (0.62, 0.415, -0.09), 0.018, 0.018, 'cast_iron_green')

    # 3. 9 Contoured Beveled California Redwood Slats + Domed Brass/Iron Carriage Bolts!
    for (sz, sy, tilt) in seat_slats + back_slats:
        q = Quaternion(Vector((1, 0, 0)), tilt)
        # Beveled slat cross-section extruded along X (`[-bench_w/2, +bench_w/2]`)
        mk = m.mark()
        sweep_rect(m, [(-bench_w * 0.5, 0.0, 0.0), (bench_w * 0.5, 0.0, 0.0)], 0.024, 0.068, 'redwood_slat', up_hint=(0, 1, 0))
        # 3 domed brass/iron carriage bolt heads seated along the slat centerline
        for bx in (-0.63, 0.0, 0.63):
            lathe(m, [(0.0085, 0.011), (0.0075, 0.016), (0.0, 0.0185)], 8, 'brass_dark', at=(bx, 0.0, 0.0), caps=(False, False))
        m.place(mk, at=(0.0, sy, sz), q=q)


# ============================================================================ 6. CONSERVATORY WATERING CLUTTER

def build_conservatory_watering_clutter(m):
    """Lived-in Victorian Conservatory botanical watering station (`~0.78 x 0.72 x 0.54 m`, pivot at floor center):
    Brass standpipe bibcock spigot + spoked wheel valve + slotted Victorian floor drain grate +
    coiled dark rubber hose w/ brass nozzle + copper long-spout watering can + angled brass plaque."""
    # A. Victorian Cast-Iron & Brass Standpipe Bibcock Spigot (`x = -0.25, z = -0.08`)
    sx, sz = -0.25, -0.08
    # Bolted octagonal floor base flange + 4 hex lag bolts
    lathe(m, [(0.082, 0.0), (0.082, 0.022), (0.056, 0.045), (0.044, 0.068)], 8, 'cast_iron_green', at=(sx, 0.0, sz))
    for k in range(4):
        a = (k + 0.5) * TAU / 4.0
        hex_bolt(m, (sx + 0.062 * math.cos(a), 0.022, sz + 0.062 * math.sin(a)), (0, 1, 0), 0.010, 0.009, 'forged_bolt')
    # Turned fluted cast-iron riser post w/ decorative brass collar & finial cap
    lathe(m, [
        (0.036, 0.065), (0.033, 0.44), (0.042, 0.46), (0.032, 0.48),
        (0.032, 0.62), (0.042, 0.64), (0.028, 0.67), (0.014, 0.70), (0.0, 0.715),
    ], 14, 'cast_iron_green', at=(sx, 0.0, sz))
    lathe(m, [(0.039, 0.49), (0.044, 0.51), (0.044, 0.55), (0.039, 0.57)], 14, 'brass_aged', at=(sx, 0.0, sz))
    # Gooseneck cast-brass bibcock faucet projecting forward (+Z) over drain grate
    spout_pts = bez([
        (sx, 0.53, sz + 0.032),
        (sx, 0.53, sz + 0.11),
        (sx, 0.52, sz + 0.165),
        (sx, 0.445, sz + 0.172),
    ], 10)
    sweep(m, spout_pts, [0.018, 0.016, 0.015, 0.014, 0.013, 0.013, 0.013, 0.013, 0.013, 0.015, 0.014], 10, 'brass_aged', caps=True)
    # Valve bonnet & crimson spoked cast-iron handwheel atop bibcock
    lathe(m, [(0.018, 0.53), (0.016, 0.575), (0.010, 0.58), (0.010, 0.612)], 10, 'brass_aged', at=(sx, 0.0, sz + 0.10))
    wheel_pts = [(sx + 0.044 * math.cos(TAU * k / 16), 0.610, sz + 0.10 + 0.044 * math.sin(TAU * k / 16)) for k in range(16)]
    sweep(m, wheel_pts, [0.008], 6, 'valve_red', caps=False, closed_loop=True)
    for k in range(5):
        a = TAU * k / 5.0
        bar(m, (sx, 0.610, sz + 0.10), (sx + 0.042 * math.cos(a), 0.610, sz + 0.10 + 0.042 * math.sin(a)), 0.007, 0.007, 'valve_red')
    hex_bolt(m, (sx, 0.614, sz + 0.10), (0, 1, 0), 0.009, 0.008, 'brass_aged')

    # B. Flush Ornate Slotted Cast-Iron Floor Drain Grate directly beneath faucet (`x = -0.25, z = +0.10`)
    gx, gz = sx, sz + 0.18
    gh = 0.11
    box(m, (gx - gh, 0.0, gz - gh), (gx + gh, 0.006, gz + gh), 'drain_well')
    for (p0, p1) in [
        ((gx - gh, 0.009, gz - gh), (gx + gh, 0.009, gz - gh)),
        ((gx - gh, 0.009, gz + gh), (gx + gh, 0.009, gz + gh)),
        ((gx - gh, 0.009, gz - gh), (gx - gh, 0.009, gz + gh)),
        ((gx + gh, 0.009, gz - gh), (gx + gh, 0.009, gz + gh)),
    ]:
        bar(m, p0, p1, 0.018, 0.014, 'forged_iron')
    for k in range(1, 6):
        off = -gh + 2.0 * gh * k / 6.0
        bar(m, (gx - gh + 0.012, 0.010, gz + off), (gx + gh - 0.012, 0.010, gz + off), 0.009, 0.010, 'forged_iron')
    bar(m, (gx, 0.010, gz - gh + 0.012), (gx, 0.010, gz + gh - 0.012), 0.010, 0.010, 'forged_iron')

    # C. Smoothly Coiled 3-Turn Dark Rubber Garden Watering Hose w/ Brass Nozzle (`x = +0.04, z = +0.11`)
    # Continuous smooth helical coil (no floor-step kinks!) resting cleanly on y = 0, uncoiling clear of watering can!
    hx, hz = 0.04, 0.11
    hose_pts = []
    n_coil = 108
    for i in range(n_coil):
        t = i / (n_coil - 1)
        turns = 2.85 * TAU * t + 0.35
        # Smoothly spiral outward on bottom layer then gently ride up onto second resting tier
        r = 0.098 + 0.036 * t + 0.008 * math.sin(turns * 0.5)
        y = 0.015 + 0.025 * (t ** 1.35) + 0.003 * math.sin(turns * 1.5)
        hose_pts.append((hx + r * math.cos(turns), max(0.014, y), hz + r * math.sin(turns)))
    # Smooth tail curving out forward-right (+X, +Z) to rest the turned brass spray nozzle clearly on the floor
    p_tail0 = Vector(hose_pts[-1])
    t_tail0 = (Vector(hose_pts[-1]) - Vector(hose_pts[-2])).normalized()
    p_tail3 = Vector((0.205, 0.018, 0.215))
    tail_bez = bez([
        p_tail0,
        p_tail0 + t_tail0 * 0.06,
        Vector((0.155, 0.022, 0.225)),
        p_tail3,
    ], 14)
    hose_pts.extend([tuple(p) for p in tail_bez[1:]])
    sweep(m, hose_pts, [0.0125], 10, 'hose_rubber', caps=True)
    # Turned solid-brass spray nozzle + knurled coupling resting cleanly at free end of hose
    p_end = Vector(hose_pts[-1])
    t_end = (Vector(hose_pts[-1]) - Vector(hose_pts[-2])).normalized()
    lathe(m, [
        (0.015, 0.0), (0.018, 0.014), (0.014, 0.026), (0.017, 0.034),
        (0.015, 0.058), (0.010, 0.095), (0.008, 0.114), (0.004, 0.117),
    ], 14, 'brass_aged', at=p_end, axis=t_end)

    # D. Classic Victorian Hammered-Copper & Brass Long-Spout Watering Can (`x = +0.25, z = -0.10`)
    cx, cz = 0.25, -0.10
    lathe(m, [
        (0.0, 0.0), (0.102, 0.0), (0.105, 0.012), (0.099, 0.016),
        (0.095, 0.212), (0.101, 0.219), (0.099, 0.229), (0.090, 0.229),
        (0.090, 0.192), (0.0, 0.192),
    ], 24, 'copper_can', at=(cx, 0.0, cz))
    # Rolled brass top chime ring & bottom reinforcement band
    lathe(m, [(0.102, 0.216), (0.105, 0.223), (0.102, 0.231)], 24, 'brass_aged', at=(cx, 0.0, cz), caps=(False, False))
    lathe(m, [(0.106, 0.002), (0.107, 0.014), (0.103, 0.018)], 24, 'brass_aged', at=(cx, 0.0, cz), caps=(False, False))
    # Graceful sweeping tapered copper spout + oval brass sprinkler rose head!
    q_can = Quaternion(Vector((0, 1, 0)), math.radians(-32))
    mk_can = m.mark()
    sp_pts = bez([(0.090, 0.055, 0.0), (0.175, 0.098, 0.0), (0.235, 0.182, 0.0), (0.290, 0.254, 0.0)], 12)
    sp_rads = [0.021 - 0.011 * (i / 12.0) for i in range(13)]
    sweep(m, sp_pts, sp_rads, 10, 'copper_can', caps=True)
    # Brushed brass rose sprinkler head at spout tip
    rose_dir = (sp_pts[-1] - sp_pts[-2]).normalized()
    lathe(m, [
        (0.010, 0.0), (0.031, 0.022), (0.039, 0.036), (0.037, 0.044), (0.0, 0.052),
    ], 16, 'brass_aged', at=sp_pts[-1], axis=rose_dir)
    # Sweeping top carrying arch handle + rear pouring D-handle
    top_h = bez([(-0.086, 0.222, 0.0), (-0.058, 0.312, 0.0), (0.058, 0.312, 0.0), (0.089, 0.222, 0.0)], 12)
    sweep(m, top_h, [0.008], 8, 'brass_aged', caps=True)
    rear_h = bez([(-0.092, 0.202, 0.0), (-0.170, 0.178, 0.0), (-0.170, 0.058, 0.0), (-0.095, 0.038, 0.0)], 12)
    sweep(m, rear_h, [0.008], 8, 'copper_can', caps=True)
    m.place(mk_can, at=(cx, 0.0, cz), q=q_can)

    # E. Angled Wrought-Iron & Brushed-Brass Botanical Specimen Plaque (`x = -0.02, z = -0.20`)
    px, pz = -0.02, -0.20
    lathe(m, [(0.028, 0.0), (0.028, 0.010), (0.010, 0.022), (0.009, 0.40)], 10, 'forged_iron', at=(px, 0.0, pz))
    q_pl = Quaternion(Vector((0, 1, 0)), math.radians(16)) @ Quaternion(Vector((1, 0, 0)), math.radians(-38))
    mk_pl = m.mark()
    box(m, (-0.096, -0.058, -0.008), (0.096, 0.058, 0.004), 'forged_iron')
    box(m, (-0.088, -0.050, 0.003), (0.088, 0.050, 0.008), 'brass_aged')
    # Recessed dark patinated bronze field w/ raised brass inner border & botanical specimen header bars
    box(m, (-0.078, -0.040, 0.007), (0.078, 0.040, 0.010), 'plaque_face')
    box(m, (-0.064, 0.016, 0.0095), (0.064, 0.024, 0.0125), 'brass_aged')
    box(m, (-0.050, -0.002, 0.0095), (0.050, 0.004, 0.0120), 'brass_aged')
    box(m, (-0.038, -0.020, 0.0095), (0.038, -0.015, 0.0120), 'brass_aged')
    for bx in (-0.082, 0.082):
        for by in (-0.044, 0.044):
            lathe(m, [(0.0045, 0.007), (0.0032, 0.012)], 8, 'brass_aged', at=(bx, by, 0.0), axis=(0, 0, 1))
    m.place(mk_pl, at=(px, 0.42, pz), q=q_pl)


# ============================================================================ 7. ORCHID TERRACOTTA HERO

def build_orchid_terracotta_hero(m):
    """Wheel-thrown chamfered salt-ringed terracotta pot + saucer + mounded orchid bark & aerial roots +
    glossy curved basal leaves + 2 bamboo stakes + 2 arching spikes carrying 9 sculpted 3D orchid blooms & 4 buds!
    (`~0.36 x 0.74 x 0.36 m`, pivot at bottom center of saucer)."""
    # 1. Flared clay drip saucer (`y = 0.0..0.034`)
    lathe(m, [
        (0.0, 0.0), (0.104, 0.0), (0.128, 0.028), (0.132, 0.034),
        (0.122, 0.036), (0.114, 0.028), (0.096, 0.012), (0.0, 0.012),
    ], 32, 'terracotta_saucer')

    # 2. Wheel-thrown terracotta pot (`y = 0.012..0.222`) w/ subtle throwing ribs & thick rolled beaded rim collar!
    pot_prof = [
        (0.0, 0.012),
        (0.078, 0.012),
        (0.086, 0.045),
        (0.095, 0.085),
        (0.104, 0.125),
        (0.112, 0.165),
        (0.117, 0.178),
        (0.127, 0.182),   # crisp rolled nursery collar lip
        (0.129, 0.214),
        (0.123, 0.222),
        (0.112, 0.222),
        (0.106, 0.212),
        (0.102, 0.180),
        (0.0, 0.180),
    ]
    lathe(m, pot_prof, 32, 'terracotta_pot')

    # 3. Sculpted lumpy dark orchid-bark & emerald sphagnum moss potting mound (`y = 0.185..0.232`)
    n_az, n_r = 20, 4
    mound_c = m.vert((0.0, 0.232, 0.0))
    m_rings = []
    for k in range(1, n_r + 1):
        rf = k / n_r
        r_ring = []
        for s in range(n_az):
            a = TAU * s / n_az
            r = 0.106 * rf
            bump = 0.008 * math.sin(5.0 * a + k * 1.4) + 0.005 * math.cos(9.0 * a - k)
            y = 0.230 - 0.028 * (rf * rf) + bump * (1.0 - 0.4 * rf)
            r_ring.append(m.vert((r * math.cos(a), y, r * math.sin(a))))
        m_rings.append(r_ring)
    for s in range(n_az):
        sn = (s + 1) % n_az
        m.face([mound_c, m_rings[0][sn], m_rings[0][s]], 'sphagnum_moss' if s % 3 == 0 else 'orchid_bark')
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
    for k in range(n_r - 1):
        for s in range(n_az):
            sn = (s + 1) % n_az
            paint = 'sphagnum_moss' if ((s + k) % 3 == 0) else 'orchid_bark'
            m.face([m_rings[k][s], m_rings[k][sn], m_rings[k + 1][sn], m_rings[k + 1][s]], paint)
            m.orient_cap(len(m.f) - 1, (0, 1, 0))

    # 5 Sinuous silvery-green aerial orchid roots arching cleanly over the terracotta rim without clipping!
    for idx in range(5):
        a = idx * TAU / 5.0 + 0.42
        cs, sn = math.cos(a), math.sin(a)
        a2 = a + 0.36 * (1 if idx % 2 == 0 else -1)
        r_pts = bez([
            (0.032 * cs, 0.228, 0.032 * sn),
            (0.088 * cs, 0.244, 0.088 * sn),
            (0.136 * math.cos(a2), 0.236, 0.136 * math.sin(a2)),
            (0.146 * math.cos(a2 + 0.18), 0.182 + 0.016 * (idx % 2), 0.146 * math.sin(a2 + 0.18)),
        ], 10)
        sweep(m, r_pts, [0.0048, 0.0046, 0.0043, 0.0040, 0.0038, 0.0035, 0.0032, 0.0029, 0.0026, 0.0022, 0.0017], 6, 'aerial_root', caps=True)

    # 4. Six broad fleshy rounded-oval glossy Phalaenopsis basal leaves with gentle folded midrib keel
    leaf_specs = [
        (0.15, 0.190, 0.082, 0.32, 0.230),
        (1.22, 0.175, 0.078, 0.38, 0.232),
        (2.38, 0.200, 0.086, 0.28, 0.228),
        (3.45, 0.180, 0.076, 0.35, 0.230),
        (4.52, 0.168, 0.074, 0.44, 0.235),
        (5.55, 0.152, 0.068, 0.56, 0.238),
    ]
    for (ang, length, width, arch, y0) in leaf_specs:
        cs, sn = math.cos(ang), math.sin(ang)
        rdir = Vector((cs, 0.0, sn))
        ldir = Vector((-sn, 0.0, cs))

        def lfn(u, v):
            # Classic broad fleshy spoon-oval moth-orchid leaf silhouette (rounded tip, narrow clasping base)
            w_env = (math.sin(PI * (u ** 0.58)) ** 0.56) * (0.28 + 0.72 * min(1.0, u / 0.22))
            s_rad = length * u
            s_up = length * (arch * u - (arch + 0.24) * u * u) + 0.0075 * (v * v) * w_env
            pos = Vector((0.0, y0, 0.0)) + rdir * (0.012 + s_rad) + ldir * (width * 0.5 * w_env * v) + Vector((0.0, s_up, 0.0))
            nrm = Vector((0.0, 1.0, 0.0)) + rdir * (0.35 * u) + ldir * (-v * 0.26)
            return pos, nrm.normalized()

        thick_blade(m, lfn, 8, 4, 0.0030, 'orchid_leaf')

    # 5. Two slender bamboo support stakes + stem clips + 2 gracefully arching flower spikes w/ 9 delicate 3D blooms & 4 buds!
    def add_orchid_bloom(pos, fwd, scale=1.0):
        """Botanically refined 3D Phalaenopsis moth-orchid blossom:
        3 soft oval backing sepals, 2 broad rounded butterfly wing petals, golden throat callus,
        and a dainty 3-lobed crimson-magenta curled labellum lip."""
        fwd_v = Vector(fwd).normalized()
        up_v = Vector((0, 1, 0))
        right_v = fwd_v.cross(up_v)
        if right_v.length < 1e-4:
            right_v = Vector((1, 0, 0))
        right_v.normalize()
        up_v = right_v.cross(fwd_v).normalized()
        mk = m.mark()

        def orchid_petal(ang_2d, length, width, back_bend, cup, paint, roundness=0.55):
            ca, sa = math.cos(ang_2d), math.sin(ang_2d)

            def fn(u, v):
                w_env = math.sin(PI * (u ** roundness)) ** 0.56
                lx = ca * length * u - sa * (width * 0.5 * w_env * v)
                ly = sa * length * u + ca * (width * 0.5 * w_env * v)
                lz = back_bend * (u * u) + cup * (1.0 - v * v) * w_env
                nrm = Vector((ca * 0.12 * u, sa * 0.12 * u, 1.0)).normalized()
                return Vector((lx, ly, lz)), nrm

            thick_blade(m, fn, 6, 4, 0.0011 * scale, paint)

        # 3 narrower softly-rounded backing sepals (dorsal top + lower-left + lower-right)
        for ang in (PI * 0.5, -PI * 0.22, -PI * 0.78):
            orchid_petal(ang, 0.039 * scale, 0.025 * scale, -0.008 * scale, 0.003 * scale, 'orchid_sepal', roundness=0.62)
        # 2 broad overlapping butterfly-wing lateral petals (signature Phalaenopsis silhouette!)
        for ang in (0.12, PI - 0.12):
            orchid_petal(ang, 0.045 * scale, 0.042 * scale, 0.003 * scale, 0.005 * scale, 'orchid_petal', roundness=0.48)
        # Delicate central golden throat column + callus
        col_pts = [
            (0.0, 0.002 * scale, 0.001 * scale),
            (0.0, 0.001 * scale, 0.008 * scale),
            (0.0, -0.002 * scale, 0.013 * scale),
        ]
        sweep(m, col_pts, [0.0034 * scale, 0.0038 * scale, 0.0026 * scale], 8, 'orchid_throat', caps=True)
        # Dainty 3-lobed crimson-magenta labellum lip: 2 cupped upright side wings + graceful downward-curled lower tongue
        for sx in (-1.0, 1.0):
            orchid_petal(-PI * 0.5 + sx * 0.68, 0.016 * scale, 0.011 * scale, 0.012 * scale, 0.003 * scale, 'orchid_lip', roundness=0.58)
        def lip_tongue(u, v):
            w_env = math.sin(PI * (u ** 0.68)) ** 0.65
            lx = 0.0085 * scale * w_env * v
            ly = -0.003 * scale - 0.020 * scale * u
            lz = 0.004 * scale + 0.016 * scale * math.sin(PI * 0.65 * u) - 0.004 * scale * (v * v)
            return Vector((lx, ly, lz)), Vector((0.0, 0.35, 0.94)).normalized()
        thick_blade(m, lip_tongue, 5, 4, 0.0010 * scale, 'orchid_lip')

        # Orient bloom from local (+Z front) onto `fwd_v`
        rot = Matrix((
            (right_v.x, up_v.x, fwd_v.x, pos.x),
            (right_v.y, up_v.y, fwd_v.y, pos.y),
            (right_v.z, up_v.z, fwd_v.z, pos.z),
            (0.0, 0.0, 0.0, 1.0),
        ))
        m.apply(mk, rot)

    spike_specs = [
        # (az, arch_reach, peak_h, n_blooms, stake_h)
        (0.42, 0.165, 0.725, 5, 0.56),
        (3.65, 0.150, 0.645, 4, 0.50),
    ]
    for s_idx, (az, reach, peak_h, n_blooms, stake_h) in enumerate(spike_specs):
        cs, sn = math.cos(az), math.sin(az)
        # Bamboo support stake standing slightly behind the spike curve
        stake_x, stake_z = -0.024 * cs, -0.024 * sn
        lathe(m, [(0.0040, 0.20), (0.0036, stake_h)], 8, 'bamboo_stake', at=(stake_x, 0.0, stake_z))
        # Graceful arching orchid flower spike curve
        sp_pts = bez([
            (0.008 * cs, 0.225, 0.008 * sn),
            (0.016 * cs, peak_h * 0.78, 0.016 * sn),
            (reach * 0.68 * cs, peak_h * 1.04, reach * 0.68 * sn),
            (reach * 1.05 * cs, peak_h * 0.84, reach * 1.05 * sn),
        ], 16)
        sp_rads = [0.0044 - 0.0022 * (i / 16.0) for i in range(17)]
        sweep(m, sp_pts, sp_rads, 8, 'orchid_stem', caps=True)
        # 2 tiny nursery stem clips binding spike to bamboo stake
        for clip_i in (3, 6):
            cp = sp_pts[clip_i]
            bar(m, (stake_x, cp.y, stake_z), (cp.x, cp.y, cp.z), 0.007, 0.006, 'orchid_stem')
        # Sculpted blooms alternating along upper half of arching spike
        for b in range(n_blooms):
            idx = 7 + b * 2
            if idx >= len(sp_pts) - 2:
                break
            bp = sp_pts[idx]
            side = 1.0 if (b % 2 == 0) else -1.0
            lat = Vector((-sn, 0.0, cs)) * side
            pedicel_end = bp + lat * 0.020 + Vector((cs * 0.014, -0.006, sn * 0.014))
            bar(m, bp, pedicel_end, 0.0028, 0.0028, 'orchid_stem')
            fwd = (Vector((cs, -0.18, sn)) + lat * 0.55).normalized()
            add_orchid_bloom(pedicel_end, fwd, scale=1.10 - 0.08 * b)
        # 2 Unopened terminal buds near the graceful drooping tip
        for b_idx, tip_i in enumerate((len(sp_pts) - 3, len(sp_pts) - 1)):
            bp = sp_pts[tip_i]
            bdir = (sp_pts[min(tip_i + 1, len(sp_pts) - 1)] - sp_pts[max(tip_i - 1, 0)]).normalized()
            r_bud = 0.010 - 0.0025 * b_idx
            lathe(m, [(0.0, 0.0), (r_bud, 0.009), (r_bud * 0.7, 0.018), (0.0, 0.024)], 10, 'orchid_bud', at=bp, axis=bdir)


# ============================================================================ 8. HIGHLAND FERN CLUSTER

def build_highland_fern_cluster(m):
    """Sculpted 3D cloud-forest bipinnate sword-fern cluster (`~1.24 x 0.64 x 1.24 m`, pivot at root base).
    Features lumpy mossy-humus rhizome crown, 6 coiled spiral fiddlehead crosiers, and 24 lush multi-tier
    arching 3D fronds each with tapered rachis stems & 16-20 closely-feathered overlapping pinna pairs."""
    # 1. Lumpy organic emerald-mossy fibrous rhizome root crown mound (no smooth brown bowl!)
    n_az, n_rad = 18, 4
    crown_top = m.vert((0.0, 0.072, 0.0))
    crown_bot = m.vert((0.0, 0.0, 0.0))
    c_rings = []
    for k in range(1, n_rad + 1):
        rf = k / n_rad
        ring = []
        for s in range(n_az):
            a = TAU * s / n_az
            r = 0.112 * rf * (1.0 + 0.10 * math.sin(4.0 * a + k) + 0.06 * math.cos(7.0 * a))
            bump = 0.010 * math.sin(5.0 * a + k * 1.3) + 0.006 * math.cos(9.0 * a)
            y = 0.0 if k == n_rad else max(0.008, 0.068 * (1.0 - 0.85 * rf * rf) + bump * (1.0 - 0.5 * rf))
            ring.append(m.vert((r * math.cos(a), y, r * math.sin(a))))
        c_rings.append(ring)
    for s in range(n_az):
        sn = (s + 1) % n_az
        m.face([crown_top, c_rings[0][sn], c_rings[0][s]], 'sphagnum_moss')
        m.orient_cap(len(m.f) - 1, (0, 1, 0))
        m.face([crown_bot, c_rings[-1][s], c_rings[-1][sn]], 'fern_rhizome')
        m.orient_cap(len(m.f) - 1, (0, -1, 0))
    for k in range(n_rad - 1):
        for s in range(n_az):
            sn = (s + 1) % n_az
            paint = 'sphagnum_moss' if (k < 2 or (s + k) % 2 == 0) else 'fern_rhizome'
            m.face([c_rings[k][s], c_rings[k][sn], c_rings[k + 1][sn], c_rings[k + 1][s]], paint)
            m.orient_cap(len(m.f) - 1, (0, 1, 0))

    # 2. Six plump coiled spiral fiddlehead crosiers unfurling out of the mossy heart!
    for k in range(6):
        a = k * TAU / 6.0 + 0.35
        cs, sn = math.cos(a), math.sin(a)
        r_dir = Vector((cs, 0.0, sn))
        pts = []
        rads = []
        stem_h = 0.15 + 0.055 * (k % 3)
        for i in range(6):
            t = i / 5.0
            pts.append(r_dir * (0.020 + 0.036 * t) + Vector((0.0, 0.04 + stem_h * t, 0.0)))
            rads.append(0.0072 - 0.0014 * t)
        curl_c = pts[-1] + r_dir * 0.026
        for j in range(1, 14):
            th = j * 0.46
            cr = 0.026 * math.exp(-0.13 * th)
            pts.append(curl_c + r_dir * (-cr * math.cos(th)) + Vector((0.0, cr * math.sin(th), 0.0)))
            rads.append(max(0.0024, 0.0058 * (1.0 - 0.55 * j / 13.0)))
        sweep(m, pts, rads, 6, 'fern_fiddlehead', caps=True)

    # 3. 24 Lush multi-tier gracefully arching 3D sword-fern fronds w/ closely feathered overlapping pinnae!
    def add_fern_frond(az, length, rise_h, droop_y, max_pinna_len, pairs, paint_leaf):
        cs, sn = math.cos(az), math.sin(az)
        rdir = Vector((cs, 0.0, sn))
        ldir = Vector((-sn, 0.0, cs))
        # Arching Bezier rachis centerline rising smoothly from the mossy crown
        p0 = rdir * 0.026 + Vector((0.0, 0.036, 0.0))
        p1 = rdir * (length * 0.32) + Vector((0.0, 0.04 + rise_h * 1.15, 0.0))
        p2 = rdir * (length * 0.72) + Vector((0.0, 0.04 + rise_h * 0.90, 0.0))
        p3 = rdir * length + Vector((0.0, max(0.025, droop_y), 0.0))
        spine_pts = bez([p0, p1, p2, p3], 12)
        spine_rads = [0.0055 * (1.0 - 0.74 * (i / 12.0)) + 0.0014 for i in range(13)]
        sweep(m, spine_pts, spine_rads, 5, 'fern_rachis', caps=True)

        def eval_spine(t):
            u = 1.0 - t
            pos = p0 * (u ** 3) + p1 * (3 * u * u * t) + p2 * (3 * u * t * t) + p3 * (t ** 3)
            tang = (p1 - p0) * (3 * u * u) + (p2 - p1) * (6 * u * t) + (p3 - p2) * (3 * t * t)
            return pos, tang.normalized()

        # Closely-spaced, lushly feathered 3D V-trough sword-fern pinnae along both sides of the rachis!
        for j in range(pairs):
            t = 0.09 + 0.89 * (j / max(pairs - 1, 1))
            env = math.sin(PI * ((t - 0.04) / 0.97)) ** 0.62
            plen = max_pinna_len * (0.24 + 0.76 * env)
            # Generous width (`0.72` pitch) so pinnae read as a lush full feathered sword-fern plume!
            pw = (length / pairs * 0.72) * (0.58 + 0.42 * env)
            c0, tg = eval_spine(t)
            up_loc = ldir.cross(tg).normalized()
            if up_loc.y < 0:
                up_loc = -up_loc
            for side in (-1.0, 1.0):
                # Alternate slightly along rachis & sweep gracefully outward-forward
                c_base = c0 + tg * (0.12 * side * length / pairs)
                pdir = (ldir * (side * 0.92) + tg * 0.34 - Vector((0.0, 0.12, 0.0))).normalized()
                wdir = tg
                mid_p = c_base + pdir * (plen * 0.50) + up_loc * (plen * 0.07)
                tip_p = c_base + pdir * plen - Vector((0.0, plen * 0.10, 0.0))
                if tip_p.y < 0.008:
                    tip_p.y = 0.008
                if mid_p.y < 0.010:
                    mid_p.y = 0.010
                # Broad feathered lance pinna (top + slightly offset underside for clean double-sided thickness)
                b0 = m.vert(c_base - wdir * (pw * 0.48))
                b1 = m.vert(c_base + wdir * (pw * 0.48))
                mc = m.vert(mid_p + up_loc * 0.0038)
                ml = m.vert(mid_p - wdir * (pw * 0.58) - up_loc * 0.0018)
                mr = m.vert(mid_p + wdir * (pw * 0.58) - up_loc * 0.0018)
                tp = m.vert(tip_p)
                f0 = len(m.f)
                m.face([b0, ml, mc], paint_leaf)
                m.face([b0, mc, b1], paint_leaf)
                m.face([b1, mc, mr], paint_leaf)
                m.face([ml, tp, mc], paint_leaf)
                m.face([mc, tp, mr], paint_leaf)
                for fi in range(f0, len(m.f)):
                    m.orient_cap(fi, up_loc)
                off_d = -up_loc * 0.0020
                b0d = m.vert(Vector(m.v[b0]) + off_d)
                b1d = m.vert(Vector(m.v[b1]) + off_d)
                mcd = m.vert(Vector(m.v[mc]) + off_d)
                mld = m.vert(Vector(m.v[ml]) + off_d)
                mrd = m.vert(Vector(m.v[mr]) + off_d)
                tpd = m.vert(Vector(m.v[tp]) + off_d)
                f1 = len(m.f)
                m.face([b0d, mcd, mld], paint_leaf)
                m.face([b0d, b1d, mcd], paint_leaf)
                m.face([b1d, mrd, mcd], paint_leaf)
                m.face([mld, mcd, tpd], paint_leaf)
                m.face([mcd, mrd, tpd], paint_leaf)
                for fi in range(f1, len(m.f)):
                    m.orient_cap(fi, -up_loc)

    # Inner upright bright-chartreuse young fronds (6)
    for k in range(6):
        a = k * TAU / 6.0 + 0.18 + 0.12 * math.sin(k * 2.3)
        add_fern_frond(a, 0.36 + 0.05 * (k % 2), 0.52 + 0.06 * (k % 3), 0.36, 0.088, 15, 'fern_young')
    # Middle sweeping emerald hero fronds (10)
    for k in range(10):
        a = (k + 0.35) * TAU / 10.0 + 0.08 * math.cos(k * 1.9)
        add_fern_frond(a, 0.53 + 0.06 * (k % 2), 0.44 + 0.05 * (k % 3), 0.16, 0.118, 18, 'fern_mid')
    # Outer low-cascading deep forest-green skirt fronds (8) concealing the mossy crown cleanly!
    for k in range(8):
        a = (k + 0.62) * TAU / 8.0 + 0.09 * math.sin(k * 3.1)
        add_fern_frond(a, 0.60 + 0.06 * (k % 2), 0.25 + 0.05 * (k % 2), 0.04, 0.126, 19, 'fern_outer')


# ============================================================================ hero registry

HEROES = {
    'victoria_lily_pad': dict(
        build=build_victoria_lily_pad,
        atlas=1024,
        overhead=True,
        ao=0.18,
        bevel=None,
        pivot='waterline center (0, 0, 0); upturned rim rises to +Y',
        slot='conservatory_west_wing_pool_and_dome_basin',
    ),
    'victoria_lily_flower': dict(
        build=build_victoria_lily_flower,
        atlas=1024,
        overhead=True,
        ao=0.10,
        bevel=None,
        pivot='waterline calyx base (0, 0, 0); petals open upward along +Y',
        slot='conservatory_water_lily_blossoms',
    ),
    'windmill_crown_gear': dict(
        build=build_windmill_crown_gear,
        atlas=1024,
        overhead=True,
        ao=0.45,
        bevel=(0.005, 1),
        pivot='gearwheel center (0, 0, 0); exact Dutch r_gear=1.24m, bore r=0.215m (Murphy scales XZ by 0.8871)',
        slot='dutch_and_murphy_windmill_crown_gearwheel',
    ),
    'windmill_iron_collar': dict(
        build=build_windmill_iron_collar,
        atlas=1024,
        overhead=True,
        ao=0.22,
        bevel=(0.003, 1),
        pivot='shaft collar center (0, 0, 0); fits r_shaft=0.22m vertical oak drive shaft',
        slot='dutch_and_murphy_windmill_iron_collars',
    ),
    'conservatory_victorian_bench': dict(
        build=build_conservatory_victorian_bench,
        atlas=1024,
        overhead=False,
        ao=0.35,
        bevel=None,
        pivot='floor center (0, 0, 0); long axis along +X, bench faces +Z, seat height 0.45m',
        slot='conservatory_vestibule_and_east_wing_benches',
    ),
    'conservatory_watering_clutter': dict(
        build=build_conservatory_watering_clutter,
        atlas=1024,
        overhead=False,
        ao=0.28,
        bevel=None,
        pivot='floor center (0, 0, 0); spigot & grate on -X, coiled hose & watering can on +X, facing +Z',
        slot='conservatory_lived_in_watering_station',
    ),
    'orchid_terracotta_hero': dict(
        build=build_orchid_terracotta_hero,
        atlas=1024,
        overhead=False,
        ao=0.22,
        bevel=None,
        pivot='saucer bottom center (0, 0, 0); sits flush on East Wing redwood staging shelves',
        slot='conservatory_east_wing_orchid_pots',
    ),
    'highland_fern_cluster': dict(
        build=build_highland_fern_cluster,
        atlas=1024,
        overhead=False,
        ao=0.30,
        bevel=None,
        pivot='root crown base (0, 0, 0); sits on West Wing volcanic basalt rockery & Palm Dome beds',
        slot='conservatory_west_wing_rockery_and_dome_ferns',
    ),
}


# ============================================================================ Blender & Cycles pipeline

def ensure_cycles():
    engines = [e.identifier for e in bpy.types.RenderSettings.bl_rna.properties['engine'].enum_items]
    if 'CYCLES' not in engines:
        bpy.ops.preferences.addon_enable(module='cycles')


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    ensure_cycles()


def select_only(obj):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def to_object(m, name):
    me = bpy.data.meshes.new(name)
    verts = [(x, -z, y) for (x, y, z) in m.v]
    me.from_pydata(verts, [], [list(f) for f in m.f])
    me.update()
    assert len(me.polygons) == len(m.f), f'{name}: {len(me.polygons)} faces vs {len(m.f)} built'
    paints = sorted(set(m.p), key=m.p.index)
    attr = me.attributes.new('paint', 'FLOAT', 'FACE')
    attr.data.foreach_set('value', [float(paints.index(p)) for p in m.p])
    me.shade_smooth()
    me.set_sharp_from_angle(angle=SHARP_ANGLE)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj, paints


def unwrap(obj):
    select_only(obj)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(60),
        margin_method='FRACTION',
        island_margin=0.005,
        area_weight=0.0,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin_method='FRACTION', margin=0.005, shape_method='CONCAVE')
    except TypeError:
        bpy.ops.uv.pack_islands(rotate=True, margin=0.005)
    bpy.ops.object.mode_set(mode='OBJECT')


def ground_plane():
    me = bpy.data.meshes.new('ground')
    me.from_pydata([(-12, -12, 0), (12, -12, 0), (12, 12, 0), (-12, 12, 0)], [], [[0, 1, 2, 3]])
    obj = bpy.data.objects.new('ground', me)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def bake(obj, res, overhead, ao_dist):
    """Cycles float32 bakes: paint ID, object position, normal, AO, bevel edge mask, plus valid-texel mask."""
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.use_denoising = False
    sc.cycles.seed = 0
    sc.cycles.use_animated_seed = False
    sc.render.bake.margin = BAKE_MARGIN
    sc.render.bake.margin_type = 'EXTEND'
    if not overhead:
        ground_plane()

    xs = [v.co for v in obj.data.vertices]
    mn = Vector((min(c.x for c in xs), min(c.y for c in xs), min(c.z for c in xs))) - Vector((0.01, 0.01, 0.01))
    mx = Vector((max(c.x for c in xs), max(c.y for c in xs), max(c.z for c in xs))) + Vector((0.01, 0.01, 0.01))
    size = mx - mn

    mat = bpy.data.materials.new('bake')
    mat.use_nodes = True
    obj.data.materials.clear()
    obj.data.materials.append(mat)
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    emit = N.new('ShaderNodeEmission')
    emit.inputs['Strength'].default_value = 1.0
    L.new(emit.outputs['Emission'], out.inputs['Surface'])
    tex = N.new('ShaderNodeTexImage')

    attr = N.new('ShaderNodeAttribute')
    attr.attribute_type = 'GEOMETRY'
    attr.attribute_name = 'paint'
    idm = N.new('ShaderNodeMath')
    idm.operation = 'MULTIPLY'
    idm.inputs[1].default_value = 1.0 / 64.0
    L.new(attr.outputs['Fac'], idm.inputs[0])

    tc = N.new('ShaderNodeTexCoord')
    sub = N.new('ShaderNodeVectorMath')
    sub.operation = 'SUBTRACT'
    sub.inputs[1].default_value = mn
    L.new(tc.outputs['Object'], sub.inputs[0])
    div = N.new('ShaderNodeVectorMath')
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = size
    L.new(sub.outputs['Vector'], div.inputs[0])

    geo = N.new('ShaderNodeNewGeometry')
    nrm = N.new('ShaderNodeVectorMath')
    nrm.operation = 'MULTIPLY_ADD'
    nrm.inputs[1].default_value = (0.5, 0.5, 0.5)
    nrm.inputs[2].default_value = (0.5, 0.5, 0.5)
    L.new(geo.outputs['Normal'], nrm.inputs[0])

    ao = N.new('ShaderNodeAmbientOcclusion')
    ao.samples = 16
    ao.inputs['Distance'].default_value = ao_dist

    bev = N.new('ShaderNodeBevel')
    bev.samples = 8
    bev.inputs['Radius'].default_value = 0.005
    dot = N.new('ShaderNodeVectorMath')
    dot.operation = 'DOT_PRODUCT'
    L.new(bev.outputs['Normal'], dot.inputs[0])
    L.new(geo.outputs['Normal'], dot.inputs[1])
    edge = N.new('ShaderNodeMath')
    edge.operation = 'SUBTRACT'
    edge.inputs[0].default_value = 1.0
    L.new(dot.outputs['Value'], edge.inputs[1])

    # Exact UV coverage mask (zero margin) so height-map normal gradients never spike across island gutters!
    one_val = N.new('ShaderNodeValue')
    one_val.outputs[0].default_value = 1.0

    passes = {
        'mask': (one_val.outputs[0], 1, 0),
        'id':   (idm.outputs[0], 1, BAKE_MARGIN),
        'pos':  (div.outputs['Vector'], 1, BAKE_MARGIN),
        'nrm':  (nrm.outputs['Vector'], 1, BAKE_MARGIN),
        'ao':   (ao.outputs['AO'], 20, BAKE_MARGIN),
        'edge': (edge.outputs[0], 12, BAKE_MARGIN),
    }

    select_only(obj)
    got = {}
    for name, (sock, samples, margin) in passes.items():
        img = bpy.data.images.new(f'bake-{name}', res, res, alpha=False, float_buffer=True)
        img.colorspace_settings.name = 'Non-Color'
        tex.image = img
        nt.nodes.active = tex
        for lnk in list(emit.inputs['Color'].links):
            L.remove(lnk)
        L.new(sock, emit.inputs['Color'])
        sc.cycles.samples = samples
        bpy.ops.object.bake(type='EMIT', margin=margin, margin_type='EXTEND', use_clear=True)
        px = np.empty(res * res * 4, dtype=np.float32)
        img.pixels.foreach_get(px)
        got[name] = px.reshape(res * res, 4)[:, :3].astype(np.float64)
        bpy.data.images.remove(img)

    for o in list(bpy.context.scene.objects):
        if o.name.startswith('ground'):
            bpy.data.objects.remove(o, do_unlink=True)
    obj.data.materials.clear()
    bpy.data.materials.remove(mat)

    pb = np.array(mn) + got['pos'] * np.array(size)
    P = np.stack([pb[:, 0], pb[:, 2], -pb[:, 1]], axis=1)
    nb = got['nrm'] * 2.0 - 1.0
    Nn = np.stack([nb[:, 0], nb[:, 2], -nb[:, 1]], axis=1)
    Nn /= np.maximum(np.linalg.norm(Nn, axis=1, keepdims=True), 1e-6)
    pid = np.rint(got['id'][:, 0] * 64.0).astype(np.int64)
    mask = got['mask'][:, 0] > 0.5
    return pid, P, Nn, np.clip(got['ao'][:, 0], 0.0, 1.0), np.clip(got['edge'][:, 0], 0.0, 1.0), mask


# ============================================================================ per-texel weathering + normal map

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint64) * np.uint64(0x9E3779B1)) ^ (iy.astype(np.uint64) * np.uint64(0x85EBCA77)) \
        ^ (iz.astype(np.uint64) * np.uint64(0xC2B2AE3D)) ^ np.uint64(seed)
    h ^= h >> np.uint64(15)
    h *= np.uint64(0x2C1B3C6D)
    h ^= h >> np.uint64(12)
    h *= np.uint64(0x297A2D39)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float64) / float(0xFFFFFF)


def vnoise(P, seed):
    Pi = np.floor(P)
    f = P - Pi
    f = f * f * (3.0 - 2.0 * f)
    Pi = Pi.astype(np.int64)
    out = np.zeros(len(P))
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out += _hash(Pi[:, 0] + dx, Pi[:, 1] + dy, Pi[:, 2] + dz, seed) * w
    return out


def fbm(P, seed, octaves=4):
    tot, amp, norm = np.zeros(len(P)), 1.0, 0.0
    for o in range(octaves):
        tot += vnoise(P * (2.0 ** o), seed + o * 1013) * amp
        norm += amp
        amp *= 0.5
    return tot / norm


def ss(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def weather_and_normals(name, paints, pid, P, N, ao, edge, mask, res, overhead):
    """Synthesize linear albedo, roughness, metalness, and a clean tangent-space normal map (RGB uint8)."""
    n = len(pid)
    seed = zlib.crc32(name.encode())
    y = P[:, 1]
    up = np.clip(N[:, 1], 0.0, 1.0)
    n1 = fbm(P * 5.0, seed + 1, 4)
    n2 = fbm(P * 18.0, seed + 2, 3)
    n3 = fbm(P * 52.0, seed + 3, 2)
    n_wood = fbm(P * np.array([12.0, 46.0, 46.0]), seed + 4, 3)
    n_rad = fbm(np.stack([np.hypot(P[:, 0], P[:, 2]) * 26.0, P[:, 1] * 38.0, np.arctan2(P[:, 2], P[:, 0]) * 18.0], axis=1), seed + 5, 3)
    n_ham = fbm(P * 75.0, seed + 6, 2)
    n_vein = fbm(P * 68.0, seed + 7, 3)
    em = np.clip(edge * 6.5, 0.0, 1.0)
    convex = em * ss(0.50, 0.90, ao)
    dust = lin('#655a4c')
    rust_col = lin('#6e3a1f')
    salt_col = lin('#dfd7c7')

    col = np.zeros((n, 3))
    rough = np.ones(n)
    metal = np.zeros(n)
    height = np.zeros(n)

    for i, pname in enumerate(paints):
        s = pid == i
        if not s.any():
            continue
        p = PAINTS[pname]
        cnt = int(s.sum())
        c = np.tile(lin(p['c']), (cnt, 1))
        r = np.full(cnt, p['r'])
        mt = np.full(cnt, p['m'])
        h = np.zeros(cnt)

        # Broad + medium organic mottling
        mot = p.get('mottle', 0.12)
        c *= (1.0 + mot * (n1[s] - 0.5) * 2.0)[:, None]
        c *= (1.0 + mot * 0.55 * (n2[s] - 0.5) * 2.0)[:, None]

        # Wood grain fibers + micro-grooves
        if p.get('wood'):
            g = p.get('grain', 0.6)
            ring = 0.5 + 0.5 * np.sin((n_wood[s] * 14.0 + P[s, 1] * 28.0 + P[s, 2] * 22.0))
            c *= (1.0 - g * 0.24 * (1.0 - ring) + g * 0.08 * (n3[s] - 0.5))[:, None]
            r += g * 0.08 * (1.0 - ring)
            h += g * (0.45 * ring + 0.30 * n3[s])
        elif p.get('grain'):
            g = p['grain']
            c *= (1.0 + g * 0.14 * (n3[s] - 0.5))[:, None]
            h += g * (0.55 * n3[s] + 0.35 * n2[s])

        # Hammered forged-iron dimples & scale
        if p.get('hammer'):
            hm = p['hammer']
            dimp = (n_ham[s] - 0.5) * 2.0
            c *= (1.0 + hm * 0.14 * dimp)[:, None]
            r += hm * 0.12 * (0.5 - n_ham[s])
            h += hm * (0.65 * n_ham[s] + 0.25 * n2[s])

        # Botanical leaf cellular veins & wet sheen
        if p.get('vein'):
            vn = p['vein']
            vr = 0.5 + 0.5 * np.sin(n_vein[s] * 12.0 + np.hypot(P[s, 0], P[s, 2]) * 42.0)
            c *= (1.0 + vn * 0.12 * (vr - 0.5))[:, None]
            h += vn * (0.42 * vr + 0.28 * n_vein[s])
        if p.get('wet'):
            wt = p['wet']
            dew = ss(0.45, 0.80, n2[s]) * wt
            r = r * (1.0 - 0.42 * dew)

        # Terracotta wheel-throwing grooves + natural horizontal mineral salt efflorescence rings!
        if p.get('salt'):
            st = p['salt']
            throw = 0.5 + 0.5 * np.sin(P[s, 1] * 240.0 + n2[s] * 1.8)
            h += 0.30 * throw
            # Soft horizontal mineral water-evaporation tide rings (never vertical tiger stripes!)
            horiz_wave = 0.5 + 0.5 * np.sin(y[s] * 58.0 + n1[s] * 4.2 + n2[s] * 1.5)
            upper_ring = ss(0.11, 0.165, y[s]) * (1.0 - ss(0.195, 0.228, y[s]))
            lower_ring = ss(0.035, 0.065, y[s]) * (1.0 - ss(0.075, 0.115, y[s])) * 0.45
            band = np.clip(upper_ring + lower_ring, 0.0, 1.0)
            cloudy = ss(0.32, 0.76, n2[s] * 0.55 + n1[s] * 0.45) * (0.45 + 0.55 * horiz_wave)
            salt_m = np.clip(st * band * cloudy * 0.55, 0.0, 0.42)
            c = c + (salt_col - c) * salt_m[:, None]
            r = r + (0.94 - r) * salt_m
            # Damp moisture darkening near saucer base
            damp = (1.0 - ss(0.01, 0.085, y[s])) * 0.34
            c *= (1.0 - damp)[:, None]
            r *= (1.0 - damp * 0.32)

        if p.get('fade'):
            lum = (c * np.array([0.2126, 0.7152, 0.0722])).sum(1, keepdims=True)
            faded = lum * 1.12 + 0.02
            k = (p['fade'] * (0.35 + 0.65 * up[s]) * (0.55 + 0.8 * n1[s]))[:, None]
            c = c + (faded - c) * np.clip(k, 0.0, 0.85)
            r += 0.06 * k[:, 0]

        if p.get('wear'):
            w = p['wear'] * ss(0.14, 0.58, convex[s]) * (0.45 + 0.55 * ss(0.30, 0.70, n2[s]))
            c = c + (lin(p.get('wear_col', '#909090')) - c) * w[:, None]
            r = r + (0.44 - r) * w
            mt = mt + (p.get('wear_metal', mt) - mt) * w

        if p.get('rust'):
            q = n2[s] * 0.55 + (1.0 - ao[s]) * 0.40 + n3[s] * 0.15
            rr = np.clip(p['rust'] * ss(0.52, 0.78, q) * 2.2, 0.0, 0.82)
            c = c + (rust_col * (0.78 + 0.44 * n1[s])[:, None] - c) * rr[:, None]
            r = r + (0.90 - r) * rr
            mt = mt * (1.0 - rr)

        if p.get('grime') and not overhead:
            g = p['grime'] * (0.65 * (1.0 - ss(0.0, 0.14, y[s])) + 0.45 * (1.0 - ao[s])) * (0.6 + 0.7 * n2[s])
            g = np.clip(g, 0.0, 0.78)
            c = c + (dust * (0.8 + 0.4 * n1[s])[:, None] - c) * g[:, None]
            r = r + (0.92 - r) * g
            mt = mt * (1.0 - g * 0.8)

        # Crevice AO modulation in albedo (softened so ORM R-channel AO doesn't double-crush shadows)
        c *= (0.58 + 0.42 * ao[s])[:, None]
        col[s] = c
        rough[s] = r
        metal[s] = mt
        height[s] = h

    # Derive clean tangent-space normal map from 2D height field strictly inside UV islands
    h2 = height.reshape(res, res)
    m2 = mask.reshape(res, res)
    # Zero gradients wherever neighboring pixel crosses UV gutter or paint boundary
    pid2 = pid.reshape(res, res)
    dx = np.zeros_like(h2)
    dy = np.zeros_like(h2)
    same_x = m2[:, :-1] & m2[:, 1:] & (pid2[:, :-1] == pid2[:, 1:])
    same_y = m2[:-1, :] & m2[1:, :] & (pid2[:-1, :] == pid2[1:, :])
    dx[:, :-1] = np.where(same_x, h2[:, 1:] - h2[:, :-1], 0.0)
    dy[:-1, :] = np.where(same_y, h2[1:, :] - h2[:-1, :], 0.0)
    strength = 2.6
    nx = -dx * strength
    ny = -dy * strength
    nz = np.ones_like(h2)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz)
    nrm8 = np.stack([
        np.clip(np.round((nx * inv_l * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny * inv_l * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz * inv_l * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=2).astype(np.uint8).reshape(res * res, 3)

    return np.clip(col, 0.0, 1.0), np.clip(rough, 0.06, 1.0), np.clip(metal, 0.0, 1.0), nrm8


def make_image(name, rgb8, res, colorspace):
    img = bpy.data.images.new(name, res, res, alpha=False)
    img.colorspace_settings.name = colorspace
    px = np.ones((res * res, 4), dtype=np.float32)
    px[:, :3] = rgb8.astype(np.float32) / 255.0
    img.pixels.foreach_set(px.ravel())
    path = os.path.join(bpy.app.tempdir, f'{name}.png')
    img.filepath_raw = path
    img.file_format = 'PNG'
    img.save()
    return img


def assign_body_material(obj, albedo_img, nrm_img, mr_img):
    """Assign single `body` PBR material sharing albedo, tangent-space normal, and ORM textures."""
    me = obj.data
    me.materials.clear()
    mat = bpy.data.materials.new('body')
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')

    t0 = nt.nodes.new('ShaderNodeTexImage')
    t0.image = albedo_img
    nt.links.new(t0.outputs['Color'], bsdf.inputs['Base Color'])

    t1 = nt.nodes.new('ShaderNodeTexImage')
    t1.image = nrm_img
    nm = nt.nodes.new('ShaderNodeNormalMap')
    nm.inputs['Strength'].default_value = 0.85
    nt.links.new(t1.outputs['Color'], nm.inputs['Color'])
    nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

    t2 = nt.nodes.new('ShaderNodeTexImage')
    t2.image = mr_img
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(t2.outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])

    me.materials.append(mat)
    if 'paint' in me.attributes:
        me.attributes.remove(me.attributes['paint'])


def export_glb(obj, path):
    select_only(obj)
    props = bpy.ops.export_scene.gltf.get_rna_type().properties
    kw = dict(
        filepath=path,
        export_format='GLB',
        use_selection=True,
        export_image_format='JPEG',
        export_jpeg_quality=JPEG_QUALITY,
        export_yup=True,
        export_apply=True,
        export_texcoords=True,
        export_normals=True,
        export_tangents=False,
        export_materials='EXPORT',
        export_animations=False,
        export_skins=False,
        export_morph=False,
        export_extras=False,
        export_cameras=False,
        export_lights=False,
        export_all_vertex_colors=False,
    )
    if 'export_vertex_color' in props:
        vc = props['export_vertex_color'].enum_items.keys()
        if 'NONE' in vc:
            kw['export_vertex_color'] = 'NONE'
    if 'export_attributes' in props:
        kw['export_attributes'] = False
    bpy.ops.export_scene.gltf(**kw)


def read_glb(path):
    """Audit exported GLB: glTF 2.0 header, bounds, triangles, materials, baseline JPEG images & UV range."""
    data = open(path, 'rb').read()
    magic, ver, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF' and ver == 2 and length == len(data), f'{path}: invalid GLB header'
    off = 12
    js, blob = None, b''
    while off < length:
        clen, ctype = struct.unpack_from('<I4s', data, off)
        chunk = data[off + 8: off + 8 + clen]
        if ctype == b'JSON':
            js = json.loads(chunk)
        elif ctype == b'BIN\x00':
            blob = chunk
        off += 8 + clen
    mn, mx = [1e9] * 3, [-1e9] * 3
    tris = 0
    for mesh in js['meshes']:
        for prim in mesh['primitives']:
            acc = js['accessors'][prim['attributes']['POSITION']]
            for i in range(3):
                mn[i] = min(mn[i], acc['min'][i])
                mx[i] = max(mx[i], acc['max'][i])
            tris += (js['accessors'][prim['indices']]['count'] if 'indices' in prim else acc['count']) // 3
            assert 'TEXCOORD_0' in prim['attributes'], f'{path}: missing TEXCOORD_0'
            assert 'NORMAL' in prim['attributes'], f'{path}: missing NORMAL'
    images = []
    for img in js.get('images', []):
        bv = js['bufferViews'][img['bufferView']]
        b = blob[bv.get('byteOffset', 0): bv.get('byteOffset', 0) + bv['byteLength']]
        baseline = b[:2] == b'\xff\xd8' and b'\xff\xc0' in b and b'\xff\xc2' not in b
        w = h = None
        i = b.find(b'\xff\xc0')
        if i >= 0:
            h, w = struct.unpack_from('>HH', b, i + 5)
        images.append({'mime': img.get('mimeType'), 'baseline': baseline, 'size': [w, h], 'bytes': len(b)})
    mats = [mt.get('name') for mt in js.get('materials', [])]
    mat0 = js['materials'][0]
    has_maps = {
        'baseColor': 'baseColorTexture' in mat0.get('pbrMetallicRoughness', {}),
        'normal': 'normalTexture' in mat0,
        'metallicRoughness': 'metallicRoughnessTexture' in mat0.get('pbrMetallicRoughness', {}),
    }
    return {
        'min': mn, 'max': mx, 'dims': [mx[i] - mn[i] for i in range(3)],
        'triangles': tris, 'materials': mats, 'images': images, 'hasMaps': has_maps,
    }


def build_hero(name, spec):
    os.makedirs(OUT_DIR, exist_ok=True)
    reset()
    m = Mesh()
    spec['build'](m)
    res = spec.get('atlas', ATLAS_PX)
    obj, paints = to_object(m, name)

    if spec.get('bevel'):
        w, seg = spec['bevel']
        select_only(obj)
        mod = obj.modifiers.new('bevel', 'BEVEL')
        mod.width = w
        mod.segments = seg
        mod.limit_method = 'ANGLE'
        mod.angle_limit = math.radians(48)
        mod.use_clamp_overlap = True
        bpy.ops.object.modifier_apply(modifier='bevel')
        obj.data.set_sharp_from_angle(angle=SHARP_ANGLE)

    unwrap(obj)
    pid, P_pos, Nn, ao, edge, mask = bake(obj, res, spec.get('overhead', False), spec.get('ao', 0.30))
    col, rough, metal, nrm8 = weather_and_normals(name, paints, pid, P_pos, Nn, ao, edge, mask, res, spec.get('overhead', False))

    albedo_img = make_image(f'{name}-albedo', to_srgb8(col), res, 'sRGB')
    nrm_img = make_image(f'{name}-normal', nrm8, res, 'Non-Color')
    mr8 = np.stack([
        np.clip(np.round(ao * 255.0), 0, 255),
        np.clip(np.round(rough * 255.0), 0, 255),
        np.clip(np.round(metal * 255.0), 0, 255),
    ], axis=1).astype(np.uint8)
    mr_img = make_image(f'{name}-orm', mr8, res, 'Non-Color')

    assign_body_material(obj, albedo_img, nrm_img, mr_img)
    out_path = os.path.join(OUT_DIR, f'{name}-v1.glb')
    export_glb(obj, out_path)

    info = read_glb(out_path)
    raw = open(out_path, 'rb').read()
    assert info['materials'][0] == 'body', f'{name}: first material {info["materials"][0]}'
    assert all(im['baseline'] and im['mime'] == 'image/jpeg' for im in info['images']), f'{name}: images {info["images"]}'
    assert all(info['hasMaps'].values()), f'{name}: missing PBR maps {info["hasMaps"]}'

    row = {
        'path': f'public/assets/park-heroes/{name}-v1.glb',
        'url': f'/assets/park-heroes/{name}-v1.glb',
        'slot': spec['slot'],
        'pivotAnchor': spec['pivot'],
        'sha256': hashlib.sha256(raw).hexdigest(),
        'bytes': len(raw),
        'triangles': info['triangles'],
        'dimensionsM': [round(d, 4) for d in info['dims']],
        'boundsM': {'min': [round(x, 4) for x in info['min']], 'max': [round(x, 4) for x in info['max']]},
        'atlasPx': res,
        'materials': info['materials'],
        'maps': info['hasMaps'],
        'images': info['images'],
        'source': {
            'generator': 'procedural Blender 5.1 model + Cycles-baked albedo/normal/ORM atlas (scripts/assets/build-park-heroes-v1.py)',
            'script': 'scripts/assets/build-park-heroes-v1.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'authored for this repository',
        },
    }
    print(f'[park-heroes-v1] {name}: {info["triangles"]} tris, {len(raw):,} B, dims={row["dimensionsM"]}, '
          f'bounds=[{row["boundsM"]["min"]}..{row["boundsM"]["max"]}], imgs={[im["size"] for im in info["images"]]}')
    return row


# ============================================================================ studio inspection renders

def render_studio_sheets(render_dir, names):
    """Render Cycles studio turntable/contact sheets of re-imported `.glb` files for visual QA."""
    os.makedirs(render_dir, exist_ok=True)
    reset()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 48
    sc.cycles.use_denoising = True
    for vt in ('AgX', 'Filmic', 'Standard'):
        try:
            sc.view_settings.view_transform = vt
            break
        except TypeError:
            continue

    world = bpy.data.worlds.new('studio_world')
    sc.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.58, 0.62, 0.68, 1.0)
    bg.inputs['Strength'].default_value = 0.75

    # Warm golden-hour key sun + cool skylight fill
    sun = bpy.data.objects.new('sun_key', bpy.data.lights.new('sun_key', 'SUN'))
    sun.data.energy = 3.8
    sun.data.color = (1.0, 0.93, 0.82)
    sun.data.angle = math.radians(2.5)
    sun.rotation_euler = (math.radians(46), math.radians(12), math.radians(-38))
    sc.collection.objects.link(sun)

    fill = bpy.data.objects.new('sun_fill', bpy.data.lights.new('sun_fill', 'SUN'))
    fill.data.energy = 1.1
    fill.data.color = (0.76, 0.86, 1.0)
    fill.data.angle = math.radians(18.0)
    fill.rotation_euler = (math.radians(58), math.radians(-10), math.radians(140))
    sc.collection.objects.link(fill)

    gmat = bpy.data.materials.new('studio_ground')
    gmat.use_nodes = True
    gbsdf = next(n for n in gmat.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    gbsdf.inputs['Base Color'].default_value = (0.24, 0.23, 0.22, 1.0)
    gbsdf.inputs['Roughness'].default_value = 0.85

    def bounds(objs):
        bpy.context.view_layer.update()
        pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
        return (
            Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts))),
            Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts))),
        )

    def shoot(path, objs, res_x, res_y, az, el=24.0, pad=1.14):
        mn, mx = bounds(objs)
        c = (mn + mx) * 0.5
        cam_d = bpy.data.cameras.new('cam')
        cam_d.type = 'ORTHO'
        cam = bpy.data.objects.new('cam', cam_d)
        sc.collection.objects.link(cam)
        d = Vector((
            math.sin(math.radians(az)) * math.cos(math.radians(el)),
            -math.cos(math.radians(az)) * math.cos(math.radians(el)),
            math.sin(math.radians(el)),
        ))
        cam.location = c + d * 40.0
        cam.rotation_euler = (-d).to_track_quat('-Z', 'Y').to_euler()
        rot = cam.rotation_euler.to_matrix()
        right, upv = rot @ Vector((1, 0, 0)), rot @ Vector((0, 1, 0))
        corners = [Vector((x, y, z)) for x in (mn.x, mx.x) for y in (mn.y, mx.y) for z in (mn.z, mx.z)]
        w = max(abs((p - c).dot(right)) for p in corners) * 2.0
        h = max(abs((p - c).dot(upv)) for p in corners) * 2.0
        cam_d.ortho_scale = max(w, h * (res_x / res_y)) * pad
        cam_d.clip_end = 500.0
        sc.camera = cam
        sc.render.resolution_x, sc.render.resolution_y = res_x, res_y
        sc.render.filepath = path
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(cam, do_unlink=True)

    for name in names:
        glb_path = os.path.join(OUT_DIR, f'{name}-v1.glb')
        if not os.path.exists(glb_path):
            continue
        before = set(bpy.data.objects)
        bpy.ops.import_scene.gltf(filepath=glb_path)
        objs = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
        mn, mx = bounds(objs)
        # Place matte studio floor right under the imported model
        gme = bpy.data.meshes.new('g')
        span = max(mx.x - mn.x, mx.y - mn.y, 1.0) * 3.0
        cx, cy = (mn.x + mx.x) * 0.5, (mn.y + mx.y) * 0.5
        gme.from_pydata([
            (cx - span, cy - span, mn.z - 0.002),
            (cx + span, cy - span, mn.z - 0.002),
            (cx + span, cy + span, mn.z - 0.002),
            (cx - span, cy + span, mn.z - 0.002),
        ], [], [[0, 1, 2, 3]])
        gobj = bpy.data.objects.new('g', gme)
        gobj.data.materials.append(gmat)
        sc.collection.objects.link(gobj)
        el = 38.0 if name in ('victoria_lily_pad', 'victoria_lily_flower', 'windmill_crown_gear') else 22.0
        shoot(os.path.join(render_dir, f'studio-{name}.png'), objs, 900, 900, az=32.0, el=el)
        for o in objs + [gobj]:
            bpy.data.objects.remove(o, do_unlink=True)
    print(f'[park-heroes-v1] studio sheets rendered to {render_dir}')


# ============================================================================ main

def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    render_dir = None
    if '--renders' in argv:
        i = argv.index('--renders')
        render_dir = argv[i + 1]
        del argv[i:i + 2]
    no_build = '--no-build' in argv
    only = [a for a in argv if not a.startswith('--')] or list(HEROES)

    rows = {}
    if os.path.exists(PROVENANCE_PATH):
        rows = json.load(open(PROVENANCE_PATH)).get('assets', {})

    if not no_build:
        for name in only:
            rows[name] = build_hero(name, HEROES[name])
        os.makedirs(OUT_DIR, exist_ok=True)
        prov = {
            'version': 'park-heroes-v1',
            'note': 'Golden Gate Park & San Francisco landmark AAA hero GLBs sculpted and Cycles-baked '
                    'by scripts/assets/build-park-heroes-v1.py (zero external downloads or generated meshes). '
                    'Frame: glTF Y-up, single `body` material carrying 1024x1024 baseline-JPEG albedo, '
                    'tangent-space normal, and ORM (R=AO, G=roughness, B=metalness) textures.',
            'assets': {k: rows[k] for k in sorted(rows)},
        }
        with open(PROVENANCE_PATH, 'w') as f:
            json.dump(prov, f, indent=2)
            f.write('\n')
        print(f'[park-heroes-v1] wrote {PROVENANCE_PATH}')

    if render_dir:
        render_studio_sheets(render_dir, only)


if __name__ == '__main__':
    main()
