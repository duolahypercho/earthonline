"""Build the 1925 San Francisco Chinatown Grant Avenue Dragon Streetlight hero GLB
(v1, 4K Cycles-baked PBR + semantic shader tags).

Usage (headless, Blender 4.5 / 5.x):
  /Applications/Blender.app/Contents/MacOS/Blender -b --factory-startup \\
      --python scripts/assets/build-chinatown-lamp-v1.py -- \\
      [--renders DIR] [--no-build]

Asset built into public/assets/street-props/:
  lampGrantDragon-v1.glb - Historic 1925 Walter D'Arcy Ryan San Francisco Chinatown
                           Grant Avenue Dragon Streetlight (6.26 m tall, luminaire
                           center y = 5.12 m matching LAMP_HEAD.column):
                             - Octagonal oxblood-red cast-iron pedestal with 8 raised
                               beveled cream-gold shield cartouche panels & lotus torus rings
                             - Swelled 16-flute jade-turquoise lotus calyx bulb, slender
                               fluted bamboo shaft & 3 matching jade-turquoise bamboo node rings
                             - Chinese-red molded lotus capital encircled by twin sculpted 3D
                               coiling antique-bronze imperial dragons with serrated dorsal
                               crests, clawed talons gripping shaft & lantern, and roaring
                               horned dragon heads
                             - Hexagonal Chinese-red pagoda lantern with 6 warm frosted
                               milk-glass panes (lamp_glass:emissive-glass), 3D antique-gold
                               Chinese huiwen key-fret lattice brackets, carved bamboo-leaf
                               transom frieze, 36-rib concave fluted pagoda roof with 6
                               upturned volute eaves, 12 stacked hanging bronze temple bells,
                               and tiered red-and-bronze lotus spire finial.

Provenance manifest written alongside the GLB:
  public/assets/street-props/chinatown-props-v1.provenance.json

Frame convention (matches embarcadero-props-v1 and eo-render props_lib.rs):
  glTF Y-up, metres, scale 1.0, origin at ground center y = 0.0,
  +X along street frontage (twin coiling dragons frame +/-X in bold silhouette),
  -Z toward roadway front, +Z toward sidewalk back.
  Embeds ONE shared 4K (4096x4096) baseline JPEG PBR triple reused across all
  semantic material slots: albedo (sRGB), tangent-space normal (OpenGL +Y), and ORM
  (R=AO, G=roughness, B=metalness). Each glTF material carries `extras.shaderTag`,
  `extras.surfaceClass`, and `extras.surfaceTagId` matching `eo_assets::material_tags`.
"""

import bpy
import gc
import hashlib
import json
import math
import os
import struct
import sys
import tempfile
import zlib

import numpy as np
from mathutils import Matrix, Quaternion, Vector

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_DIR = os.path.join(ROOT, 'public', 'assets', 'street-props')
OUT_PROV = os.path.join(OUT_DIR, 'chinatown-props-v1.provenance.json')

ATLAS_PX = 4096
AO_BAKE_PX = 2048
JPEG_QUALITY = 88
BAKE_MARGIN_4K = 24
BAKE_MARGIN_2K = 12
STRIP_H = 512
SHARP_ANGLE = math.radians(40.0)
TAU = math.tau

# Warm 3000 K night luminaire glow (normalized to unit peak, matching street-props-v2).
LAMP_EMISSIVE = (1.0, 0.73, 0.45)

SOURCES = [
    dict(
        id='sf-chinatown-dragon-streetlight-1925',
        value=(
            "Historic 1925 San Francisco Chinatown Grant Avenue dragon streetlamp designed by "
            "Walter D'Arcy Ryan (43 cast-iron standards along Grant Ave from Bush to Broadway, "
            "~20.5 ft / 6.26 m overall height, luminaire center 5.12 m, octagonal oxblood-red & "
            "cream-gold paneled base, fluted jade-turquoise lotus bulb and bamboo-node shaft, "
            "twin coiling antique-bronze Chinese dragons gripping a hexagonal Chinese-red pagoda "
            "lantern with gold huiwen key-fret lattice, bamboo frieze, curved fluted pagoda roof "
            "with 6 upturned scroll eaves and 12 stacked hanging bronze bells)"
        ),
        url='https://www.sfpuc.gov/sites/default/files/documents/20220201StreetlightCatalog.pdf',
        usedFor=(
            'lampGrantDragon-v1.glb overall height (6.26 m), luminaire center (5.12 m), octagonal '
            'paneled pedestal, fluted jade-turquoise bamboo shaft, twin coiling bronze dragons, '
            'hexagonal red pagoda lantern, gold fretwork and 12 hanging bells'
        ),
    ),
]

# ============================================================================ paints
# Physically calibrated sRGB base albedos, roughness & weathering parameters for 4K synthesis.
P = dict
PAINTS = {
    # Deep rich oxblood-maroon cast-iron pedestal plinth, panel borders & scotia moldings (ref_0.jpg)
    'base_red': P(
        c='#541719', r=0.46, m=0.08, mottle=0.18, fade=0.12, streak=0.30, grime=0.46,
        wear=0.52, wear_col='#332927', wear_metal=0.48, rust=0.26, cast_grain=1.25, bump=0.015,
    ),
    # Warm aged parchment-cream enamel on octagonal shield plaques & lotus torus cushions
    'base_cream': P(
        c='#c4aa74', r=0.48, m=0.04, mottle=0.15, fade=0.10, streak=0.32, grime=0.40,
        wear=0.44, wear_col='#7c6848', wear_metal=0.28, rust=0.14, cast_grain=1.10, bump=0.012,
    ),
    # Authentic rich SF Chinatown jade-teal enamel on fluted lotus bulb, shaft & bamboo nodes
    'shaft_jade': P(
        c='#1e9482', r=0.40, m=0.08, mottle=0.16, fade=0.14, streak=0.28, grime=0.22,
        wear=0.48, wear_col='#193f3b', wear_metal=0.46, rust=0.14, salt=0.12, cast_grain=1.20, bump=0.014,
    ),
    # Deep Chinese-crimson enamel on hexagonal lantern mullions, stepped base tray & lotus capital
    'lantern_red': P(
        c='#841a18', r=0.44, m=0.08, mottle=0.18, fade=0.15, streak=0.30, grime=0.26,
        wear=0.58, wear_col='#3d312e', wear_metal=0.52, rust=0.18, salt=0.08, cast_grain=1.20, bump=0.014,
    ),
    # Sun-baked dusty weathered Chinese-crimson on the exposed fluted pagoda roof tiles (ref_3.jpg)
    'roof_red': P(
        c='#8e2624', r=0.54, m=0.06, mottle=0.20, fade=0.26, streak=0.34, grime=0.28,
        wear=0.54, wear_col='#493936', wear_metal=0.46, rust=0.16, salt=0.10, cast_grain=1.25, bump=0.015,
    ),
    # Deep shadowed crimson underside soffit & bamboo-frieze recess backing
    'lantern_red_dark': P(
        c='#4a1110', r=0.66, m=0.05, mottle=0.14, fade=0.04, streak=0.22, grime=0.36,
        wear=0.24, wear_col='#2d2321', wear_metal=0.34, rust=0.12, cast_grain=1.0, bump=0.011,
    ),
    # Sculpted antique cast bronze twin coiling imperial dragons (4K diamond scales + verdigris)
    'dragon_bronze': P(
        c='#927133', r=0.36, m=0.84, mottle=0.20, fade=0.06, streak=0.18, grime=0.22,
        wear=0.58, wear_col='#cda95a', wear_metal=0.92, verdigris=0.42, scales=1.0, bump=0.022,
    ),
    # Weathered antique gilt-bronze Chinese huiwen key-fretwork, bamboo frieze & 12 hanging bells
    'fretwork_gold': P(
        c='#a4833e', r=0.38, m=0.80, mottle=0.18, fade=0.08, streak=0.20, grime=0.20,
        wear=0.52, wear_col='#d6b566', wear_metal=0.90, verdigris=0.32, cast_grain=0.90, bump=0.013,
    ),
    # Weathered cast-iron base anchor bolts & lower shaft utility access door fasteners
    'fasteners': P(
        c='#3c3e40', r=0.64, m=0.52, mottle=0.20, grime=0.42,
        wear=0.36, wear_col='#74787a', wear_metal=0.76, rust=0.68, cast_grain=1.2, bump=0.018,
    ),
    # Aged warm-parchment frosted milk-glass lantern panes (center y = 5.120 m == LAMP_HEAD.column)
    'lamp_glass': P(
        c='#dfd4bc', r=0.28, m=0.00, mottle=0.06, dust=0.24, glass_patina=1.0, bump=0.003,
    ),
}

# Semantic glTF material slots matching `eo_assets::material_tags::SurfaceTag` IDs:
#   1 = painted-metal, 3 = cast-iron, 4 = emissive-glass, 11 = bronze/copper
SEMANTIC_MATS = {
    'lampGrantDragon': [
        dict(name='grant_base_red:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('base_red',)),
        dict(name='grant_base_cream:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('base_cream',)),
        dict(name='grant_shaft_jade:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('shaft_jade',)),
        dict(name='grant_lantern_red:painted-metal', shaderTag='painted-metal', surfaceClass='painted-metal',
             surfaceTagId=1, paints=('lantern_red', 'roof_red', 'lantern_red_dark')),
        dict(name='grant_dragon_bronze:bronze:aged', shaderTag='bronze:aged', surfaceClass='bronze-copper',
             surfaceTagId=11, paints=('dragon_bronze',)),
        dict(name='grant_fretwork_gold:bronze:aged', shaderTag='bronze:aged', surfaceClass='bronze-copper',
             surfaceTagId=11, paints=('fretwork_gold',)),
        dict(name='grant_fasteners:cast-iron', shaderTag='cast-iron', surfaceClass='cast-iron',
             surfaceTagId=3, paints=('fasteners',)),
        dict(name='lamp_glass:emissive-glass', shaderTag='emissive-glass', surfaceClass='emissive-glass',
             surfaceTagId=4, paints=('lamp_glass',), emissive=LAMP_EMISSIVE),
    ],
}


def lin_hex(hexstr):
    h = hexstr.lstrip('#')
    c = [int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4)]
    return np.array([x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c], dtype=np.float32)


def srgb_encode(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055).astype(np.float32)


# ============================================================================ mesh kit

class Mesh:
    """Collector of vertices, faces, and per-face paint tags in glTF Y-up space."""

    def __init__(self):
        self.v = []
        self.f = []
        self.p = []

    def vert(self, pt):
        i = len(self.v)
        self.v.append(Vector(pt))
        return i

    def face(self, idx, paint):
        assert paint in PAINTS, paint
        if len(idx) >= 3 and len(set(idx)) == len(idx):
            self.f.append(tuple(idx))
            self.p.append(paint)

    def mark(self):
        return len(self.v), len(self.f)

    def apply(self, mk, mat):
        for i in range(mk[0], len(self.v)):
            self.v[i] = mat @ self.v[i]

    def place(self, mk, at=(0, 0, 0), axis=None, q=None, scale=None):
        mat = Matrix.Identity(4)
        if scale is not None:
            mat = Matrix.Diagonal((scale[0], scale[1], scale[2], 1.0))
        if axis is not None:
            d = Vector(axis).normalized()
            u = Vector((0, 1, 0))
            if d.dot(u) < -0.99999:
                rot = Quaternion((1, 0, 0), math.pi)
            else:
                rot = u.rotation_difference(d)
            mat = rot.to_matrix().to_4x4() @ mat
        if q is not None:
            mat = q.to_matrix().to_4x4() @ mat
        mat = Matrix.Translation(Vector(at)) @ mat
        self.apply(mk, mat)

    def newell(self, idx):
        n = Vector((0.0, 0.0, 0.0))
        k = len(idx)
        for i in range(k):
            a, b = self.v[idx[i]], self.v[idx[(i + 1) % k]]
            n.x += (a.y - b.y) * (a.z + b.z)
            n.y += (a.z - b.z) * (a.x + b.x)
            n.z += (a.x - b.x) * (a.y + b.y)
        return n

    def centroid(self, idx):
        s = Vector((0.0, 0.0, 0.0))
        for i in idx:
            s += self.v[i]
        return s / len(idx)

    def reverse(self, fi):
        self.f[fi] = tuple(reversed(self.f[fi]))

    def orient_from(self, f0, centre):
        c = Vector(centre)
        for fi in range(f0, len(self.f)):
            if self.newell(self.f[fi]).dot(self.centroid(self.f[fi]) - c) < 0:
                self.reverse(fi)

    def orient_cap(self, fi, outward):
        if self.newell(self.f[fi]).dot(Vector(outward)) < 0:
            self.reverse(fi)


def _bridge(m, rings, centres, paint, closed=True):
    f0 = len(m.f)
    for k in range(len(rings) - 1):
        a, b = rings[k], rings[k + 1]
        n = len(a)
        for i in range(n if closed else n - 1):
            j = (i + 1) % n
            seen = []
            for idx in (a[i], a[j], b[j], b[i]):
                if idx not in seen:
                    seen.append(idx)
            if len(seen) >= 3:
                m.face(seen, paint)
    score = 0.0
    for fi in range(f0, len(m.f)):
        idx = m.f[fi]
        nrm = m.newell(idx)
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


def sweep(m, pts, radii, sides, paint, caps=True, closed_loop=False, squash=None, phase=0.0,
          return_frames=False, rib_amp=0.0):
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
    ref = Vector((0, 0, 1)) if abs(t0.z) < 0.9 else Vector((1, 0, 0))
    nrm = t0.cross(ref).normalized()
    prev = t0
    rings, centres, frames = [], [], []
    for i in range(n):
        t = tan(i)
        nrm = (prev.rotation_difference(t) @ nrm).normalized()
        prev = t
        b = t.cross(nrm)
        r_i = rad(i)
        if rib_amp > 0.0 and 0 < i < n - 1:
            r_i *= 1.0 + rib_amp * (1.0 if (i % 2 == 0) else -0.5)
        ring = []
        for j in range(sides):
            a = phase + TAU * j / sides
            d = nrm * (math.cos(a) * (squash or 1.0)) + b * math.sin(a)
            ring.append(m.vert(pts[i] + d * r_i))
        rings.append(ring)
        centres.append(tuple(pts[i]))
        if return_frames:
            frames.append((pts[i], t, nrm.copy(), b.copy(), r_i))
    if closed_loop:
        rings.append(rings[0])
        centres.append(centres[0])
    _bridge(m, rings, centres, paint)
    if caps and not closed_loop:
        m.face(list(rings[0]), paint)
        m.orient_cap(len(m.f) - 1, -tan(0))
        m.face(list(rings[n - 1]), paint)
        m.orient_cap(len(m.f) - 1, tan(n - 1))
    if return_frames:
        return frames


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
        return
    mk = m.mark()
    box(m, (-w / 2, 0.0, -t / 2), (w / 2, L, t / 2), paint)
    dn = d / L
    u = Vector((0, 1, 0))
    q = Quaternion((1, 0, 0), math.pi) if dn.dot(u) < -0.99999 else u.rotation_difference(dn)
    m.place(mk, at=p0, q=q)


def bez(p, k):
    p = [Vector(x) for x in p]
    out = []
    for i in range(k + 1):
        t = i / k
        u = 1.0 - t
        out.append(p[0] * (u * u * u) + p[1] * (3 * u * u * t) + p[2] * (3 * u * t * t) + p[3] * (t * t * t))
    return out


def catmull_rom(ctrl, sub=4):
    """Smooth Catmull-Rom spline passing directly through every control point."""
    pts = [Vector(p) for p in ctrl]
    ext = [pts[0] + (pts[0] - pts[1])] + pts + [pts[-1] + (pts[-1] - pts[-2])]
    out = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        steps = sub if i < len(ext) - 3 else sub + 1
        for s in range(steps):
            t = s / sub
            t2, t3 = t * t, t * t * t
            v = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(v)
    return out


def flutes(n, depth):
    return lambda a: 1.0 - depth * (0.5 - 0.5 * math.cos(n * a))


# ============================================================================ Chinatown Dragon Streetlight

def _build_pedestal(m):
    """Octagonal cast-iron base pedestal (y = 0.000..0.745 m) matching Grant Avenue ref_0.jpg:
    dark oxblood-red stepped octagonal plinth with 8 raised beveled cream-gold shield cartouche
    plaques, swelled cream-gold torus cushion, red scotia cove, and upper cream lotus collar."""
    oct_phase = math.pi / 8.0

    # 1. Stepped octagonal oxblood-red foot plinth (y = 0.000..0.072 m)
    lathe(m, [
        (0.258, 0.000), (0.258, 0.036), (0.248, 0.048), (0.242, 0.072),
    ], 8, 'base_red', phase=oct_phase, caps=(True, True))

    # 4 cast-iron base anchor hex bolts tucked on the diagonal foot shoulders
    for k in range(4):
        a = (k * 0.5 + 0.25) * math.pi
        lathe(m, [(0.017, 0.0), (0.017, 0.007), (0.011, 0.008), (0.011, 0.024)], 6, 'fasteners',
              at=(0.226 * math.cos(a), 0.036, 0.226 * math.sin(a)), caps=(False, True))

    # 2. Octagonal oxblood-red pedestal body drum (y = 0.070..0.342 m)
    lathe(m, [
        (0.240, 0.070), (0.236, 0.205), (0.230, 0.342),
    ], 8, 'base_red', phase=oct_phase, caps=(False, True))

    # 8 raised beveled cream-gold octagonal shield cartouche plaques (1 per face, matching ref_0.jpg!)
    # Apothem of 8-gon at r = 0.235 is 0.235 * cos(22.5 deg) = 0.2171 m; face width = 0.1798 m.
    for k in range(8):
        ang = k * (TAU / 8.0)
        q = Quaternion((0, 1, 0), -ang)
        mk = m.mark()
        # Stepped beveled cream-gold Chinese arch-topped shield plaque in local face coords (+X outward)
        # Base outer skirt at x = 0.215..0.227, front raised beveled face at x = 0.230
        hw_b, hw_m, hw_t = 0.068, 0.070, 0.046
        y0, ym, yt, ypk = 0.098, 0.248, 0.292, 0.314
        # Back profile (seated slightly inside red wall at x = 0.214 -> zero floating seams!)
        pts_back = [
            (0.214, y0, -hw_b), (0.214, ym, -hw_m), (0.214, yt, -hw_t),
            (0.214, ypk, 0.0),
            (0.214, yt, hw_t), (0.214, ym, hw_m), (0.214, y0, hw_b),
        ]
        # Mid chamfer shoulder
        pts_mid = [
            (0.227, y0 + 0.004, -hw_b * 0.96), (0.227, ym, -hw_m * 0.96), (0.227, yt - 0.002, -hw_t * 0.95),
            (0.227, ypk - 0.004, 0.0),
            (0.227, yt - 0.002, hw_t * 0.95), (0.227, ym, hw_m * 0.96), (0.227, y0 + 0.004, hw_b * 0.96),
        ]
        # Front proud beveled shield face
        pts_front = [
            (0.233, y0 + 0.012, -hw_b * 0.84), (0.233, ym - 0.004, -hw_m * 0.84), (0.233, yt - 0.008, -hw_t * 0.80),
            (0.233, ypk - 0.012, 0.0),
            (0.233, yt - 0.008, hw_t * 0.80), (0.233, ym - 0.004, hw_m * 0.84), (0.233, y0 + 0.012, hw_b * 0.84),
        ]
        rb = [m.vert(p) for p in pts_back]
        rm = [m.vert(p) for p in pts_mid]
        rf = [m.vert(p) for p in pts_front]
        _bridge(m, [rb, rm, rf], [(0.214, 0.205, 0.0), (0.227, 0.205, 0.0), (0.233, 0.205, 0.0)], 'base_cream')
        # Front cap (triangulated fan from center boss so subtle convexity catches sunlight!)
        vc = m.vert((0.236, 0.204, 0.0))
        nf = len(rf)
        for i in range(nf):
            j = (i + 1) % nf
            m.face([vc, rf[i], rf[j]], 'base_cream')
            m.orient_cap(len(m.f) - 1, (1, 0, 0))
        m.place(mk, q=q)

    # 3. Stepped oxblood-red shoulder transition (octagonal -> circular, y = 0.340..0.402 m)
    lathe(m, [
        (0.236, 0.340), (0.236, 0.358), (0.214, 0.376), (0.194, 0.402),
    ], 16, 'base_red', phase=oct_phase, caps=(False, False))

    # 4. Bold swelled cream-gold torus cushion (y = 0.400..0.528 m, 36-sided silky smooth!)
    lathe(m, [
        (0.194, 0.400), (0.210, 0.416), (0.222, 0.438), (0.227, 0.460),
        (0.223, 0.484), (0.210, 0.506), (0.192, 0.519), (0.174, 0.528),
    ], 36, 'base_cream', caps=(False, False))

    # 5. Deep oxblood-red concave scotia cove (y = 0.526..0.614 m, cleanly tucked inside upper cream collar!)
    lathe(m, [
        (0.176, 0.526), (0.160, 0.542), (0.150, 0.562), (0.148, 0.578),
        (0.154, 0.596), (0.160, 0.614),
    ], 36, 'base_red', caps=(False, False))

    # 6. Upper cream-gold lotus cushion ring (y = 0.606..0.696 m, 48-sided silky smooth 16-lobe!)
    lathe(m, [
        (0.168, 0.606), (0.180, 0.622), (0.187, 0.644), (0.185, 0.666),
        (0.174, 0.682), (0.156, 0.696),
    ], 48, 'base_cream', shape=flutes(16, 0.022), caps=(False, False))

    # 7. Narrow oxblood-red upper seating collar (y = 0.694..0.746 m)
    lathe(m, [
        (0.158, 0.694), (0.162, 0.712), (0.150, 0.730), (0.134, 0.746),
    ], 36, 'base_red', caps=(False, False))


def _build_shaft_and_capital(m):
    """Jade-turquoise 16-flute lotus bulb, bamboo-node shaft (y = 0.744..4.155 m),
    utility inspection door, and Chinese-red molded lotus capital neck (y = 4.150..4.660 m)."""
    # 1. Silky-smooth 64-sided 16-flute jade-turquoise lotus calyx bulb (y = 0.744..1.305 m)
    bulb = [
        (0.132, 0.744), (0.146, 0.790), (0.157, 0.848), (0.163, 0.912),
        (0.161, 0.980), (0.152, 1.052), (0.138, 1.132), (0.122, 1.216), (0.104, 1.305),
    ]
    lathe(m, bulb, 64, 'shaft_jade', shape=flutes(16, 0.052), caps=(False, False))

    # 2. Jade-turquoise double-beaded collar directly above the lotus bulb (y = 1.302..1.385 m)
    lathe(m, [
        (0.104, 1.302), (0.118, 1.320), (0.108, 1.340),
        (0.116, 1.360), (0.095, 1.385),
    ], 32, 'shaft_jade', caps=(False, False))

    # 3. Slender tapered jade-turquoise bamboo shaft (y = 1.382..4.158 m)
    lathe(m, [
        (0.094, 1.382), (0.086, 2.020), (0.079, 2.760), (0.073, 3.440), (0.068, 4.158),
    ], 32, 'shaft_jade', shape=flutes(16, 0.022), caps=(False, False))

    # 4. Three sculpted jade-turquoise bamboo node rings (matching ref_0.jpg — same turquoise as shaft!)
    for (yn, r_base) in ((2.020, 0.086), (2.760, 0.079), (3.440, 0.073)):
        lathe(m, [
            (r_base, yn - 0.040),
            (r_base + 0.015, yn - 0.022),
            (r_base + 0.008, yn - 0.004),
            (r_base + 0.016, yn + 0.016),
            (r_base + 0.011, yn + 0.032),
            (r_base - 0.001, yn + 0.044),
        ], 24, 'shaft_jade', caps=(False, False))

    # Subtle rectangular cast-iron utility access hatch on sidewalk (+Z) face of lower shaft
    box(m, (-0.038, 1.460, 0.076), (0.038, 1.720, 0.098), 'shaft_jade')
    for sy in (1.488, 1.692):
        lathe(m, [(0.006, 0.0), (0.006, 0.008)], 6, 'fasteners',
              at=(0.0, sy, 0.098), axis=(0, 0, 1), caps=(False, True))

    # 5. Compact Chinese-red sculpted upper lotus-vase capital neck (y = 4.150..4.660 m, matching ref_3.jpg!)
    lathe(m, [
        (0.068, 4.150),
        (0.088, 4.175),
        (0.080, 4.205),
        (0.104, 4.285),
        (0.108, 4.365),
        (0.092, 4.445),
        (0.078, 4.505),
        (0.104, 4.575),
        (0.145, 4.628),
        (0.180, 4.660),
    ], 28, 'lantern_red', shape=flutes(12, 0.035), caps=(False, True))


def _build_dragon_head(m, at, yaw_rad, pitch_rad, flip_z=1.0):
    """Sculpted imperial Chinese dragon head with roaring open jaws, fangs, curled snout,
    brow bosses, eyes, swept-back stag antlers, flowing cheek mane, and twin S-curved barbels.
    Authored in local head frame (+X snout forward, +Y up, +Z lateral), then transformed."""
    mk = m.mark()
    paint = 'dragon_bronze'

    # 1. Cranium & upper snout profile swept along +X
    upper_pts = [
        (-0.022, 0.002, 0.0),
        (0.005, 0.010, 0.0),
        (0.034, 0.014, 0.0),
        (0.060, 0.011, 0.0),
        (0.080, 0.016, 0.0),
        (0.092, 0.024, 0.0),  # proud upturned scrolled dragon nose!
    ]
    sweep(m, upper_pts, [0.028, 0.031, 0.026, 0.021, 0.018, 0.011], 8, paint, squash=0.86)

    # Twin flared nostril scrolls & broad snout bridge
    for sz in (-1.0, 1.0):
        lathe(m, [(0.006, 0.0), (0.011, 0.008), (0.008, 0.015), (0.0, 0.018)], 6, paint,
              at=(0.076, 0.019, sz * 0.012), axis=(0.2, 0.6, sz * 0.7))

    # 2. Prominent overhanging brow ridges & bulging eyeball bosses
    for sz in (-1.0, 1.0):
        brow = bez([
            (0.012, 0.028, sz * 0.014),
            (0.028, 0.042, sz * 0.025),
            (0.046, 0.036, sz * 0.024),
            (0.056, 0.024, sz * 0.018),
        ], 5)
        sweep(m, brow, [0.007, 0.009, 0.010, 0.008, 0.006, 0.005], 6, paint)
        # Spherical eye boss under brow
        lathe(m, [(0.0, -0.008), (0.008, -0.004), (0.009, 0.0), (0.008, 0.004), (0.0, 0.008)], 8, paint,
              at=(0.034, 0.023, sz * 0.022), caps=(False, False))

    # 3. Open roaring lower jaw with chin beard & 4 curved fangs
    jaw_pts = [
        (0.004, -0.008, 0.0),
        (0.028, -0.022, 0.0),
        (0.056, -0.034, 0.0),
        (0.078, -0.036, 0.0),
    ]
    sweep(m, jaw_pts, [0.020, 0.017, 0.013, 0.008], 7, paint, squash=0.72)
    # 4 curved bronze fangs inside roaring mouth
    for sz in (-1.0, 1.0):
        # Upper fang
        sweep(m, [(0.068, 0.003, sz * 0.011), (0.071, -0.009, sz * 0.010), (0.069, -0.018, sz * 0.009)],
              [0.0045, 0.0032, 0.0012], 5, paint)
        # Lower fang
        sweep(m, [(0.064, -0.030, sz * 0.009), (0.067, -0.020, sz * 0.009), (0.066, -0.013, sz * 0.008)],
              [0.0040, 0.0028, 0.0011], 5, paint)

    # 4. Twin swept-back branching imperial Chinese dragon antlers/horns
    for sz in (-1.0, 1.0):
        horn = bez([
            (0.006, 0.026, sz * 0.016),
            (-0.020, 0.064, sz * 0.030),
            (-0.056, 0.088, sz * 0.034),
            (-0.082, 0.112, sz * 0.026),
        ], 7)
        sweep(m, horn, [0.0095, 0.0085, 0.0075, 0.0065, 0.0055, 0.0045, 0.0032, 0.0018], 6, paint)
        # Secondary antler tine branching upward
        tine = bez([
            (-0.026, 0.066, sz * 0.030),
            (-0.030, 0.092, sz * 0.038),
            (-0.022, 0.106, sz * 0.040),
            (-0.014, 0.114, sz * 0.038),
        ], 4)
        sweep(m, tine, [0.0055, 0.0042, 0.0030, 0.0020, 0.0012], 5, paint)

    # 5. Flowing mane flames & swept cheek beard tufts
    for idx_m, (dy, dz, sweep_y) in enumerate([
        (0.016, 0.028, 0.036), (-0.004, 0.030, 0.012), (-0.020, 0.022, -0.016),
        (0.016, -0.028, 0.036), (-0.004, -0.030, 0.012), (-0.020, -0.022, -0.016),
    ]):
        tuft = bez([
            (0.008, dy, dz),
            (-0.016, dy + sweep_y * 0.4, dz * 1.25),
            (-0.044, dy + sweep_y * 0.9, dz * 1.15),
            (-0.064, dy + sweep_y, dz * 0.85),
        ], 5)
        sweep(m, tuft, [0.008, 0.007, 0.0055, 0.004, 0.0025, 0.0012], 5, paint)

    # 6. Twin graceful S-curved whiskers (barbels) streaming from behind the nostrils
    for sz in (-1.0, 1.0):
        whisker = bez([
            (0.062, 0.006, sz * 0.018),
            (0.072, -0.014, sz * 0.044),
            (0.042, -0.036, sz * 0.064),
            (0.014, -0.024, sz * 0.076),
        ], 6)
        sweep(m, whisker, [0.0038, 0.0034, 0.0030, 0.0026, 0.0022, 0.0018, 0.0012], 5, paint)

    q = Quaternion((0, 1, 0), yaw_rad) @ Quaternion((0, 0, 1), pitch_rad)
    m.place(mk, at=at, q=q, scale=(1.0, 1.0, flip_z))


def _build_claw_paw(m, wrist_pt, dir_vec, spread_axis, paint='dragon_bronze', scale=1.0, n_toes=3):
    """Sculpted muscular dragon wrist with 3-4 curling splayed clawed talons."""
    wrist = Vector(wrist_pt)
    d = Vector(dir_vec).normalized()
    s_ax = Vector(spread_axis)
    s_ax = (s_ax - d * s_ax.dot(d)).normalized()
    curl_ax = d.cross(s_ax).normalized()
    for k in range(n_toes):
        frac = (k / max(n_toes - 1, 1)) - 0.5
        ang = frac * 0.95
        td = (d * math.cos(ang) + s_ax * math.sin(ang)).normalized()
        p0 = wrist + s_ax * (frac * 0.018 * scale)
        p1 = p0 + td * (0.024 * scale) + curl_ax * (0.004 * scale)
        p2 = p1 + td * (0.022 * scale) + curl_ax * (0.012 * scale)
        p3 = p2 + td * (0.012 * scale) + curl_ax * (0.016 * scale)
        sweep(m, [p0, p1, p2, p3],
              [0.009 * scale, 0.0075 * scale, 0.0052 * scale, 0.0020 * scale], 5, paint)


def _build_single_dragon(m, rot_y_rad):
    """One full sculpted 3D coiling antique-bronze Chinese dragon (`y = 3.50..4.68 m`)
    matching ref_3.jpg: spiral tail scroll on turquoise pole, helical climb around shaft,
    dramatic outward S-arch torso along +X, 26 backward-swept dorsal crest spines,
    clawed hind paws gripping pole & red capital, twin reaching forelegs clasping the
    hexagonal red lantern tray, and proud sculpted horned dragon head."""
    mk = m.mark()
    paint = 'dragon_bronze'

    # 1. Spiral tail-tip scroll pressed flat onto the turquoise pole front/side (y = 3.50..3.64 m)
    tail_scroll = []
    for i in range(13):
        t = i / 12.0
        # Flat spiral in (theta, y) projected onto cylinder r = 0.079 m
        ang_sp = -math.pi * 0.4 + t * TAU * 1.05
        rr_sp = 0.008 + 0.036 * t
        th_c = -1.65 + (rr_sp * math.cos(ang_sp)) / 0.080
        yy_c = 3.565 + rr_sp * math.sin(ang_sp)
        r_cyl = 0.079 + 0.004 * t
        tail_scroll.append(Vector((r_cyl * math.cos(th_c), yy_c, r_cyl * math.sin(th_c))))
    sweep(m, tail_scroll, [0.005 + 0.008 * (i / 12.0) for i in range(13)], 6, paint)

    # 2. Continuous smooth spine: helical wrap around turquoise shaft -> bold outward S-arch -> neck!
    # Double-helix guarantee: theta increases monotonically with y, so the 180-deg twin NEVER collides!
    ctrl = [tail_scroll[-1]]
    # Helical climb (y = 3.63 -> 4.14 m, sweeping theta from -1.25 rad cleanly around turquoise shaft!)
    n_hel = 9
    for i in range(1, n_hel + 1):
        t = i / n_hel
        th = -1.25 - t * 3.95
        yy = 3.63 + t * 0.50
        rr = 0.085 + 0.025 * t
        ctrl.append(Vector((rr * math.cos(th), yy, rr * math.sin(th))))

    # Compact muscular outward S-arch hugging closer to the red vase capital (matching ref_3.jpg!)
    ctrl.extend([
        Vector((0.152, 4.165, -0.034)),
        Vector((0.228, 4.225, -0.040)),
        Vector((0.264, 4.325, -0.024)),
        Vector((0.248, 4.425, -0.004)),
        Vector((0.214, 4.492,  0.006)),
        Vector((0.252, 4.542, -0.008)),
        Vector((0.298, 4.568, -0.015)),
    ])
    spine = catmull_rom(ctrl, sub=3)
    n_sp = len(spine)
    radii = []
    for i in range(n_sp):
        t = i / max(n_sp - 1, 1)
        if t < 0.46:
            # Tail thickens smoothly into beefy coiled trunk
            r = 0.014 + 0.030 * (t / 0.46)
        elif t < 0.78:
            # Muscular cast-bronze arched chest belly (35% beefier than v1!)
            u = (t - 0.46) / 0.32
            r = 0.044 + 0.008 * math.sin(math.pi * u)
        else:
            # Proud sculptural neck up to dragon cranium
            u = (t - 0.78) / 0.22
            r = 0.044 - 0.014 * u
        radii.append(r)

    frames = sweep(m, spine, radii, 10, paint, squash=0.90, return_frames=True, rib_amp=0.055)

    # 3. Broad sculpted cast-bronze dorsal crest waves along the outer spine (authentic ref_3.jpg relief!)
    for i in range(7, n_sp - 3, 2):
        pt, tan_v, _, _, r_i = frames[i]
        out = Vector((pt.x, 0.0, pt.z))
        if out.length < 1e-4:
            out = Vector((1.0, 0.0, 0.0))
        out.normalize()
        crest_up = (out - tan_v * out.dot(tan_v))
        if crest_up.length < 1e-4:
            crest_up = Vector((0.0, 1.0, 0.0))
        crest_up.normalize()
        side = tan_v.cross(crest_up).normalized()
        t_frac = i / max(n_sp - 1, 1)
        h_fin = 0.014 + 0.016 * math.sin(math.pi * min(1.0, max(0.0, (t_frac - 0.1) / 0.85)))
        w_fin = 0.025
        th_fin = 0.0085
        p_base = pt + crest_up * (r_i * 0.80)
        p_tip = p_base + crest_up * h_fin - tan_v * (h_fin * 0.55)
        p_front = p_base + tan_v * (w_fin * 0.65)
        p_back = p_base - tan_v * (w_fin * 0.75)
        v0 = m.vert(p_front + side * th_fin)
        v1 = m.vert(p_back + side * th_fin)
        v2 = m.vert(p_tip + side * (th_fin * 0.35))
        v3 = m.vert(p_front - side * th_fin)
        v4 = m.vert(p_back - side * th_fin)
        v5 = m.vert(p_tip - side * (th_fin * 0.35))
        f0 = len(m.f)
        m.face([v0, v1, v2], paint)
        m.face([v3, v5, v4], paint)
        m.face([v0, v2, v5, v3], paint)
        m.face([v1, v4, v5, v2], paint)
        m.face([v0, v3, v4, v1], paint)
        m.orient_from(f0, (p_base + p_tip) * 0.5)

    # 4. Lower hind leg gripping the turquoise pole (visible center-bottom of ref_3.jpg!)
    hind_idx = int(n_sp * 0.28)
    hp0 = spine[hind_idx]
    hp_out = Vector((hp0.x, 0.0, hp0.z)).normalized()
    hp_tan = Vector((-hp_out.z, 0.0, hp_out.x))
    hind_leg = bez([
        hp0,
        hp0 + hp_out * 0.044 + hp_tan * 0.032 - Vector((0, 0.022, 0)),
        hp0 + hp_out * 0.022 + hp_tan * 0.058 - Vector((0, 0.056, 0)),
        Vector((hp_out.x * 0.080 + hp_tan.x * 0.046, hp0.y - 0.068, hp_out.z * 0.080 + hp_tan.z * 0.046)),
    ], 6)
    sweep(m, hind_leg, [0.024, 0.020, 0.018, 0.017, 0.016, 0.015, 0.013], 7, paint)
    paw1 = hind_leg[-1]
    paw1_in = Vector((-paw1.x, 0.0, -paw1.z)).normalized()
    _build_claw_paw(m, paw1, (paw1_in + Vector((0, -0.35, 0))).normalized(), (0, 1, 0), paint, scale=1.08, n_toes=3)

    # 5. Mid-torso sculpted gripping paw pressing the lower red capital (center of ref_3.jpg!)
    mid_leg = bez([
        Vector((0.168, 4.175, -0.042)),
        Vector((0.145, 4.215, -0.076)),
        Vector((0.112, 4.245, -0.082)),
        Vector((0.088, 4.268, -0.062)),
    ], 5)
    sweep(m, mid_leg, [0.024, 0.020, 0.018, 0.016, 0.015, 0.013], 7, paint)
    _build_claw_paw(m, mid_leg[-1], (-0.35, 0.88, 0.32), (1, 0, 0.5), paint, scale=1.10, n_toes=3)

    # 6. Twin iconic reaching forelegs thrusting STRAIGHT UP with splayed talons visibly clasping
    #    the outside lower lip of the red hexagonal lantern base (matching ref_3.jpg!)
    for sz, x_wrist, z_wrist in ((-1.0, 0.214, -0.110), (1.0, 0.210, 0.110)):
        shoulder = Vector((0.232, 4.395, sz * 0.016 - 0.008))
        elbow = Vector((0.218, 4.460, sz * 0.078))
        forearm = Vector((x_wrist + 0.014, 4.578, z_wrist * 1.06))
        wrist = Vector((x_wrist, 4.668, z_wrist))
        arm_pts = bez([shoulder, elbow, forearm, wrist], 8)
        sweep(m, arm_pts, [0.028, 0.025, 0.022, 0.020, 0.019, 0.018, 0.018, 0.017, 0.016], 8, paint)
        # Elbow flame/feather spur jutting outward-downward
        spur = bez([elbow, elbow + Vector((0.032, -0.020, sz * 0.018)),
                    elbow + Vector((0.050, -0.034, sz * 0.024)),
                    elbow + Vector((0.062, -0.040, sz * 0.020))], 4)
        sweep(m, spur, [0.012, 0.0095, 0.0068, 0.0042, 0.0018], 5, paint)
        # 4 curling bronze talons gripping UP AND OVER the outer red hexagonal lantern base lip!
        _build_claw_paw(m, wrist, (-0.10, 0.94, -sz * 0.30), (-sz * 0.48, 0.0, 1.0), paint, scale=1.24, n_toes=4)

    # 7. Proud sculpted roaring dragon head mounted on the upper arched neck!
    _build_dragon_head(m, at=(0.302, 4.572, -0.016), yaw_rad=math.radians(14.0), pitch_rad=math.radians(22.0))

    m.place(mk, q=Quaternion((0, 1, 0), rot_y_rad))


def _build_huiwen_fretwork_face(m, face_ang, apothem, face_w):
    """3D antique-gold Chinese huiwen (回纹 / Greek-key meander) corner lattice brackets at
    BOTH top (y = 5.268..5.442 m) and bottom (y = 4.796..4.916 m) of one hexagonal glass face,
    plus carved openwork bamboo-leaf transom frieze (y = 5.476..5.546 m) matching ref_3.jpg!"""
    mk = m.mark()
    paint = 'fretwork_gold'
    x_bar = apothem + 0.005   # proud 5 mm in front of recessed milk-glass pane
    th = 0.0085               # crisp 8.5 mm bronze bar thickness
    dp = 0.010                # 10 mm 3D relief depth

    def seg(u0, y0, u1, y1):
        # Horizontal or vertical rectangular bronze fret bar on face plane X = x_bar
        a, b = min(u0, u1), max(u0, u1)
        c, d = min(y0, y1), max(y0, y1)
        if abs(u1 - u0) >= abs(y1 - y0):
            box(m, (x_bar - dp * 0.5, c - th * 0.5, a - th * 0.5),
                (x_bar + dp * 0.5, d + th * 0.5, b + th * 0.5), paint)
        else:
            box(m, (x_bar - dp * 0.5, c - th * 0.5, a - th * 0.5),
                (x_bar + dp * 0.5, d + th * 0.5, b + th * 0.5), paint)

    hw = face_w * 0.445  # inner clear half-width between red corner mullions (~0.106 m)

    # --- A. UPPER HUIWEN KEY-FRET CORNER BRACKETS (y = 5.270..5.442 m) ---
    yt = 5.438
    # Full-width top gold frame rail
    seg(-hw, yt, hw, yt)
    for s in (-1.0, 1.0):
        # Outer vertical leg descending along corner mullion
        seg(s * hw, yt, s * hw, 5.275)
        # Stepped spiral key-fret meander turning inward -> up -> inward -> down -> center!
        seg(s * hw, 5.275, s * (hw - 0.032), 5.275)
        seg(s * (hw - 0.032), 5.275, s * (hw - 0.032), 5.398)
        seg(s * (hw - 0.032), 5.398, s * (hw - 0.060), 5.398)
        seg(s * (hw - 0.060), 5.398, s * (hw - 0.060), 5.330)
        seg(s * (hw - 0.060), 5.330, s * (hw - 0.082), 5.330)
        # Inner stepped hook connecting up to top rail
        seg(s * (hw - 0.082), 5.330, s * (hw - 0.082), 5.418)
        seg(s * (hw - 0.016), 5.310, s * (hw - 0.016), 5.418)
        seg(s * (hw - 0.016), 5.418, s * (hw - 0.048), 5.418)
    # Central top key-fret bridge linking left & right meanders
    seg(-0.026, 5.376, 0.026, 5.376)
    seg(-0.026, 5.376, -0.026, 5.418)
    seg(0.026, 5.376, 0.026, 5.418)

    # --- B. LOWER HUIWEN KEY-FRET CORNER BRACKETS (y = 4.798..4.916 m) ---
    yb = 4.802
    seg(-hw, yb, hw, yb)
    for s in (-1.0, 1.0):
        seg(s * hw, yb, s * hw, 4.912)
        seg(s * hw, 4.912, s * (hw - 0.030), 4.912)
        seg(s * (hw - 0.030), 4.912, s * (hw - 0.030), 4.832)
        seg(s * (hw - 0.030), 4.832, s * (hw - 0.056), 4.832)
        seg(s * (hw - 0.056), 4.832, s * (hw - 0.056), 4.888)
        seg(s * (hw - 0.056), 4.888, s * (hw - 0.082), 4.888)
        seg(s * (hw - 0.082), 4.888, s * (hw - 0.082), 4.824)
        seg(s * (hw - 0.015), 4.824, s * (hw - 0.015), 4.884)
    # Central lower key-fret clasp
    seg(-0.026, 4.852, 0.026, 4.852)
    seg(-0.026, 4.824, -0.026, 4.852)
    seg(0.026, 4.824, 0.026, 4.852)

    # --- C. UPPER CARVED GOLD BAMBOO-LEAF TRANSOM FRIEZE (y = 5.475..5.545 m) ---
    # Matching the delicate carved golden bamboo-leaf relief directly under the pagoda roof in ref_3.jpg!
    xf = apothem + 0.008
    # Crossed diagonal bamboo stems
    bar(m, (xf, 5.478, -hw * 0.90), (xf, 5.544, hw * 0.15), 0.007, 0.008, paint)
    bar(m, (xf, 5.478, hw * 0.90), (xf, 5.544, -hw * 0.15), 0.007, 0.008, paint)
    # 7 sculpted pointed bamboo leaves fanning along the frieze
    leaf_specs = [
        (-0.072, 5.512, 0.55, 0.048),
        (-0.045, 5.524, -0.45, 0.050),
        (-0.018, 5.502, 0.35, 0.046),
        (0.000, 5.526, 0.00, 0.046),
        (0.018, 5.502, -0.35, 0.046),
        (0.045, 5.524, 0.45, 0.050),
        (0.072, 5.512, -0.55, 0.048),
    ]
    for (lz, ly, tilt, llen) in leaf_specs:
        # Pointed diamond bamboo leaf prism (4 verts front + 4 back)
        lw = 0.011
        ca, sa = math.cos(tilt), math.sin(tilt)
        pts_2d = [(-llen * 0.5, 0.0), (0.0, lw), (llen * 0.5, 0.0), (0.0, -lw)]
        l_mk = m.mark()
        vf = [m.vert((xf + 0.006, ly + u * sa + v * ca, lz + u * ca - v * sa)) for (u, v) in pts_2d]
        vb = [m.vert((xf - 0.004, ly + u * sa + v * ca, lz + u * ca - v * sa)) for (u, v) in pts_2d]
        f0 = len(m.f)
        m.face([vf[0], vf[1], vf[2], vf[3]], paint)
        m.face([vb[0], vb[3], vb[2], vb[1]], paint)
        for ii in range(4):
            jj = (ii + 1) % 4
            m.face([vb[ii], vb[jj], vf[jj], vf[ii]], paint)
        m.orient_from(f0, (xf + 0.001, ly, lz))

    m.place(mk, q=Quaternion((0, 1, 0), -face_ang))


def _build_pagoda_lantern(m):
    """Hexagonal Chinese-red pagoda lantern (y = 4.640..6.265 m), frosted milk-glass panes
    centered at y = 5.120 m (LAMP_HEAD.column), 3D gold huiwen key-fretwork, bamboo-leaf frieze,
    36-rib concave fluted pagoda roof with 6 upturned volute corner eaves, 12 hanging bronze
    temple bells (2 stacked per corner), and tiered red-and-bronze lotus spire finial."""
    # Corners at 0, 60, 120, 180, 240, 300 deg -> two sharp eave corners directly over +/-X dragons!
    r_hex = 0.256
    apothem = r_hex * math.cos(math.pi / 6.0)  # 0.2217 m
    face_w = r_hex                             # 0.256 m

    # 1. Crisp stepped hexagonal Chinese-red base tray (y = 4.650..4.775 m, ref_3.jpg)
    lathe(m, [
        (0.185, 4.650), (0.246, 4.664), (0.278, 4.696),
        (0.280, 4.736), (0.270, 4.748), (0.264, 4.775),
    ], 6, 'lantern_red', phase=0.0, caps=(True, True))

    # 2. Hexagonal bottom, mid-glass-head & top-cornice Chinese-red frame rails
    # Bottom rail (4.765..4.800 m)
    lathe(m, [(0.264, 4.765), (0.264, 4.800)], 6, 'lantern_red', phase=0.0, caps=(True, True))
    # Upper glass-head rail (5.442..5.476 m)
    lathe(m, [(0.262, 5.442), (0.262, 5.476)], 6, 'lantern_red', phase=0.0, caps=(True, True))
    # Recessed dark red shadow backing behind the gold bamboo-leaf transom frieze (5.474..5.552 m)
    lathe(m, [(0.236, 5.474), (0.236, 5.552)], 6, 'lantern_red_dark', phase=0.0, caps=(False, True))
    # Upper cornice rail directly under pagoda eaves (5.545..5.576 m)
    lathe(m, [(0.272, 5.545), (0.278, 5.562), (0.268, 5.576)], 6, 'lantern_red', phase=0.0, caps=(True, True))

    # 3. Six chamfered vertical Chinese-red corner mullions (y = 4.768..5.568 m)
    for k in range(6):
        ang = k * (TAU / 6.0)
        cx, cz = (r_hex - 0.008) * math.cos(ang), (r_hex - 0.008) * math.sin(ang)
        lathe(m, [(0.017, 4.768), (0.017, 5.568)], 8, 'lantern_red',
              at=(cx, 0.0, cz), phase=math.pi / 8.0, caps=(False, False))

    # 4. Six frosted warm-ivory milk-glass panes (`lamp_glass:emissive-glass`)
    # Exact vertical bounds y = 4.780..5.460 m -> center y = 5.120 m == LAMP_HEAD.column!
    lathe(m, [(0.242, 4.780), (0.242, 5.460)], 6, 'lamp_glass', phase=0.0, caps=(False, False))

    # 5. 3D antique-gold Chinese huiwen key-fret lattice + carved bamboo-leaf frieze on ALL 6 faces!
    for k in range(6):
        face_ang = (k + 0.5) * (TAU / 6.0)
        _build_huiwen_fretwork_face(m, face_ang, apothem=apothem - 0.011, face_w=face_w)

    # 6. Concave swept Chinese-red hexagonal pagoda roof (`y = 5.555..5.955 m`) with
    #    36 curved fluted tile ribs, shadowed soffit underside, and 6 upturned volute eaves!
    # Smooth catenary concave pagoda profile (r_corner at 6 vertices, scalloped mid-facet inset)
    roof_levels = [
        # (t, y, r_corner, mid_scale)
        (0.00, 5.560, 0.432, 0.975),
        (0.14, 5.588, 0.365, 0.968),
        (0.30, 5.635, 0.294, 0.964),
        (0.50, 5.708, 0.220, 0.968),
        (0.72, 5.804, 0.152, 0.978),
        (0.90, 5.898, 0.106, 0.990),
        (1.00, 5.955, 0.084, 1.000),
    ]
    n_sub = 6  # 6 subdivisions per hexagonal face = 36 smooth perimeter stations!
    n_ring = 6 * n_sub

    def roof_pt(r_corner, mid_scale, s_idx):
        face_i = (s_idx // n_sub) % 6
        u = (s_idx % n_sub) / n_sub
        a0 = face_i * (TAU / 6.0)
        a1 = (face_i + 1) * (TAU / 6.0)
        p0 = Vector((r_corner * math.cos(a0), 0.0, r_corner * math.sin(a0)))
        p1 = Vector((r_corner * math.cos(a1), 0.0, r_corner * math.sin(a1)))
        p = p0.lerp(p1, u)
        # Subtle concave pagoda eave scallop sag toward mid-face
        sag = 1.0 - (1.0 - mid_scale) * math.sin(math.pi * u)
        return Vector((p.x * sag, 0.0, p.z * sag))

    top_rings, bot_rings = [], []
    thick = 0.016
    for (t, yy, rc, ms) in roof_levels:
        rt, rb = [], []
        # Slight upward corner lift at the outer eave edge (t == 0) matching Chinese pagoda eaves!
        for s in range(n_ring):
            u = (s % n_sub) / n_sub
            corner_lift = 0.022 * ((1.0 - math.sin(math.pi * u)) ** 2) * ((1.0 - t) ** 2.2)
            p = roof_pt(rc, ms, s)
            rt.append(m.vert((p.x, yy + corner_lift, p.z)))
            rb.append(m.vert((p.x * 0.96, yy + corner_lift - thick, p.z * 0.96)))
        top_rings.append(rt)
        bot_rings.append(rb)

    # Top roof faces (normal outward/up, sun-baked dusty weathered pagoda roof red)
    for k in range(len(top_rings) - 1):
        a, b = top_rings[k], top_rings[k + 1]
        for s in range(n_ring):
            ns = (s + 1) % n_ring
            m.face([a[s], a[ns], b[ns], b[s]], 'roof_red')
            m.orient_cap(len(m.f) - 1, (0, 1, 0))
    # Shadowed underside soffit faces (normal down)
    for k in range(len(bot_rings) - 1):
        a, b = bot_rings[k], bot_rings[k + 1]
        for s in range(n_ring):
            ns = (s + 1) % n_ring
            m.face([a[s], b[s], b[ns], a[ns]], 'lantern_red_dark')
            m.orient_cap(len(m.f) - 1, (0, -1, 0))
    # Close outer eave fascia lip cleanly
    for s in range(n_ring):
        ns = (s + 1) % n_ring
        c_mid = (m.v[top_rings[0][s]] + m.v[top_rings[0][ns]]) * 0.5
        m.face([top_rings[0][s], top_rings[0][ns], bot_rings[0][ns], bot_rings[0][s]], 'roof_red')
        m.orient_cap(len(m.f) - 1, (c_mid.x, -0.1, c_mid.z))

    # 30 curved raised roof-tile ribs (5 interior ribs per face x 6 faces) + 6 bold corner hip ridges
    # sweeping smoothly from apex down to the scalloped eave edge (matching ref_3.jpg!)
    for s in range(n_ring):
        is_hip = (s % n_sub) == 0
        u = (s % n_sub) / n_sub
        pts_rib = []
        for (t, yy, rc, ms) in reversed(roof_levels):
            corner_lift = 0.022 * ((1.0 - math.sin(math.pi * u)) ** 2) * ((1.0 - t) ** 2.2)
            p = roof_pt(rc, ms, s)
            pts_rib.append(Vector((p.x, yy + corner_lift + (0.008 if is_hip else 0.004), p.z)))
        if is_hip:
            # Bold hip ridge curling UP and BACK into a proud Chinese C-scroll volute eave tip!
            face_i = (s // n_sub) % 6
            ang = face_i * (TAU / 6.0)
            ca, sa = math.cos(ang), math.sin(ang)
            # Extend beyond the eave corner into an iconic upturned rolled scroll volute!
            scroll_center_r = 0.448
            scroll_center_y = 5.654
            for k_sc in range(11):
                ts = k_sc / 10.0
                # Spiral from bottom (-90 deg) sweeping outward -> up -> curling tightly inward!
                a_sc = -math.pi * 0.55 + ts * TAU * 0.88
                r_sc = 0.056 * (1.0 - 0.62 * ts)
                rr_pt = scroll_center_r + r_sc * math.cos(a_sc)
                yy_pt = scroll_center_y + r_sc * math.sin(a_sc)
                pts_rib.append(Vector((rr_pt * ca, yy_pt, rr_pt * sa)))
            r_list = ([0.011, 0.012, 0.013, 0.014, 0.015, 0.016, 0.017]
                      + [0.017 - 0.008 * (k / 10.0) for k in range(11)])
            sweep(m, pts_rib, r_list, 6, 'roof_red')
            # Sculpted circular eye boss inside each volute curl
            lathe(m, [(0.013, -0.012), (0.013, 0.012)], 8, 'roof_red',
                  at=(scroll_center_r * ca, scroll_center_y, scroll_center_r * sa),
                  axis=(-sa, 0.0, ca), caps=(True, True))
        else:
            # Crisp fluted terracotta-style cast-iron roof tile ridge
            r_tile = [0.0045, 0.0052, 0.0060, 0.0068, 0.0076, 0.0082, 0.0088]
            sweep(m, pts_rib, r_tile, 5, 'roof_red')

    # 7. Twelve hanging stacked antique-bronze temple bells (2 bells per upturned eave x 6 = 12 bells!)
    # Look at ref_3.jpg: under every upturned corner eave hangs a thin rod with TWO stacked flared bells!
    for k in range(6):
        ang = k * (TAU / 6.0)
        bx, bz = 0.412 * math.cos(ang), 0.412 * math.sin(ang)
        # Hanging bronze rod from eave underside down through both bells
        lathe(m, [(0.0032, 5.335), (0.0032, 5.588)], 6, 'fretwork_gold', at=(bx, 0.0, bz), caps=(True, False))
        # Upper bronze pagoda bell (y = 5.475..5.545 m)
        bell_hi = [
            (0.007, 5.545), (0.014, 5.536), (0.020, 5.515),
            (0.028, 5.490), (0.034, 5.476), (0.027, 5.474), (0.018, 5.495),
        ]
        lathe(m, bell_hi, 12, 'fretwork_gold', at=(bx, 0.0, bz), shape=flutes(6, 0.06), caps=(True, False))
        # Lower stacked smaller bronze pagoda bell (y = 5.358..5.420 m)
        bell_lo = [
            (0.006, 5.420), (0.012, 5.412), (0.017, 5.394),
            (0.024, 5.372), (0.029, 5.358), (0.023, 5.356), (0.015, 5.376),
        ]
        lathe(m, bell_lo, 12, 'fretwork_gold', at=(bx, 0.0, bz), shape=flutes(6, 0.06), caps=(True, False))
        # Tiny clapper bead below lower bell
        lathe(m, [(0.0, 5.324), (0.007, 5.334), (0.0, 5.344)], 6, 'fretwork_gold', at=(bx, 0.0, bz), caps=(False, False))

    # 8. Tiered Chinese-red & antique-bronze pagoda spire finial (y = 5.950..6.265 m, ref_3.jpg top!)
    # Hexagonal red apex plinth
    lathe(m, [(0.094, 5.950), (0.094, 5.968), (0.070, 5.986)], 6, 'lantern_red', phase=0.0, caps=(False, True))
    # Antique-bronze beaded cushion collar
    lathe(m, [(0.066, 5.984), (0.076, 6.000), (0.060, 6.016)], 16, 'fretwork_gold', caps=(False, False))
    # Fluted tapered red neck
    lathe(m, [(0.056, 6.014), (0.044, 6.050), (0.038, 6.086)], 16, 'lantern_red',
          shape=flutes(8, 0.05), caps=(False, False))
    # Swelled antique-bronze double torus ring
    lathe(m, [
        (0.042, 6.084), (0.062, 6.100), (0.050, 6.114), (0.058, 6.128), (0.042, 6.142),
    ], 16, 'fretwork_gold', caps=(False, False))
    # Sculpted Chinese-red lotus bud finial & bronze pearl tip (topping at 6.265 m)
    lathe(m, [
        (0.042, 6.140), (0.052, 6.168), (0.048, 6.198), (0.032, 6.228), (0.016, 6.246),
    ], 16, 'lantern_red', shape=flutes(8, 0.04), caps=(False, False))
    lathe(m, [(0.017, 6.244), (0.012, 6.256), (0.000, 6.266)], 10, 'fretwork_gold', caps=(False, False))


def build_lamp_grant_dragon(m):
    """Assemble the complete 1925 San Francisco Chinatown Grant Avenue Dragon Streetlight."""
    _build_pedestal(m)
    _build_shaft_and_capital(m)
    _build_single_dragon(m, 0.0)
    _build_single_dragon(m, math.pi)
    _build_pagoda_lantern(m)
    return {
        'front': '-Z (Grant Avenue roadway)',
        'lights': [[0.0, 5.120, 0.0]],
        'heightM': 6.266,
        'luminaireCenterY': 5.120,
        'lightNote': 'hexagonal frosted milk-glass pagoda lantern centered at y = 5.120 m (LAMP_HEAD.column)',
    }


# ============================================================================ Blender plumbing & UV

def reset():
    for o in list(bpy.data.objects):
        bpy.data.objects.remove(o, do_unlink=True)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.images,
                bpy.data.lights, bpy.data.cameras, bpy.data.worlds, bpy.data.curves):
        for item in list(col):
            if item.users == 0:
                col.remove(item)
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.use_denoising = False
    sc.cycles.seed = 0
    sc.cycles.use_animated_seed = False


def select_only(obj):
    for o in bpy.context.scene.objects:
        o.select_set(False)
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj


def to_object(m, name):
    """Build a Blender mesh object; glTF (x, y, z) -> Blender (x, -z, y)."""
    me = bpy.data.meshes.new(name)
    verts = [(p.x, -p.z, p.y) for p in m.v]
    me.from_pydata(verts, [], [list(f) for f in m.f])
    me.update()
    assert len(me.polygons) == len(m.f), f'{name}: {len(me.polygons)} vs {len(m.f)}'
    paints = sorted(set(m.p), key=m.p.index)
    pid = {n: i for i, n in enumerate(paints)}
    attr = me.attributes.new('paint', 'FLOAT', 'FACE')
    attr.data.foreach_set('value', [float(pid[n]) for n in m.p])
    me.polygons.foreach_set('use_smooth', [True] * len(me.polygons))
    if hasattr(me, 'set_sharp_from_angle'):
        me.set_sharp_from_angle(angle=SHARP_ANGLE)
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    return obj, paints


def unwrap_smart(obj):
    select_only(obj)
    me = obj.data
    uvl = me.uv_layers.new(name='atlas')
    me.uv_layers.active = uvl
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='SELECT')
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(58.0),
        island_margin=0.006,
        area_weight=0.15,
        correct_aspect=True,
        scale_to_bounds=False,
    )
    try:
        bpy.ops.uv.pack_islands(rotate=True, margin_method='FRACTION', margin=0.006, shape_method='CONCAVE')
    except TypeError:
        bpy.ops.uv.pack_islands(rotate=True, margin=0.006)
    bpy.ops.object.mode_set(mode='OBJECT')


def upsample_2x(a):
    h, w = a.shape
    out = np.empty((h * 2, w * 2), dtype=np.float32)
    a_r = np.pad(a, ((0, 1), (0, 1)), mode='edge')
    out[0::2, 0::2] = a
    out[0::2, 1::2] = 0.5 * (a_r[:-1, :-1] + a_r[:-1, 1:])
    out[1::2, 0::2] = 0.5 * (a_r[:-1, :-1] + a_r[1:, :-1])
    out[1::2, 1::2] = 0.25 * (a_r[:-1, :-1] + a_r[:-1, 1:] + a_r[1:, :-1] + a_r[1:, 1:])
    return out


def bake_channels(obj, res4k, res2k, ground_z=0.0, ao_dist=0.38, bevel_r=0.007):
    """Cycles 4K bake of coverage, paint id, glTF pos, glTF normal + 2K->4K ray-traced AO & bevel."""
    sc = bpy.context.scene
    me = obj.data
    gm = bpy.data.meshes.new('_ground')
    gm.from_pydata([(-20.0, -20.0, ground_z), (20.0, -20.0, ground_z),
                    (20.0, 20.0, ground_z), (-20.0, 20.0, ground_z)], [], [[0, 1, 2, 3]])
    go = bpy.data.objects.new('_ground', gm)
    sc.collection.objects.link(go)

    xs = [v.co for v in me.vertices]
    mn = Vector((min(c.x for c in xs), min(c.y for c in xs), min(c.z for c in xs))) - Vector((0.02, 0.02, 0.02))
    mx = Vector((max(c.x for c in xs), max(c.y for c in xs), max(c.z for c in xs))) + Vector((0.02, 0.02, 0.02))
    size = mx - mn

    mat = bpy.data.materials.new('_bake')
    nt = mat.node_tree
    N, L = nt.nodes, nt.links
    N.clear()
    out = N.new('ShaderNodeOutputMaterial')
    em = N.new('ShaderNodeEmission')
    em.inputs['Strength'].default_value = 1.0
    L.new(em.outputs[0], out.inputs[0])

    tex = N.new('ShaderNodeTexImage')
    img4k = bpy.data.images.new('_target4k', res4k, res4k, alpha=False, float_buffer=True)
    img4k.colorspace_settings.name = 'Non-Color'
    img2k = bpy.data.images.new('_target2k', res2k, res2k, alpha=False, float_buffer=True)
    img2k.colorspace_settings.name = 'Non-Color'
    tex.image = img4k
    N.active = tex

    attr = N.new('ShaderNodeAttribute')
    attr.attribute_type = 'GEOMETRY'
    attr.attribute_name = 'paint'
    div = N.new('ShaderNodeMath')
    div.operation = 'DIVIDE'
    div.inputs[1].default_value = 64.0
    L.new(attr.outputs['Fac'], div.inputs[0])

    geom = N.new('ShaderNodeNewGeometry')
    p_sub = N.new('ShaderNodeVectorMath')
    p_sub.operation = 'SUBTRACT'
    p_sub.inputs[1].default_value = mn
    p_div = N.new('ShaderNodeVectorMath')
    p_div.operation = 'DIVIDE'
    p_div.inputs[1].default_value = size
    L.new(geom.outputs['Position'], p_sub.inputs[0])
    L.new(p_sub.outputs['Vector'], p_div.inputs[0])

    n_mul = N.new('ShaderNodeVectorMath')
    n_mul.operation = 'SCALE'
    n_mul.inputs['Scale'].default_value = 0.5
    n_add = N.new('ShaderNodeVectorMath')
    n_add.operation = 'ADD'
    n_add.inputs[1].default_value = (0.5, 0.5, 0.5)
    L.new(geom.outputs['Normal'], n_mul.inputs[0])
    L.new(n_mul.outputs['Vector'], n_add.inputs[0])

    ao = N.new('ShaderNodeAmbientOcclusion')
    ao.samples = 16
    ao.inputs['Distance'].default_value = ao_dist

    bev = N.new('ShaderNodeBevel')
    bev.samples = 8
    bev.inputs['Radius'].default_value = bevel_r
    dot = N.new('ShaderNodeVectorMath')
    dot.operation = 'DOT_PRODUCT'
    L.new(geom.outputs['Normal'], dot.inputs[0])
    L.new(bev.outputs['Normal'], dot.inputs[1])
    sub = N.new('ShaderNodeMath')
    sub.operation = 'SUBTRACT'
    sub.inputs[0].default_value = 1.0
    L.new(dot.outputs['Value'], sub.inputs[1])

    cov = N.new('ShaderNodeValue')
    cov.outputs[0].default_value = 1.0

    me.materials.clear()
    me.materials.append(mat)
    select_only(obj)
    sc.render.bake.margin_type = 'EXTEND'
    sc.render.bake.use_clear = True

    def run_pass(sock, samples, target_img, res, margin, channels=3):
        tex.image = target_img
        N.active = tex
        for lnk in list(em.inputs['Color'].links):
            L.remove(lnk)
        L.new(sock, em.inputs['Color'])
        sc.cycles.samples = samples
        sc.render.bake.margin = margin
        bpy.ops.object.bake(type='EMIT', margin=margin, margin_type='EXTEND', use_clear=True)
        px = np.empty(res * res * 4, dtype=np.float32)
        target_img.pixels.foreach_get(px)
        arr = px.reshape(res, res, 4)
        return arr[:, :, 0].copy() if channels == 1 else arr[:, :, :3].copy()

    cov4 = run_pass(cov.outputs[0], 1, img4k, res4k, BAKE_MARGIN_4K, channels=1)
    id4 = run_pass(div.outputs[0], 1, img4k, res4k, BAKE_MARGIN_4K, channels=1)
    pos4 = run_pass(p_div.outputs['Vector'], 1, img4k, res4k, BAKE_MARGIN_4K, channels=3)
    nrm4 = run_pass(n_add.outputs['Vector'], 1, img4k, res4k, BAKE_MARGIN_4K, channels=3)
    ao2 = run_pass(ao.outputs['AO'], 16, img2k, res2k, BAKE_MARGIN_2K, channels=1)
    edge2 = run_pass(sub.outputs[0], 12, img2k, res2k, BAKE_MARGIN_2K, channels=1)

    bpy.data.objects.remove(go, do_unlink=True)
    bpy.data.meshes.remove(gm)
    me.materials.clear()
    bpy.data.materials.remove(mat)
    bpy.data.images.remove(img4k)
    bpy.data.images.remove(img2k)

    # Decode Blender (x, y, z) -> glTF (x, z, -y) in float32
    mn_a = np.array(mn, dtype=np.float32)
    sz_a = np.array(size, dtype=np.float32)
    pos4 *= sz_a[None, None, :]
    pos4 += mn_a[None, None, :]
    P = np.empty_like(pos4)
    P[:, :, 0] = pos4[:, :, 0]
    P[:, :, 1] = pos4[:, :, 2]
    P[:, :, 2] = -pos4[:, :, 1]
    del pos4

    nrm4 *= 2.0
    nrm4 -= 1.0
    Nn = np.empty_like(nrm4)
    Nn[:, :, 0] = nrm4[:, :, 0]
    Nn[:, :, 1] = nrm4[:, :, 2]
    Nn[:, :, 2] = -nrm4[:, :, 1]
    del nrm4
    Nn /= np.maximum(np.linalg.norm(Nn, axis=-1, keepdims=True), 1e-6)

    pid = np.rint(id4 * 64.0).astype(np.int16)
    del id4
    cover = cov4 > 0.5
    del cov4

    ao4 = np.clip(upsample_2x(ao2) if res2k * 2 == res4k else ao2, 0.0, 1.0)
    edge4 = np.clip(upsample_2x(edge2) if res2k * 2 == res4k else edge2, 0.0, 1.0)
    del ao2, edge2
    return cover, pid, P, Nn, ao4, edge4


# ============================================================================ 4K PBR weathering & scales

def _hash(ix, iy, iz, seed):
    h = (ix.astype(np.uint64) * np.uint64(0x9E3779B1)) ^ (iy.astype(np.uint64) * np.uint64(0x85EBCA77)) \
        ^ (iz.astype(np.uint64) * np.uint64(0xC2B2AE3D)) ^ np.uint64(seed)
    h ^= h >> np.uint64(15)
    h *= np.uint64(0x2C1B3C6D)
    h ^= h >> np.uint64(12)
    h *= np.uint64(0x297A2D39)
    h ^= h >> np.uint64(15)
    return (h & np.uint64(0xFFFFFF)).astype(np.float32) * np.float32(1.0 / 0xFFFFFF)


def vnoise(P, seed):
    Pi = np.floor(P)
    f = (P - Pi).astype(np.float32)
    f = f * f * (np.float32(3.0) - np.float32(2.0) * f)
    Pi = Pi.astype(np.int64)
    out = np.zeros(len(P), dtype=np.float32)
    for dx in (0, 1):
        wx = f[:, 0] if dx else (np.float32(1.0) - f[:, 0])
        for dy in (0, 1):
            wxy = wx * (f[:, 1] if dy else (np.float32(1.0) - f[:, 1]))
            for dz in (0, 1):
                w = wxy * (f[:, 2] if dz else (np.float32(1.0) - f[:, 2]))
                out += _hash(Pi[:, 0] + dx, Pi[:, 1] + dy, Pi[:, 2] + dz, seed) * w
    return out


def fbm(P, seed, octaves=4):
    tot = np.zeros(len(P), dtype=np.float32)
    amp, norm = np.float32(1.0), np.float32(0.0)
    for o in range(octaves):
        tot += vnoise(P * np.float32(2.0 ** o), seed + o * 1013) * amp
        norm += amp
        amp *= np.float32(0.5)
    return tot / norm


def ss(e0, e1, x):
    t = np.clip((x - np.float32(e0)) / np.float32(e1 - e0), np.float32(0.0), np.float32(1.0))
    return t * t * (np.float32(3.0) - np.float32(2.0) * t)


def weather(kind, paints, cover, pid, P, N, ao, edge):
    """Strip-processed 4K PBR weathering synthesis: authentic SF Chinatown cast-iron enamel,
    4K overlapping diamond Chinese dragon-scale relief + antique bronze crevice umber/verdigris,
    sun-faded Chinese-red pagoda patina, and subtly weathered milk-glass panes."""
    H, W = pid.shape
    seed = zlib.crc32(f'chinatown-{kind}-v1-4k'.encode())
    dust = lin_hex('#6a6256')
    rust_col = lin_hex('#6a371c')
    salt_col = lin_hex('#adbab7')
    verd_col = lin_hex('#3c7b6a')
    umber_col = lin_hex('#2b1e0e')
    bronze_hi = lin_hex('#cca858')
    luma_w = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

    col = np.zeros((H, W, 3), dtype=np.float32)
    rough = np.full((H, W), 0.70, dtype=np.float32)
    metal = np.zeros((H, W), dtype=np.float32)
    height = np.zeros((H, W), dtype=np.float32)
    ao_out = ao.copy()

    bright_ids = {paints.index(b) for b in ('lamp_glass',) if b in paints}
    paint_lin = {name: lin_hex(PAINTS[name]['c']) for name in paints}
    wear_lin = {name: lin_hex(PAINTS[name].get('wear_col', '#909496')) for name in paints}

    for y0 in range(0, H, STRIP_H):
        y1 = min(H, y0 + STRIP_H)
        sh = y1 - y0
        Pf = P[y0:y1].reshape(-1, 3)
        Nf = N[y0:y1].reshape(-1, 3)
        aof = ao[y0:y1].ravel()
        edgef = edge[y0:y1].ravel()
        pidf = pid[y0:y1].ravel()
        n_pix = len(pidf)

        y = Pf[:, 1]
        up = np.clip(Nf[:, 1], np.float32(0.0), np.float32(1.0))
        n1 = fbm(Pf * np.float32(3.4), seed + 1, 3)
        n2 = fbm(Pf * np.float32(12.5), seed + 2, 3)
        n3 = fbm(Pf * np.array([30.0, 1.8, 30.0], dtype=np.float32), seed + 3, 2)
        n4 = fbm(Pf * np.float32(26.0), seed + 4, 2)
        n5 = vnoise(Pf * np.float32(1.6), seed + 5)
        grain_4k = vnoise(Pf * np.float32(165.0), seed + 6)

        em = np.clip(edgef * np.float32(6.5), np.float32(0.0), np.float32(1.0))
        convex = em * ss(0.46, 0.88, aof)

        sc = np.zeros((n_pix, 3), dtype=np.float32)
        sr = np.full(n_pix, 0.70, dtype=np.float32)
        sm = np.zeros(n_pix, dtype=np.float32)
        sh_arr = np.zeros(n_pix, dtype=np.float32)
        sao = aof.copy()

        for i, name in enumerate(paints):
            s = pidf == i
            cnt = int(s.sum())
            if cnt == 0:
                continue
            p = PAINTS[name]
            c = np.broadcast_to(paint_lin[name], (cnt, 3)).copy()
            r = np.full(cnt, p['r'], dtype=np.float32)
            mt = np.full(cnt, p['m'], dtype=np.float32)
            bp = np.float32(p.get('bump', 0.010))
            ht = (n2[s] - np.float32(0.5)) * bp + (grain_4k[s] - np.float32(0.5)) * (bp * np.float32(0.75))
            ao_local = aof[s].copy()

            mot = np.float32(p.get('mottle', 0.1))
            c *= (np.float32(1.0) + mot * (n1[s] - np.float32(0.5)) * np.float32(2.0))[:, None]
            c *= (np.float32(1.0) + mot * np.float32(0.55) * (n2[s] - np.float32(0.5)) * np.float32(2.0))[:, None]

            # 4K sand-cast iron orange-peel micro-pebble grain
            if p.get('cast_grain'):
                cg = (grain_4k[s] - np.float32(0.5)) * np.float32(p['cast_grain'])
                c *= (np.float32(1.0) + cg * np.float32(0.08))[:, None]
                r += cg * np.float32(0.06)
                ht += cg * np.float32(0.008)

            # Native 4K overlapping diamond Chinese dragon-scale relief + burnished ridge / umber valley!
            if p.get('scales'):
                ps = Pf[s]
                ang_d = np.arctan2(ps[:, 2], ps[:, 0])
                r_d = np.hypot(ps[:, 0], ps[:, 2])
                # Dual triplanar-like scale coordinate so scales wrap seamlessly on coils AND outward S-arch!
                u_sc = (ps[:, 0] + ps[:, 2]) * np.float32(62.0) + ang_d * np.float32(7.0)
                v_sc = ps[:, 1] * np.float32(74.0) + r_d * np.float32(24.0)
                # Overlapping scalloped diamond scales (staggered rows!)
                row = np.floor(v_sc)
                u_shift = u_sc + (row % np.float32(2.0)) * np.float32(0.5)
                fu = u_shift - np.floor(u_shift) - np.float32(0.5)
                fv = v_sc - row - np.float32(0.5)
                d_scale = np.hypot(fu * np.float32(1.45), fv * np.float32(1.25))
                scale_dome = np.clip(np.float32(1.0) - d_scale * np.float32(1.45), np.float32(0.0), np.float32(1.0))
                scale_ridge = ss(0.18, 0.72, scale_dome)
                scale_groove = np.float32(1.0) - ss(0.05, 0.28, scale_dome)
                # Raised golden-bronze scale crowns vs dark espresso-umber cast bronze crevices!
                c = c + (bronze_hi - c) * (scale_ridge * np.float32(0.32))[:, None]
                c = c + (umber_col - c) * (scale_groove * np.float32(0.62))[:, None]
                r = r + (np.float32(0.28) - r) * (scale_ridge * np.float32(0.45))
                r = r + (np.float32(0.76) - r) * (scale_groove * np.float32(0.65))
                mt = mt + (np.float32(0.92) - mt) * (scale_ridge * np.float32(0.35))
                mt = mt * (np.float32(1.0) - scale_groove * np.float32(0.68))
                ht += scale_dome * np.float32(0.018) - scale_groove * np.float32(0.008)
                ao_local *= (np.float32(0.76) + np.float32(0.24) * scale_ridge)

            # Antique bronze dark crevice oxidation + subtle coastal green verdigris patina
            if p.get('verdigris'):
                crev = np.clip(np.float32(1.0) - aof[s], np.float32(0.0), np.float32(1.0))
                # Deep cast bronze umber in tight crevices (makes sculpted dragons & fretwork POP!)
                umb = ss(0.15, 0.65, crev) * np.float32(0.72)
                c = c + (umber_col - c) * umb[:, None]
                r = r + (np.float32(0.78) - r) * umb * np.float32(0.65)
                mt = mt * (np.float32(1.0) - umb * np.float32(0.70))
                # Subtle SF coastal verdigris settled strictly in sheltered upward crevices
                vd = np.float32(p['verdigris']) * ss(0.28, 0.78, crev) * (np.float32(0.35) + np.float32(0.65) * up[s]) * ss(0.35, 0.72, n2[s])
                c = c + (verd_col - c) * (vd * np.float32(0.75))[:, None]
                r = r + (np.float32(0.86) - r) * vd
                mt = mt * (np.float32(1.0) - vd * np.float32(0.90))

            # Aged frosted milk-glass warm lower-pane dust, rust-drip & urban speckle patina (ref_3.jpg!)
            if p.get('glass_patina'):
                g_t = np.clip((y[s] - np.float32(4.78)) / np.float32(0.68), np.float32(0.0), np.float32(1.0))
                g_mid = np.float32(1.0) - ((g_t - np.float32(0.5)) * np.float32(2.0)) ** 2
                c *= (np.float32(0.86) + np.float32(0.15) * np.clip(g_mid, 0.0, 1.0))[:, None]
                low_dust = (np.float32(1.0) - ss(0.0, 0.40, g_t)) * ss(0.28, 0.76, n2[s]) * np.float32(0.36)
                top_drip = ss(0.68, 1.0, g_t) * ss(0.45, 0.78, n3[s]) * np.float32(0.22)
                speck = ss(0.80, 0.92, n4[s]) * (np.float32(1.0) - ss(0.10, 0.90, g_t)) * np.float32(0.28)
                pat = np.clip(low_dust + top_drip + speck, 0.0, 0.55)
                c = c + (dust * np.float32(1.05) - c) * pat[:, None]
                r = r + np.float32(0.40) * pat

            if p.get('fade'):
                lum = (c * luma_w).sum(1, keepdims=True)
                faded = lum * np.float32(1.14) + np.float32(0.022)
                k = (np.float32(p['fade']) * (np.float32(0.28) + np.float32(0.72) * up[s]) * (np.float32(0.55) + np.float32(0.90) * n5[s]))[:, None]
                c = c + (faded - c) * np.clip(k, 0.0, 0.72)
                r = r + np.float32(0.09) * k[:, 0]

            if p.get('salt'):
                sl = np.float32(p['salt']) * ss(0.56, 0.84, n4[s] * np.float32(0.65) + n1[s] * np.float32(0.35)) * (np.float32(0.35) + np.float32(0.65) * up[s])
                c = c + (salt_col - c) * (sl * np.float32(0.22))[:, None]
                r = r + np.float32(0.10) * sl

            if p.get('streak'):
                mk = ss(0.50, 0.76, n3[s]) * np.float32(p['streak']) * (np.float32(0.55) + np.float32(0.45) * (np.float32(1.0) - up[s]))
                c *= (np.float32(1.0) - np.float32(0.26) * mk)[:, None]
                r = r + np.float32(0.08) * mk

            # Crisp micro-chipped convex edge wear (real chipped paint / burnished bronze rims!)
            if p.get('wear'):
                w = np.float32(p['wear']) * ss(0.16, 0.56, convex[s]) * ss(0.28, 0.68, n4[s])
                c = c + (wear_lin[name] - c) * w[:, None]
                r = r + (np.float32(0.34) - r) * w
                mt = mt + (np.float32(p.get('wear_metal', 0.50)) - mt) * w
                ht -= w * np.float32(0.007)

            # Disciplined photographic SF seam/bolt/base rust (tactile cast-iron corrosion in crevices & foot!)
            if p.get('rust'):
                crev = np.float32(1.0) - aof[s]
                base_damp = np.float32(1.0) - ss(0.0, 0.36, y[s])
                q = crev * np.float32(0.46) + base_damp * np.float32(0.36) + em[s] * np.float32(0.22) + n4[s] * np.float32(0.30)
                rr = np.clip(np.float32(p['rust']) * ss(0.50, 0.76, q) * np.float32(2.3), 0.0, 0.82)
                c = c + (rust_col * (np.float32(0.72) + np.float32(0.55) * n1[s])[:, None] - c) * rr[:, None]
                r = r + (np.float32(0.90) - r) * rr
                mt = mt * (np.float32(1.0) - rr)
                ht += rr * np.float32(0.016)

            if p.get('dust'):
                d = np.float32(p['dust']) * (np.float32(0.45) + np.float32(0.55) * n1[s]) * (np.float32(0.40) + np.float32(0.60) * up[s])
                c = c + (dust * np.float32(1.30) - c) * (d * np.float32(0.36))[:, None]
                r = r + (np.float32(0.56) - r) * d * np.float32(0.45)

            if p.get('grime'):
                g = np.float32(p['grime']) * (np.float32(0.82) * (np.float32(1.0) - ss(0.0, 0.26, y[s])) + np.float32(0.18) * (np.float32(1.0) - ss(0.0, 0.75, y[s]))) * (np.float32(0.65) + np.float32(0.70) * n4[s])
                g = g + np.float32(p['grime']) * np.float32(0.36) * (np.float32(1.0) - aof[s]) * (np.float32(0.50) + n2[s])
                g = np.clip(g, 0.0, 0.78)
                c = c + (dust * (np.float32(0.74) + np.float32(0.46) * n1[s])[:, None] - c) * g[:, None]
                r = r + (np.float32(0.90) - r) * g
                mt = mt * (np.float32(1.0) - g * np.float32(0.80))

            ao_w = np.float32(0.24) if i in bright_ids else np.float32(0.52)
            c *= ((np.float32(1.0) - ao_w) + ao_w * ao_local)[:, None]

            sc[s] = c
            sr[s] = r
            sm[s] = mt
            sh_arr[s] = ht
            sao[s] = ao_local

        col[y0:y1] = sc.reshape(sh, W, 3)
        rough[y0:y1] = sr.reshape(sh, W)
        metal[y0:y1] = sm.reshape(sh, W)
        height[y0:y1] = sh_arr.reshape(sh, W)
        ao_out[y0:y1] = sao.reshape(sh, W)

    np.clip(col, 0.004, 0.96, out=col)
    np.clip(rough, 0.14, 0.98, out=rough)
    np.clip(metal, 0.0, 0.94, out=metal)
    np.clip(ao_out, 0.04, 1.0, out=ao_out)

    if cover.any():
        col[~cover] = col[cover].mean(axis=0)
        rough[~cover] = rough[cover].mean()
        metal[~cover] = metal[cover].mean()
        ao_out[~cover] = np.float32(1.0)
        height[~cover] = np.float32(0.0)

    # Full-frame 4K tangent-space normal map (OpenGL +Y up; crisp tactile cast-iron & scale relief!)
    dv, du = np.gradient(height)
    del height
    strength = np.float32(7.5)
    nrm = np.empty((H, W, 3), dtype=np.float32)
    nrm[:, :, 0] = -du * strength
    nrm[:, :, 1] = -dv * strength
    nrm[:, :, 2] = np.float32(1.0)
    del du, dv
    inv_len = np.float32(1.0) / np.sqrt(nrm[:, :, 0] ** 2 + nrm[:, :, 1] ** 2 + np.float32(1.0))
    nrm[:, :, 0] = nrm[:, :, 0] * inv_len * np.float32(0.5) + np.float32(0.5)
    nrm[:, :, 1] = nrm[:, :, 1] * inv_len * np.float32(0.5) + np.float32(0.5)
    nrm[:, :, 2] = inv_len * np.float32(0.5) + np.float32(0.5)
    del inv_len
    return col, rough, metal, nrm, ao_out


def save_jpeg(rgb, path, encode, quality=JPEG_QUALITY):
    a = srgb_encode(rgb) if encode else np.clip(rgb, 0.0, 1.0).astype(np.float32, copy=False)
    h, w = a.shape[:2]
    img = bpy.data.images.new(os.path.basename(path), w, h, alpha=False)
    img.colorspace_settings.name = 'Non-Color'
    rgba = np.ones((h, w, 4), dtype=np.float32)
    rgba[:, :, :3] = a
    img.pixels.foreach_set(rgba.ravel())
    del rgba
    img.filepath_raw = path
    img.file_format = 'JPEG'
    img.save(quality=quality)
    bpy.data.images.remove(img)


def apply_materials(obj, kind, paints, maps):
    me = obj.data
    vals = np.empty(len(me.polygons), dtype=np.float32)
    me.attributes['paint'].data.foreach_get('value', vals)
    face_paints = [paints[int(round(v))] for v in vals]

    specs = SEMANTIC_MATS[kind]
    paint_to_slot = {}
    for idx_s, sp in enumerate(specs):
        for pn in sp['paints']:
            paint_to_slot[pn] = idx_s
    for fp in set(face_paints):
        assert fp in paint_to_slot, f'{kind}: paint {fp!r} missing from SEMANTIC_MATS'

    img_alb = bpy.data.images.load(maps['albedo'])
    img_orm = bpy.data.images.load(maps['orm'])
    img_orm.colorspace_settings.name = 'Non-Color'
    img_nrm = bpy.data.images.load(maps['normal'])
    img_nrm.colorspace_settings.name = 'Non-Color'

    me.materials.clear()
    for sp in specs:
        mat = bpy.data.materials.new(sp['name'])
        mat['shaderTag'] = sp['shaderTag']
        mat['surfaceClass'] = sp['surfaceClass']
        mat['surfaceTagId'] = int(sp['surfaceTagId'])

        nt = mat.node_tree
        bsdf = next(n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED')

        uvn = nt.nodes.new('ShaderNodeUVMap')
        uvn.uv_map = 'atlas'

        ta = nt.nodes.new('ShaderNodeTexImage')
        ta.image = img_alb
        to = nt.nodes.new('ShaderNodeTexImage')
        to.image = img_orm
        tn = nt.nodes.new('ShaderNodeTexImage')
        tn.image = img_nrm
        for t in (ta, to, tn):
            nt.links.new(uvn.outputs['UV'], t.inputs['Vector'])

        nt.links.new(ta.outputs['Color'], bsdf.inputs['Base Color'])
        sep = nt.nodes.new('ShaderNodeSeparateColor')
        nt.links.new(to.outputs['Color'], sep.inputs['Color'])
        nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
        nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])

        nm = nt.nodes.new('ShaderNodeNormalMap')
        nm.uv_map = 'atlas'
        nt.links.new(tn.outputs['Color'], nm.inputs['Color'])
        nt.links.new(nm.outputs['Normal'], bsdf.inputs['Normal'])

        if sp.get('emissive'):
            bsdf.inputs['Emission Color'].default_value = (*sp['emissive'], 1.0)
            bsdf.inputs['Emission Strength'].default_value = 1.0

        me.materials.append(mat)

    idx = [paint_to_slot[p] for p in face_paints]
    me.polygons.foreach_set('material_index', idx)
    if 'paint' in me.attributes:
        me.attributes.remove(me.attributes['paint'])
    return [sp['name'] for sp in specs]


def canonical_indices(path):
    with open(path, 'rb') as f:
        b = bytearray(f.read())
    jlen = struct.unpack_from('<I', b, 12)[0]
    gj = json.loads(bytes(b[20:20 + jlen]))
    boff = 20 + jlen + 8
    for mesh in gj['meshes']:
        for prim in mesh['primitives']:
            acc = gj['accessors'][prim['indices']]
            view = gj['bufferViews'][acc['bufferView']]
            fmt = {5121: 'B', 5123: 'H', 5125: 'I'}[acc['componentType']]
            start = boff + view.get('byteOffset', 0) + acc.get('byteOffset', 0)
            n = acc['count']
            idx = list(struct.unpack_from(f'<{n}{fmt}', b, start))
            tris = []
            for t in range(0, n, 3):
                a = idx[t:t + 3]
                k = a.index(min(a))
                tris.append(tuple(a[k:] + a[:k]))
            tris.sort()
            struct.pack_into(f'<{n}{fmt}', b, start, *[i for t in tris for i in t])
    with open(path, 'wb') as f:
        f.write(b)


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
        export_extras=True,
        export_cameras=False,
        export_lights=False,
    )
    if 'export_vertex_color' in props and 'NONE' in props['export_vertex_color'].enum_items.keys():
        kw['export_vertex_color'] = 'NONE'
    if 'export_all_vertex_colors' in props:
        kw['export_all_vertex_colors'] = False
    if 'export_attributes' in props:
        kw['export_attributes'] = False
    bpy.ops.export_scene.gltf(**kw)
    canonical_indices(path)


def read_glb_info(path):
    data = open(path, 'rb').read()
    magic, ver, length = struct.unpack_from('<4sII', data, 0)
    assert magic == b'glTF' and ver == 2 and length == len(data)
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
    mat_extras = {mt.get('name'): mt.get('extras', {}) for mt in js.get('materials', [])}
    return {
        'min': mn,
        'max': mx,
        'dims': [mx[i] - mn[i] for i in range(3)],
        'triangles': tris,
        'materials': mats,
        'materialExtras': mat_extras,
        'images': images,
    }


KINDS = {
    'lampGrantDragon': dict(
        build=build_lamp_grant_dragon,
        budget=25000,
        ground_z=0.0,
        ao_dist=0.38,
        bevel_r=0.007,
    ),
}


def build_kind(kind):
    spec = KINDS[kind]
    reset()
    m = Mesh()
    extra = spec['build'](m) or {}
    obj, paints = to_object(m, kind)
    unwrap_smart(obj)

    cover, pid, P, Nn, ao, edge = bake_channels(
        obj, ATLAS_PX, AO_BAKE_PX, ground_z=spec['ground_z'], ao_dist=spec['ao_dist'], bevel_r=spec['bevel_r']
    )
    col, rough, metal, nrm, ao_b = weather(kind, paints, cover, pid, P, Nn, ao, edge)
    del cover, pid, P, Nn, ao, edge
    gc.collect()

    orm = np.stack([ao_b, rough, metal], axis=-1)
    del ao_b, rough, metal

    out_glb = os.path.join(OUT_DIR, f'{kind}-v1.glb')
    os.makedirs(OUT_DIR, exist_ok=True)
    with tempfile.TemporaryDirectory() as tdir:
        maps = {
            'albedo': os.path.join(tdir, f'{kind}-albedo.jpg'),
            'orm': os.path.join(tdir, f'{kind}-orm.jpg'),
            'normal': os.path.join(tdir, f'{kind}-normal.jpg'),
        }
        save_jpeg(col, maps['albedo'], encode=True, quality=88)
        del col
        save_jpeg(orm, maps['orm'], encode=False, quality=86)
        del orm
        save_jpeg(nrm, maps['normal'], encode=False, quality=90)
        del nrm
        gc.collect()
        apply_materials(obj, kind, paints, maps)
        export_glb(obj, out_glb)

    info = read_glb_info(out_glb)
    data = open(out_glb, 'rb').read()
    expected_mats = [sp['name'] for sp in SEMANTIC_MATS[kind]]
    assert info['materials'] == expected_mats, f'{kind}: materials {info["materials"]} != {expected_mats}'
    for sp in SEMANTIC_MATS[kind]:
        ex = info['materialExtras'].get(sp['name'], {})
        assert ex.get('shaderTag') == sp['shaderTag'], f'{kind} {sp["name"]}: missing/bad shaderTag {ex}'
        assert ex.get('surfaceClass') == sp['surfaceClass'], f'{kind} {sp["name"]}: missing/bad surfaceClass {ex}'
    assert len(info['images']) == 3, f'{kind}: expected 3 shared 4K images, got {len(info["images"])}'
    assert all(im['baseline'] and im['mime'] == 'image/jpeg' and im['size'] == [ATLAS_PX, ATLAS_PX]
               for im in info['images']), f'{kind}: bad images {info["images"]}'
    assert info['triangles'] <= spec['budget'], f'{kind}: {info["triangles"]} tris exceeds budget {spec["budget"]}'

    mat_tags = {
        sp['name']: {
            'shaderTag': sp['shaderTag'],
            'surfaceClass': sp['surfaceClass'],
            'surfaceTagId': sp['surfaceTagId'],
        }
        for sp in SEMANTIC_MATS[kind]
    }
    row = {
        'path': f'public/assets/street-props/{kind}-v1.glb',
        'url': f'/assets/street-props/{kind}-v1.glb',
        'sha256': hashlib.sha256(data).hexdigest(),
        'bytes': len(data),
        'triangles': info['triangles'],
        'triangleBudget': spec['budget'],
        'dimensionsM': [round(d, 4) for d in info['dims']],
        'boundsM': {
            'min': [round(x, 4) for x in info['min']],
            'max': [round(x, 4) for x in info['max']],
        },
        'scale': 1.0,
        'materials': info['materials'],
        'materialTags': mat_tags,
        'atlasPx': ATLAS_PX,
        'images': info['images'],
        'source': {
            'generator': 'procedural Blender model and 4K Cycles-baked PBR weathering atlas (this script); no imported, generated or traced geometry',
            'script': 'scripts/assets/build-chinatown-lamp-v1.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'authored for this repository',
        },
        **extra,
    }
    print(
        f'[chinatown-props-v1] {kind}: {info["triangles"]}/{spec["budget"]} tris, '
        f'{len(data)} B ({len(data) / 1048576:.2f} MiB), dims {[round(d, 3) for d in info["dims"]]}, '
        f'mats {info["materials"]}, imgs {[(im["size"], im["bytes"]) for im in info["images"]]}'
    )
    return row


# ============================================================================ Cycles studio critique renders

def setup_studio_scene():
    reset()
    sc = bpy.context.scene
    sc.render.engine = 'CYCLES'
    sc.cycles.device = 'CPU'
    sc.cycles.samples = 48
    sc.cycles.use_denoising = False
    for vt in ('AgX', 'Filmic', 'Standard'):
        try:
            sc.view_settings.view_transform = vt
            break
        except TypeError:
            continue

    world = bpy.data.worlds.new('studio_w')
    sc.world = world
    bg = world.node_tree.nodes['Background']
    bg.inputs['Color'].default_value = (0.76, 0.79, 0.83, 1.0)
    bg.inputs['Strength'].default_value = 0.95

    sun = bpy.data.objects.new('key_sun', bpy.data.lights.new('key_sun', 'SUN'))
    sun.data.energy = 3.2
    sun.data.angle = math.radians(3.0)
    sun.rotation_euler = (math.radians(46), math.radians(10), math.radians(-140))
    sc.collection.objects.link(sun)

    fill = bpy.data.objects.new('fill_sun', bpy.data.lights.new('fill_sun', 'SUN'))
    fill.data.energy = 0.90
    fill.data.angle = math.radians(18.0)
    fill.data.color = (0.85, 0.92, 1.0)
    fill.rotation_euler = (math.radians(58), math.radians(-15), math.radians(45))
    sc.collection.objects.link(fill)

    gm = bpy.data.materials.new('studio_floor')
    gb = next(n for n in gm.node_tree.nodes if n.type == 'BSDF_PRINCIPLED')
    gb.inputs['Base Color'].default_value = (0.58, 0.59, 0.60, 1.0)
    gb.inputs['Roughness'].default_value = 0.90
    me_g = bpy.data.meshes.new('studio_floor')
    me_g.from_pydata([(-25, -25, 0), (25, -25, 0), (25, 25, 0), (-25, 25, 0)], [], [[0, 1, 2, 3]])
    og = bpy.data.objects.new('studio_floor', me_g)
    og.data.materials.append(gm)
    sc.collection.objects.link(og)
    return sc


def import_daylight_glb(path):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=path)
    objs = [o for o in bpy.data.objects if o not in before and o.type == 'MESH']
    for o in objs:
        for mt in o.data.materials:
            if mt and mt.node_tree:
                for nd in mt.node_tree.nodes:
                    if nd.type == 'BSDF_PRINCIPLED':
                        nd.inputs['Emission Strength'].default_value = 0.0
    return objs


def shoot_cam(sc, filepath, loc, target, lens=50.0, res=(900, 900), ortho_scale=None):
    cd = bpy.data.cameras.new('cam')
    if ortho_scale is not None:
        cd.type = 'ORTHO'
        cd.ortho_scale = ortho_scale
    else:
        cd.lens = lens
    cd.clip_end = 500.0
    cam = bpy.data.objects.new('cam', cd)
    sc.collection.objects.link(cam)
    cam.location = Vector(loc)
    cam.rotation_euler = (Vector(target) - Vector(loc)).to_track_quat('-Z', 'Y').to_euler()
    sc.camera = cam
    sc.render.resolution_x, sc.render.resolution_y = res
    sc.render.filepath = filepath
    bpy.ops.render.render(write_still=True)
    bpy.data.objects.remove(cam, do_unlink=True)


def render_critique_sheets(render_dir):
    """Render Cycles studio critique shots (full front, 3/4 street, dragons+lantern close-up,
    pedestal close-up) directly matching ref_0.jpg & ref_3.jpg angles."""
    os.makedirs(render_dir, exist_ok=True)
    sc = setup_studio_scene()
    import_daylight_glb(os.path.join(OUT_DIR, 'lampGrantDragon-v1.glb'))
    # Full front elevation (glTF -Z maps to Blender +Y)
    shoot_cam(sc, os.path.join(render_dir, 'dragon-lamp-front.png'),
              (0.0, 10.5, 3.12), (0.0, 0.0, 3.12), res=(680, 1280), ortho_scale=6.65)
    # Full 3/4 street perspective
    shoot_cam(sc, os.path.join(render_dir, 'dragon-lamp-3q.png'),
              (-3.6, 8.2, 2.85), (0.0, 0.0, 3.05), lens=50.0, res=(720, 1280))
    # Close-up of sculpted bronze dragons, hexagonal pagoda lantern, gold fretwork & 12 bells (matches ref_3.jpg!)
    shoot_cam(sc, os.path.join(render_dir, 'dragon-lamp-head-closeup.png'),
              (-0.55, 3.15, 4.78), (0.0, 0.0, 4.92), lens=56.0, res=(900, 1240))
    # Close-up of octagonal oxblood-red & cream-gold shielded pedestal + fluted jade lotus bulb (matches ref_0.jpg!)
    shoot_cam(sc, os.path.join(render_dir, 'dragon-lamp-base-closeup.png'),
              (-0.48, 1.85, 0.72), (0.0, 0.0, 0.62), lens=52.0, res=(860, 1000))
    print(f'[chinatown-props-v1] studio critique renders written to {render_dir}')


def main():
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    render_dir = None
    if '--renders' in argv:
        i = argv.index('--renders')
        render_dir = argv[i + 1]
        del argv[i:i + 2]
    no_build = '--no-build' in argv

    rows = {}
    if not no_build:
        for kind in KINDS:
            rows[kind] = build_kind(kind)
        prov = {
            'version': 'chinatown-props-v1',
            'note': (
                'Historic 1925 San Francisco Chinatown Grant Avenue dragon streetlamp modelled '
                'from parameters by scripts/assets/build-chinatown-lamp-v1.py in Blender: no imported, '
                'generated or traced geometry and no downloaded imagery. Frame: glTF Y up, origin at '
                'ground centre y = 0.0, +X along Grant Avenue frontage, -Z toward roadway front. '
                'Embeds ONE shared 4K (4096x4096) baseline JPEG PBR triple (sRGB albedo, OpenGL +Y '
                'tangent-space normal, linear ORM R=AO G=rough B=metal) reused across explicit '
                'semantic material slots carrying extras.shaderTag / extras.surfaceClass / extras.surfaceTagId.'
            ),
            'assets': {k: rows[k] for k in sorted(rows)},
            'dimensionSources': SOURCES,
            'surfaceTagRegistry': {
                '1': 'painted-metal',
                '3': 'cast-iron',
                '4': 'emissive-glass',
                '11': 'bronze-copper',
            },
            'materialNames': {
                'grant_base_red:painted-metal': 'weathered oxblood-crimson cast-iron octagonal pedestal plinth, panel frames and scotia moldings',
                'grant_base_cream:painted-metal': 'warm parchment-cream enamel beveled octagonal shield plaques and swelled torus cushions',
                'grant_shaft_jade:painted-metal': 'weathered SF jade-turquoise 16-flute lotus bulb, bamboo-fluted shaft and matching bamboo node rings',
                'grant_lantern_red:painted-metal': 'sun-weathered Chinese-red pagoda lantern frame, mullions, fluted curved roof with 6 upturned scroll eaves and red lotus capital',
                'grant_dragon_bronze:bronze:aged': 'twin sculpted 3D coiling antique-bronze Chinese dragons with 4K diamond scale relief, dorsal spines, claws and horned heads',
                'grant_fretwork_gold:bronze:aged': 'weathered antique gilt-bronze Chinese huiwen key-fretwork brackets, carved bamboo-leaf transom frieze and 12 hanging temple bells',
                'grant_fasteners:cast-iron': 'weathered cast-iron base anchor bolts and lower utility door screws',
                'lamp_glass:emissive-glass': 'frosted warm-ivory milk-glass hexagonal pagoda lantern panes centered at y = 5.120 m',
            },
        }
        with open(OUT_PROV, 'w') as fh:
            json.dump(prov, fh, indent=2)
            fh.write('\n')
        print(f'[chinatown-props-v1] wrote {OUT_PROV}')

    if render_dir and os.path.exists(os.path.join(OUT_DIR, 'lampGrantDragon-v1.glb')):
        render_critique_sheets(render_dir)


if __name__ == '__main__':
    main()
