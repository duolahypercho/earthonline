"""Build the high-detail 1914 Stockton Tunnel South Portal Beaux-Arts Hero GLB
and Sutter-Stockton Garage NW English Ivy Cascade Hero GLB (Blender 5.x / Cycles).

Usage (headless):
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
      --python scripts/blender-landmarks/build_stockton_portal_hero.py -- [--renders DIR]

High-detail PBR & micro-geometry architecture:
  * stockton_tunnel_portal_hero.glb (4 dedicated PBR materials for maximum texel density):
      - Slot 0 `limestone_ashlar`: world-tiled 4K CC0 sandstone + concrete PBR with strong
        tangent normals, wide calibrated roughness breakup (0.54-0.96), ashlar block joints,
        and rainwater drip mineral streaks.
      - Slot 1 `limestone_carved`: Cycles-baked AO/bevel 4K CC0 carved stonework for the
        16-flute Tuscan columns, molded archivolts, carved console keystones, rosette
        medallions, 34 cornice dentils, and turned Bush St stone balusters.
      - Slot 2 `aged_bronze_hardware`: weathered dark oxidized bronze (`metallic=0.86`,
        `roughness=0.24-0.60`) for sign housings, rain hoods, L-brackets, and hex bolts.
      - Slot 3 `portal_signage`: weathered `/aged-sign`-grade backlit cobalt
        `QUIET THROUGH TUNNEL` glass (glossy R=0.14-0.28 + corner dust grime) and yellow
        MUTCD `13'-0"` diamond (retroreflective R=0.34-0.76, bolt rust drips, chipped border).
  * sutter_stockton_ivy_hero.glb (2 dedicated PBR materials):
      - Slot 0 `ivy_woody_stems`: rough fibrous bark (`roughness=0.84-0.95`)
      - Slot 1 `ivy_leaves_glossy`: waxy glossy Hedera helix leaf-vein normal & specular
        roughness (`0.26-0.52`), mature dark emerald foliage + bright shoot tips.
"""

import bpy
import bmesh
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile

import numpy as np
from mathutils import Matrix, Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import build_city_heroes as ch  # Verified 4K CC0 PBR loader, Cycles AO baker & glTF verifier

ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_DIR = os.path.join(ROOT, 'public', 'assets', 'landmarks', 'stockton-tunnel')
PROVENANCE_PATH = os.path.join(OUT_DIR, 'stockton-tunnel.provenance.json')

SHARP_ANGLE = math.radians(42.0)


# ---------------------------------------------------------------------------
# Aged Signage PBR Painter (high-contrast weathered QUIET THROUGH TUNNEL + 13'-0")
# ---------------------------------------------------------------------------

def render_portal_signage_atlas(res=1024):
    """Paint aged-sign PBR textures (albedo, tangent normal, ORM, emissive) at 1024x1024:
      - Left half  U in [0.03, 0.47]: Backlit cobalt 'QUIET THROUGH TUNNEL' glass plaque
        with subtle top visor dust/rain grime, fine glass scratches, and glossy roughness contrast.
      - Right half U in [0.53, 0.97]: Weathered yellow MUTCD '13'-0"' vertical clearance diamond
        with sun-fade gradient, chipped dark border wear, vertical rust bolt streaks, and
        retroreflective vs matte-chip roughness contrast.
    """
    helper = f"""
import os, sys
from PIL import Image, ImageDraw, ImageFont

res = {res}
out_dir = sys.argv[1]

alb = Image.new('RGB', (res, res), (36, 38, 42))
emi = Image.new('RGB', (res, res), (0, 0, 0))
# ORM: R=AO, G=Roughness, B=Metalness
orm = Image.new('RGB', (res, res), (230, 145, 0))
da, de, do = ImageDraw.Draw(alb), ImageDraw.Draw(emi), ImageDraw.Draw(orm)

def load_font(size):
    for p in (
        '/System/Library/Fonts/Supplemental/Arial Bold.ttf',
        '/System/Library/Fonts/Supplemental/DIN Condensed Bold.ttf',
        '/System/Library/Fonts/Helvetica.ttc',
    ):
        if os.path.exists(p):
            try: return ImageFont.truetype(p, size)
            except Exception: pass
    return ImageFont.load_default()

# ---- 1. Left half: Backlit cobalt 'QUIET THROUGH TUNNEL' glass plaque ----
x0, y0, x1, y1 = int(res * 0.03), int(res * 0.14), int(res * 0.47), int(res * 0.86)
da.rectangle((x0 - 12, y0 - 12, x1 + 12, y1 + 12), fill=(44, 40, 34))
do.rectangle((x0 - 12, y0 - 12, x1 + 12, y1 + 12), fill=(205, 115, 200))
# Deep cobalt backlit glass panel
da.rectangle((x0, y0, x1, y1), fill=(16, 62, 146))
de.rectangle((x0, y0, x1, y1), fill=(18, 62, 148))
do.rectangle((x0, y0, x1, y1), fill=(248, 42, 0))  # glossy glass center (R ~ 0.16)
# Crisp white inner border
da.rectangle((x0 + 16, y0 + 16, x1 - 16, y1 - 16), outline=(234, 240, 248), width=7)
de.rectangle((x0 + 16, y0 + 16, x1 - 16, y1 - 16), outline=(185, 214, 248), width=7)

cx = (x0 + x1) // 2
f_big, f_med, f_sub = load_font(int(res * 0.105)), load_font(int(res * 0.072)), load_font(int(res * 0.095))
for text, fnt, yy in (('QUIET', f_big, int(y0 + (y1 - y0) * 0.24)), ('THROUGH', f_med, int(y0 + (y1 - y0) * 0.52)), ('TUNNEL', f_sub, int(y0 + (y1 - y0) * 0.78))):
    for dr, col in ((da, (242, 246, 252)), (de, (220, 236, 255))):
        bb = dr.textbbox((0, 0), text, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.text((cx - tw // 2, yy - th // 2 - bb[1]), text, fill=col, font=fnt)

# Top rain-drip dust grime band along glass bezel edge (raises roughness & lowers AO)
for dy in range(44):
    a = max(0.0, 1.0 - dy / 44.0)
    g_r = int(42 + 120 * a * a)
    do.line((x0 + 4, y0 + dy, x1 - 4, y0 + dy), fill=(int(248 - 70 * a), g_r, 0))
    if dy < 16:
        da.line((x0 + 4, y0 + dy, x1 - 4, y0 + dy), fill=(26, 46, 86))

# ---- 2. Right half: Aged MUTCD Yellow 13'-0" vertical clearance diamond ----
rx0, ry0, rx1, ry1 = int(res * 0.53), int(res * 0.12), int(res * 0.97), int(res * 0.88)
rcx, rcy = (rx0 + rx1) // 2, (ry0 + ry1) // 2
rad = int(min(rx1 - rx0, ry1 - ry0) * 0.48)
da.rectangle((rx0, ry0, rx1, ry1), fill=(216, 166, 32))
do.rectangle((rx0, ry0, rx1, ry1), fill=(240, 102, 0))  # retroreflective sheeting (R ~ 0.40)

# Diamond border + clearance arrows + '13'-0"'
da.polygon([(rcx, ry0 + 22), (rx1 - 22, rcy), (rcx, ry1 - 22), (rx0 + 22, rcy)], outline=(22, 22, 24), width=13)
f_cl = load_font(int(res * 0.105))
cl_txt = "13'-0\\""
bb = da.textbbox((0, 0), cl_txt, font=f_cl)
tw, th = bb[2] - bb[0], bb[3] - bb[1]
da.text((rcx - tw // 2, rcy - th // 2 - bb[1]), cl_txt, fill=(22, 22, 24), font=f_cl)
da.polygon([(rcx, rcy - int(rad * 0.28)), (rcx - 28, rcy - int(rad * 0.54)), (rcx + 28, rcy - int(rad * 0.54))], fill=(22, 22, 24))
da.polygon([(rcx, rcy + int(rad * 0.28)), (rcx - 28, rcy + int(rad * 0.54)), (rcx + 28, rcy + int(rad * 0.54))], fill=(22, 22, 24))

# Aged sign weathering: mounting bolts + vertical rust-drip streaks!
for by in (ry0 + 58, ry1 - 58):
    da.ellipse((rcx - 9, by - 9, rcx + 9, by + 9), fill=(76, 62, 50), outline=(38, 28, 22), width=2)
    do.ellipse((rcx - 9, by - 9, rcx + 9, by + 9), fill=(180, 130, 195))
    for sy in range(1, 56):
        w_s = max(2, int(8 * (1.0 - sy / 58.0)))
        fade = 1.0 - sy / 56.0
        col_r = (int(216 * (1 - 0.55 * fade) + 108 * 0.55 * fade), int(166 * (1 - 0.65 * fade) + 54 * 0.65 * fade), int(32 * (1 - 0.6 * fade) + 28 * 0.6 * fade))
        da.line((rcx - w_s // 2, by + 8 + sy, rcx + w_s // 2, by + 8 + sy), fill=col_r)
        do.line((rcx - w_s // 2, by + 8 + sy, rcx + w_s // 2, by + 8 + sy), fill=(210, int(102 + 95 * fade), 0))

alb.save(os.path.join(out_dir, 'alb.png'))
emi.save(os.path.join(out_dir, 'emi.png'))
orm.save(os.path.join(out_dir, 'orm.png'))
"""
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(['python3', '-c', helper, td], check=True)
        def load_rgb_2d(name):
            im = bpy.data.images.load(os.path.join(td, name), check_existing=False)
            arr = np.empty(res * res * 4, dtype=np.float32)
            im.pixels.foreach_get(arr)
            bpy.data.images.remove(im)
            return np.clip(arr.reshape(res, res, 4)[:, :, :3] * 255.0, 0.0, 255.0)
        alb_np = load_rgb_2d('alb.png')
        emi_np = load_rgb_2d('emi.png')
        orm_np = load_rgb_2d('orm.png')

    # Multi-frequency aged-sign weathering, UV sun-fade & tangent-space relief in Blender NumPy
    rng = np.random.default_rng(1914)
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    # Smooth multi-octave urban grime + fine weathered enamel grain
    coarse = rng.normal(0.0, 1.0, (res // 8, res // 8)).astype(np.float32)
    coarse_up = np.repeat(np.repeat(coarse, 8, axis=0), 8, axis=1)
    # 2-pass box smooth on coarse grid
    for _ in range(3):
        coarse_up = 0.25 * (
            np.roll(coarse_up, 1, axis=0) + np.roll(coarse_up, -1, axis=0)
            + np.roll(coarse_up, 1, axis=1) + np.roll(coarse_up, -1, axis=1)
        )
    fine = rng.normal(0.0, 0.32, (res, res)).astype(np.float32)
    streak = np.sin(xx * math.tau * 26.0 + np.sin(yy * math.tau * 5.0) * 1.4) * 0.22
    n_arr = np.clip(0.55 * coarse_up + 0.35 * fine + streak, -1.0, 1.0)

    right_mask = np.zeros((res, res), dtype=np.float32)
    right_mask[:, int(res * 0.50):] = 1.0
    left_mask = 1.0 - right_mask

    # Micro-dirt, scuffing & roughness breakup (stronger on yellow sign, restrained on glass)
    alb_np = np.clip(alb_np * (1.0 + 0.09 * n_arr[:, :, None] * right_mask[:, :, None] + 0.04 * n_arr[:, :, None] * left_mask[:, :, None]), 8.0, 250.0)
    orm_np[:, :, 1] = np.clip(orm_np[:, :, 1] + 46.0 * n_arr * right_mask + 24.0 * n_arr * left_mask, 28.0, 238.0)
    orm_np[:, :, 0] = np.clip(orm_np[:, :, 0] - 20.0 * np.maximum(0.0, -n_arr), 145.0, 255.0)

    # Subtle UV sun-fade slightly chalking the upper half (v -> 1 in Blender bottom-up layout)
    yy_grad = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]
    alb_np = np.clip(alb_np + 13.0 * yy_grad[:, :, None] * right_mask[:, :, None], 8.0, 252.0)
    orm_np[:, :, 1] = np.clip(orm_np[:, :, 1] + 30.0 * yy_grad * right_mask, 28.0, 238.0)

    # Tangent-space enamel/bolt/grime micro-relief normal map
    gx = np.roll(n_arr, -1, axis=1) - np.roll(n_arr, 1, axis=1)
    gy = np.roll(n_arr, -1, axis=0) - np.roll(n_arr, 1, axis=0)
    st = 0.85 * right_mask + 0.30 * left_mask
    nx_t, ny_t, nz_t = -gx * st, gy * st, np.ones_like(gx)
    nl = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t)
    nrm_arr = np.stack([
        np.clip(np.round((nx_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    alb_arr = np.clip(np.round(alb_np), 0, 255).reshape(-1, 3).astype(np.uint8)
    orm_arr = np.clip(np.round(orm_np), 0, 255).reshape(-1, 3).astype(np.uint8)
    emi_arr = np.clip(np.round(emi_np), 0, 255).reshape(-1, 3).astype(np.uint8)
    return alb_arr, nrm_arr, orm_arr, emi_arr


# ---------------------------------------------------------------------------
# High-Detail 3D Architectural Modeling Helpers (Blender Z-up -> glTF Y-up)
# ---------------------------------------------------------------------------

def add_box(bm, x0, x1, y0, y1, z0, z1, mat_idx=0):
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    sx, sy, sz = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4), max(z1 - z0, 1e-4)
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0)))
    for v in ret['verts']:
        for f in v.link_faces:
            f.material_index = mat_idx
    return ret['verts']


def add_cylinder(bm, cx, cy, z0, z1, r0, r1, segs=18, mat_idx=1):
    h = max(z1 - z0, 1e-4)
    ret = bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=segs,
        radius1=r0,
        radius2=r1,
        depth=h,
        matrix=Matrix.Translation((cx, cy, 0.5 * (z0 + z1))),
    )
    for v in ret['verts']:
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True
    return ret['verts']


def add_fluted_column_shaft(bm, cx, cy, z0, z1, r_bot, r_top, flutes=16, mat_idx=1):
    """Build an authentic classical Beaux-Arts entasis column shaft with 16 carved
    concave flutes and sharp fillets (smooth-shaded concave troughs!)."""
    ring_pts = flutes * 2  # alternating fillet ridge & concave flute trough
    z_rings = 6
    rings = []
    for iz in range(z_rings + 1):
        t = iz / z_rings
        z = z0 + (z1 - z0) * t
        # Classical slight entasis bulge + taper
        entasis = 0.015 * math.sin(t * math.pi)
        r_base = r_bot * (1.0 - t) + r_top * t + entasis
        # Taper flutes smoothly to flush cylinder at top & bottom necking
        flute_amp = 0.022 * math.sin(min(1.0, t * 5.0) * math.pi * 0.5) * math.sin(min(1.0, (1.0 - t) * 5.0) * math.pi * 0.5)
        ring = []
        for k in range(ring_pts):
            ang = math.tau * k / ring_pts
            r = r_base - (flute_amp if (k % 2 == 1) else 0.0)
            ring.append(bm.verts.new((cx + r * math.cos(ang), cy + r * math.sin(ang), z)))
        rings.append(ring)
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(ring_pts):
            j = (k + 1) % ring_pts
            f = bm.faces.new([r0[k], r0[j], r1[j], r1[k]])
            f.material_index = mat_idx
            f.smooth = True


def add_rusticated_ashlar_pier(bm, x0, x1, y_front, z0, z1, courses=9, mat_idx=0):
    """Add real 3D beveled rusticated Beaux-Arts ashlar stone courses with recessed
    horizontal mortar reveal channels across a portal pier face."""
    dz = (z1 - z0) / courses
    gap = 0.045  # crisp recessed mortar shadow reveal!
    for k in range(courses):
        za = z0 + k * dz + gap * 0.5
        zb = z0 + (k + 1) * dz - gap * 0.5
        # Subtle course-to-course proud relief variation (hand-dressed stone!)
        proud = 0.065 + (0.014 if k % 2 == 0 else 0.0)
        add_box(bm, x0 + 0.03, x1 - 0.03, y_front - proud, y_front + 0.02, za, zb, mat_idx=mat_idx)


def add_arch_spandrel_wall(bm, x0, x1, y_front, y_back, z_top, arch_cx, arch_rx, arch_spring_z, arch_crown_z, segs=22, mat_idx=0):
    xs_arch, zs_arch = [], []
    for k in range(segs + 1):
        ang = math.pi * k / segs
        xs_arch.append(arch_cx + arch_rx * math.cos(ang))
        zs_arch.append(arch_spring_z + (arch_crown_z - arch_spring_z) * math.sin(ang))

    for k in range(segs):
        xa, za = xs_arch[k], zs_arch[k]
        xb, zb = xs_arch[k + 1], zs_arch[k + 1]
        for pts, sm in (
            ([(xa, y_front, za), (xb, y_front, zb), (xb, y_front, z_top), (xa, y_front, z_top)], False),
            ([(xb, y_back, zb), (xa, y_back, za), (xa, y_back, z_top), (xb, y_back, z_top)], False),
            ([(xa, y_back, za), (xb, y_back, zb), (xb, y_front, zb), (xa, y_front, za)], True),
            ([(xa, y_front, z_top), (xb, y_front, z_top), (xb, y_back, z_top), (xa, y_back, z_top)], False),
        ):
            f = bm.faces.new([bm.verts.new(p) for p in pts])
            f.material_index = mat_idx
            f.smooth = sm


def add_archivolt_ring(bm, cx, y_front, y_back, rx_in, rz_in, rx_out, rz_out, z_spring, segs=24, mat_idx=1):
    for k in range(segs):
        a0 = math.pi * k / segs
        a1 = math.pi * (k + 1) / segs
        p_in0 = (cx + rx_in * math.cos(a0), z_spring + rz_in * math.sin(a0))
        p_in1 = (cx + rx_in * math.cos(a1), z_spring + rz_in * math.sin(a1))
        p_out0 = (cx + rx_out * math.cos(a0), z_spring + rz_out * math.sin(a0))
        p_out1 = (cx + rx_out * math.cos(a1), z_spring + rz_out * math.sin(a1))
        for pts in (
            [(p_in0[0], y_front, p_in0[1]), (p_in1[0], y_front, p_in1[1]), (p_out1[0], y_front, p_out1[1]), (p_out0[0], y_front, p_out0[1])],
            [(p_out0[0], y_front, p_out0[1]), (p_out1[0], y_front, p_out1[1]), (p_out1[0], y_back, p_out1[1]), (p_out0[0], y_back, p_out0[1])],
            [(p_in0[0], y_back, p_in0[1]), (p_in1[0], y_back, p_in1[1]), (p_in1[0], y_front, p_in1[1]), (p_in0[0], y_front, p_in0[1])],
        ):
            f = bm.faces.new([bm.verts.new(p) for p in pts])
            f.material_index = mat_idx
            f.smooth = True


def add_carved_medallion(bm, cx, y_wall, cz, radius, depth, segs=18, mat_idx=1):
    """Beaux-Arts carved stone spandrel medallion: outer molded wreath ring, recessed dish,
    central boss & 8 carved radial rosette petals."""
    rot = Matrix.Translation((cx, y_wall - depth * 0.5, cz)) @ Matrix.Rotation(math.radians(90), 4, 'X')
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius, radius2=radius * 0.92, depth=depth, matrix=rot)
    for v in ret['verts']:
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True
    # Carved central boss
    rot2 = Matrix.Translation((cx, y_wall - depth * 1.15, cz)) @ Matrix.Rotation(math.radians(90), 4, 'X')
    ret2 = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius * 0.38, radius2=radius * 0.24, depth=depth * 0.72, matrix=rot2)
    for v in ret2['verts']:
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True
    # 8 carved radial rosette lobes around the boss
    for k in range(8):
        a = math.tau * k / 8.0
        px = cx + math.cos(a) * radius * 0.58
        pz = cz + math.sin(a) * radius * 0.58
        rot3 = Matrix.Translation((px, y_wall - depth * 1.05, pz)) @ Matrix.Rotation(math.radians(90), 4, 'X')
        ret3 = bmesh.ops.create_cone(bm, cap_ends=True, segments=8, radius1=radius * 0.14, radius2=radius * 0.08, depth=depth * 0.45, matrix=rot3)
        for v in ret3['verts']:
            for f in v.link_faces:
                f.material_index = mat_idx
                f.smooth = True


def add_baluster(bm, cx, cy, z0, z1, mat_idx=1):
    profile = [
        (0.00, 0.092), (0.10, 0.086), (0.22, 0.054), (0.40, 0.098),
        (0.56, 0.084), (0.74, 0.048), (0.86, 0.078), (1.00, 0.090),
    ]
    segs = 12
    rings = []
    for t, r in profile:
        z = z0 + (z1 - z0) * t
        rings.append([bm.verts.new((cx + r * math.cos(math.tau * k / segs), cy + r * math.sin(math.tau * k / segs), z)) for k in range(segs)])
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(segs):
            j = (k + 1) % segs
            f = bm.faces.new([r0[k], r0[j], r1[j], r1[k]])
            f.material_index = mat_idx
            f.smooth = True


def add_uv_sign_quad(bm, uv_layer, corners_xyz, corners_uv, mat_idx=3):
    verts = [bm.verts.new(p) for p in corners_xyz]
    f = bm.faces.new(verts)
    f.material_index = mat_idx
    for loop, uv in zip(f.loops, corners_uv):
        loop[uv_layer].uv = uv
    return f


# ---------------------------------------------------------------------------
# Hero 1: 1914 Stockton Tunnel South Portal (4-Material High-Detail Beaux-Arts)
# ---------------------------------------------------------------------------

def build_stockton_portal_mesh():
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new('UVMap')

    # Material slots:
    #   0 = limestone_ashlar      (world-tiled 4K CC0 ashlar masonry wall + piers + plinths!)
    #   1 = limestone_carved      (Cycles AO/bevel 4K CC0 columns, archivolts, medallions, dentils, balustrade!)
    #   2 = aged_bronze_hardware  (weathered dark metallic bronze sign frames, visors, L-brackets, hex bolts!)
    #   3 = portal_signage        (aged-sign backlit cobalt QUIET THROUGH TUNNEL + weathered yellow 13'-0"!)
    y_f = -0.28
    y_b = 1.25
    z_embed = -0.90

    # 1. Main roadway arch spandrel wall & piers (Slot 0: high-texel-density tiled 4K ashlar masonry!)
    add_arch_spandrel_wall(bm, -6.15, 6.15, y_f, y_b, 6.08, arch_cx=0.0, arch_rx=6.15, arch_spring_z=3.35, arch_crown_z=5.35, segs=24, mat_idx=0)
    for px0, px1 in ((-12.20, -10.45), (-8.15, -6.15), (6.15, 8.15), (10.45, 12.20)):
        add_box(bm, px0, px1, y_f, y_b, z_embed, 6.08, mat_idx=0)
        # Real 3D rusticated ashlar stone blocks with mortar reveal channels!
        add_rusticated_ashlar_pier(bm, px0, px1, y_f, 1.05, 5.85, courses=8, mat_idx=0)
        # Heavy rusticated plinth base & impost molding band (Slot 1: carved stone!)
        add_box(bm, px0 - 0.06, px1 + 0.06, y_f - 0.18, y_f + 0.04, z_embed, 0.85, mat_idx=1)
        add_box(bm, px0 - 0.10, px1 + 0.10, y_f - 0.25, y_f + 0.04, 0.85, 1.04, mat_idx=1)
        add_box(bm, px0 - 0.08, px1 + 0.08, y_f - 0.22, y_f + 0.04, 2.86, 3.08, mat_idx=1)

    # 2. West & East pedestrian portal arches + deep vestibules + carved archivolts
    for sx in (-9.30, 9.30):
        add_arch_spandrel_wall(bm, sx - 1.15, sx + 1.15, y_f, y_b, 6.08, arch_cx=sx, arch_rx=1.15, arch_spring_z=2.95, arch_crown_z=4.10, segs=16, mat_idx=0)
        add_box(bm, sx - 1.18, sx + 1.18, y_b - 0.15, y_b + 0.15, z_embed, 4.30, mat_idx=0)
        add_archivolt_ring(bm, sx, y_f - 0.20, y_f + 0.02, 1.13, 1.13, 1.44, 1.44, 2.95, segs=16, mat_idx=1)
        # Stepped console keystone
        add_box(bm, sx - 0.22, sx + 0.22, y_f - 0.30, y_f + 0.02, 3.98, 4.52, mat_idx=1)
        add_box(bm, sx - 0.28, sx + 0.28, y_f - 0.34, y_f - 0.22, 4.44, 4.58, mat_idx=1)

    # 3. Sculpted 3-tier Beaux-Arts main roadway archivolt + console keystone
    add_archivolt_ring(bm, 0.0, y_f - 0.20, y_f + 0.02, 6.12, 1.98, 6.46, 2.32, 3.35, segs=24, mat_idx=1)
    add_archivolt_ring(bm, 0.0, y_f - 0.32, y_f - 0.16, 6.40, 2.26, 6.72, 2.58, 3.35, segs=24, mat_idx=1)
    add_archivolt_ring(bm, 0.0, y_f - 0.40, y_f - 0.28, 6.68, 2.54, 6.88, 2.74, 3.35, segs=24, mat_idx=1)
    # Sculpted tapered console keystone + scroll cap
    add_box(bm, -0.50, 0.50, y_f - 0.46, y_f + 0.02, 5.15, 6.06, mat_idx=1)
    add_box(bm, -0.62, 0.62, y_f - 0.52, y_f - 0.36, 5.88, 6.12, mat_idx=1)
    add_box(bm, -0.36, 0.36, y_f - 0.50, y_f - 0.40, 5.26, 5.88, mat_idx=1)

    # 4. Four engaged 16-flute Tuscan columns (real concave carved flutes!)
    for cx in (-11.30, -7.15, 7.15, 11.30):
        col_y = y_f - 0.34
        add_box(bm, cx - 0.52, cx + 0.52, col_y - 0.48, y_f + 0.05, z_embed, 0.92, mat_idx=1)
        add_box(bm, cx - 0.58, cx + 0.58, col_y - 0.54, y_f + 0.05, 0.92, 1.08, mat_idx=1)
        add_cylinder(bm, cx, col_y, 1.08, 1.28, 0.45, 0.39, segs=20, mat_idx=1)
        add_fluted_column_shaft(bm, cx, col_y, 1.28, 5.48, r_bot=0.38, r_top=0.33, flutes=16, mat_idx=1)
        add_cylinder(bm, cx, col_y, 5.48, 5.60, 0.37, 0.37, segs=20, mat_idx=1)
        add_cylinder(bm, cx, col_y, 5.60, 5.84, 0.35, 0.48, segs=20, mat_idx=1)
        add_box(bm, cx - 0.54, cx + 0.54, col_y - 0.54, y_f + 0.05, 5.84, 6.06, mat_idx=1)

    # 5. Carved rosette Beaux-Arts spandrel medallions
    for sx in (-9.30, 9.30):
        add_carved_medallion(bm, sx, y_f, 5.20, radius=0.54, depth=0.22, segs=18, mat_idx=1)

    # 6. Classical Entablature: Architrave + Frieze + 36 Dentils + Modillion Cornice
    add_box(bm, -12.48, 12.48, y_f - 0.44, y_b, 6.06, 6.32, mat_idx=1)
    add_box(bm, -12.40, 12.40, y_f - 0.35, y_b, 6.32, 6.72, mat_idx=0)
    add_box(bm, -12.62, 12.62, y_f - 0.58, y_b, 6.72, 6.90, mat_idx=1)
    add_box(bm, -12.86, 12.86, y_f - 0.86, y_b, 6.90, 7.16, mat_idx=1)
    for i in range(36):
        dx = -12.1 + i * (24.2 / 35.0)
        add_box(bm, dx - 0.15, dx + 0.15, y_f - 0.70, y_f - 0.34, 6.65, 6.89, mat_idx=1)

    # 7. Bush St Classical Stone Balustrade Parapet (Z = 7.16 .. 8.38 m)
    bal_y = y_f - 0.24
    add_box(bm, -12.36, 12.36, bal_y - 0.26, bal_y + 0.26, 7.16, 7.36, mat_idx=1)
    add_box(bm, -12.46, 12.46, bal_y - 0.32, bal_y + 0.32, 8.16, 8.36, mat_idx=1)
    for px in (-11.30, -7.15, 7.15, 11.30):
        add_box(bm, px - 0.56, px + 0.56, bal_y - 0.34, bal_y + 0.34, 7.16, 8.38, mat_idx=1)
        add_box(bm, px - 0.64, px + 0.64, bal_y - 0.40, bal_y + 0.40, 8.32, 8.46, mat_idx=1)
    for a, b, count in ((-10.40, -8.05, 5), (-6.25, 6.25, 22), (8.05, 10.40, 5)):
        for k in range(count):
            add_baluster(bm, a + (b - a) * (k + 0.5) / count, bal_y, 7.35, 8.17, mat_idx=1)

    # 8. Aged Bronze Hardware (Slot 2) + Aged Signage Faces (Slot 3)
    # 8A. Backlit cobalt 'QUIET THROUGH TUNNEL' transom box + bronze weather hood + mounting bolts
    qx0, qx1 = -0.96, 0.96
    qz0, qz1 = 5.56, 6.46
    qy_back, qy_front = y_f - 0.42, y_f - 0.60
    # Oxidized bronze housing + projecting rain-hood visor + side mounting L-brackets
    add_box(bm, qx0 - 0.06, qx1 + 0.06, qy_front + 0.015, qy_back + 0.16, qz0 - 0.06, qz1 + 0.06, mat_idx=2)
    add_box(bm, qx0 - 0.08, qx1 + 0.08, qy_front - 0.10, qy_back + 0.14, qz1 + 0.04, qz1 + 0.10, mat_idx=2)
    for bx in (qx0 - 0.12, qx1 + 0.12):
        add_box(bm, bx - 0.04, bx + 0.04, qy_front + 0.04, qy_back + 0.18, qz0 + 0.12, qz1 - 0.12, mat_idx=2)
    add_uv_sign_quad(
        bm, uv_layer,
        [(qx0, qy_front, qz0), (qx1, qy_front, qz0), (qx1, qy_front, qz1), (qx0, qy_front, qz1)],
        [(0.03, 0.14), (0.47, 0.14), (0.47, 0.86), (0.03, 0.86)],
        mat_idx=3,
    )

    # 8B. Yellow MUTCD '13'-0"' vertical clearance diamond + rear bronze mounting strut & 3D hex bolts
    dcx, dcz = 4.95, 5.45
    dy_front = y_f - 0.45
    dr = 0.62
    # Slender vertical bronze mounting bar tucked cleanly behind the diamond silhouette (zero square overhang!)
    add_box(bm, dcx - 0.14, dcx + 0.14, dy_front + 0.02, y_f + 0.04, dcz - 0.36, dcz + 0.36, mat_idx=2)
    # 3D hex mounting bolt heads at top & bottom of diamond
    for bz in (dcz + dr * 0.68, dcz - dr * 0.68):
        add_box(bm, dcx - 0.032, dcx + 0.032, dy_front - 0.024, dy_front + 0.01, bz - 0.032, bz + 0.032, mat_idx=2)
    add_uv_sign_quad(
        bm, uv_layer,
        [(dcx, dy_front, dcz - dr), (dcx + dr, dy_front, dcz), (dcx, dy_front, dcz + dr), (dcx - dr, dy_front, dcz)],
        [(0.75, 0.12), (0.97, 0.50), (0.75, 0.88), (0.53, 0.50)],
        mat_idx=3,
    )

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new('stockton_tunnel_portal_hero')
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new('stockton_tunnel_portal_hero', me)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.set_sharp_from_angle(angle=SHARP_ANGLE)
    return obj


# ---------------------------------------------------------------------------
# Hero 2: Sutter-Stockton Garage NW English Ivy Cascade (2-Material Glossy Leaves + Bark)
# ---------------------------------------------------------------------------

def build_garage_ivy_mesh():
    """Connected botanical English ivy cascade with 2 dedicated materials:
    Slot 0 `ivy_woody_stems` (rough fibrous bark) and Slot 1 `ivy_leaves_glossy`
    (waxy 3-lobed Hedera helix foliage with specular leaf-vein detail)."""
    bm = bmesh.new()
    rng = np.random.default_rng(44402)

    def add_leaf_cluster(center, outward, scale, rot_z):
        rot = Matrix.Rotation(rot_z, 4, 'Z') @ Matrix.Rotation(rng.uniform(-0.35, 0.35), 4, 'X')
        local_pts = [
            Vector((0.0, 0.0, 0.04 * scale)),
            Vector((0.36 * scale, -0.05 * scale, -0.04 * scale)),
            Vector((0.24 * scale, -0.09 * scale, -0.26 * scale)),
            Vector((0.0, -0.11 * scale, -0.44 * scale)),
            Vector((-0.24 * scale, -0.09 * scale, -0.26 * scale)),
            Vector((-0.36 * scale, -0.05 * scale, -0.04 * scale)),
        ]
        vs = [bm.verts.new(center + outward + (rot @ p)) for p in local_pts]
        f = bm.faces.new(vs)
        f.material_index = 1
        f.smooth = True

    # Upper lush foliage crown (Slot 1: glossy leaves!)
    segs_x, segs_z = 26, 6
    crown_grid = []
    for iz in range(segs_z + 1):
        tv = iz / segs_z
        row = []
        for ix in range(segs_x + 1):
            tu = ix / segs_x
            x = -4.6 + 9.2 * tu
            wave = 0.14 * math.sin(x * 2.2) + 0.08 * math.cos(x * 5.3 + tv * 3.1)
            z = 0.32 - tv * (0.95 + 0.25 * math.sin(x * 1.4 + 0.7))
            bulge = math.sin(tv * math.pi) * (0.34 + 0.12 * math.sin(x * 3.0)) + (1.0 - tv) * 0.12
            y = -0.04 - max(0.04, bulge + wave * 0.35)
            row.append(bm.verts.new((x, y, z)))
        crown_grid.append(row)
    for iz in range(segs_z):
        for ix in range(segs_x):
            f = bm.faces.new([crown_grid[iz][ix], crown_grid[iz][ix + 1], crown_grid[iz + 1][ix + 1], crown_grid[iz + 1][ix]])
            f.material_index = 1
            f.smooth = True

    # Dense overlapping 3D leaf shingle clusters covering the entire upper crown (zero smooth tube look!)
    for _ in range(95):
        cx = rng.uniform(-4.55, 4.55)
        cz = rng.uniform(-0.72, 0.34)
        cy = -0.26 - rng.uniform(0.05, 0.28)
        sc = rng.uniform(0.46, 0.78)
        add_leaf_cluster(Vector((cx, cy, cz)), Vector((0.0, -0.04, 0.0)), sc, rot_z=rng.uniform(-0.95, 0.95))

    # 22 woody trailing vine stems (Slot 0: rough bark!) + anchored 3-lobed leaves (Slot 1: glossy!)
    for i in range(22):
        x0 = -4.35 + 8.70 * (i + rng.uniform(-0.22, 0.22)) / 21.0
        drop = rng.uniform(1.05, 2.75) * (1.0 - 0.18 * abs(x0 / 4.6))
        phase = rng.uniform(0.0, math.tau)
        n_steps = int(round(drop / 0.24)) + 3
        prev_ring = None
        for s in range(n_steps):
            t = s / max(n_steps - 1, 1)
            z = 0.18 - t * drop
            sway_x = 0.12 * math.sin(t * 5.2 + phase)
            y = -0.14 - 0.20 * math.sin(t * math.pi) * (1.0 - 0.35 * t)
            pt = Vector((x0 + sway_x, y, z))
            r = 0.024 * (1.0 - 0.45 * t)
            ring = [
                bm.verts.new(pt + Vector((r, 0.0, 0.0))),
                bm.verts.new(pt + Vector((0.0, -r, 0.0))),
                bm.verts.new(pt + Vector((-r, 0.0, 0.0))),
                bm.verts.new(pt + Vector((0.0, r, 0.0))),
            ]
            if prev_ring is not None:
                for k in range(4):
                    j = (k + 1) % 4
                    fs = bm.faces.new([prev_ring[k], prev_ring[j], ring[j], ring[k]])
                    fs.material_index = 0
                    fs.smooth = True
            prev_ring = ring

            for side in (-1.0, 1.0):
                sc = rng.uniform(0.42, 0.68) * (1.0 - 0.28 * t)
                off = Vector((side * rng.uniform(0.04, 0.14), -rng.uniform(0.02, 0.10), rng.uniform(-0.04, 0.04)))
                add_leaf_cluster(pt, off, sc, rot_z=side * rng.uniform(0.25, 0.75))

    bmesh.ops.triangulate(bm, faces=bm.faces)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new('sutter_stockton_ivy_hero')
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new('sutter_stockton_ivy_hero', me)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.set_sharp_from_angle(angle=SHARP_ANGLE)
    return obj


# ---------------------------------------------------------------------------
# High-Detail PBR Synthesis & Material Wiring
# ---------------------------------------------------------------------------

def assign_pbr_material(name, albedo_img, nrm_img, orm_img, emissive_img=None, double_sided=False):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = not double_sided
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new('ShaderNodeOutputMaterial')
    bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
    nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    t_alb = nt.nodes.new('ShaderNodeTexImage')
    t_alb.image = albedo_img
    nt.links.new(t_alb.outputs['Color'], bsdf.inputs['Base Color'])

    t_nrm = nt.nodes.new('ShaderNodeTexImage')
    t_nrm.image = nrm_img
    nmap = nt.nodes.new('ShaderNodeNormalMap')
    nt.links.new(t_nrm.outputs['Color'], nmap.inputs['Color'])
    nt.links.new(nmap.outputs['Normal'], bsdf.inputs['Normal'])

    t_orm = nt.nodes.new('ShaderNodeTexImage')
    t_orm.image = orm_img
    sep = nt.nodes.new('ShaderNodeSeparateColor')
    nt.links.new(t_orm.outputs['Color'], sep.inputs['Color'])
    nt.links.new(sep.outputs['Green'], bsdf.inputs['Roughness'])
    nt.links.new(sep.outputs['Blue'], bsdf.inputs['Metallic'])

    grp = bpy.data.node_groups.get('glTF Material Output') or bpy.data.node_groups.new('glTF Material Output', 'ShaderNodeTree')
    if 'Occlusion' not in [i.name for i in grp.interface.items_tree]:
        grp.interface.new_socket(name='Occlusion', in_out='INPUT', socket_type='NodeSocketFloat')
    gnode = nt.nodes.new('ShaderNodeGroup')
    gnode.node_tree = grp
    nt.links.new(sep.outputs['Red'], gnode.inputs['Occlusion'])

    if emissive_img is not None:
        t_emi = nt.nodes.new('ShaderNodeTexImage')
        t_emi.image = emissive_img
        nt.links.new(t_emi.outputs['Color'], bsdf.inputs['Emission Color'])
        bsdf.inputs['Emission Strength'].default_value = 1.0

    return mat


def synthesize_tiled_ashlar_pbr(cc0_root, res=1024):
    """Synthesize a razor-crisp seamless 1024x1024 repeating 4K-CC0 Beaux-Arts limestone
    ashlar texture (world-mapped at 1 tile = 3.2 m -> ~10x higher texel density!)."""
    cc0_stone = ch.get_cc0_set(cc0_root, 'sandstone')
    cc0_conc = ch.get_cc0_set(cc0_root, 'concrete042a')

    # Direct seamless 2D resample of the 4K sandstone + concrete scans at full texture crispness
    def resample(arr2d):
        h, w = arr2d.shape[:2]
        ys = (np.arange(res) * h // res) % h
        xs = (np.arange(res) * w // res) % w
        return arr2d[ys[:, None], xs[None, :]]

    alb_s = resample(cc0_stone['alb_rel'])
    alb_c = resample(cc0_conc['alb_rel'])
    bmp_s = resample(cc0_stone['bump'])
    bmp_c = resample(cc0_conc['bump'])
    rdel_s = resample(cc0_stone['rough_delta'])
    rdel_c = resample(cc0_conc['rough_delta'])
    ao_s = resample(cc0_stone['ao'])
    ao_c = resample(cc0_conc['ao'])

    # Warm-cool mineral stone breakup + subtle horizontal Beaux-Arts ashlar joint lines
    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    mineral_var = 0.5 + 0.5 * np.sin(xx * math.tau * 2.0 + np.cos(yy * math.tau * 3.0) * 0.9)
    # 6 ashlar courses per 3.2 m tile (0.53 m tall courses, staggered vertical joints)
    course_idx = np.floor(yy * 6.0)
    h_mortar = np.abs((yy * 6.0) % 1.0 - 0.5) > 0.475
    v_phase = (xx * 3.0 + 0.5 * (course_idx % 2.0)) % 1.0
    v_mortar = np.abs(v_phase - 0.5) > 0.486
    mortar = (h_mortar | v_mortar).astype(np.float32)

    base_warm = ch.lin('#cdc8bb')
    base_cool = ch.lin('#bbb8ae')
    base_mix = base_warm[None, None, :] * mineral_var[:, :, None] + base_cool[None, None, :] * (1.0 - mineral_var[:, :, None])
    col = base_mix * (0.64 * alb_s + 0.36 * alb_c)
    # Darken recessed ashlar mortar channels & rain streaks
    rain_streak = np.clip(0.5 + 0.5 * np.sin(xx * math.tau * 5.0 + np.sin(yy * math.tau * 2.0) * 0.4), 0.0, 1.0) ** 3.0
    col = col * (1.0 - 0.32 * mortar[:, :, None] - 0.12 * rain_streak[:, :, None])
    col = np.clip(col, 0.04, 0.85)

    # Wide physically calibrated roughness variation (0.54 damp mineral streaks -> 0.95 chalky mortar!)
    rough = np.clip(0.80 + 0.24 * rdel_s + 0.14 * rdel_c + 0.12 * mortar - 0.14 * rain_streak, 0.54, 0.96)
    ao_out = np.clip((0.65 * ao_s + 0.35 * ao_c) * (1.0 - 0.48 * mortar), 0.20, 1.0)
    metal = np.zeros_like(rough)

    # Strong multi-frequency tangent-space micro-relief normal map (`strength = 3.2`!)
    h_map = 0.56 * bmp_s + 0.44 * bmp_c - 0.38 * mortar
    gx = np.roll(h_map, -1, axis=1) - np.roll(h_map, 1, axis=1)
    gy = np.roll(h_map, -1, axis=0) - np.roll(h_map, 1, axis=0)
    nx_t, ny_t, nz_t = -gx * 3.2, gy * 3.2, np.ones_like(gx)
    nl = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t)
    nrm8 = np.stack([
        np.clip(np.round((nx_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    orm8 = np.stack([
        np.clip(np.round(ao_out * 255.0), 0, 255),
        np.clip(np.round(rough * 255.0), 0, 255),
        np.clip(np.round(metal * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    return ch.to_srgb8(col.reshape(-1, 3)), nrm8, orm8


def synthesize_aged_bronze_pbr(cc0_root, res=512):
    """Synthesize weathered oxidized architectural bronze (`metallic=0.86`, `roughness=0.24-0.62`,
    subtle verdigris & edge highlight wear) for the portal sign frames, visors & bolts."""
    cc0_met = ch.get_cc0_set(cc0_root, 'metal009')
    h, w = cc0_met['bump'].shape
    ys = (np.arange(res) * h // res) % h
    xs = (np.arange(res) * w // res) % w
    alb_m = cc0_met['alb_rel'][ys[:, None], xs[None, :]]
    bmp_m = cc0_met['bump'][ys[:, None], xs[None, :]]
    rdel_m = cc0_met['rough_delta'][ys[:, None], xs[None, :]]

    yy, xx = np.mgrid[0:res, 0:res].astype(np.float32) / res
    patina = np.clip(0.5 + 0.5 * np.sin(xx * math.tau * 3.0 + np.cos(yy * math.tau * 4.0)), 0.0, 1.0) ** 2.2
    bronze_dark = ch.lin('#4a3c2a')
    verdigris = ch.lin('#426658')
    col = bronze_dark[None, None, :] * alb_m * (1.0 - 0.28 * patina[:, :, None]) + verdigris[None, None, :] * (0.28 * patina[:, :, None])
    col = np.clip(col, 0.02, 0.70)
    rough = np.clip(0.36 + 0.24 * rdel_m + 0.22 * patina, 0.22, 0.68)
    metal = np.clip(0.90 - 0.35 * patina, 0.45, 0.96)
    ao = np.clip(0.86 - 0.16 * patina, 0.55, 1.0)

    gx = np.roll(bmp_m, -1, axis=1) - np.roll(bmp_m, 1, axis=1)
    gy = np.roll(bmp_m, -1, axis=0) - np.roll(bmp_m, 1, axis=0)
    nx_t, ny_t, nz_t = -gx * 2.4, gy * 2.4, np.ones_like(gx)
    nl = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t)
    nrm8 = np.stack([
        np.clip(np.round((nx_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    orm8 = np.stack([
        np.clip(np.round(ao * 255.0), 0, 255),
        np.clip(np.round(rough * 255.0), 0, 255),
        np.clip(np.round(metal * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    return ch.to_srgb8(col.reshape(-1, 3)), nrm8, orm8


def unwrap_and_bake_portal(obj, cc0_root, res=1024):
    """Assign world-scale box-projected tiled UVs to Slot 0 (`limestone_ashlar`) and Slot 2
    (`aged_bronze_hardware`), Cycles-bake Slot 1 (`limestone_carved`), and keep exact UVs on Slot 3."""
    me = obj.data

    # 1. Smart project Slot 1 (carved columns/archivolts/balustrade/dentils) cleanly into [0,1]
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    for poly in me.polygons:
        poly.select = (poly.material_index == 1)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.010, area_weight=1.0, correct_aspect=True, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode='OBJECT')

    # 2. World-scale triplanar box UVs for Slot 0 (`limestone_ashlar`: 1 tile = 3.2 m -> ultra-sharp!)
    #    and Slot 2 (`aged_bronze_hardware`: 1 tile = 0.9 m) + exact UVs for Slot 3 (`portal_signage`)!
    uv_layer = me.uv_layers.active.data
    for poly in me.polygons:
        mi = poly.material_index
        if mi in (0, 2):
            tile = 3.2 if mi == 0 else 0.9
            n = poly.normal
            ax, ay, az = abs(n.x), abs(n.y), abs(n.z)
            for li in poly.loop_indices:
                v = me.vertices[me.loops[li].vertex_index].co
                if ay >= ax and ay >= az:
                    uv_layer[li].uv = (v.x / tile, v.z / tile)
                elif ax >= az:
                    uv_layer[li].uv = (v.y / tile, v.z / tile)
                else:
                    uv_layer[li].uv = (v.x / tile, v.y / tile)
        elif mi == 3:
            if poly.center.x < 1.0:
                for li in poly.loop_indices:
                    v = me.vertices[me.loops[li].vertex_index].co
                    uv_layer[li].uv = (0.03 + 0.44 * ((v.x + 0.96) / 1.92), 0.14 + 0.72 * ((v.z - 5.56) / 0.90))
            else:
                for li in poly.loop_indices:
                    v = me.vertices[me.loops[li].vertex_index].co
                    uv_layer[li].uv = (0.75 + 0.22 * ((v.x - 4.95) / 0.62), 0.50 + 0.38 * ((v.z - 5.45) / 0.62))

    # 3. Isolate Slot 1 geometry for clean Cycles AO/edge/position bake!
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.duplicate()
    bake_obj = bpy.context.active_object
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    for poly in bake_obj.data.polygons:
        poly.select = (poly.material_index != 1)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.delete(type='FACE')
    bpy.ops.object.mode_set(mode='OBJECT')
    bake_obj.data.materials.clear()

    _, P_pos, Nn, ao, edge, _ = ch.bake(bake_obj, res, False, 0.58)
    bpy.data.objects.remove(bake_obj, do_unlink=True)

    cc0_stone = ch.get_cc0_set(cc0_root, 'sandstone')
    cc0_conc = ch.get_cc0_set(cc0_root, 'concrete042a')
    alb_s, bump_s, rdel_s, ao_s = ch.sample_triplanar(cc0_stone, P_pos, Nn, tile_m=2.4)
    alb_c, bump_c, rdel_c, _ = ch.sample_triplanar(cc0_conc, P_pos, Nn, tile_m=1.6)

    base_lin = ch.lin('#ccc7ba')
    col = base_lin[None, :] * (0.60 * alb_s + 0.40 * alb_c)

    z_h, x_w = P_pos[:, 2], P_pos[:, 0]
    drip_wave = 0.5 + 0.5 * np.sin(x_w * 3.8 + np.sin(x_w * 9.3) * 1.6)
    cornice_drip = np.clip((7.1 - z_h) / 1.5, 0.0, 1.0) * np.clip((z_h - 4.7) / 1.7, 0.0, 1.0) * drip_wave
    base_splash = np.clip((1.45 - z_h) / 1.45, 0.0, 1.0)
    grime = np.clip(0.36 * cornice_drip + 0.40 * base_splash + 0.32 * (1.0 - ao), 0.0, 0.72)
    col = col * (1.0 - grime[:, None]) + ch.lin('#5c574d')[None, :] * grime[:, None]

    # Sharp bright carved stone edge wear on column flutes, dentils, keystones & balusters
    edge_hl = np.clip(edge * 0.34, 0.0, 0.34)
    col = col * (1.0 - edge_hl[:, None]) + ch.lin('#e6e1d5')[None, :] * edge_hl[:, None]
    col = np.clip(col, 0.03, 0.85)

    # Wide calibrated roughness breakup (0.58 damp streak / polished edges -> 0.96 dusty porous grime)
    rough = np.clip(0.78 + 0.22 * rdel_s + 0.14 * rdel_c + 0.14 * grime - 0.14 * edge, 0.56, 0.96)
    metal = np.zeros_like(rough)
    ao_out = np.clip(ao * (0.65 + 0.35 * ao_s), 0.18, 1.0)

    bump_h = (0.58 * bump_s + 0.42 * bump_c).reshape(res, res)
    gx = np.roll(bump_h, -1, axis=1) - np.roll(bump_h, 1, axis=1)
    gy = np.roll(bump_h, -1, axis=0) - np.roll(bump_h, 1, axis=0)
    nx_t, ny_t, nz_t = -gx * 2.8, gy * 2.8, np.ones_like(gx)
    nl = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t)
    nrm8 = np.stack([
        np.clip(np.round((nx_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    orm8 = np.stack([
        np.clip(np.round(ao_out * 255.0), 0, 255),
        np.clip(np.round(rough * 255.0), 0, 255),
        np.clip(np.round(metal * 255.0), 0, 255),
    ], axis=1).astype(np.uint8)
    return ch.to_srgb8(col), nrm8, orm8


def bake_ivy_two_materials(obj, cc0_root, res=1024):
    """Synthesize rough woody bark (Slot 0) and glossy veined Hedera helix foliage (Slot 1)."""
    ch.unwrap(obj)
    # Bake on a duplicate so `ch.bake()`'s `materials.clear()` preserves `obj`'s Slot 0 / Slot 1 assignments!
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.duplicate()
    bake_obj = bpy.context.active_object
    _, P_pos, Nn, ao, edge, _ = ch.bake(bake_obj, res, False, 0.38)
    bpy.data.objects.remove(bake_obj, do_unlink=True)
    cc0_conc = ch.get_cc0_set(cc0_root, 'concrete042a')
    _, bump_c, rdel_c, _ = ch.sample_triplanar(cc0_conc, P_pos, Nn, tile_m=0.45)

    p = P_pos
    # Multi-frequency organic foliage breakup (non-periodic cellular breakup, zero linear stripes!)
    c1 = np.sin(p[:, 0] * 14.3 + np.cos(p[:, 2] * 19.1) * 1.4) * np.cos(p[:, 2] * 16.7 - np.sin(p[:, 0] * 11.9) * 1.3)
    c2 = np.sin(p[:, 0] * 31.7 - p[:, 1] * 24.5 + np.sin(p[:, 2] * 29.3)) * np.cos(p[:, 2] * 33.1 + np.cos(p[:, 0] * 27.4))
    leaf_var = np.clip(0.5 + 0.34 * c1 + 0.18 * c2, 0.0, 1.0)
    vein = np.clip(0.5 + 0.5 * c2, 0.0, 1.0) ** 3.0
    sun_tip = np.clip((p[:, 2] + 2.8) / 3.2, 0.0, 1.0) * np.clip(-p[:, 1] / 0.52, 0.0, 1.0)

    col = ch.lin('#1a3014')[None, :] * (1.0 - leaf_var[:, None]) + ch.lin('#325220')[None, :] * leaf_var[:, None]
    tip_w = np.clip(0.36 * sun_tip + 0.18 * edge, 0.0, 0.52)
    col = col * (1.0 - tip_w[:, None]) + ch.lin('#52742c')[None, :] * tip_w[:, None]
    col = col * (1.0 - 0.10 * vein[:, None]) + ch.lin('#768f46')[None, :] * (0.10 * vein[:, None])
    col = np.clip(col * (0.48 + 0.52 * ao[:, None]), 0.018, 0.24)

    # Calibrated waxy foliage roughness (0.36 sunlit leaves -> 0.66 shaded dusty interior, zero plastic glare!)
    rough = np.clip(0.50 + 0.16 * rdel_c - 0.12 * sun_tip - 0.04 * vein, 0.36, 0.66)
    metal = np.zeros_like(rough)
    ao_out = np.clip(ao, 0.22, 1.0)

    bump_h = (0.42 * bump_c + 0.40 * leaf_var + 0.18 * vein).reshape(res, res)
    gx = np.roll(bump_h, -1, axis=1) - np.roll(bump_h, 1, axis=1)
    gy = np.roll(bump_h, -1, axis=0) - np.roll(bump_h, 1, axis=0)
    nx_t, ny_t, nz_t = -gx * 3.4, gy * 3.4, np.ones_like(gx)
    nl = np.sqrt(nx_t * nx_t + ny_t * ny_t + nz_t * nz_t)
    nrm8 = np.stack([
        np.clip(np.round((nx_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((ny_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((nz_t / nl * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    orm8 = np.stack([
        np.clip(np.round(ao_out * 255.0), 0, 255),
        np.clip(np.round(rough * 255.0), 0, 255),
        np.clip(np.round(metal * 255.0), 0, 255),
    ], axis=1).astype(np.uint8)

    # Woody bark material (512x512 fibrous rough bark, R=0.84-0.96)
    br = 512
    yy, xx = np.mgrid[0:br, 0:br].astype(np.float32) / br
    fib = 0.5 + 0.5 * np.sin(xx * math.tau * 18.0 + np.sin(yy * math.tau * 5.0) * 1.5)
    bcol = ch.lin('#3d3226')[None, None, :] * (0.72 + 0.48 * fib[:, :, None])
    brough = np.clip(0.86 + 0.08 * (1.0 - fib), 0.80, 0.96)
    bao = np.clip(0.75 + 0.25 * fib, 0.55, 1.0)
    bgx = np.roll(fib, -1, axis=1) - np.roll(fib, 1, axis=1)
    bgy = np.roll(fib, -1, axis=0) - np.roll(fib, 1, axis=0)
    bnx, bny, bnz = -bgx * 2.8, bgy * 2.8, np.ones_like(bgx)
    bnl = np.sqrt(bnx * bnx + bny * bny + bnz * bnz)
    bnrm8 = np.stack([
        np.clip(np.round((bnx / bnl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((bny / bnl * 0.5 + 0.5) * 255.0), 0, 255),
        np.clip(np.round((bnz / bnl * 0.5 + 0.5) * 255.0), 0, 255),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    borm8 = np.stack([
        np.clip(np.round(bao * 255.0), 0, 255),
        np.clip(np.round(brough * 255.0), 0, 255),
        np.zeros_like(bao, dtype=np.uint8),
    ], axis=-1).reshape(-1, 3).astype(np.uint8)
    return (ch.to_srgb8(bcol.reshape(-1, 3)), bnrm8, borm8, br), (ch.to_srgb8(col), nrm8, orm8, res)


def build_all(render_dir=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    cc0_root = ch.discover_cc0_root()
    rows = {}

    # --- 1. 1914 Stockton Tunnel South Portal Hero (4 Dedicated High-Detail PBR Materials) ---
    ch.reset()
    portal_obj = build_stockton_portal_mesh()
    for i in range(4):
        portal_obj.data.materials.append(bpy.data.materials.new(f'placeholder_{i}'))

    alb0, nrm0, orm0 = synthesize_tiled_ashlar_pbr(cc0_root, res=1024)
    alb1, nrm1, orm1 = unwrap_and_bake_portal(portal_obj, cc0_root, res=1024)
    alb2, nrm2, orm2 = synthesize_aged_bronze_pbr(cc0_root, res=512)
    alb3, nrm3, orm3, emi3 = render_portal_signage_atlas(res=1024)

    portal_obj.data.materials[0] = assign_pbr_material(
        'limestone_ashlar',
        ch.make_image('st-ashlar-alb', alb0, 1024, 'sRGB'),
        ch.make_image('st-ashlar-nrm', nrm0, 1024, 'Non-Color'),
        ch.make_image('st-ashlar-orm', orm0, 1024, 'Non-Color'),
    )
    portal_obj.data.materials[1] = assign_pbr_material(
        'limestone_carved',
        ch.make_image('st-carved-alb', alb1, 1024, 'sRGB'),
        ch.make_image('st-carved-nrm', nrm1, 1024, 'Non-Color'),
        ch.make_image('st-carved-orm', orm1, 1024, 'Non-Color'),
    )
    portal_obj.data.materials[2] = assign_pbr_material(
        'aged_bronze_hardware',
        ch.make_image('st-bronze-alb', alb2, 512, 'sRGB'),
        ch.make_image('st-bronze-nrm', nrm2, 512, 'Non-Color'),
        ch.make_image('st-bronze-orm', orm2, 512, 'Non-Color'),
    )
    portal_obj.data.materials[3] = assign_pbr_material(
        'portal_signage',
        ch.make_image('st-sign-alb', alb3, 1024, 'sRGB'),
        ch.make_image('st-sign-nrm', nrm3, 1024, 'Non-Color'),
        ch.make_image('st-sign-orm', orm3, 1024, 'Non-Color'),
        emissive_img=ch.make_image('st-sign-emi', emi3, 1024, 'sRGB'),
    )

    portal_path = os.path.join(OUT_DIR, 'stockton_tunnel_portal_hero.glb')
    ch.export_glb(portal_obj, portal_path)
    pinfo = ch.read_glb(portal_path)
    praw = open(portal_path, 'rb').read()
    rows['stockton_tunnel_portal_hero'] = {
        'path': 'public/assets/landmarks/stockton-tunnel/stockton_tunnel_portal_hero.glb',
        'url': '/assets/landmarks/stockton-tunnel/stockton_tunnel_portal_hero.glb',
        'landmark': 'Stockton Street Tunnel South Portal (1914)',
        'slot': 'portal_facade',
        'pivotAnchor': 'road_center_south_face',
        'sha256': hashlib.sha256(praw).hexdigest(),
        'bytes': len(praw),
        'triangles': pinfo['triangles'],
        'dimensionsM': [round(d, 4) for d in pinfo['dims']],
        'boundsM': {'min': [round(x, 4) for x in pinfo['min']], 'max': [round(x, 4) for x in pinfo['max']]},
        'atlasPx': 1024,
        'materials': pinfo['materials'],
        'maps': pinfo['hasMaps'],
        'images': pinfo['images'],
        'cc0Sources': [
            ch.get_cc0_set(cc0_root, 'sandstone')['meta'],
            ch.get_cc0_set(cc0_root, 'concrete042a')['meta'],
            ch.get_cc0_set(cc0_root, 'metal009')['meta'],
        ],
        'source': {
            'generator': 'procedural Blender 1914 Beaux-Arts portal (fluted columns, rusticated ashlar, 4-mat 4K CC0 PBR + aged signage) (scripts/blender-landmarks/build_stockton_portal_hero.py)',
            'script': 'scripts/blender-landmarks/build_stockton_portal_hero.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'CC0-1.0 textures / authored geometry for this repository',
        },
    }
    print(f'[stockton-tunnel] portal: {pinfo["triangles"]} tris, {len(praw):,} B, mats={pinfo["materials"]}')

    # --- 2. Sutter-Stockton Garage NW English Ivy Cascade Hero (2 Dedicated PBR Materials) ---
    ch.reset()
    ivy_obj = build_garage_ivy_mesh()
    ivy_obj.data.materials.append(bpy.data.materials.new('ph_0'))
    ivy_obj.data.materials.append(bpy.data.materials.new('ph_1'))
    (balb, bnrm, borm, br), (lalb, lnrm, lorm, lr) = bake_ivy_two_materials(ivy_obj, cc0_root, res=1024)
    ivy_obj.data.materials[0] = assign_pbr_material(
        'ivy_woody_stems',
        ch.make_image('st-bark-alb', balb, br, 'sRGB'),
        ch.make_image('st-bark-nrm', bnrm, br, 'Non-Color'),
        ch.make_image('st-bark-orm', borm, br, 'Non-Color'),
    )
    ivy_obj.data.materials[1] = assign_pbr_material(
        'ivy_leaves_glossy',
        ch.make_image('st-leaf-alb', lalb, lr, 'sRGB'),
        ch.make_image('st-leaf-nrm', lnrm, lr, 'Non-Color'),
        ch.make_image('st-leaf-orm', lorm, lr, 'Non-Color'),
        double_sided=True,
    )

    ivy_path = os.path.join(OUT_DIR, 'sutter_stockton_ivy_hero.glb')
    ch.export_glb(ivy_obj, ivy_path)
    iinfo = ch.read_glb(ivy_path)
    iraw = open(ivy_path, 'rb').read()
    rows['sutter_stockton_ivy_hero'] = {
        'path': 'public/assets/landmarks/stockton-tunnel/sutter_stockton_ivy_hero.glb',
        'url': '/assets/landmarks/stockton-tunnel/sutter_stockton_ivy_hero.glb',
        'landmark': 'Sutter-Stockton Garage NW Bush St Ivy Cascade',
        'slot': 'facade_ivy',
        'pivotAnchor': 'spandrel_top_center',
        'thinSheet': True,
        'sha256': hashlib.sha256(iraw).hexdigest(),
        'bytes': len(iraw),
        'triangles': iinfo['triangles'],
        'dimensionsM': [round(d, 4) for d in iinfo['dims']],
        'boundsM': {'min': [round(x, 4) for x in iinfo['min']], 'max': [round(x, 4) for x in iinfo['max']]},
        'atlasPx': 1024,
        'materials': iinfo['materials'],
        'maps': iinfo['hasMaps'],
        'images': iinfo['images'],
        'cc0Sources': [ch.get_cc0_set(cc0_root, 'concrete042a')['meta']],
        'source': {
            'generator': 'procedural Blender English ivy cascade (bark + glossy veined leaves PBR) (scripts/blender-landmarks/build_stockton_portal_hero.py)',
            'script': 'scripts/blender-landmarks/build_stockton_portal_hero.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'CC0-1.0 textures / authored geometry for this repository',
        },
    }
    print(f'[stockton-tunnel] ivy: {iinfo["triangles"]} tris, {len(iraw):,} B, mats={iinfo["materials"]}')

    prov = {
        'version': 'stockton-tunnel-v2',
        'note': 'High-detail 4K-CC0-baked 1914 Stockton Street Tunnel South Portal (4 PBR materials: tiled ashlar limestone, carved fluted stone, oxidized bronze hardware, aged backlit signage) & Sutter-Stockton Garage NW English ivy hero GLBs.',
        'assets': {k: rows[k] for k in sorted(rows)},
    }
    with open(PROVENANCE_PATH, 'w') as f:
        json.dump(prov, f, indent=2)
        f.write('\n')
    print(f'[stockton-tunnel] wrote {PROVENANCE_PATH}')

    if render_dir:
        ch.OUT_DIR = OUT_DIR
        ch.render_studio_sheets(render_dir, ['stockton_tunnel_portal_hero', 'sutter_stockton_ivy_hero'])


if __name__ == '__main__':
    argv = sys.argv[sys.argv.index('--') + 1:] if '--' in sys.argv else []
    rdir = None
    if '--renders' in argv:
        i = argv.index('--renders')
        rdir = argv[i + 1]
    build_all(render_dir=rdir)
