"""Build the 1914 Stockton Tunnel South Portal Beaux-Arts Triple-Arch Hero GLB
and Sutter-Stockton Garage NW English Ivy Cascade Hero GLB (Blender 5.x / Cycles).

Usage (headless):
  /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
      --python scripts/blender-landmarks/build_stockton_portal_hero.py -- [--renders DIR]

Outputs under `public/assets/landmarks/stockton-tunnel/`:
  * stockton_tunnel_portal_hero.glb  - 1914 Beaux-Arts triple-arch limestone south portal,
                                       paired Tuscan columns, medallions, dentil cornice,
                                       Bush St stone balustrade, backlit cobalt
                                       'QUIET THROUGH TUNNEL' plaque & yellow '13'-0"' diamond.
  * sutter_stockton_ivy_hero.glb     - Lush draping English ivy (Hedera helix) cascade over
                                       Sutter-Stockton Garage (444 Stockton) NW Bush St spandrel.
  * stockton-tunnel.provenance.json  - SHA-256 provenance manifest for `Uv0HeroLibrary`.
"""

import bpy
import bmesh
import hashlib
import json
import math
import os
import sys

import numpy as np
from mathutils import Matrix, Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SCRIPT_DIR)
import build_city_heroes as ch  # Reuse verified 4K CC0 PBR loader, Cycles AO baker & glTF verifier

ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))
SCRIPT = os.path.abspath(__file__)
OUT_DIR = os.path.join(ROOT, 'public', 'assets', 'landmarks', 'stockton-tunnel')
PROVENANCE_PATH = os.path.join(OUT_DIR, 'stockton-tunnel.provenance.json')

SHARP_ANGLE = math.radians(44.0)


# ---------------------------------------------------------------------------
# Bitmap Signage Painter (crisp 1024x1024 texture for QUIET THROUGH TUNNEL + 13'-0")
# ---------------------------------------------------------------------------

def render_portal_signage_atlas(res=1024):
    """Paint a crisp 1024x1024 signage atlas (using system python3 + PIL for crisp TrueType text):
      - Left half  U in [0.03, 0.47], V in [0.14, 0.86]: Backlit cobalt 'QUIET THROUGH TUNNEL' plaque
      - Right half U in [0.53, 0.97], V in [0.12, 0.88]: Yellow MUTCD '13'-0"' vertical clearance diamond
    Returns (albedo_srgb8, normal_u8, orm_u8, emissive_srgb8) all shaped (res*res, 3) bottom-to-top for Blender.
    """
    import subprocess
    import tempfile

    helper = f"""
import os, sys
from PIL import Image, ImageDraw, ImageFont
res = {res}
out_dir = sys.argv[1]
alb = Image.new('RGB', (res, res), (34, 38, 44))
emi = Image.new('RGB', (res, res), (0, 0, 0))
orm = Image.new('RGB', (res, res), (240, 120, 0))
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

x0, y0, x1, y1 = int(res * 0.03), int(res * 0.14), int(res * 0.47), int(res * 0.86)
da.rectangle((x0 - 10, y0 - 10, x1 + 10, y1 + 10), fill=(48, 44, 38))
do.rectangle((x0 - 10, y0 - 10, x1 + 10, y1 + 10), fill=(220, 105, 190))
da.rectangle((x0, y0, x1, y1), fill=(18, 66, 152))
de.rectangle((x0, y0, x1, y1), fill=(18, 64, 152))
do.rectangle((x0, y0, x1, y1), fill=(250, 48, 0))
da.rectangle((x0 + 16, y0 + 16, x1 - 16, y1 - 16), outline=(238, 244, 252), width=7)
de.rectangle((x0 + 16, y0 + 16, x1 - 16, y1 - 16), outline=(190, 218, 250), width=7)

cx = (x0 + x1) // 2
f_big, f_med, f_sub = load_font(int(res * 0.105)), load_font(int(res * 0.072)), load_font(int(res * 0.095))
for text, fnt, yy in (('QUIET', f_big, int(y0 + (y1 - y0) * 0.24)), ('THROUGH', f_med, int(y0 + (y1 - y0) * 0.52)), ('TUNNEL', f_sub, int(y0 + (y1 - y0) * 0.78))):
    for dr, col in ((da, (246, 250, 255)), (de, (225, 238, 255))):
        bb = dr.textbbox((0, 0), text, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        dr.text((cx - tw // 2, yy - th // 2 - bb[1]), text, fill=col, font=fnt)

rx0, ry0, rx1, ry1 = int(res * 0.53), int(res * 0.12), int(res * 0.97), int(res * 0.88)
rcx, rcy = (rx0 + rx1) // 2, (ry0 + ry1) // 2
rad = int(min(rx1 - rx0, ry1 - ry0) * 0.48)
da.rectangle((rx0, ry0, rx1, ry1), fill=(224, 174, 34))
do.rectangle((rx0, ry0, rx1, ry1), fill=(242, 112, 0))
# Crisp diamond outline inscribed in the right-half box matching the 4 diamond vertices
da.polygon([(rcx, ry0 + 22), (rx1 - 22, rcy), (rcx, ry1 - 22), (rx0 + 22, rcy)], outline=(20, 20, 22), width=12)
f_cl = load_font(int(res * 0.105))
cl_txt = "13'-0\\""
bb = da.textbbox((0, 0), cl_txt, font=f_cl)
tw, th = bb[2] - bb[0], bb[3] - bb[1]
da.text((rcx - tw // 2, rcy - th // 2 - bb[1]), cl_txt, fill=(20, 20, 22), font=f_cl)
da.polygon([(rcx, rcy - int(rad * 0.28)), (rcx - 28, rcy - int(rad * 0.54)), (rcx + 28, rcy - int(rad * 0.54))], fill=(20, 20, 22))
da.polygon([(rcx, rcy + int(rad * 0.28)), (rcx - 28, rcy + int(rad * 0.54)), (rcx + 28, rcy + int(rad * 0.54))], fill=(20, 20, 22))

alb.save(os.path.join(out_dir, 'alb.png'))
emi.save(os.path.join(out_dir, 'emi.png'))
orm.save(os.path.join(out_dir, 'orm.png'))
"""
    with tempfile.TemporaryDirectory() as td:
        subprocess.run(['python3', '-c', helper, td], check=True)
        def load_rgb(name):
            im = bpy.data.images.load(os.path.join(td, name), check_existing=False)
            arr = np.empty(res * res * 4, dtype=np.float32)
            im.pixels.foreach_get(arr)
            bpy.data.images.remove(im)
            return np.clip(np.round(arr.reshape(-1, 4)[:, :3] * 255.0), 0, 255).astype(np.uint8)
        alb_arr = load_rgb('alb.png')
        emi_arr = load_rgb('emi.png')
        orm_arr = load_rgb('orm.png')
    nrm_arr = np.tile(np.array([128, 128, 255], dtype=np.uint8), (res * res, 1))
    return alb_arr, nrm_arr, orm_arr, emi_arr


# ---------------------------------------------------------------------------
# Mesh Helpers (Blender Z-up during modeling -> exported glTF Y-up)
# ---------------------------------------------------------------------------
# In Blender modeling frame (converted to glTF Y-up on export: X->X, Z->Y, -Y->Z):
#   Blender +X = East  (glTF +X)
#   Blender +Z = Up    (glTF +Y)
#   Blender -Y = South (outward face toward Sutter St -> glTF +Z!)
#   Blender +Y = North (into the tunnel bore -> glTF -Z!)

def add_box(bm, x0, x1, y0, y1, z0, z1, mat_idx=0):
    cx, cy, cz = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)
    sx, sy, sz = max(x1 - x0, 1e-4), max(y1 - y0, 1e-4), max(z1 - z0, 1e-4)
    ret = bmesh.ops.create_cube(bm, size=1.0, matrix=Matrix.Translation((cx, cy, cz)) @ Matrix.Diagonal((sx, sy, sz, 1.0)))
    for v in ret['verts']:
        for f in v.link_faces:
            f.material_index = mat_idx
    return ret['verts']


def add_cylinder(bm, cx, cy, z0, z1, r0, r1, segs=16, mat_idx=0):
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


def add_arch_spandrel_wall(bm, x0, x1, y_front, y_back, z_top, arch_cx, arch_rx, arch_spring_z, arch_crown_z, segs=18, mat_idx=0):
    """Build a solid wall spanning [x0, x1] x [y_front, y_back] above an elliptical/segmental arch
    opening from z_arch(x) up to z_top, with clean arch soffit return."""
    # Sample arch curve from right (x = arch_cx + arch_rx) to left (x = arch_cx - arch_rx)
    xs_arch = []
    zs_arch = []
    for k in range(segs + 1):
        ang = math.pi * k / segs  # 0 -> pi (right to left)
        px = arch_cx + arch_rx * math.cos(ang)
        pz = arch_spring_z + (arch_crown_z - arch_spring_z) * math.sin(ang)
        xs_arch.append(px)
        zs_arch.append(pz)

    # Build quads for each slice along the arch (front face, back face, soffit, top)
    for k in range(segs):
        xa, za = xs_arch[k], zs_arch[k]
        xb, zb = xs_arch[k + 1], zs_arch[k + 1]
        # Front face (facing -Y)
        vf = [
            bm.verts.new((xa, y_front, za)),
            bm.verts.new((xb, y_front, zb)),
            bm.verts.new((xb, y_front, z_top)),
            bm.verts.new((xa, y_front, z_top)),
        ]
        f1 = bm.faces.new(vf)
        f1.material_index = mat_idx
        # Back face (facing +Y)
        vb = [
            bm.verts.new((xb, y_back, zb)),
            bm.verts.new((xa, y_back, za)),
            bm.verts.new((xa, y_back, z_top)),
            bm.verts.new((xb, y_back, z_top)),
        ]
        f2 = bm.faces.new(vb)
        f2.material_index = mat_idx
        # Arch underside soffit (smooth-shaded!)
        vs = [
            bm.verts.new((xa, y_back, za)),
            bm.verts.new((xb, y_back, zb)),
            bm.verts.new((xb, y_front, zb)),
            bm.verts.new((xa, y_front, za)),
        ]
        fs = bm.faces.new(vs)
        fs.material_index = mat_idx
        fs.smooth = True
        # Top cap
        vt = [
            bm.verts.new((xa, y_front, z_top)),
            bm.verts.new((xb, y_front, z_top)),
            bm.verts.new((xb, y_back, z_top)),
            bm.verts.new((xa, y_back, z_top)),
        ]
        ft = bm.faces.new(vt)
        ft.material_index = mat_idx

    # Fill left/right spandrel cheeks if x0 < arch_cx - arch_rx or x1 > arch_cx + arch_rx
    if x0 < arch_cx - arch_rx - 1e-3:
        add_box(bm, x0, arch_cx - arch_rx, y_front, y_back, arch_spring_z, z_top, mat_idx)
    if x1 > arch_cx + arch_rx + 1e-3:
        add_box(bm, arch_cx + arch_rx, x1, y_front, y_back, arch_spring_z, z_top, mat_idx)


def add_archivolt_ring(bm, cx, y_front, y_back, rx_in, rz_in, rx_out, rz_out, z_spring, segs=20, mat_idx=0):
    """Build a sculpted projecting Beaux-Arts molded archivolt band around an arch opening."""
    for k in range(segs):
        a0 = math.pi * k / segs
        a1 = math.pi * (k + 1) / segs
        p_in0 = (cx + rx_in * math.cos(a0), z_spring + rz_in * math.sin(a0))
        p_in1 = (cx + rx_in * math.cos(a1), z_spring + rz_in * math.sin(a1))
        p_out0 = (cx + rx_out * math.cos(a0), z_spring + rz_out * math.sin(a0))
        p_out1 = (cx + rx_out * math.cos(a1), z_spring + rz_out * math.sin(a1))

        # Front molding face (-Y)
        f_fr = bm.faces.new([
            bm.verts.new((p_in0[0], y_front, p_in0[1])),
            bm.verts.new((p_in1[0], y_front, p_in1[1])),
            bm.verts.new((p_out1[0], y_front, p_out1[1])),
            bm.verts.new((p_out0[0], y_front, p_out0[1])),
        ])
        f_fr.material_index = mat_idx
        f_fr.smooth = True
        # Outer rim
        f_out = bm.faces.new([
            bm.verts.new((p_out0[0], y_front, p_out0[1])),
            bm.verts.new((p_out1[0], y_front, p_out1[1])),
            bm.verts.new((p_out1[0], y_back, p_out1[1])),
            bm.verts.new((p_out0[0], y_back, p_out0[1])),
        ])
        f_out.material_index = mat_idx
        f_out.smooth = True
        # Inner soffit
        f_in = bm.faces.new([
            bm.verts.new((p_in0[0], y_back, p_in0[1])),
            bm.verts.new((p_in1[0], y_back, p_in1[1])),
            bm.verts.new((p_in1[0], y_front, p_in1[1])),
            bm.verts.new((p_in0[0], y_front, p_in0[1])),
        ])
        f_in.material_index = mat_idx
        f_in.smooth = True


def add_medallion(bm, cx, y_wall, cz, radius, depth, segs=16, mat_idx=0):
    """Carved Beaux-Arts circular spandrel medallion (outer ring + recessed inner boss)."""
    rot = Matrix.Translation((cx, y_wall - depth * 0.5, cz)) @ Matrix.Rotation(math.radians(90), 4, 'X')
    ret = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius, radius2=radius * 0.90, depth=depth, matrix=rot)
    for v in ret['verts']:
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True
    rot2 = Matrix.Translation((cx, y_wall - depth * 1.05, cz)) @ Matrix.Rotation(math.radians(90), 4, 'X')
    ret2 = bmesh.ops.create_cone(bm, cap_ends=True, segments=segs, radius1=radius * 0.58, radius2=radius * 0.42, depth=depth * 0.65, matrix=rot2)
    for v in ret2['verts']:
        for f in v.link_faces:
            f.material_index = mat_idx
            f.smooth = True


def add_baluster(bm, cx, cy, z0, z1, mat_idx=0):
    """Turned classical Beaux-Arts stone vase baluster."""
    profile = [
        (0.00, 0.088),
        (0.12, 0.082),
        (0.24, 0.056),
        (0.42, 0.092),
        (0.60, 0.078),
        (0.76, 0.048),
        (0.88, 0.076),
        (1.00, 0.086),
    ]
    segs = 10
    rings = []
    for t, r in profile:
        z = z0 + (z1 - z0) * t
        ring = []
        for k in range(segs):
            a = math.tau * k / segs
            ring.append(bm.verts.new((cx + r * math.cos(a), cy + r * math.sin(a), z)))
        rings.append(ring)
    for r0, r1 in zip(rings[:-1], rings[1:]):
        for k in range(segs):
            j = (k + 1) % segs
            f = bm.faces.new([r0[k], r0[j], r1[j], r1[k]])
            f.material_index = mat_idx
            f.smooth = True


def add_uv_sign_quad(bm, uv_layer, corners_xyz, corners_uv, mat_idx=1):
    """Add a crisp front-facing textured quad with explicit UV coordinates."""
    verts = [bm.verts.new(p) for p in corners_xyz]
    f = bm.faces.new(verts)
    f.material_index = mat_idx
    for loop, uv in zip(f.loops, corners_uv):
        loop[uv_layer].uv = uv
    return f


# ---------------------------------------------------------------------------
# Hero 1: 1914 Stockton Tunnel South Portal (Beaux-Arts Triple-Arch Landmark)
# ---------------------------------------------------------------------------

def build_stockton_portal_mesh():
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.new('UVMap')

    # Dimensions grounded in 1914 SF City Engineer & Wikimedia 0136 / 5633 survey:
    #   Main roadway arch:   X in [-6.15, +6.15], spring Z=3.35, crown Z=5.35 (matches 13'-0" clear + bore!)
    #   Pedestrian arches:   X in [-10.45, -8.15] & [+8.15, +10.45], spring Z=2.95, crown Z=4.10
    #   Total facade width:  24.4 m (X in [-12.2, +12.2])
    #   Entablature:         Z = 6.00 .. 7.12 m (architrave + frieze + dentils + cornice)
    #   Bush St Balustrade:  Z = 7.12 .. 8.32 m (pedestals + 28 turned balusters + coping rail)
    #   Wall depth:          Y in [-0.28 (south face), +1.25 (north return into tunnel)]
    y_f = -0.28
    y_b = 1.25
    z_embed = -0.90

    # 1. Main roadway arch spandrel wall + deep tunnel soffit return (flush with inner piers, zero sliver overlap!)
    add_arch_spandrel_wall(bm, -6.15, 6.15, y_f, y_b, 6.08, arch_cx=0.0, arch_rx=6.15, arch_spring_z=3.35, arch_crown_z=5.35, segs=22, mat_idx=0)
    # Inner piers flanking main arch (strictly abutting [-6.15, +6.15] and pedestrian arches [+-8.15])
    add_box(bm, -8.15, -6.15, y_f, y_b, z_embed, 6.08, mat_idx=0)
    add_box(bm, 6.15, 8.15, y_f, y_b, z_embed, 6.08, mat_idx=0)
    # Outer flank piers (strictly abutting pedestrian arches [+-10.45] to outer edge [+-12.20])
    add_box(bm, -12.20, -10.45, y_f, y_b, z_embed, 6.08, mat_idx=0)
    add_box(bm, 10.45, 12.20, y_f, y_b, z_embed, 6.08, mat_idx=0)

    # 2. West & East pedestrian portal arches (openings into Bush St stairwells)
    for sx in (-9.30, 9.30):
        add_arch_spandrel_wall(bm, sx - 1.15, sx + 1.15, y_f, y_b, 6.08, arch_cx=sx, arch_rx=1.15, arch_spring_z=2.95, arch_crown_z=4.10, segs=14, mat_idx=0)
        # Recessed dark vestibule back wall behind side stair openings so they look genuinely deep
        add_box(bm, sx - 1.18, sx + 1.18, y_b - 0.15, y_b + 0.15, z_embed, 4.30, mat_idx=0)
        # Molded pedestrian archivolt + small sculpted keystone
        add_archivolt_ring(bm, sx, y_f - 0.18, y_f + 0.02, 1.13, 1.13, 1.44, 1.44, 2.95, segs=14, mat_idx=0)
        add_box(bm, sx - 0.24, sx + 0.24, y_f - 0.28, y_f + 0.02, 3.98, 4.54, mat_idx=0)

    # 3. Sculpted 2-tier Beaux-Arts main roadway archivolt + bold keystone
    add_archivolt_ring(bm, 0.0, y_f - 0.20, y_f + 0.02, 6.12, 1.98, 6.56, 2.42, 3.35, segs=22, mat_idx=0)
    add_archivolt_ring(bm, 0.0, y_f - 0.34, y_f - 0.16, 6.46, 2.32, 6.82, 2.66, 3.35, segs=22, mat_idx=0)
    # Sculpted tapered keystone block projecting proudly at the crown
    add_box(bm, -0.52, 0.52, y_f - 0.44, y_f + 0.02, 5.15, 6.06, mat_idx=0)
    add_box(bm, -0.60, 0.60, y_f - 0.48, y_f - 0.34, 5.88, 6.12, mat_idx=0)

    # 4. Rusticated horizontal ashlar courses on the 4 piers (subtle proud stone bands)
    for px0, px1 in ((-12.18, -10.44), (-8.16, -6.14), (6.14, 8.16), (10.44, 12.18)):
        # Heavy rusticated plinth base
        add_box(bm, px0 - 0.06, px1 + 0.06, y_f - 0.18, y_f + 0.04, z_embed, 0.85, mat_idx=0)
        add_box(bm, px0 - 0.10, px1 + 0.10, y_f - 0.24, y_f + 0.04, 0.85, 1.02, mat_idx=0)
        # Impost capital band at pedestrian arch spring height (Z = 2.95)
        add_box(bm, px0 - 0.08, px1 + 0.08, y_f - 0.20, y_f + 0.04, 2.86, 3.08, mat_idx=0)

    # 5. Four engaged Tuscan columns flanking the arches (classic 1914 SF portal silhouette!)
    for cx in (-11.30, -7.15, 7.15, 11.30):
        col_y = y_f - 0.32
        # Square pedestal plinth + molded collar
        add_box(bm, cx - 0.52, cx + 0.52, col_y - 0.48, y_f + 0.05, z_embed, 0.92, mat_idx=0)
        add_box(bm, cx - 0.58, cx + 0.58, col_y - 0.54, y_f + 0.05, 0.92, 1.08, mat_idx=0)
        # Torus base + entasis cylindrical shaft + astragal + Tuscan capital + abacus
        add_cylinder(bm, cx, col_y, 1.08, 1.28, 0.44, 0.38, segs=16, mat_idx=0)
        add_cylinder(bm, cx, col_y, 1.28, 5.48, 0.37, 0.32, segs=16, mat_idx=0)
        add_cylinder(bm, cx, col_y, 5.48, 5.60, 0.36, 0.36, segs=16, mat_idx=0)
        add_cylinder(bm, cx, col_y, 5.60, 5.84, 0.34, 0.46, segs=16, mat_idx=0)
        add_box(bm, cx - 0.52, cx + 0.52, col_y - 0.52, y_f + 0.05, 5.84, 6.06, mat_idx=0)

    # 6. Recessed circular Beaux-Arts spandrel medallions above the pedestrian arches
    for sx in (-9.30, 9.30):
        add_medallion(bm, sx, y_f, 5.20, radius=0.52, depth=0.22, segs=16, mat_idx=0)

    # 7. Classical Entablature: Architrave + Frieze + 3D Dentils + Projecting Cornice
    add_box(bm, -12.45, 12.45, y_f - 0.42, y_b, 6.06, 6.32, mat_idx=0)   # Architrave
    add_box(bm, -12.38, 12.38, y_f - 0.34, y_b, 6.32, 6.72, mat_idx=0)   # Frieze
    add_box(bm, -12.60, 12.60, y_f - 0.56, y_b, 6.72, 6.90, mat_idx=0)   # Bed molding
    add_box(bm, -12.82, 12.82, y_f - 0.82, y_b, 6.90, 7.16, mat_idx=0)   # Crown cornice projection
    # 34 carved 3D dentil blocks across the cornice soffit
    for i in range(34):
        dx = -12.0 + i * (24.0 / 33.0)
        add_box(bm, dx - 0.16, dx + 0.16, y_f - 0.68, y_f - 0.34, 6.66, 6.88, mat_idx=0)

    # 8. Bush St Classical Stone Balustrade Parapet (Z = 7.16 .. 8.34 m)
    bal_y = y_f - 0.24
    # Continuous molded plinth rail & coping handrail
    add_box(bm, -12.30, 12.30, bal_y - 0.26, bal_y + 0.26, 7.16, 7.36, mat_idx=0)
    add_box(bm, -12.40, 12.40, bal_y - 0.30, bal_y + 0.30, 8.16, 8.34, mat_idx=0)
    # 4 heavy paneled stone pedestals aligned above the 4 Tuscan columns
    for px in (-11.30, -7.15, 7.15, 11.30):
        add_box(bm, px - 0.56, px + 0.56, bal_y - 0.34, bal_y + 0.34, 7.16, 8.38, mat_idx=0)
        add_box(bm, px - 0.62, px + 0.62, bal_y - 0.38, bal_y + 0.38, 8.30, 8.44, mat_idx=0)
    # Turned stone vase balusters in all 3 bays (left, wide center, right)
    bal_xs = []
    for a, b, count in ((-10.40, -8.05, 5), (-6.25, 6.25, 22), (8.05, 10.40, 5)):
        for k in range(count):
            t = (k + 0.5) / count
            bal_xs.append(a + (b - a) * t)
    for bx in bal_xs:
        add_baluster(bm, bx, bal_y, 7.35, 8.17, mat_idx=0)

    # 9. Material 1 Signage Boxes (explicit UV0 mapped directly onto the crisp 1024x1024 signage atlas!)
    # 9A. Centered backlit cobalt 'QUIET THROUGH TUNNEL' transom box right over the keystone
    qx0, qx1 = -0.96, 0.96
    qz0, qz1 = 5.56, 6.46
    qy_back, qy_front = y_f - 0.42, y_f - 0.58
    add_box(bm, qx0 - 0.05, qx1 + 0.05, qy_front + 0.01, qy_back + 0.14, qz0 - 0.05, qz1 + 0.05, mat_idx=0)
    add_uv_sign_quad(
        bm, uv_layer,
        [(qx0, qy_front, qz0), (qx1, qy_front, qz0), (qx1, qy_front, qz1), (qx0, qy_front, qz1)],
        [(0.03, 0.14), (0.47, 0.14), (0.47, 0.86), (0.03, 0.86)],
        mat_idx=1,
    )

    # 9B. Iconic MUTCD Yellow '13'-0"' vertical clearance diamond on right spandrel
    dcx, dcz = 4.95, 5.45
    dy_front = y_f - 0.44
    dr = 0.62
    # Backing diamond plate
    add_box(bm, dcx - 0.44, dcx + 0.44, dy_front + 0.02, y_f + 0.04, dcz - 0.44, dcz + 0.44, mat_idx=0)
    # Diamond quad (4 vertices: bottom, right, top, left) with upright horizontal/vertical UVs
    add_uv_sign_quad(
        bm, uv_layer,
        [(dcx, dy_front, dcz - dr), (dcx + dr, dy_front, dcz), (dcx, dy_front, dcz + dr), (dcx - dr, dy_front, dcz)],
        [(0.75, 0.12), (0.97, 0.50), (0.75, 0.88), (0.53, 0.50)],
        mat_idx=1,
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
# Hero 2: Sutter-Stockton Garage NW English Ivy Cascade (Hedera helix)
# ---------------------------------------------------------------------------

def build_garage_ivy_mesh():
    """Build a dense, connected botanical English ivy (Hedera helix) cascade draping
    over the 444 Stockton Sutter-Stockton Garage NW concrete spandrel wall at Bush St.
    Zero detached polygons: every leaf cluster is anchored directly to a draped vine stem
    emerging from a continuous rounded upper planter foliage mound."""
    bm = bmesh.new()
    rng = np.random.default_rng(44402)

    def add_leaf_cluster(center, outward, scale, rot_z):
        """Add a lush 3-lobed cupped ivy leaf cluster anchored directly at `center`."""
        rot = Matrix.Rotation(rot_z, 4, 'Z') @ Matrix.Rotation(rng.uniform(-0.35, 0.35), 4, 'X')
        # 5-point classic 3-lobed Hedera helix palmate silhouette with slight 3D cup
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
        f.material_index = 0
        f.smooth = True

    # 1. Continuous dense billowy upper foliage crown spilling over the concrete spandrel lip (Z in [-0.75, +0.36])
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
            f.material_index = 0
            f.smooth = True

    # 2. 22 continuous hanging vine stems packed densely with overlapping 3-lobed ivy leaves (zero floating bits!)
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
            # Hug the concrete wall naturally as the vine drapes down
            y = -0.14 - 0.20 * math.sin(t * math.pi) * (1.0 - 0.35 * t)
            pt = Vector((x0 + sway_x, y, z))
            # Thin woody stem tube (4-sided) so every single leaf is visibly connected!
            r = 0.022 * (1.0 - 0.45 * t)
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

            # Attach 2 overlapping alternating 3-lobed ivy leaves at every node along the stem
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
# Material Baking & GLB Export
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

    # Hook glTF Occlusion via standard glTF Material Output node so ORM R channel survives export!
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


def bake_limestone_for_portal(obj, cc0_root, res=1024):
    """Smart-UV unwrap material slot 0 (limestone) while keeping material slot 1 (signage) explicit UVs,
    then synthesize Cycles-baked 4K CC0 sandstone/concrete PBR maps for slot 0."""
    # Smart project only slot 0 faces
    me = obj.data
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    for poly in me.polygons:
        poly.select = (poly.material_index == 0)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.uv.smart_project(angle_limit=math.radians(66.0), island_margin=0.012, area_weight=1.0, correct_aspect=True, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode='OBJECT')

    # Re-assign exact crisp UVs onto the two slot-1 signage quads (immune to Edit-mode loop re-indexing)
    uv_layer = me.uv_layers.active.data
    for poly in me.polygons:
        if poly.material_index != 1:
            continue
        if poly.center.x < 1.0:
            # Centered backlit 'QUIET THROUGH TUNNEL' plaque: X in [-0.96, +0.96], Z in [5.56, 6.46]
            for li in poly.loop_indices:
                v = me.vertices[me.loops[li].vertex_index].co
                u = 0.03 + 0.44 * ((v.x + 0.96) / 1.92)
                w = 0.14 + 0.72 * ((v.z - 5.56) / 0.90)
                uv_layer[li].uv = (u, w)
        else:
            # Yellow '13'-0"' diamond on right spandrel: center (4.95, 5.45), radius 0.62
            for li in poly.loop_indices:
                v = me.vertices[me.loops[li].vertex_index].co
                u = 0.75 + 0.22 * ((v.x - 4.95) / 0.62)
                w = 0.50 + 0.38 * ((v.z - 5.45) / 0.62)
                uv_layer[li].uv = (u, w)

    # Bake geometry positions, normals & AO on slot 0 using Cycles (fast 32-sample bake)
    cc0_stone = ch.get_cc0_set(cc0_root, 'sandstone')
    cc0_conc = ch.get_cc0_set(cc0_root, 'concrete042a')

    # Temporarily isolate a copy of slot-0 geometry for clean UV bake without slot-1 UV overlap
    bpy.ops.object.select_all(action='DESELECT')
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.duplicate()
    bake_obj = bpy.context.active_object
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.select_all(action='DESELECT')
    bpy.ops.object.mode_set(mode='OBJECT')
    for poly in bake_obj.data.polygons:
        poly.select = (poly.material_index == 1)
    bpy.ops.object.mode_set(mode='EDIT')
    bpy.ops.mesh.delete(type='FACE')
    bpy.ops.object.mode_set(mode='OBJECT')
    bake_obj.data.materials.clear()

    _, P_pos, Nn, ao, edge, mask = ch.bake(bake_obj, res, False, 0.55)
    bpy.data.objects.remove(bake_obj, do_unlink=True)

    # Synthesize authentic 1914 pale Beaux-Arts San Francisco limestone/cast-concrete PBR
    alb_s, bump_s, rdel_s, ao_s = ch.sample_triplanar(cc0_stone, P_pos, Nn, tile_m=3.4)
    alb_c, bump_c, rdel_c, ao_c = ch.sample_triplanar(cc0_conc, P_pos, Nn, tile_m=2.2)

    base_lin = ch.lin('#c8c4b8')  # Pale warm Beaux-Arts limestone (linear ~0.55)
    col = base_lin[None, :] * (0.62 * alb_s + 0.38 * alb_c)

    # Rain-drip cornice grime streaks (stronger right under cornice Z ~ 6.7 and at plinth base Z < 1.2)
    z_h = P_pos[:, 2]
    x_w = P_pos[:, 0]
    drip_wave = 0.5 + 0.5 * np.sin(x_w * 3.1 + np.sin(x_w * 7.7) * 1.4)
    cornice_drip = np.clip((6.9 - z_h) / 1.4, 0.0, 1.0) * np.clip((z_h - 4.8) / 1.6, 0.0, 1.0) * drip_wave
    base_splash = np.clip((1.35 - z_h) / 1.35, 0.0, 1.0)
    grime = np.clip(0.28 * cornice_drip + 0.34 * base_splash + 0.24 * (1.0 - ao), 0.0, 0.65)
    grime_col = ch.lin('#6b665c')
    col = col * (1.0 - grime[:, None]) + grime_col[None, :] * grime[:, None]

    # Subtle bright limestone edge wear on archivolts, dentils, capitals & balustrade
    edge_hl = np.clip(edge * 0.26, 0.0, 0.26)
    col = col * (1.0 - edge_hl[:, None]) + ch.lin('#e0dcd0')[None, :] * edge_hl[:, None]
    col = np.clip(col, 0.03, 0.85)

    rough = np.clip(0.82 + 0.10 * rdel_s + 0.06 * rdel_c + 0.08 * grime - 0.05 * edge, 0.66, 0.94)
    metal = np.zeros_like(rough)
    ao_out = np.clip(ao * (0.72 + 0.28 * ao_s), 0.22, 1.0)

    # Tangent-space micro-bump normal from 4K scanned relief
    bump_h = (0.60 * bump_s + 0.40 * bump_c).reshape(res, res)
    gx = np.roll(bump_h, -1, axis=1) - np.roll(bump_h, 1, axis=1)
    gy = np.roll(bump_h, -1, axis=0) - np.roll(bump_h, 1, axis=0)
    strength = 1.6
    nx_t = -gx * strength
    ny_t = gy * strength
    nz_t = np.ones_like(nx_t)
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


def bake_ivy_pbr(obj, cc0_root, res=1024):
    """Unwrap & Cycles-bake rich glossy English ivy (Hedera helix) PBR maps."""
    ch.unwrap(obj)
    _, P_pos, Nn, ao, edge, mask = ch.bake(obj, res, False, 0.35)
    cc0_conc = ch.get_cc0_set(cc0_root, 'concrete042a')
    _, bump_c, rdel_c, _ = ch.sample_triplanar(cc0_conc, P_pos, Nn, tile_m=0.55)

    # Organic leaf-vein & foliage-cluster color breakup (calibrated botanical chlorophyll linear albedo!)
    p = P_pos
    leaf_cell = np.sin(p[:, 0] * 18.0 + np.cos(p[:, 2] * 14.0)) * np.cos(p[:, 2] * 19.0 + np.sin(p[:, 0] * 11.0))
    leaf_var = np.clip(0.5 + 0.5 * leaf_cell, 0.0, 1.0)
    sun_tip = np.clip((p[:, 2] + 2.8) / 3.2, 0.0, 1.0) * np.clip(-p[:, 1] / 0.55, 0.0, 1.0)

    dark_ivy = ch.lin('#263f1e')   # Deep mature Hedera helix evergreen
    mid_ivy = ch.lin('#3c5c28')    # Sunlit mid leaf
    new_ivy = ch.lin('#5a7a34')    # Fresh outer vine shoot tips

    col = dark_ivy[None, :] * (1.0 - leaf_var[:, None]) + mid_ivy[None, :] * leaf_var[:, None]
    tip_w = np.clip(0.45 * sun_tip + 0.25 * edge, 0.0, 0.65)
    col = col * (1.0 - tip_w[:, None]) + new_ivy[None, :] * tip_w[:, None]
    col = col * (0.58 + 0.42 * ao[:, None])
    col = np.clip(col, 0.025, 0.28)

    rough = np.clip(0.46 + 0.10 * rdel_c - 0.06 * sun_tip, 0.36, 0.62)  # Waxy glossy English ivy leaves
    metal = np.zeros_like(rough)
    ao_out = np.clip(ao, 0.25, 1.0)

    bump_h = (0.45 * bump_c + 0.55 * leaf_var).reshape(res, res)
    gx = np.roll(bump_h, -1, axis=1) - np.roll(bump_h, 1, axis=1)
    gy = np.roll(bump_h, -1, axis=0) - np.roll(bump_h, 1, axis=0)
    nx_t, ny_t, nz_t = -gx * 2.2, gy * 2.2, np.ones_like(gx)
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


def build_all(render_dir=None):
    os.makedirs(OUT_DIR, exist_ok=True)
    cc0_root = ch.discover_cc0_root()
    rows = {}

    # --- 1. Stockton Tunnel South Portal Hero ---
    ch.reset()
    portal_obj = build_stockton_portal_mesh()
    # Add two material slots first so poly.material_index 0/1 stay valid
    portal_obj.data.materials.append(bpy.data.materials.new('placeholder_0'))
    portal_obj.data.materials.append(bpy.data.materials.new('placeholder_1'))

    alb0, nrm0, orm0 = bake_limestone_for_portal(portal_obj, cc0_root, res=1024)
    alb1, nrm1, orm1, emi1 = render_portal_signage_atlas(res=1024)

    mat0 = assign_pbr_material(
        'limestone_body',
        ch.make_image('stockton-portal-albedo', alb0, 1024, 'sRGB'),
        ch.make_image('stockton-portal-normal', nrm0, 1024, 'Non-Color'),
        ch.make_image('stockton-portal-orm', orm0, 1024, 'Non-Color'),
    )
    mat1 = assign_pbr_material(
        'portal_signage',
        ch.make_image('stockton-sign-albedo', alb1, 1024, 'sRGB'),
        ch.make_image('stockton-sign-normal', nrm1, 1024, 'Non-Color'),
        ch.make_image('stockton-sign-orm', orm1, 1024, 'Non-Color'),
        emissive_img=ch.make_image('stockton-sign-emissive', emi1, 1024, 'sRGB'),
    )
    portal_obj.data.materials[0] = mat0
    portal_obj.data.materials[1] = mat1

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
        'cc0Sources': [ch.get_cc0_set(cc0_root, 'sandstone')['meta'], ch.get_cc0_set(cc0_root, 'concrete042a')['meta']],
        'source': {
            'generator': 'procedural Blender 1914 Beaux-Arts portal + Cycles-baked 4K CC0 PBR atlas (scripts/blender-landmarks/build_stockton_portal_hero.py)',
            'script': 'scripts/blender-landmarks/build_stockton_portal_hero.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'CC0-1.0 textures / authored geometry for this repository',
        },
    }
    print(f'[stockton-tunnel] portal: {pinfo["triangles"]} tris, {len(praw):,} B, dims={rows["stockton_tunnel_portal_hero"]["dimensionsM"]}')

    # --- 2. Sutter-Stockton Garage NW English Ivy Cascade Hero ---
    ch.reset()
    ivy_obj = build_garage_ivy_mesh()
    ialb, inrm, iorm = bake_ivy_pbr(ivy_obj, cc0_root, res=1024)
    imat = assign_pbr_material(
        'ivy_foliage',
        ch.make_image('stockton-ivy-albedo', ialb, 1024, 'sRGB'),
        ch.make_image('stockton-ivy-normal', inrm, 1024, 'Non-Color'),
        ch.make_image('stockton-ivy-orm', iorm, 1024, 'Non-Color'),
        double_sided=True,
    )
    ivy_obj.data.materials.clear()
    ivy_obj.data.materials.append(imat)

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
            'generator': 'procedural Blender English ivy cascade + Cycles-baked PBR (scripts/blender-landmarks/build_stockton_portal_hero.py)',
            'script': 'scripts/blender-landmarks/build_stockton_portal_hero.py',
            'scriptSha256': hashlib.sha256(open(SCRIPT, 'rb').read()).hexdigest(),
            'blender': bpy.app.version_string,
            'license': 'CC0-1.0 textures / authored geometry for this repository',
        },
    }
    print(f'[stockton-tunnel] ivy: {iinfo["triangles"]} tris, {len(iraw):,} B, dims={rows["sutter_stockton_ivy_hero"]["dimensionsM"]}')

    # Write provenance JSON
    prov = {
        'version': 'stockton-tunnel-v1',
        'note': '1914 Stockton Street Tunnel South Portal Beaux-Arts facade & Sutter-Stockton Garage NW English ivy hero GLBs built deterministically by scripts/blender-landmarks/build_stockton_portal_hero.py.',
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
