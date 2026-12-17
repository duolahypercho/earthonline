"""Shared photorealistic automotive component library for Earth Online fleet enhancement.

All builders operate in Blender's vehicle authoring/import frame:
  +X = vehicle left (US LHD driver side)
  -Y = vehicle nose (forward)
  +Z = up, ground contact at z = 0.0

Strict engine contract compliance (eo-agents + eo-render + Blender Cycles):
  - ZERO images/textures (pure geometry, crisp bevels, smooth normals, calibrated PBR factors)
  - ZERO KHR_materials_transmission / KHR_materials_volume / morph targets
  - ALL materials use canonical `Vehicle*` names and `doubleSided = True`
  - Every component cleanly respects exact pivot/hinge hierarchies (Wheel_XX -> Wheel_XX_Spin,
    Wheel_XX_Caliper on non-spinning Wheel_XX, Door_XX, Hood, Trunk, Seat_XX, SteeringWheel)
"""
import math
import sys
from pathlib import Path

import bmesh
import bpy
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import car_records  # noqa: E402  (CM2: the game's finish records)


# ---------------------------------------------------------------------------
# 1. Material calibration (calibrated for BOTH Cycles photorealism & eo-render)
# ---------------------------------------------------------------------------

def ensure_vehicle_material(
    name,
    base_color,
    metallic=0.0,
    roughness=0.5,
    coat=0.0,
    coat_rough=0.03,
    specular=0.5,
    alpha=1.0,
    emit=None,
    emit_strength=0.0,
    sheen=0.0,
):
    """Create or recalibrate a canonical Vehicle* PBR material.

    (CM2) A material the game binds to a finish record (car_records.py) takes the record's
    numbers in place of the ones passed here: the records win, as in the game.
    """
    assert name.startswith('Vehicle'), f'Material name must start with Vehicle: {name}'
    rec = car_records.principled(name, emit=emit, emit_strength=emit_strength)
    if rec is not None:
        base_color = rec.get('base_color', base_color)
        metallic = rec['metallic']
        roughness = rec['roughness']
        coat = rec['coat']
        coat_rough = rec.get('coat_rough', coat_rough)
        specular = rec['specular']
        alpha = rec.get('alpha', alpha)
        emit = rec.get('emit', emit)
        emit_strength = rec.get('emit_strength', emit_strength)
    mat = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    mat.use_nodes = True
    mat.use_backface_culling = False  # glTF doubleSided: true (required by contract)

    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if bsdf is None:
        nt.nodes.clear()
        out = nt.nodes.new('ShaderNodeOutputMaterial')
        bsdf = nt.nodes.new('ShaderNodeBsdfPrincipled')
        nt.links.new(bsdf.outputs['BSDF'], out.inputs['Surface'])

    # Remove any texture/procedural nodes so glTF exports pure PBR factors only
    for link in list(nt.links):
        if link.to_node == bsdf:
            nt.links.remove(link)

    bsdf.inputs['Base Color'].default_value = (base_color[0], base_color[1], base_color[2], 1.0)
    bsdf.inputs['Metallic'].default_value = float(metallic)
    bsdf.inputs['Roughness'].default_value = float(roughness)
    bsdf.inputs['Alpha'].default_value = float(alpha)

    if 'IOR' in bsdf.inputs:
        bsdf.inputs['IOR'].default_value = 1.52
    if 'Specular IOR Level' in bsdf.inputs:
        bsdf.inputs['Specular IOR Level'].default_value = float(specular)
    if 'Transmission Weight' in bsdf.inputs:
        bsdf.inputs['Transmission Weight'].default_value = 0.0  # NEVER emit KHR_materials_transmission
    if 'Coat Weight' in bsdf.inputs:
        bsdf.inputs['Coat Weight'].default_value = float(coat)
    if 'Coat Roughness' in bsdf.inputs:
        bsdf.inputs['Coat Roughness'].default_value = float(coat_rough)
    if 'Sheen Weight' in bsdf.inputs:
        bsdf.inputs['Sheen Weight'].default_value = float(sheen)
    if emit is not None and 'Emission Color' in bsdf.inputs:
        bsdf.inputs['Emission Color'].default_value = (emit[0], emit[1], emit[2], 1.0)
        bsdf.inputs['Emission Strength'].default_value = float(emit_strength)
    elif 'Emission Strength' in bsdf.inputs:
        bsdf.inputs['Emission Strength'].default_value = 0.0

    if alpha < 0.999:
        if hasattr(mat, 'blend_method'):
            try:
                mat.blend_method = 'BLEND'
            except Exception:
                pass
        if hasattr(mat, 'surface_render_method'):
            try:
                mat.surface_render_method = 'BLENDED'
            except Exception:
                pass
    else:
        if hasattr(mat, 'blend_method'):
            try:
                mat.blend_method = 'OPAQUE'
            except Exception:
                pass
        if hasattr(mat, 'surface_render_method'):
            try:
                mat.surface_render_method = 'DITHERED'
            except Exception:
                pass
    return mat


def calibrate_standard_materials(
    paint_color=(0.036, 0.044, 0.056),
    caliper_color=(0.24, 0.25, 0.27),
    caliper_metallic=0.68,
    caliper_rough=0.32,
):
    """Calibrate the full canonical Vehicle* material library.

    (CM2) Every slot the game binds to a finish record (all but VehicleVoid and
    VehiclePlate here) takes the record's numbers (car_records.py), not the ones below:
    the paint's colour stays the caller's, its coat roughness is the paint master's.

    Every factor is chosen to satisfy BOTH:
      1. Blender Cycles studio/daylight photorealism (zero milky glass, rich clearcoat,
         deep ruby taillamps, deep black tires, CNC two-tone alloys).
      2. eo-agents / eo-render runtime role shaders (agents_draw.wgsl):
         - VehiclePaint: overwritten per-car by engine; liquid clearcoat in Cycles.
         - VehicleGlass: dark solar tint at alpha=0.28 (engine sets albedo=0, absorb=max(a,0.25)).
         - VehicleHeadlampLens: neutral dark crystal at alpha=0.09 (engine hi-lo < 0.5*hi -> clear!).
         - VehicleTaillampLens: red-dominant (R > 2.5*G) ruby crystal at alpha=0.42 (engine pillow optics!).
    """
    M = {}
    # Calibrated for BOTH Cycles liquid clearcoat AND eo-render default medium (solid paints stay solid!)
    M['paint'] = ensure_vehicle_material(
        'VehiclePaint', paint_color, metallic=0.18, roughness=0.25, coat=1.0, coat_rough=0.025
    )
    # base.r >= 0.11 prevents agents_draw.wgsl:864 from falsely tagging clear windshield as limo is_tint!
    M['glass'] = ensure_vehicle_material(
        'VehicleGlass', (0.115, 0.145, 0.148), metallic=0.0, roughness=0.015,
        coat=1.0, coat_rough=0.01, specular=0.85, alpha=0.28
    )
    M['glass_tint'] = ensure_vehicle_material(
        'VehicleGlassTint', (0.014, 0.019, 0.021), metallic=0.0, roughness=0.015,
        coat=1.0, coat_rough=0.01, specular=0.85, alpha=0.62
    )
    # Chromium-coated door-mirror glass reflects about 45 % (FMVSS 111 asks at least 35 %), not a
    # polished silver's 95 %: seen from behind the car it mirrors the street as a dark pane, not a white cap.
    M['mirror'] = ensure_vehicle_material(
        'VehicleMirror', (0.45, 0.46, 0.47), metallic=1.0, roughness=0.03, coat=0.4, coat_rough=0.01
    )
    M['head_lens'] = ensure_vehicle_material(
        'VehicleHeadlampLens', (0.036, 0.042, 0.048), metallic=0.0, roughness=0.012,
        coat=1.0, coat_rough=0.01, specular=0.90, alpha=0.09
    )
    M['tail_lens'] = ensure_vehicle_material(
        'VehicleTaillampLens', (0.34, 0.006, 0.006), metallic=0.0, roughness=0.015,
        coat=1.0, coat_rough=0.01, specular=0.90, alpha=0.40
    )
    M['head_emit'] = ensure_vehicle_material(
        'VehicleHeadlamp', (0.92, 0.95, 1.0), metallic=0.0, roughness=0.08,
        coat=0.8, emit=(0.90, 0.95, 1.0), emit_strength=2.8
    )
    M['drl'] = ensure_vehicle_material(
        'VehicleDRL', (0.95, 0.97, 1.0), metallic=0.0, roughness=0.10,
        coat=0.6, emit=(0.94, 0.97, 1.0), emit_strength=4.2
    )
    M['tail_emit'] = ensure_vehicle_material(
        'VehicleTaillamp', (0.62, 0.008, 0.005), metallic=0.0, roughness=0.12,
        coat=0.5, emit=(1.0, 0.016, 0.008), emit_strength=4.2
    )
    M['indicator'] = ensure_vehicle_material(
        'VehicleIndicator', (0.85, 0.32, 0.01), metallic=0.0, roughness=0.14,
        coat=0.6, emit=(1.0, 0.36, 0.01), emit_strength=0.85
    )
    M['reverse'] = ensure_vehicle_material(
        'VehicleReverse', (0.88, 0.90, 0.92), metallic=0.1, roughness=0.08,
        coat=0.8, emit=(0.95, 0.96, 1.0), emit_strength=0.45
    )
    M['reflector'] = ensure_vehicle_material(
        'VehicleLampReflector', (0.95, 0.95, 0.96), metallic=1.0, roughness=0.03
    )
    M['chrome'] = ensure_vehicle_material(
        'VehicleChrome', (0.92, 0.93, 0.95), metallic=1.0, roughness=0.04
    )
    M['alloy'] = ensure_vehicle_material(
        'VehicleAlloy', (0.80, 0.82, 0.84), metallic=0.96, roughness=0.15, coat=0.45, coat_rough=0.05
    )
    M['alloy_dark'] = ensure_vehicle_material(
        'VehicleAlloyDark', (0.055, 0.058, 0.066), metallic=0.82, roughness=0.26, coat=0.35, coat_rough=0.08
    )
    M['metal_dark'] = ensure_vehicle_material(
        'VehicleMetalDark', (0.075, 0.078, 0.085), metallic=0.85, roughness=0.32
    )
    M['metal_cast'] = ensure_vehicle_material(
        'VehicleMetalCast', (0.36, 0.36, 0.37), metallic=0.88, roughness=0.46
    )
    M['steel'] = ensure_vehicle_material(
        'VehicleSteel', (0.72, 0.73, 0.75), metallic=0.96, roughness=0.24
    )
    M['brake_disc'] = ensure_vehicle_material(
        'VehicleBrakeDisc', (0.74, 0.75, 0.77), metallic=0.92, roughness=0.24
    )
    M['caliper'] = ensure_vehicle_material(
        'VehicleCaliper', caliper_color, metallic=caliper_metallic, roughness=caliper_rough,
        coat=0.40, coat_rough=0.08
    )
    M['tyre'] = ensure_vehicle_material(
        'VehicleTyre', (0.013, 0.013, 0.014), metallic=0.0, roughness=0.78, specular=0.22
    )
    M['trim_black'] = ensure_vehicle_material(
        'VehicleTrimBlack', (0.012, 0.012, 0.014), metallic=0.0, roughness=0.42, specular=0.35
    )
    M['trim_gloss'] = ensure_vehicle_material(
        'VehicleTrimGloss', (0.008, 0.009, 0.011), metallic=0.12, roughness=0.08,
        coat=1.0, coat_rough=0.02
    )
    M['trim_satin'] = ensure_vehicle_material(
        'VehicleTrimSatin', (0.022, 0.023, 0.026), metallic=0.0, roughness=0.56, specular=0.30
    )
    M['underbody'] = ensure_vehicle_material(
        'VehicleUnderbody', (0.014, 0.014, 0.015), metallic=0.0, roughness=0.84, specular=0.18
    )
    M['void'] = ensure_vehicle_material(
        'VehicleVoid', (0.002, 0.002, 0.002), metallic=0.0, roughness=1.0, specular=0.0
    )
    M['interior'] = ensure_vehicle_material(
        'VehicleInterior', (0.026, 0.024, 0.024), metallic=0.0, roughness=0.66, sheen=0.15
    )
    M['interior_trim'] = ensure_vehicle_material(
        'VehicleInteriorTrim', (0.18, 0.19, 0.20), metallic=0.75, roughness=0.26
    )
    M['seat_insert'] = ensure_vehicle_material(
        'VehicleSeatInsert', (0.042, 0.036, 0.034), metallic=0.0, roughness=0.76, sheen=0.22
    )
    M['screen'] = ensure_vehicle_material(
        'VehicleScreen', (0.008, 0.010, 0.014), metallic=0.0, roughness=0.04,
        coat=1.0, coat_rough=0.01, emit=(0.14, 0.24, 0.42), emit_strength=0.45
    )
    M['plate'] = ensure_vehicle_material(
        'VehiclePlate', (0.78, 0.78, 0.76), metallic=0.0, roughness=0.42
    )
    return M


# ---------------------------------------------------------------------------
# 2. Core BMesh / Scene utilities
# ---------------------------------------------------------------------------

def parent_keep(ob, parent):
    """Reparent ob under parent without moving it in world space."""
    bpy.context.view_layer.update()
    w = ob.matrix_world.copy()
    ob.parent = parent
    ob.matrix_parent_inverse = Matrix.Identity(4)
    ob.matrix_world = w


def remove_obj(ob):
    if ob is None:
        return
    me = ob.data if ob.type == 'MESH' else None
    bpy.data.objects.remove(ob, do_unlink=True)
    if me is not None and me.users == 0:
        bpy.data.meshes.remove(me)


def remove_by_prefix(prefixes):
    for o in list(bpy.data.objects):
        if any(o.name.startswith(p) for p in prefixes):
            remove_obj(o)


def face_rearward(bm):
    """Orient a mirror pane's faces toward the driver: +Y, rearward in the authoring frame (nose -Y).
    recalc_face_normals leaves an open pane facing either way."""
    bm.faces.ensure_lookup_table()
    acc = Vector((0.0, 0.0, 0.0))
    for f in bm.faces:
        acc += f.normal * f.calc_area()
    if acc.y < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
    bm.normal_update()


def create_mesh_obj(name, bm, mat_list, parent=None, local_space=False, smooth_angle_deg=None):
    """Finalize a BMesh into a Blender object with optional smooth-angle edge splitting."""
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    if smooth_angle_deg is None:
        for f in bm.faces:
            f.smooth = True
    else:
        thresh = math.radians(smooth_angle_deg)
        for f in bm.faces:
            f.smooth = True
        sharp_edges = [
            e for e in bm.edges
            if len(e.link_faces) == 2 and e.calc_face_angle(0.0) > thresh
        ]
        if sharp_edges:
            bmesh.ops.split_edges(bm, edges=sharp_edges)
    bm.to_mesh(me)
    bm.free()
    for m in mat_list:
        me.materials.append(m)
    ob = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(ob)
    if parent is not None:
        if local_space:
            ob.parent = parent
            ob.matrix_parent_inverse = Matrix.Identity(4)
            ob.location = (0.0, 0.0, 0.0)
            ob.rotation_euler = (0.0, 0.0, 0.0)
            ob.scale = (1.0, 1.0, 1.0)
        else:
            parent_keep(ob, parent)
    return ob


def add_lathe(bm, profile_r_x, segs, mat_idx=0, close_caps=False, x_offset=0.0):
    """Spin a (radius, axial_x) profile around the X axis into bm."""
    rings = []
    for i in range(segs):
        a = 2.0 * math.pi * i / segs
        ca, sa = math.cos(a), math.sin(a)
        rings.append([bm.verts.new((ax + x_offset, r * ca, r * sa)) for r, ax in profile_r_x])
    n = len(profile_r_x)
    created = []
    for i in range(segs):
        r0 = rings[i]
        r1 = rings[(i + 1) % segs]
        for j in range(n - 1):
            # Skip degenerate zero-radius quads at poles
            if profile_r_x[j][0] < 1e-6 and profile_r_x[j + 1][0] < 1e-6:
                continue
            try:
                f = bm.faces.new((r0[j], r0[j + 1], r1[j + 1], r1[j]))
                f.material_index = mat_idx
                f.smooth = True
                created.append(f)
            except ValueError:
                pass
    if close_caps and n >= 2:
        for idx, rev in ((0, True), (n - 1, False)):
            if profile_r_x[idx][0] > 1e-5:
                loop = [rings[i][idx] for i in range(segs)]
                if rev:
                    loop = list(reversed(loop))
                try:
                    f = bm.faces.new(loop)
                    f.material_index = mat_idx
                    f.smooth = False
                    created.append(f)
                except ValueError:
                    pass
    return created


def add_loft(bm, rings_pts, mat_idx=0, cap_start=True, cap_end=True, smooth=True, close_u=False):
    """Loft a list of 3D cross-section point loops into bm."""
    rings = [[bm.verts.new(Vector(p)) for p in r] for r in rings_pts]
    n_rings = len(rings)
    m = len(rings[0])
    faces = []
    u_pairs = list(zip(rings, rings[1:])) + ([(rings[-1], rings[0])] if close_u else [])
    for a, b in u_pairs:
        for j in range(m):
            j2 = (j + 1) % m
            try:
                f = bm.faces.new((a[j], a[j2], b[j2], b[j]))
                f.material_index = mat_idx
                f.smooth = smooth
                faces.append(f)
            except ValueError:
                pass
    if not close_u and cap_start and m >= 3:
        try:
            f = bm.faces.new(list(reversed(rings[0])))
            f.material_index = mat_idx
            f.smooth = False
            faces.append(f)
        except ValueError:
            pass
    if not close_u and cap_end and m >= 3:
        try:
            f = bm.faces.new(rings[-1])
            f.material_index = mat_idx
            f.smooth = False
            faces.append(f)
        except ValueError:
            pass
    return faces


def add_beveled_box(bm, size, center, rot_mat=None, bevel=0.0, segs=2, mat_idx=0, smooth=True):
    """Add a cleanly beveled box directly into an existing BMesh."""
    b2 = bmesh.new()
    bmesh.ops.create_cube(b2, size=1.0)
    bmesh.ops.scale(b2, vec=Vector(size), verts=b2.verts)
    if bevel > 0.0:
        bmesh.ops.bevel(
            b2, geom=list(b2.edges), offset=bevel, segments=segs,
            affect='EDGES', profile=0.5, clamp_overlap=True
        )
    xform = Matrix.Translation(Vector(center))
    if rot_mat is not None:
        xform = xform @ rot_mat.to_4x4()
    bmesh.ops.transform(b2, matrix=xform, verts=b2.verts)
    vmap = {v: bm.verts.new(v.co) for v in b2.verts}
    faces = []
    for f in b2.faces:
        nf = bm.faces.new([vmap[v] for v in f.verts])
        nf.material_index = mat_idx
        nf.smooth = smooth
        faces.append(nf)
    b2.free()
    return faces


def add_cylinder(bm, r1, r2, depth, center, axis='X', segs=24, mat_idx=0, smooth=True, cap=True):
    """Add a cylinder/frustum aligned along axis into bm."""
    b2 = bmesh.new()
    bmesh.ops.create_cone(
        b2, cap_ends=cap, cap_tris=False, segments=segs,
        radius1=r1, radius2=r2, depth=depth
    )
    if axis == 'X':
        rot = Matrix.Rotation(math.pi * 0.5, 4, 'Y')
    elif axis == 'Y':
        rot = Matrix.Rotation(math.pi * 0.5, 4, 'X')
    else:
        rot = Matrix.Identity(4)
    bmesh.ops.transform(b2, matrix=Matrix.Translation(Vector(center)) @ rot, verts=b2.verts)
    vmap = {v: bm.verts.new(v.co) for v in b2.verts}
    faces = []
    for f in b2.faces:
        nf = bm.faces.new([vmap[v] for v in f.verts])
        nf.material_index = mat_idx
        nf.smooth = smooth if len(f.verts) == 4 else False
        faces.append(nf)
    b2.free()
    return faces


def add_tube_along_curve(bm, pts, radii, segs=12, mat_idx=0, cap_ends=True, aspect=(1.0, 1.0)):
    """Sweep an elliptical/rounded cross-section along a 3D polyline."""
    if len(pts) < 2:
        return []
    pts = [Vector(p) for p in pts]
    if isinstance(radii, (int, float)):
        radii = [float(radii)] * len(pts)
    rings = []
    prev_n = None
    for i, p in enumerate(pts):
        if i == 0:
            t = (pts[1] - pts[0]).normalized()
        elif i == len(pts) - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[i + 1] - pts[i - 1]).normalized()
        if t.length < 1e-7:
            t = Vector((1, 0, 0))
        if prev_n is None:
            up = Vector((0, 0, 1)) if abs(t.z) < 0.92 else Vector((1, 0, 0))
            n = t.cross(up).normalized()
        else:
            n = (prev_n - t * prev_n.dot(t))
            if n.length < 1e-6:
                up = Vector((0, 0, 1)) if abs(t.z) < 0.92 else Vector((1, 0, 0))
                n = t.cross(up).normalized()
            else:
                n.normalize()
        prev_n = n
        b = t.cross(n).normalized()
        r = radii[i]
        ring = []
        for k in range(segs):
            a = 2.0 * math.pi * k / segs
            ring.append(p + n * (math.cos(a) * r * aspect[0]) + b * (math.sin(a) * r * aspect[1]))
        rings.append(ring)
    return add_loft(bm, rings, mat_idx=mat_idx, cap_start=cap_ends, cap_end=cap_ends, smooth=True)


# ---------------------------------------------------------------------------
# 3. Museum-Grade Photoreal Automotive Wheel, Tire, Ventilated Rotor & Caliper
# ---------------------------------------------------------------------------

def build_photoreal_wheel(
    side_code,
    sx,
    radius,
    width,
    rim_r,
    pivot_obj,
    spin_obj,
    mats,
    style='twin_y_10',
    rotor_r=0.192,
    caliper_side_y=1.0,
    x_center_offset=0.0,
    segs_tyre=44,
    segs_rim=44,
):
    """Build a complete museum-grade wheel assembly in local Wheel_XX / Wheel_XX_Spin space.

    side_code: 'FL', 'FR', 'RL', 'RR'
    sx: +1.0 for left (+X outward), -1.0 for right (-X outward)
    caliper_side_y: +1.0 places caliper on +Y side (aft for front wheels), -1.0 on -Y side (fore for rear wheels)
    """
    h = width * 0.5
    # ---- A. Tire (`Wheel_XX_Tyre`) ----
    # Authentic low-profile performance tire section:
    # molded rim-protector bead, contoured bulging sidewall, outer shoulder bevel,
    # 3 subtle circumferential tread channels (exact max r = radius).
    # Clean 15-point lathe keeps museum LOD0 sidewall/shoulder sculpt AND decimates
    # to a silky smooth 22-24 sided circular tire on LOD1 (256 tris)!
    R = radius
    gw = h * 0.62
    g_pos = [-gw * 0.65, 0.0, gw * 0.65]
    g_half = 0.0048
    g_depth = 0.0038

    prof = [
        (rim_r - 0.006, -h + 0.016),
        (R - 0.022, -h + 0.002),              # inner sidewall + shoulder
    ]
    for gp in g_pos:
        prof.extend([
            (R, gp - g_half),
            (R - g_depth, gp),
            (R, gp + g_half),
        ])
    prof.extend([
        (R - 0.002, h - 0.020),               # outer tread edge
        (R - 0.014, h - 0.005),               # outer shoulder bevel
        (R - 0.044, h + 0.006),               # outer sidewall apex bulge
        (rim_r + 0.014, h + 0.007),           # molded rim-protector lip!
        (rim_r - 0.004, h - 0.008),           # tucked clean to alloy lip
    ])
    prof_oriented = [(r, ax * sx) for r, ax in prof]

    bm_tyre = bmesh.new()
    add_lathe(bm_tyre, prof_oriented, segs_tyre, mat_idx=0, x_offset=x_center_offset)
    bmesh.ops.remove_doubles(bm_tyre, verts=bm_tyre.verts, dist=1e-5)
    tyre_ob = create_mesh_obj(
        f'Wheel_{side_code}_Tyre', bm_tyre, [mats['tyre']],
        parent=spin_obj, local_space=True, smooth_angle_deg=44.0
    )

    # ---- B. Two-Tone Concave Sculpted Alloy Wheel (`Wheel_XX_Lip`) ----
    # Clean 3-band welded lip+barrel + 2-band hub+cap + 10 minimal 6-tri CNC twin-Y spokes:
    # Total LOD1 structural floor = 16-seg rim/barrel (~88t) + 12-seg hub (~24t) + 10 spokes (60t) = 172t <= 180t!
    # Guarantees ALL 10 bold parallel-sided spokes stay 100% intact & ZERO-SPIKE on LOD1!
    bm_rim = bmesh.new()
    face_x = sx * (h - 0.015) + x_center_offset
    inner_x = -sx * (h - 0.018) + x_center_offset

    # 1) Welded diamond-cut outer lip (`VehicleAlloy`) transitioning smoothly into dark inner barrel (`VehicleAlloyDark`)
    segs_rim_use = 24 if style == 'police_steel' else segs_rim
    lip_prof = [
        (rim_r + 0.005, face_x + sx * 0.002),
        (rim_r - 0.004, face_x - sx * 0.002),
        (rim_r - 0.015, face_x - sx * 0.014),
    ]
    add_lathe(bm_rim, lip_prof, segs_rim_use, mat_idx=0)

    barrel_prof = [
        (rim_r - 0.015, face_x - sx * 0.014),
        (rim_r - 0.025, inner_x + sx * 0.014),
    ]
    add_lathe(bm_rim, barrel_prof, segs_rim_use, mat_idx=1)

    # 2) Clean shallow concave hub dish + ZERO-POLE coplanar flat 12-gon center cap (100% FLAT on LOD1!)
    is_bright_hub = (style in ('split_v_10', 'twin_y_10', 'luxe_multi_15', 'hatch_twin5', 'coupe_twin5'))
    is_compact_hub = (style in ('hatch_twin5', 'cross_5', 'coupe_twin5')) or (rim_r <= 0.245)
    hub_dish_x = face_x - sx * (0.048 if is_bright_hub else 0.044)
    cap_x = hub_dish_x + sx * 0.005
    cap_r = 0.0285 if is_compact_hub else 0.032
    hub_r = 0.063 if is_compact_hub else 0.078

    if style == 'steel_van':
        # Heavy-duty 16" painted-silver deep-dish stamped commercial steel wheel matching `ref_deliveryvan_*.jpg`!
        # GENUS-0 watertight continuous revolved stamped steel dish on `Wheel_XX_Lip` -> 100% ZERO-SPIKE on LOD1!
        # All 18 crisp circular stamped cooling holes + 6 hex lugs + valve stem live cleanly on `Wheel_XX_Lugs` (LOD0)!
        r_vo = rim_r - 0.028
        r_vi = rim_r * 0.500
        r_cap = rim_r * 0.425
        x_dish_o = face_x - sx * 0.024
        x_dish_m = face_x - sx * 0.036
        x_dish_i = face_x - sx * 0.044
        x_cap_top = face_x - sx * 0.020
        cap_x = x_cap_top
        cap_r = r_cap

        # Continuous deep-dish stamped steel wheel shell (`VehicleAlloy`, 100% watertight genus-0!)
        add_lathe(bm_rim, [
            (rim_r - 0.015, face_x - sx * 0.014),
            (rim_r - 0.020, face_x - sx * 0.022),
            (r_vo,          x_dish_o),
            (0.5 * (r_vo + r_vi), x_dish_m),
            (r_vi,          x_dish_i),
            (r_cap + 0.004, x_dish_i - sx * 0.003),
        ], segs_rim, mat_idx=0)
        # Heavy-duty matte-black commercial center axle hub cap (`VehicleTrimBlack`, mat_idx=2)
        add_lathe(bm_rim, [
            (r_cap + 0.004, x_dish_i - sx * 0.003),
            (r_cap,         x_dish_i + sx * 0.012),
            (r_cap * 0.84,  x_cap_top),
            (r_cap * 0.56,  x_cap_top + sx * 0.004),
        ], 20, mat_idx=2)
        cap_ring_v = [
            bm_rim.verts.new((x_cap_top + sx * 0.004, (r_cap * 0.56 + 0.0005) * math.cos(2.0 * math.pi * k / 12.0), (r_cap * 0.56 + 0.0005) * math.sin(2.0 * math.pi * k / 12.0)))
            for k in range(12)
        ]
        try:
            f_cap = bm_rim.faces.new(cap_ring_v if sx > 0 else list(reversed(cap_ring_v)))
            f_cap.material_index = 2
            f_cap.smooth = False
        except ValueError:
            pass
    elif style == 'police_steel':
        # Heavy-duty 18" gloss-black TRUE PIERCED 6-window stamped steel pursuit wheel + smooth convex domed
        # bright-chrome center hub cap matching `ref_patrolsuv_*.jpg`!
        # Engineered lean (~290 tris total on `Wheel_XX_Lip`: 144t lip/barrel + 32t hub bowl + 36t 6 pierced bridges
        # + 78t 16-seg convex chrome dome) -> ONLY 1.11x decimation to LOD1's 260t cap (100% ZERO-SPIKE on LOD1,
        # true pierced open cooling windows & silky round 16-seg chrome dome on BOTH LOD0 and LOD1)!
        # Extra LOD0 rounded-trapezoid rolled window bezels, outer dish lip, flutes & 5 hex lug nuts live on `Wheel_XX_Lugs`!
        r_vo = rim_r - 0.020
        r_vi = rim_r * 0.445
        r_cap = rim_r * 0.362
        x_dish_o = face_x - sx * 0.020
        x_dish_m = face_x - sx * 0.036
        x_dish_i = face_x - sx * 0.048
        x_cap_base = face_x - sx * 0.024
        cap_x = x_cap_base + sx * 0.016
        cap_r = r_cap

        # Lean inner stamped steel hub bowl collar (`16` segs, 1 band = 32t)
        add_lathe(bm_rim, [
            (r_vi,          x_dish_i),
            (r_cap + 0.002, x_dish_i - sx * 0.004),
        ], 16, mat_idx=0)

        # 6 TRUE PIERCED single-span 3-face stamped-steel radial bridges (6 * 6t = 36t total, ZERO-SPIKE on LOD1!)
        # Leaves 6 huge, crisp, open pass-through cooling windows revealing the brake disc & caliper on BOTH LOD0 & LOD1!
        n_webs = 6
        for k in range(n_webs):
            a_w = 2.0 * math.pi * k / n_webs + math.pi / n_webs
            rad_dir = Vector((0.0, math.cos(a_w), math.sin(a_w)))
            tan_dir = Vector((0.0, -math.sin(a_w), math.cos(a_w)))
            rings_w = []
            for rr_s, xf_s, wf_s, wb_s, dep_s in (
                (r_vi - 0.003,  x_dish_i + sx * 0.001, 0.056, 0.064, 0.018),
                (rim_r - 0.014, x_dish_o + sx * 0.001, 0.092, 0.102, 0.020),
            ):
                cen = Vector((xf_s, 0.0, 0.0)) + rad_dir * rr_s
                sec = [
                    cen + tan_dir * (-wb_s * 0.5) - Vector((sx * dep_s, 0, 0)),
                    cen + tan_dir * (-wf_s * 0.5),
                    cen + tan_dir * ( wf_s * 0.5),
                    cen + tan_dir * ( wb_s * 0.5) - Vector((sx * dep_s, 0, 0)),
                ]
                rings_w.append([bm_rim.verts.new(pt) for pt in sec])
            ra, rb = rings_w[0], rings_w[1]
            for j in range(3):
                q = (ra[j], ra[j + 1], rb[j + 1], rb[j]) if sx > 0 else (ra[j + 1], ra[j], rb[j], rb[j + 1])
                try:
                    f = bm_rim.faces.new(q)
                    f.material_index = 0 if j == 1 else 1
                    f.smooth = (j == 1)
                except ValueError:
                    pass

        # Lean silky-round 16-seg convex domed gleaming polished chrome police center hub cap (`VehicleChrome`, 78t!)
        # Exact 78t chrome cap fits cleanly inside LOD1's 260t protected chrome budget -> 100% round on LOD0 & LOD1!
        add_lathe(bm_rim, [
            (r_cap + 0.002, x_dish_i - sx * 0.004),
            (r_cap * 0.90,  x_cap_base + sx * 0.0045),
            (r_cap * 0.42,  x_cap_base + sx * 0.0165),
        ], 16, mat_idx=2)
        cap_ring_v = [
            bm_rim.verts.new((
                x_cap_base + sx * 0.0182,
                (r_cap * 0.42 + 0.0002) * math.cos(2.0 * math.pi * k / 16.0),
                (r_cap * 0.42 + 0.0002) * math.sin(2.0 * math.pi * k / 16.0),
            ))
            for k in range(16)
        ]
        try:
            f_cap = bm_rim.faces.new(cap_ring_v if sx > 0 else list(reversed(cap_ring_v)))
            f_cap.material_index = 2
            f_cap.smooth = True
        except ValueError:
            pass
    else:
        hub_prof = [
            (cap_r, cap_x),
            (hub_r, hub_dish_x + sx * 0.012),
        ]
        add_lathe(bm_rim, hub_prof, 16, mat_idx=(0 if is_bright_hub else 1))
        # Single flat coplanar 12-gon center cap face (ZERO center pole vertex -> impossible to collapse into pyramid on LOD1!)
        cap_ring_v = [
            bm_rim.verts.new((cap_x, (cap_r + 0.0005) * math.cos(2.0 * math.pi * k / 12.0), (cap_r + 0.0005) * math.sin(2.0 * math.pi * k / 12.0)))
            for k in range(12)
        ]
        try:
            f_cap = bm_rim.faces.new(cap_ring_v if sx > 0 else list(reversed(cap_ring_v)))
            f_cap.material_index = (0 if is_bright_hub else 2)
            f_cap.smooth = False
        except ValueError:
            pass

    # 3) Sculptural OEM Forged Concave Spokes (skipped for stamped steel wheels `steel_van` & `police_steel`):
    r_start = 0.052 if is_compact_hub else 0.062
    r_end = rim_r - 0.003
    if style in ('steel_van', 'police_steel'):
        pass
    elif style == 'twin_y_10':
        n_pairs = 5
        r_fork = r_start + (r_end - r_start) * 0.34  # ~0.130 m: genuine mid-radius Y-split!
        x_hub_s = hub_dish_x + sx * 0.011
        x_fork = hub_dish_x + sx * 0.024
        x_rim = face_x - sx * 0.0015
        y_spread = 0.335  # ±19.2° dramatic open motorsport Y-fork!

        def add_solid_bar(p0_r, p0_a, p0_x, w0, d0, p1_r, p1_a, p1_x, w1, d1):
            rings_s = []
            for rr, aa, xx, wf, dp in ((p0_r, p0_a, p0_x, w0, d0), (p1_r, p1_a, p1_x, w1, d1)):
                rad_d = Vector((0.0, math.cos(aa), math.sin(aa)))
                tan_d = Vector((0.0, -math.sin(aa), math.cos(aa)))
                cen = Vector((xx, 0.0, 0.0)) + rad_d * rr
                hw = wf * 0.5
                hwb = wf * 0.62
                sec = [
                    cen + tan_d * (-hwb) - Vector((sx * dp, 0, 0)),
                    cen + tan_d * (-hw),
                    cen + tan_d * (hw),
                    cen + tan_d * (hwb) - Vector((sx * dp, 0, 0)),
                ]
                rings_s.append([bm_rim.verts.new(pt) for pt in sec])
            ra, rb = rings_s[0], rings_s[1]
            for j in range(3):
                try:
                    f = bm_rim.faces.new((ra[j], ra[j + 1], rb[j + 1], rb[j]))
                    f.material_index = 0 if j == 1 else 1
                    f.smooth = False
                except ValueError:
                    pass

        for p_idx in range(n_pairs):
            base_a = 2.0 * math.pi * p_idx / n_pairs
            # 1) Sculpted radial forged Y-stem from hub dish to fork junction
            add_solid_bar(r_start, base_a, x_hub_s, 0.031, 0.024, r_fork + 0.006, base_a, x_fork, 0.028, 0.022)
            # 2) Twin forged Y-branches splitting symmetrically outward to rim lip
            for sgn in (-1.0, 1.0):
                add_solid_bar(
                    r_fork - 0.008, base_a + sgn * 0.032, x_fork - sx * 0.001, 0.0205, 0.021,
                    r_end,          base_a + sgn * y_spread, x_rim,            0.0175, 0.017,
                )
    else:
        if style == 'split_v_10':
            n_pairs = 5
            pair_angles = (-0.115, 0.115)
            tip_angles = (-0.285, 0.285)
            root_w, tip_w = 0.030, 0.0205
        elif style == 'hatch_twin5':
            # Sturdy 17" European OEM 5-twin-spoke parallel-walled machined alloy matching `ref_compacthatch_*.jpg`!
            # Compact hub + bold parallel blades stay crisp & non-pinched on BOTH LOD0 and LOD1!
            n_pairs = 5
            pair_angles = (-0.285, 0.285)
            tip_angles = (-0.112, 0.112)
            root_w, tip_w = 0.0295, 0.0270
        elif style == 'cross_5':
            # Rugged 17" bright machined-silver 5-twin-spoke crossover alloy matching `ref_compacthatchcross_*.jpg`!
            # Distinct chunky 5-pair grouping with crisp silver chamfers stays unmistakably sharp on LOD0 & LOD1!
            n_pairs = 5
            pair_angles = (-0.170, 0.170)
            tip_angles = (-0.130, 0.130)
            root_w, tip_w = 0.0355, 0.0335
        elif style == 'coupe_twin5':
            # 19" grand-touring coupe two-tone machined-silver & dark-gunmetal 5-twin-spoke parallel-blade concave alloy
            # matching `ref_coupe_{front34,rear34,side}.jpg`! Mathematically parallel slender blades stay razor-crisp on L0/L1!
            # Each twin is two radial blades (the same angle at hub and rim): parallel blades offset
            # off the radial read as skewed spokes at street distance.
            n_pairs = 5
            pair_angles = (-0.105, 0.105)
            tip_angles = (-0.105, 0.105)
            root_w, tip_w = 0.0185, 0.0205
        elif style == 'exotic_twin5':
            # 20" staggered forged satin-black supercar sculpted 5-twin-V-spoke motorsport wheels matching
            # `ref_exoticcoupe_{front34,rear34,side}.jpg`! Muscular forged blades + crisp bevels stay sharp on L0/1/2!
            n_pairs = 5
            pair_angles = (-0.235, 0.235)
            tip_angles = (-0.165, 0.165)
            root_w, tip_w = 0.0225, 0.0185
        elif style == 'suv_twin5':
            # Two-tone machined-silver + dark-gunmetal 18" bold 5-twin-V-spoke SUV alloy matching `ref_compactsuv_*.jpg`!
            # Broad razor-straight silver outer V-faces + dark-gunmetal pockets stay ultra-crisp on LOD0 & LOD1!
            n_pairs = 5
            pair_angles = (-0.155, 0.155)
            tip_angles = (-0.235, 0.235)
            root_w, tip_w = 0.0365, 0.0335
        elif style == 'luxe_multi_15':
            # 15 slender concave executive luxury turbine/multi-spoke alloys matching `ref_sedanluxe_*.jpg`!
            # Clean single-span bars on `Wheel_XX_Lip` stay sharp on LOD1; 3D CNC facets live on `Wheel_XX_Lugs`!
            n_pairs = 15
            pair_angles = (0.0,)
            tip_angles = (0.0,)
            root_w, tip_w = 0.0175, 0.0225
        elif style == 'multi10':
            n_pairs = 10
            pair_angles = (0.0,)
            tip_angles = (0.0,)
            root_w, tip_w = 0.030, 0.022
        else:
            n_pairs = 5
            pair_angles = (0.0,)
            tip_angles = (0.0,)
            root_w, tip_w = 0.044, 0.032

        for p_idx in range(n_pairs):
            base_a = 2.0 * math.pi * p_idx / n_pairs
            for da0, da1 in zip(pair_angles, tip_angles):
                rings_spoke = []
                for s_i, t in enumerate((0.0, 1.0)):
                    r = r_start + (r_end - r_start) * t
                    ang = base_a + (da0 if s_i == 0 else da1)
                    x_front = (hub_dish_x + sx * 0.012) if s_i == 0 else (face_x - sx * 0.0015)
                    w_face = root_w if s_i == 0 else tip_w
                    w_back = w_face * (1.46 if style in ('suv_twin5', 'coupe_twin5', 'exotic_twin5') else 1.24)
                    depth = (0.030 if s_i == 0 else 0.024) if style in ('suv_twin5', 'coupe_twin5', 'exotic_twin5') else (0.024 if s_i == 0 else 0.018)

                    rad_dir = Vector((0.0, math.cos(ang), math.sin(ang)))
                    tan_dir = Vector((0.0, -math.sin(ang), math.cos(ang)))
                    cen = Vector((x_front, 0.0, 0.0)) + rad_dir * r
                    hw = w_face * 0.5
                    hwb = w_back * 0.5
                    sec = [
                        cen + tan_dir * (-hwb) - Vector((sx * depth, 0, 0)),
                        cen + tan_dir * (-hw),
                        cen + tan_dir * (hw),
                        cen + tan_dir * (hwb) - Vector((sx * depth, 0, 0)),
                    ]
                    rings_spoke.append([bm_rim.verts.new(pt) for pt in sec])

                ra, rb = rings_spoke[0], rings_spoke[1]
                for j in range(3):
                    try:
                        f = bm_rim.faces.new((ra[j], ra[j + 1], rb[j + 1], rb[j]))
                        f.material_index = 0 if j == 1 else 1
                        f.smooth = False
                    except ValueError:
                        pass

    bmesh.ops.remove_doubles(bm_rim, verts=bm_rim.verts, dist=1e-5)
    lip_slot2 = mats['chrome'] if style == 'police_steel' else (mats['trim_black'] if style == 'steel_van' else mats['trim_gloss'])
    rim_ob = create_mesh_obj(
        f'Wheel_{side_code}_Lip', bm_rim,
        [mats['alloy'], mats['alloy_dark'], lip_slot2],
        parent=spin_obj, local_space=True, smooth_angle_deg=50.0 if style == 'police_steel' else 32.0
    )

    # ---- B2. LOD0 Close-Up Wheel Hardware (`Wheel_XX_Lugs` — auto-dropped cleanly on LOD1!) ----
    # Contains: outer lip return bevel, 3D concave chamfered spoke crown facets (`split_v_10` / `twin_y_10`),
    # CNC hub bezel ring, stepped center-cap ring, countersunk lug wells, hex lug bolts, and valve stem!
    bm_lugs = bmesh.new()
    # Mats: 0=VehicleAlloy, 1=VehicleAlloyDark, 2=VehicleChrome, 3=VehicleTrimGloss (or VehicleTrimBlack for steel_van)
    if style == 'steel_van':
        # 18 crisp circular stamped cooling holes flush on the continuous stamped steel dish cone (`ref_deliveryvan_*.jpg`!)
        # Each hole has a clean deep dark `VehicleVoid` circular aperture framed by a slim rolled painted-steel lip ring!
        n_vents = 18
        r_vo = rim_r - 0.028
        r_vi = rim_r * 0.500
        r_vc = 0.5 * (r_vo + r_vi)
        r_hole = min(0.0135, 0.34 * (r_vo - r_vi))

        def _dish_x(r_val):
            t = max(0.0, min(1.0, (r_val - r_vi) / max(1e-5, r_vo - r_vi)))
            if t < 0.5:
                u = t * 2.0
                return x_dish_i + (x_dish_m - x_dish_i) * u
            u = (t - 0.5) * 2.0
            return x_dish_m + (x_dish_o - x_dish_m) * u

        for k in range(n_vents):
            a_v = 2.0 * math.pi * k / n_vents
            cy_v, cz_v = r_vc * math.cos(a_v), r_vc * math.sin(a_v)
            n_c = 12
            r_in_v, r_out_v, r_dk_v = [], [], []
            for m in range(n_c):
                ma = 2.0 * math.pi * m / n_c
                cm, sm = math.cos(ma), math.sin(ma)
                y_in, z_in = cy_v + r_hole * cm, cz_v + r_hole * sm
                y_ou, z_ou = cy_v + (r_hole + 0.0042) * cm, cz_v + (r_hole + 0.0042) * sm
                y_dk, z_dk = cy_v + (r_hole - 0.0004) * cm, cz_v + (r_hole - 0.0004) * sm
                x_in = _dish_x(math.hypot(y_in, z_in)) + sx * 0.0020
                x_ou = _dish_x(math.hypot(y_ou, z_ou)) + sx * 0.0004
                x_dk = _dish_x(math.hypot(y_dk, z_dk)) + sx * 0.0010
                r_in_v.append(bm_lugs.verts.new((x_in, y_in, z_in)))
                r_out_v.append(bm_lugs.verts.new((x_ou, y_ou, z_ou)))
                r_dk_v.append(bm_lugs.verts.new((x_dk, y_dk, z_dk)))
            for m in range(n_c):
                m2 = (m + 1) % n_c
                q1 = (r_in_v[m], r_out_v[m], r_out_v[m2], r_in_v[m2])
                q2 = (r_dk_v[m], r_in_v[m], r_in_v[m2], r_dk_v[m2])
                if sx < 0:
                    q1 = tuple(reversed(q1))
                    q2 = tuple(reversed(q2))
                f1 = bm_lugs.faces.new(q1); f1.material_index = 0; f1.smooth = True
                f2 = bm_lugs.faces.new(q2); f2.material_index = 1; f2.smooth = True
            try:
                f_hole = bm_lugs.faces.new(r_dk_v if sx > 0 else list(reversed(r_dk_v)))
                f_hole.material_index = 4
                f_hole.smooth = False
            except ValueError:
                pass
        # 6 sculpted recessed commercial lug wells + dark steel lug hex nuts on the matte-black center hub cap!
        lug_r_van = rim_r * 0.305
        x_lug_van = face_x - sx * 0.024
        for i in range(6):
            a = 2.0 * math.pi * i / 6.0
            ly, lz = lug_r_van * math.cos(a), lug_r_van * math.sin(a)
            add_cylinder(bm_lugs, 0.0125, 0.0115, 0.008, (x_lug_van, ly, lz), axis='X', segs=10, mat_idx=3)
            add_cylinder(bm_lugs, 0.0086, 0.0076, 0.013, (x_lug_van + sx * 0.0025, ly, lz), axis='X', segs=6, mat_idx=1, smooth=False)
        # Subtle recessed circular center emblem ring on matte-black hub cap (unbranded commercial OEM!)
        add_lathe(bm_lugs, [
            (rim_r * 0.16, face_x - sx * 0.015),
            (rim_r * 0.19, face_x - sx * 0.012),
            (rim_r * 0.21, face_x - sx * 0.015),
        ], 20, mat_idx=3)
        # Commercial rubber valve stem
        v_ang = math.pi * 0.5
        v_r = rim_r - 0.018
        v_pos = Vector((face_x - sx * 0.022, v_r * math.cos(v_ang), v_r * math.sin(v_ang)))
        add_cylinder(bm_lugs, 0.0045, 0.0035, 0.022, v_pos, axis='X', segs=8, mat_idx=3)
        bmesh.ops.remove_doubles(bm_lugs, verts=bm_lugs.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_lugs, faces=bm_lugs.faces)
        create_mesh_obj(
            f'Wheel_{side_code}_Lugs', bm_lugs,
            [mats['alloy'], mats['alloy_dark'], mats['steel'], mats['trim_black'], mats.get('void', mats['trim_black'])],
            parent=spin_obj, local_space=True, smooth_angle_deg=36.0
        )
    elif style == 'police_steel':
        # LOD0 close-up pursuit wheel detail (`Wheel_XX_Lugs`, auto-dropped cleanly on LOD1!):
        # Smooth 36-seg outer stepped steel rim shoulder + 6 sculpted OPEN rounded-trapezoid rolled stamped-steel
        # window frames (100% OPEN PASS-THROUGH -> brake rotor & caliper visible cleanly through every window!) +
        # radial bridge flutes + smooth 24-seg liquid-mirror chrome dome skin + 5 gleaming chrome hex lug nuts!
        r_vo = rim_r - 0.020
        r_vi = rim_r * 0.445
        r_cap = rim_r * 0.362

        # Smooth 36-seg outer rolled gloss-black rim shoulder collar framing the 6 open stamped windows on LOD0
        add_lathe(bm_lugs, [
            (rim_r - 0.014, face_x - sx * 0.014),
            (rim_r - 0.017, face_x - sx * 0.019),
            (r_vo,          x_dish_o + sx * 0.0005),
        ], 36, mat_idx=0)
        # Ultra-smooth 24-seg liquid-mirror convex chrome outer hubcap skin (strictly +0.8 mm proud of LOD1's 16-seg cap!)
        add_lathe(bm_lugs, [
            (r_cap * 0.97, x_cap_base + sx * 0.0005),
            (r_cap * 0.80, x_cap_base + sx * 0.0098),
            (r_cap * 0.52, x_cap_base + sx * 0.0165),
            (r_cap * 0.22, x_cap_base + sx * 0.0194),
        ], 24, mat_idx=2)
        cap_hi_v = [
            bm_lugs.verts.new((
                x_cap_base + sx * 0.0198,
                (r_cap * 0.22 + 0.0002) * math.cos(2.0 * math.pi * k / 24.0),
                (r_cap * 0.22 + 0.0002) * math.sin(2.0 * math.pi * k / 24.0),
            ))
            for k in range(24)
        ]
        try:
            f_ch = bm_lugs.faces.new(cap_hi_v if sx > 0 else list(reversed(cap_hi_v)))
            f_ch.material_index = 2
            f_ch.smooth = True
        except ValueError:
            pass

        def _pdish_x(r_val):
            t = max(0.0, min(1.0, (r_val - r_vi) / max(1e-5, r_vo - r_vi)))
            return x_dish_i + (x_dish_o - x_dish_i) * t + sx * (0.003 * math.sin(math.pi * t))

        n_slots = 6
        r_s_in = r_vi + 0.006
        r_s_ou = r_vo - 0.006
        r_s_mid = 0.5 * (r_s_in + r_s_ou)
        for k in range(n_slots):
            a_c = 2.0 * math.pi * k / n_slots
            # Open 16-point rounded-trapezoid rolled steel aperture collar (NO solid center cap — true pass-through hole!)
            n_pts = 16
            half_da_in = math.radians(13.8)
            half_da_ou = math.radians(17.6)
            r_in_v, r_out_v, r_fl_v = [], [], []
            for m in range(n_pts):
                th = 2.0 * math.pi * m / n_pts
                ct, st = math.cos(th), math.sin(th)
                su = math.copysign(abs(ct) ** 0.56, ct)
                sv = math.copysign(abs(st) ** 0.56, st)
                rr = r_s_mid + sv * (0.5 * (r_s_ou - r_s_in))
                h_da = half_da_in + (half_da_ou - half_da_in) * (0.5 * (sv + 1.0))
                ang = a_c + su * h_da
                # Outer rolled stamped rim blending smoothly onto the steel bridges & rings
                rr_o = r_s_mid + sv * (0.5 * (r_s_ou - r_s_in) + 0.0085)
                ang_o = a_c + su * (h_da + math.radians(3.4))
                # Inner turned steel flange turning 12 mm deep into the open cutout!
                rr_f = r_s_mid + sv * (0.5 * (r_s_ou - r_s_in) - 0.0014)
                ang_f = a_c + su * (h_da - math.radians(0.6))

                y_in, z_in = rr * math.cos(ang), rr * math.sin(ang)
                y_ou, z_ou = rr_o * math.cos(ang_o), rr_o * math.sin(ang_o)
                y_fl, z_fl = rr_f * math.cos(ang_f), rr_f * math.sin(ang_f)

                x_in = _pdish_x(rr) + sx * 0.0022
                x_ou = _pdish_x(rr_o) + sx * 0.0002
                x_fl = _pdish_x(rr_f) - sx * 0.0115
                r_in_v.append(bm_lugs.verts.new((x_in, y_in, z_in)))
                r_out_v.append(bm_lugs.verts.new((x_ou, y_ou, z_ou)))
                r_fl_v.append(bm_lugs.verts.new((x_fl, y_fl, z_fl)))
            for m in range(n_pts):
                m2 = (m + 1) % n_pts
                q1 = (r_in_v[m], r_out_v[m], r_out_v[m2], r_in_v[m2])
                q2 = (r_fl_v[m], r_in_v[m], r_in_v[m2], r_fl_v[m2])
                if sx < 0:
                    q1 = tuple(reversed(q1))
                    q2 = tuple(reversed(q2))
                f1 = bm_lugs.faces.new(q1); f1.material_index = 0; f1.smooth = True
                f2 = bm_lugs.faces.new(q2); f2.material_index = 1; f2.smooth = True

            # Subtle stamped radial strengthening flute rib along each steel bridge centerline
            a_rib = a_c + math.pi / n_slots
            rd_r = Vector((0.0, math.cos(a_rib), math.sin(a_rib)))
            td_r = Vector((0.0, -math.sin(a_rib), math.cos(a_rib)))
            rib_rings = []
            for rr_k, hw_k, lift_k in (
                (r_vi + 0.008, 0.010, 0.0038),
                (r_s_mid,      0.012, 0.0054),
                (r_vo - 0.008, 0.010, 0.0032),
            ):
                xb = _pdish_x(rr_k)
                c_r = Vector((xb, 0.0, 0.0)) + rd_r * rr_k
                sec = [
                    c_r - td_r * hw_k + Vector((sx * 0.0012, 0, 0)),
                    c_r - td_r * (hw_k * 0.42) + Vector((sx * lift_k, 0, 0)),
                    c_r + td_r * (hw_k * 0.42) + Vector((sx * lift_k, 0, 0)),
                    c_r + td_r * hw_k + Vector((sx * 0.0012, 0, 0)),
                ]
                if sx < 0:
                    sec = list(reversed(sec))
                rib_rings.append(sec)
            add_loft(bm_lugs, rib_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)

        # Crisp concentric stepped chrome retention bead around domed center hub cap (`VehicleChrome`)
        add_lathe(bm_lugs, [
            (r_cap * 0.90, x_cap_base + sx * 0.0025),
            (r_cap * 0.95, x_cap_base + sx * 0.0020),
            (r_cap * 0.99, x_cap_base - sx * 0.0035),
        ], 24, mat_idx=2)
        # 5 gleaming exposed polished chrome hexagonal lug nuts seated flush on the convex 24-seg chrome dome!
        lug_r_pol = r_cap * 0.68
        x_lug_dome = x_cap_base + sx * 0.0127
        for i in range(5):
            a = 2.0 * math.pi * i / 5.0 + math.pi / 10.0
            ly, lz = lug_r_pol * math.cos(a), lug_r_pol * math.sin(a)
            add_cylinder(bm_lugs, 0.0122, 0.0112, 0.005, (x_lug_dome - sx * 0.0012, ly, lz), axis='X', segs=12, mat_idx=1)
            add_cylinder(bm_lugs, 0.0090, 0.0078, 0.013, (x_lug_dome + sx * 0.0032, ly, lz), axis='X', segs=6, mat_idx=2, smooth=False)
            add_cylinder(bm_lugs, 0.0068, 0.0044, 0.004, (x_lug_dome + sx * 0.0102, ly, lz), axis='X', segs=6, mat_idx=2, smooth=True)
        # Black rubber pursuit tire valve stem
        v_ang = math.pi * 0.5
        v_r = rim_r - 0.016
        v_pos = Vector((face_x - sx * 0.020, v_r * math.cos(v_ang), v_r * math.sin(v_ang)))
        add_cylinder(bm_lugs, 0.0044, 0.0035, 0.022, v_pos, axis='X', segs=8, mat_idx=3)
        bmesh.ops.remove_doubles(bm_lugs, verts=bm_lugs.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_lugs, faces=bm_lugs.faces)
        create_mesh_obj(
            f'Wheel_{side_code}_Lugs', bm_lugs,
            [mats['alloy'], mats['alloy_dark'], mats['chrome'], mats['trim_black']],
            parent=spin_obj, local_space=True, smooth_angle_deg=50.0
        )
    elif style == 'twin_y_10':
        # 3D concave CNC chamfered crown facets tracing the true 5-stem splitting Y-spoke geometry strictly on LOD0!
        def add_chamfer_rib(stations_raxw):
            ch_rings = []
            for rr, ang, xf, wc, wch in stations_raxw:
                rad_dir = Vector((0.0, math.cos(ang), math.sin(ang)))
                tan_dir = Vector((0.0, -math.sin(ang), math.cos(ang)))
                cen = Vector((xf, 0.0, 0.0)) + rad_dir * rr
                drop = 0.0038
                sec = [
                    cen + tan_dir * (-wch * 0.5) - Vector((sx * drop, 0, 0)),
                    cen + tan_dir * (-wc * 0.5),
                    cen + tan_dir * (wc * 0.5),
                    cen + tan_dir * (wch * 0.5) - Vector((sx * drop, 0, 0)),
                ]
                ch_rings.append([bm_lugs.verts.new(pt) for pt in sec])
            for s_i in range(len(ch_rings) - 1):
                ra, rb = ch_rings[s_i], ch_rings[s_i + 1]
                for j in range(3):
                    try:
                        f = bm_lugs.faces.new((ra[j], ra[j + 1], rb[j + 1], rb[j]))
                        f.material_index = 0
                        f.smooth = (j == 1)
                    except ValueError:
                        pass

        for p_idx in range(n_pairs):
            base_a = 2.0 * math.pi * p_idx / n_pairs
            # Concave forged stem crown facet (hub -> fork)
            add_chamfer_rib([
                (r_start,        base_a, x_hub_s + sx * 0.0030, 0.0155, 0.0295),
                (r_fork * 0.72 + r_start * 0.28, base_a, x_hub_s * 0.45 + x_fork * 0.55 + sx * 0.0032, 0.0140, 0.0275),
                (r_fork + 0.006, base_a, x_fork + sx * 0.0032,  0.0130, 0.0260),
            ])
            # Twin concave sculpted Y-branch crown facets curving gracefully outward to outer rim lip!
            for sgn in (-1.0, 1.0):
                add_chamfer_rib([
                    (r_fork - 0.006, base_a + sgn * 0.026, x_fork + sx * 0.0024,                     0.0105, 0.0195),
                    (r_fork + (r_end - r_fork) * 0.48, base_a + sgn * (y_spread * 0.58), x_fork * 0.45 + x_rim * 0.55 + sx * 0.0022, 0.0092, 0.0178),
                    (r_end,          base_a + sgn * y_spread, face_x + sx * 0.0008,                  0.0085, 0.0168),
                ])
    elif style == 'luxe_multi_15':
        # 15 slender 3D dual-beveled CNC machined luxury spoke crown facets strictly on LOD0 (`Wheel_XX_Lugs`)!
        ch_stations_15 = [
            (0.00, hub_dish_x + sx * 0.0155, 0.0085, 0.0168),
            (0.52, hub_dish_x + sx * 0.0345, 0.0098, 0.0195),
            (1.00, face_x + sx * 0.0010,     0.0112, 0.0218),
        ]
        for p_idx in range(15):
            ang = 2.0 * math.pi * p_idx / 15.0
            rad_dir = Vector((0.0, math.cos(ang), math.sin(ang)))
            tan_dir = Vector((0.0, -math.sin(ang), math.cos(ang)))
            ch_rings = []
            for tr, xf, wc, wch in ch_stations_15:
                r = r_start + (r_end - r_start) * tr
                cen = Vector((xf, 0.0, 0.0)) + rad_dir * r
                drop = 0.0034
                sec = [
                    cen + tan_dir * (-wch * 0.5) - Vector((sx * drop, 0, 0)),
                    cen + tan_dir * (-wc * 0.5),
                    cen + tan_dir * (wc * 0.5),
                    cen + tan_dir * (wch * 0.5) - Vector((sx * drop, 0, 0)),
                ]
                ch_rings.append([bm_lugs.verts.new(pt) for pt in sec])
            for s_i in range(len(ch_rings) - 1):
                ra, rb = ch_rings[s_i], ch_rings[s_i + 1]
                for j in range(3):
                    try:
                        f = bm_lugs.faces.new((ra[j], ra[j + 1], rb[j + 1], rb[j]))
                        f.material_index = 0
                        f.smooth = (j == 1)
                    except ValueError:
                        pass
    elif style in ('split_v_10', 'hatch_twin5', 'cross_5', 'suv_twin5', 'coupe_twin5', 'exotic_twin5'):
        # Add 3D sculpted chamfered spoke crown facets strictly on LOD0 (`Wheel_XX_Lugs`) so LOD0 gets
        # museum-grade dual-bevel reflections while LOD1 stays 100% spike-free!
        if style == 'cross_5':
            ch_stations = [
                (0.00, 0.00, hub_dish_x + sx * 0.0155, 0.0175, 0.0308),
                (0.54, 0.54, hub_dish_x + sx * 0.0360, 0.0170, 0.0300),
                (1.00, 1.00, face_x + sx * 0.0010,     0.0165, 0.0292),
            ]
        elif style == 'exotic_twin5':
            # Sculpted forged satin-black motorsport spoke crowns with dual bevel walls matching `ref_exoticcoupe_*.jpg`!
            ch_stations = [
                (0.00, 0.00, hub_dish_x + sx * 0.0155, 0.0125, 0.0218),
                (1.00, 1.00, face_x + sx * 0.0012,     0.0105, 0.0182),
            ]
        elif style == 'coupe_twin5':
            # Pure 2-endpoint collinear razor-straight parallel machined twin blades matching `ref_coupe_*.jpg`!
            ch_stations = [
                (0.00, 0.00, hub_dish_x + sx * 0.0155, 0.0125, 0.0210),
                (1.00, 1.00, face_x + sx * 0.0012,     0.0118, 0.0200),
            ]
        elif style == 'suv_twin5':
            # Pure 2-endpoint collinear straight machined V-spoke crowns -> ZERO mid-spoke dogleg bend!
            ch_stations = [
                (0.00, 0.00, hub_dish_x + sx * 0.0155, 0.0215, 0.0355),
                (1.00, 1.00, face_x + sx * 0.0012,     0.0195, 0.0325),
            ]
        elif style == 'hatch_twin5':
            ch_stations = [
                (0.00, 0.00, hub_dish_x + sx * 0.0150, 0.0158, 0.0285),
                (0.54, 0.54, hub_dish_x + sx * 0.0355, 0.0148, 0.0272),
                (1.00, 1.00, face_x + sx * 0.0008,     0.0138, 0.0258),
            ]
        else:
            ch_stations = [
                (0.00, 0.00, hub_dish_x + sx * 0.0155, 0.0145, 0.0285),
                (0.54, 0.58, hub_dish_x + sx * 0.0365, 0.0120, 0.0235),
                (1.00, 1.00, face_x + sx * 0.0008,     0.0100, 0.0195),
            ]
        for p_idx in range(n_pairs):
            base_a = 2.0 * math.pi * p_idx / n_pairs
            for da0, da1 in zip(pair_angles, tip_angles):
                ch_rings = []
                for tr, ta, xf, wc, wch in ch_stations:
                    r = r_start + (r_end - r_start) * tr
                    ang = base_a + da0 + (da1 - da0) * ta
                    rad_dir = Vector((0.0, math.cos(ang), math.sin(ang)))
                    tan_dir = Vector((0.0, -math.sin(ang), math.cos(ang)))
                    cen = Vector((xf, 0.0, 0.0)) + rad_dir * r
                    drop = 0.0036
                    sec = [
                        cen + tan_dir * (-wch * 0.5) - Vector((sx * drop, 0, 0)),
                        cen + tan_dir * (-wc * 0.5),
                        cen + tan_dir * (wc * 0.5),
                        cen + tan_dir * (wch * 0.5)  - Vector((sx * drop, 0, 0)),
                    ]
                    ch_rings.append([bm_lugs.verts.new(pt) for pt in sec])
                for s_i in range(len(ch_rings) - 1):
                    ra, rb = ch_rings[s_i], ch_rings[s_i + 1]
                    for j in range(3):
                        try:
                            f = bm_lugs.faces.new((ra[j], ra[j + 1], rb[j + 1], rb[j]))
                            f.material_index = 0
                            f.smooth = (j == 1)
                        except ValueError:
                            pass
    if style not in ('steel_van', 'police_steel'):
        lip_extra_prof = [
            (rim_r + 0.006, face_x - sx * 0.010),
            (rim_r + 0.005, face_x + sx * 0.002),
        ]
        add_lathe(bm_lugs, lip_extra_prof, segs_rim, mat_idx=0)
        hub_ring_prof = [
            (0.064, hub_dish_x + sx * 0.0055),
            (0.072, hub_dish_x + sx * 0.0128),
            (0.075, hub_dish_x + sx * 0.0108),
            (0.067, hub_dish_x + sx * 0.0040),
        ]
        add_lathe(bm_lugs, hub_ring_prof, 24, mat_idx=0)
        hw_mat = 0 if style in ('twin_y_10', 'exotic_twin5') else 2
        cap_ring_prof = [
            (0.027, cap_x + sx * 0.0042),
            (0.029, cap_x + sx * 0.0062),
            (0.033, cap_x + sx * 0.0052),
            (0.034, cap_x + sx * 0.0010),
        ]
        add_lathe(bm_lugs, cap_ring_prof, 20, mat_idx=hw_mat)

        lug_r = 0.052
        for i in range(5):
            a = 2.0 * math.pi * i / 5.0 + math.pi / 5.0
            ly, lz = lug_r * math.cos(a), lug_r * math.sin(a)
            add_cylinder(bm_lugs, 0.0115, 0.0115, 0.010, (hub_dish_x + sx * 0.002, ly, lz), axis='X', segs=8, mat_idx=1)
            add_cylinder(bm_lugs, 0.0085, 0.0075, 0.016, (hub_dish_x + sx * 0.006, ly, lz), axis='X', segs=6, mat_idx=hw_mat, smooth=False)
            add_cylinder(bm_lugs, 0.0065, 0.0045, 0.004, (hub_dish_x + sx * 0.014, ly, lz), axis='X', segs=6, mat_idx=hw_mat, smooth=True)

        v_ang = math.pi * 0.5
        v_r = rim_r - 0.015
        v_pos = Vector((face_x - sx * 0.022, v_r * math.cos(v_ang), v_r * math.sin(v_ang)))
        add_cylinder(bm_lugs, 0.0045, 0.0035, 0.022, v_pos, axis='X', segs=8, mat_idx=3)
        add_cylinder(bm_lugs, 0.0042, 0.0042, 0.007, v_pos + Vector((sx * 0.013, 0, 0)), axis='X', segs=8, mat_idx=hw_mat)

        bmesh.ops.remove_doubles(bm_lugs, verts=bm_lugs.verts, dist=1e-5)
        # Satin alloy nuts and valve cap on every style: polished chrome ones caught the sun as a
        # one-pixel white speck on the hub at street distance.
        lugs_mats = [mats['alloy'], mats['alloy_dark'], mats['alloy'], mats['trim_gloss']]
        create_mesh_obj(
            f'Wheel_{side_code}_Lugs', bm_lugs,
            lugs_mats,
            parent=spin_obj, local_space=True, smooth_angle_deg=32.0
        )

    # ---- C. Clean Solid Lathe Brake Rotor (`Wheel_XX_Disc`) + LOD0 Drillings/Slots/Vanes (`Wheel_XX_VentBolts`) ----
    # Separating drillings/slots/cooling vanes into `Wheel_XX_VentBolts` keeps LOD0 100% cross-drilled & slotted
    # while allowing LOD1 `Wheel_XX_Disc` (36 tris) to stay a clean, smooth circular disc with ZERO jagged shards!
    bm_disc = bmesh.new()
    # Position heavy-duty pursuit brake rotor slightly closer behind the pierced 6-window steel dish
    # so ventilated machined steel disc & caliper show authentically through the open cutouts!
    disc_x = (sx * 0.002 if style == 'police_steel' else -sx * 0.030) + x_center_offset
    if style == 'police_steel':
        rotor_r = max(rotor_r, rim_r * 0.81)
    disc_thick = 0.026
    vent_gap = 0.008
    r_hat = rotor_r * 0.52
    r_inner = rotor_r * 0.55

    hat_prof = [
        (0.032, disc_x + sx * 0.032),
        (r_hat - 0.006, disc_x + sx * 0.032),
        (r_hat + 0.006, disc_x + sx * (disc_thick * 0.5 + 0.002)),
        (r_hat + 0.006, disc_x - sx * (disc_thick * 0.5)),
    ]
    add_lathe(bm_disc, hat_prof, 24, mat_idx=1)

    # Clean unified 44-seg machined brake friction ring (outer face + perimeter + inner face)
    p_disc = [
        (r_inner, disc_x - sx * (disc_thick * 0.5)),
        (rotor_r, disc_x - sx * (disc_thick * 0.5)),
        (rotor_r, disc_x + sx * (disc_thick * 0.5)),
        (r_inner, disc_x + sx * (disc_thick * 0.5)),
    ]
    add_lathe(bm_disc, p_disc, 44, mat_idx=0)
    bmesh.ops.remove_doubles(bm_disc, verts=bm_disc.verts, dist=1e-5)
    disc_ob = create_mesh_obj(
        f'Wheel_{side_code}_Disc', bm_disc,
        [mats['brake_disc'], mats['alloy_dark']],
        parent=spin_obj, local_space=True, smooth_angle_deg=35.0
    )

    # LOD0 cross-drilled holes (30), curved ventilation slots (5), and peripheral cooling vanes (12)
    bm_vent = bmesh.new()
    for k in range(12):
        a = 2.0 * math.pi * k / 12.0
        rm = rotor_r - 0.008
        rot_v = Matrix.Rotation(a, 3, 'X')
        add_beveled_box(
            bm_vent,
            (vent_gap + 0.002, 0.018, 0.0052),
            (disc_x, rm * math.cos(a), rm * math.sin(a)),
            rot_mat=rot_v, bevel=0.0, mat_idx=0, smooth=False
        )

    x_face_out = disc_x + sx * (disc_thick * 0.5 + 0.0007)
    for k in range(10):
        base_a = 2.0 * math.pi * k / 10.0
        for j in range(3):
            rr = r_inner + (rotor_r - r_inner) * (0.20 + 0.30 * j)
            aa = base_a + 0.09 * j
            ring_h = [
                bm_vent.verts.new((
                    x_face_out,
                    rr * math.cos(aa) + 0.0030 * math.cos(2.0 * math.pi * m_i / 5.0),
                    rr * math.sin(aa) + 0.0030 * math.sin(2.0 * math.pi * m_i / 5.0),
                ))
                for m_i in range(5)
            ]
            f_h = bm_vent.faces.new(ring_h if sx > 0 else list(reversed(ring_h)))
            f_h.material_index = 1
            f_h.smooth = False
        if k % 2 == 0:
            sa0 = base_a + math.pi / 10.0 - 0.035
            sa1 = sa0 + 0.14
            r0s = r_inner + (rotor_r - r_inner) * 0.16
            r1s = r_inner + (rotor_r - r_inner) * 0.88
            sw_a = 0.011
            q_slot = [
                bm_vent.verts.new((x_face_out, r0s * math.cos(sa0 - sw_a), r0s * math.sin(sa0 - sw_a))),
                bm_vent.verts.new((x_face_out, r0s * math.cos(sa0 + sw_a), r0s * math.sin(sa0 + sw_a))),
                bm_vent.verts.new((x_face_out, r1s * math.cos(sa1 + sw_a * 0.7), r1s * math.sin(sa1 + sw_a * 0.7))),
                bm_vent.verts.new((x_face_out, r1s * math.cos(sa1 - sw_a * 0.7), r1s * math.sin(sa1 - sw_a * 0.7))),
            ]
            fs = bm_vent.faces.new(q_slot if sx > 0 else list(reversed(q_slot)))
            fs.material_index = 1
            fs.smooth = False

    bmesh.ops.remove_doubles(bm_vent, verts=bm_vent.verts, dist=1e-5)
    create_mesh_obj(
        f'Wheel_{side_code}_VentBolts', bm_vent,
        [mats['alloy_dark'], mats['void']],
        parent=spin_obj, local_space=True, smooth_angle_deg=35.0
    )

    # ---- D. Sculpted 4-Piston Monobloc Caliper with Chamfered Bridge Ribs, Pad Window & Bolts! ----
    bm_cal = bmesh.new()
    arc_center = math.radians(24.0) if caliper_side_y > 0 else math.radians(156.0)
    arc_half = math.radians(27.0)
    r_cal_in = rotor_r * 0.63
    r_cal_out = rotor_r + 0.016
    cal_w_out = 0.030
    cal_w_in = 0.024
    x_rot_out = disc_x + sx * (disc_thick * 0.5)
    x_rot_in = disc_x - sx * (disc_thick * 0.5)

    n_arc = 8
    cal_rings = []
    for i in range(n_arc + 1):
        u = i / n_arc
        a = arc_center - arc_half + (2.0 * arc_half) * u
        taper = 1.0 - 0.20 * ((2.0 * u - 1.0) ** 2)
        ri = r_cal_in + 0.009 * ((2.0 * u - 1.0) ** 2)
        ro = r_cal_out - 0.007 * ((2.0 * u - 1.0) ** 2)
        wo = cal_w_out * taper
        wi = cal_w_in * taper
        rad = Vector((0.0, math.cos(a), math.sin(a)))
        pts_xr = [
            (x_rot_out + sx * 0.002, ri),
            (x_rot_out + sx * (wo * 0.72), ri + 0.005),
            (x_rot_out + sx * wo, ri + 0.016),
            (x_rot_out + sx * wo, ro - 0.014),
            (x_rot_out + sx * (wo * 0.72), ro - 0.004),
            (disc_x + sx * 0.004, ro),
            (x_rot_in - sx * (wi * 0.75), ro - 0.005),
            (x_rot_in - sx * wi, (ri + ro) * 0.5),
            (x_rot_in - sx * (wi * 0.75), ri + 0.006),
            (x_rot_in - sx * 0.002, ri),
            (x_rot_in - sx * 0.002, rotor_r + 0.003),
            (x_rot_out + sx * 0.002, rotor_r + 0.003),
        ]
        ring = [Vector((px, 0.0, 0.0)) + rad * pr for px, pr in pts_xr]
        cal_rings.append(ring)
    add_loft(bm_cal, cal_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=False)

    # Raised chamfered stiffening ribs framing a recessed dark center pad-inspection pocket!
    a_mid = arc_center
    rot_m = Matrix.Rotation(a_mid, 3, 'X')
    r_mid = (r_cal_in + r_cal_out) * 0.50
    # Dark recessed inspection pocket on outer caliper bridge face
    add_beveled_box(
        bm_cal, (0.006, 0.022, 0.056),
        (x_rot_out + sx * (cal_w_out * 0.96), r_mid * math.cos(a_mid), r_mid * math.sin(a_mid)),
        rot_mat=rot_m, bevel=0.002, segs=1, mat_idx=1, smooth=False
    )
    # 3 Chamfered monobloc cross-bridge ribs (top, center, bottom) + 2 chrome hex assembly bolts!
    for off_deg in (-16.0, 0.0, 16.0):
        a = arc_center + math.radians(off_deg)
        rot_r = Matrix.Rotation(a, 3, 'X')
        add_beveled_box(
            bm_cal, (0.011, 0.044, 0.011),
            (x_rot_out + sx * (cal_w_out * 0.94), r_mid * math.cos(a), r_mid * math.sin(a)),
            rot_mat=rot_r, bevel=0.0025, segs=1, mat_idx=0, smooth=False
        )
    for off_deg in (-10.0, 10.0):
        a = arc_center + math.radians(off_deg)
        p_bolt = Vector((x_rot_out + sx * (cal_w_out * 1.03), (r_cal_in + 0.014) * math.cos(a), (r_cal_in + 0.014) * math.sin(a)))
        add_cylinder(bm_cal, 0.0046, 0.0046, 0.005, p_bolt, axis='X', segs=6, mat_idx=2, smooth=False)
        rp = rotor_r + 0.008
        p_pin = Vector((disc_x, rp * math.cos(a), rp * math.sin(a)))
        add_cylinder(bm_cal, 0.0034, 0.0034, disc_thick + cal_w_out * 0.95, p_pin, axis='X', segs=6, mat_idx=2)
    # Dark brake pad backing visible inside caliper throat
    add_beveled_box(
        bm_cal,
        (disc_thick + 0.012, 0.032, 0.062),
        (disc_x, (rotor_r - 0.016) * math.cos(a_mid), (rotor_r - 0.016) * math.sin(a_mid)),
        rot_mat=rot_m, bevel=0.002, segs=1, mat_idx=1, smooth=False
    )

    bmesh.ops.remove_doubles(bm_cal, verts=bm_cal.verts, dist=1e-5)
    cal_ob = create_mesh_obj(
        f'Wheel_{side_code}_Caliper', bm_cal,
        [mats['caliper'], mats['trim_black'], mats['chrome']],
        parent=pivot_obj, local_space=True, smooth_angle_deg=32.0
    )
    return tyre_ob, rim_ob, disc_ob, cal_ob


# ---------------------------------------------------------------------------
# 4. Photoreal Aerodynamic Side Mirrors
# ---------------------------------------------------------------------------

def build_photoreal_mirror(side, sx, door_pivot, anchor_pos, mats, cap_mat=None):
    """Build a closed, manifold, wind-tunnel sculpted dual-tone executive aero clamshell mirror
    parented to Door_FL/FR — smooth 360° rounded dark bezel (ZERO cat-ears, ZERO side notches,
    ZERO open holes!), recessed VehicleMirror glass, flush nose LED slit!
    cap_mat: optional upper cap material override (e.g. mats['trim_gloss'] for Sport blackout trim).
    """
    ax, ay, az = anchor_pos.x, anchor_pos.y, anchor_pos.z
    mx = ax + sx * 0.132
    my = ay + 0.056   # rear bezel plane center Y
    mz = az + 0.072

    # 1) Smooth wind-tunnel tapered teardrop door-mounted pedestal (4-ring rounded dome, ZERO blocky step!)
    bm_base = bmesh.new()
    n_f = 24
    foot_rings = []
    for dx_f, sy_f, sz_f, dz_f in (
        (-0.018, 1.00, 1.00, 0.000),
        ( 0.004, 0.90, 0.92, 0.002),
        ( 0.013, 0.72, 0.76, 0.004),
        ( 0.017, 0.44, 0.48, 0.005),
    ):
        ring_f = []
        for k in range(n_f):
            th = 2.0 * math.pi * k / n_f
            ct, st = math.cos(th), math.sin(th)
            ry = 0.044 if ct < 0 else 0.056
            rz = 0.022 * (1.0 - 0.30 * max(0.0, ct))
            ring_f.append(Vector((ax + sx * dx_f, ay + ry * sy_f * ct, az + rz * sz_f * st + dz_f)))
        foot_rings.append(ring_f)
    add_loft(bm_base, foot_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)
    stalk_pts = [
        (ax + sx * 0.004, ay + 0.000, az + 0.002),
        (ax + sx * 0.044, ay + 0.008, az + 0.018),
        (ax + sx * 0.084, ay + 0.014, az + 0.038),
        (mx - sx * 0.024, my - 0.030, mz - 0.034),
    ]
    add_tube_along_curve(bm_base, stalk_pts, [0.022, 0.0195, 0.0175, 0.0175], segs=18, mat_idx=0, aspect=(1.45, 0.85))
    bmesh.ops.recalc_face_normals(bm_base, faces=bm_base.faces)
    base_mat = mats['trim_gloss'] if (cap_mat is not None and cap_mat == mats['trim_gloss']) else mats['trim_black']
    base_ob = create_mesh_obj(
        f'Mirror_{side}_Base', bm_base, [base_mat],
        parent=door_pivot, local_space=False, smooth_angle_deg=64.0
    )

    # 2) Closed Waterproof Rounded Superellipse Clamshell Housing!
    # High-segment (44-pt) silky rounded stadium loop + smooth multi-step bezel lip (ZERO faceted edges!)
    n_p = 44
    hx = 0.092   # 184 mm realistic executive mirror width
    hz = 0.056   # 112 mm realistic executive mirror height
    p_exp = 3.2  # crisp smooth rounded executive corners

    def super_uv(k):
        th = 2.0 * math.pi * k / n_p
        c, s = math.cos(th), math.sin(th)
        su = math.copysign(abs(c) ** (2.0 / p_exp), c)
        sv = math.copysign(abs(s) ** (2.0 / p_exp), s)
        return su, sv

    def clamshell_pt(su, sv, scale_xz, dy_local, u_shift=0.0, z_shift=0.0):
        # Outboard aero tip gently tapers narrower in Z and cants slightly upward + sweeps aft ergonomically
        su_s = su * scale_xz + u_shift
        env_z = 1.0 - 0.14 * (max(0.0, su) ** 1.6)
        sv_s = sv * scale_xz * env_z
        px = mx + sx * (hx * su_s)
        pz = mz + hz * sv_s + 0.009 * su_s + z_shift
        # Ergonomic driver-facing gentle aft sweep toward outboard tip
        sweep_y = 0.024 * (((su_s + 1.0) * 0.5) ** 1.35)
        py = my + sweep_y + dy_local
        return Vector((px, py, pz))

    bm_head = bmesh.new()
    # Mats: 0=VehiclePaint (upper painted aero cap), 1=VehicleTrimBlack (lower sculpted chin & full 360° bezel)

    # A) Recessed dark inner backing plate -> smoothly rolled bezel lip -> aero nose dome!
    rim_specs = [
        # (scale_xz, dy_local, u_shift, z_shift, is_bezel)
        (0.905, -0.0130, 0.00, 0.000, True),   # 0: recessed inner bezel throat
        (0.935, -0.0035, 0.00, 0.000, True),   # 1: smooth inner bezel turn
        (0.962,  0.0012, 0.00, 0.000, True),   # 2: inner bezel chamfer
        (0.986,  0.0020, 0.00, 0.000, True),   # 3: smooth rounded bezel crown
        (1.000,  0.0000, 0.00, 0.000, False),  # 4: outer rear perimeter edge
        (1.005, -0.0140, 0.01, 0.000, False),  # 5: taut rear shoulder
        (0.960, -0.0340, 0.03, -0.001, False), # 6: mid-body wind-tunnel barrel
        (0.840, -0.0560, 0.06, -0.002, False), # 7: aero front shoulder
        (0.640, -0.0750, 0.09, -0.003, False), # 8: sculpted nose curve
        (0.360, -0.0885, 0.11, -0.004, False), # 9: inner nose dome
    ]

    uvs = [super_uv(k) for k in range(n_p)]
    ring_verts = []
    for r_idx, (sc, dy, ush, zsh, is_bez) in enumerate(rim_specs):
        rv = []
        for su, sv in uvs:
            # Subtle crisp horizontal wind-tunnel aero ridge along forward nose midline
            ridge = 0.0
            if r_idx >= 6:
                t_r = (r_idx - 5) / 4.0
                ridge = -0.0065 * math.sin(math.pi * min(1.0, t_r * 0.85)) * math.exp(-((sv + 0.06) / 0.34) ** 2)
            pt = clamshell_pt(su, sv, sc, dy + ridge, u_shift=ush, z_shift=zsh)
            rv.append(bm_head.verts.new(pt))
        ring_verts.append(rv)

    # Loft all continuous 360° rings smoothly
    for r_i in range(len(ring_verts) - 1):
        ra, rb = ring_verts[r_i], ring_verts[r_i + 1]
        is_bez = rim_specs[r_i][4] or rim_specs[r_i + 1][4]
        for k in range(n_p):
            k2 = (k + 1) % n_p
            sv_avg = 0.5 * (uvs[k][1] + uvs[k2][1])
            q = (ra[k], ra[k2], rb[k2], rb[k])
            f = bm_head.faces.new(q if sx > 0 else list(reversed(q)))
            if is_bez:
                f.material_index = 1
                f.smooth = True
            else:
                f.material_index = 0 if sv_avg > -0.26 else 1
                f.smooth = True

    # Smooth closed nose apex cap at front of aerodynamic dome!
    nose_pt = clamshell_pt(0.0, 0.0, 0.0, -0.0955, u_shift=0.12, z_shift=-0.0045)
    v_nose = bm_head.verts.new(nose_pt)
    last_ring = ring_verts[-1]
    for k in range(n_p):
        k2 = (k + 1) % n_p
        sv_avg = 0.5 * (uvs[k][1] + uvs[k2][1])
        tri = (last_ring[k], last_ring[k2], v_nose)
        f = bm_head.faces.new(tri if sx > 0 else list(reversed(tri)))
        f.material_index = 0 if sv_avg > -0.26 else 1
        f.smooth = True

    # Close recessed inner backing plate cleanly behind mirror glass (`VehicleTrimBlack`)!
    back_pt = clamshell_pt(0.0, 0.0, 0.0, -0.0135)
    v_back = bm_head.verts.new(back_pt)
    first_ring = ring_verts[0]
    for k in range(n_p):
        k2 = (k + 1) % n_p
        tri = (first_ring[k2], first_ring[k], v_back)
        f = bm_head.faces.new(tri if sx > 0 else list(reversed(tri)))
        f.material_index = 1
        f.smooth = False

    bmesh.ops.remove_doubles(bm_head, verts=bm_head.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_head, faces=bm_head.faces)
    housing_ob = create_mesh_obj(
        f'Mirror_{side}_Housing', bm_head, [cap_mat if cap_mat is not None else mats['paint'], mats['trim_black']],
        parent=door_pivot, local_space=False, smooth_angle_deg=64.0
    )

    # 3) Recessed Reflective Mirror Glass (`VehicleMirror`) conforming 100% inside the 360° rounded bezel!
    bm_gl = bmesh.new()
    gl_outer = [bm_gl.verts.new(clamshell_pt(su, sv, 0.892, -0.0078)) for su, sv in uvs]
    gl_mid = [bm_gl.verts.new(clamshell_pt(su, sv, 0.48, -0.0056)) for su, sv in uvs]
    gl_cen = bm_gl.verts.new(clamshell_pt(0.0, 0.0, 0.0, -0.0046))
    for k in range(n_p):
        k2 = (k + 1) % n_p
        q = (gl_outer[k], gl_outer[k2], gl_mid[k2], gl_mid[k])
        f1 = bm_gl.faces.new(q if sx > 0 else list(reversed(q)))
        f1.material_index = 0
        f1.smooth = True
        t = (gl_mid[k], gl_mid[k2], gl_cen)
        f2 = bm_gl.faces.new(t if sx > 0 else list(reversed(t)))
        f2.material_index = 0
        f2.smooth = True
    bmesh.ops.recalc_face_normals(bm_gl, faces=bm_gl.faces)
    face_rearward(bm_gl)
    glass_ob = create_mesh_obj(
        f'Mirror_{side}_Glass', bm_gl, [mats['mirror']],
        parent=door_pivot, local_space=False, smooth_angle_deg=45.0
    )

    # 4) Flush Recessed Hairline LED Turn Signal embedded cleanly along the outer aerodynamic nose curve!
    bm_sig = bmesh.new()
    sig_pts = []
    for j in range(11):
        t = j / 10.0
        # Sweeps smoothly across the forward outer nose dome from inboard mid to outer aero tip
        su = -0.18 + 1.06 * t
        sv = -0.12 + 0.08 * t
        # Sample exact forward nose dome surface depth at (su, sv)
        r2 = min(0.92, (su * 0.86) ** 2 + (sv * 0.86) ** 2)
        dy_surf = -0.094 * math.sqrt(max(0.08, 1.0 - r2)) - 0.0025
        pt = clamshell_pt(su, sv, 0.94, dy_surf, u_shift=0.06 * (1.0 - r2), z_shift=-0.002)
        sig_pts.append(pt)
    add_tube_along_curve(bm_sig, sig_pts, 0.0024, segs=6, mat_idx=0, aspect=(0.75, 0.90))
    sig_ob = create_mesh_obj(
        f'Mirror_{side}_Signal', bm_sig, [mats['indicator']],
        parent=door_pivot, local_space=False, smooth_angle_deg=35.0
    )
    return base_ob, housing_ob, glass_ob, sig_ob


def build_commercial_van_mirror(side, sx, door_pivot, anchor_world, mats, height=0.315, width=0.175, arm_reach=0.145, door_bvh=None):
    """Build a heavy-duty matte-black twin-arm commercial vertical van/truck side mirror.
    Matching `ref_deliveryvan_*.jpg` (reusable on deliveryVan, boxTruck, cityBus!):
      - `Mirror_{side}_Housing` (VehicleTrimBlack — kept on LOD0/1/2!): sculpted vertical rounded-rectangle
        commercial clamshell + twin rugged tubular arms + flush-seated A-pillar sail mount + glass divider!
      - `Mirror_{side}_Glass` (VehicleMirror): superellipse-clamped upper main pane + lower convex spotter!
      - `Mirror_{side}_Signal` (VehicleIndicator): flush contoured lower-outer amber side-repeater lens!
    """
    a = Vector(anchor_world)
    # Mirror head center (swept cleanly outboard & slightly aft of A-pillar door sail)
    hc = Vector((a.x + sx * (arm_reach + width * 0.36), a.y - 0.032, a.z + 0.055))
    hx = width * 0.50
    hz = height * 0.50
    depth = 0.095

    # 1) Smooth injection-molded matte-black commercial mirror clamshell + twin arms + sail mount (`Mirror_{side}_Housing`)
    bm_h = bmesh.new()
    n_p = 36
    # Smooth superellipse vertical rounded-rectangle silhouette (ZERO polygon facets!)
    uvs = []
    for k in range(n_p):
        ang = 2.0 * math.pi * k / n_p
        ca, sa = math.cos(ang), math.sin(ang)
        su = math.copysign(abs(ca) ** 0.52, ca)
        sv = math.copysign(abs(sa) ** 0.50, sa)
        uvs.append((su, sv))

    def _m_pt(su, sv, sc, dy_off):
        rake_y = 0.016 * (su * sx)
        return Vector((
            hc.x + su * hx * sc,
            hc.y + dy_off + rake_y,
            hc.z + sv * hz * sc,
        ))

    # Recessed glass lip -> smooth rolled outer bezel -> contoured aero clamshell -> front aero dome
    s_layers = [
        (0.87, -0.006),   # inner cavity wall behind glass
        (0.89,  0.009),   # inner bezel lip
        (0.95,  0.012),   # smooth rounded bezel crest
        (1.00,  0.004),   # outer bezel roll
        (1.01, -0.028),   # mid clamshell body
        (0.94, -0.070),   # rounded front shoulder
        (0.74, -0.092),   # aero front nose dome
    ]
    rings_h = [[bm_h.verts.new(_m_pt(su, sv, sc, dy)) for su, sv in uvs] for sc, dy in s_layers]
    for r0, r1 in zip(rings_h, rings_h[1:]):
        for k in range(n_p):
            k2 = (k + 1) % n_p
            q = (r0[k], r0[k2], r1[k2], r1[k])
            f = bm_h.faces.new(q); f.material_index = 0; f.smooth = True
    # Close front aero nose dome + recessed inner mirror cavity backing cleanly (watertight flat cap, ZERO pole pinch!)
    vc_f = bm_h.verts.new(hc + Vector((0.0, -depth - 0.004, 0.0)))
    for k in range(n_p):
        k2 = (k + 1) % n_p
        bm_h.faces.new((rings_h[-1][k], rings_h[-1][k2], vc_f)).smooth = True
    try:
        f_back = bm_h.faces.new(list(reversed(rings_h[0])))
        f_back.material_index = 0
        f_back.smooth = False
    except ValueError:
        pass

    # Horizontal matte-black glass divider bar cleanly recessed INSIDE the mirror aperture (never pokes past bezel!)
    z_div = hc.z - hz * 0.34
    add_beveled_box(
        bm_h, (width * 0.84, 0.012, 0.011),
        (hc.x, hc.y + 0.001, z_div), bevel=0.002, segs=1, mat_idx=0, smooth=False
    )

    # A-pillar matte-black triangular sail mount flush-seated onto door beltline (raycasted if door_bvh provided -> ZERO overhanging corner!)
    def _sail_x(yy, zz, proud_d):
        if door_bvh is not None:
            h, _, _, _ = door_bvh.ray_cast(Vector((sx * 2.2, yy, zz)), Vector((-sx, 0, 0)), 3.0)
            if h is not None and abs(h.x) > 0.85:
                return h.x + sx * proud_d
        return a.x + sx * proud_d

    sail_specs = [
        (a.y - 0.072, a.z - 0.074, 0.005),  # front-bottom corner flush onto door beltline (covers door corner notch!)
        (a.y + 0.076, a.z - 0.074, 0.007),  # aft-bottom corner flush onto door beltline
        (a.y + 0.058, a.z + 0.140, 0.012),  # upper-aft A-pillar peak
        (a.y - 0.036, a.z + 0.032, 0.011),  # forward A-pillar shoulder
    ]
    sail_pts = [(_sail_x(yy, zz, -0.028), yy, zz) for yy, zz, _ in sail_specs]
    sail_out = [(_sail_x(yy, zz, pr),     yy, zz) for yy, zz, pr in sail_specs]
    vs_in = [bm_h.verts.new(p) for p in sail_pts]
    vs_ou = [bm_h.verts.new(p) for p in sail_out]
    for k in range(4):
        k2 = (k + 1) % 4
        q = (vs_in[k], vs_in[k2], vs_ou[k2], vs_ou[k])
        if sx < 0:
            q = tuple(reversed(q))
        bm_h.faces.new(q).smooth = True
    bm_h.faces.new(vs_ou if sx > 0 else list(reversed(vs_ou))).smooth = False

    # Twin smooth tubular commercial mounting struts (upper + lower, 12-seg smooth oval tubes!)
    x_arm_in = _sail_x(a.y, a.z, -0.006)
    x_arm_out = hc.x - sx * (hx * 0.72)
    for dz_arm, dy_arm, rad_a in ((0.062, 0.010, 0.0145), (-0.034, -0.012, 0.0155)):
        arm_curve = []
        for s_k in range(6):
            t = s_k / 5.0
            ts = t * t * (3.0 - 2.0 * t)
            xx = x_arm_in + (x_arm_out - x_arm_in) * t
            yy = (a.y + dy_arm + 0.012) * (1.0 - ts) + (hc.y - 0.036) * ts
            zz = (a.z + dz_arm) * (1.0 - ts) + (hc.z + dz_arm * 0.85) * ts
            arm_curve.append(Vector((xx, yy, zz)))
        add_tube_along_curve(bm_h, arm_curve, rad_a, segs=12, mat_idx=0, cap_ends=True, aspect=(1.25, 0.90))

    bmesh.ops.remove_doubles(bm_h, verts=bm_h.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    housing_ob = create_mesh_obj(
        f'Mirror_{side}_Housing', bm_h, [mats['trim_black']],
        parent=door_pivot, local_space=False, smooth_angle_deg=52.0
    )

    # 2) Two-zone crisp reflective commercial mirror glass (`Mirror_{side}_Glass`, VehicleMirror)
    #    Every vertex is clamped strictly INSIDE the superellipse cavity (`<= 0.875`) so glass fills the
    #    aperture cleanly edge-to-edge while NEVER poking through the 0.95+ outer clamshell bevel!
    bm_gl = bmesh.new()
    for z0_g, z1_g, bulge in ((z_div + 0.006, hc.z + hz * 0.875, 0.002), (hc.z - hz * 0.875, z_div - 0.006, 0.005)):
        g_grid = []
        for iz in range(9):
            vz = iz / 8.0
            zz_raw = z0_g + (z1_g - z0_g) * vz
            sv_raw = (zz_raw - hc.z) / hz
            rem = max(0.01, 1.0 - min(0.99, (abs(sv_raw) / 0.885) ** 2.0))
            su_max = 0.878 * (rem ** 0.52)
            row = []
            for ix in range(9):
                vx = -1.0 + 2.0 * (ix / 8.0)
                su_g = vx * su_max
                xx = hc.x + su_g * hx
                r2 = min(1.0, vx * vx + (2.0 * vz - 1.0) ** 2)
                rake_y = 0.016 * (su_g * sx)
                yy = hc.y + 0.000 + rake_y + bulge * (1.0 - r2)
                row.append(bm_gl.verts.new((xx, yy, zz_raw)))
            g_grid.append(row)
        for iz in range(8):
            for ix in range(8):
                f = bm_gl.faces.new((g_grid[iz][ix], g_grid[iz][ix + 1], g_grid[iz + 1][ix + 1], g_grid[iz + 1][ix]))
                f.material_index = 0; f.smooth = True
    bmesh.ops.recalc_face_normals(bm_gl, faces=bm_gl.faces)
    face_rearward(bm_gl)
    glass_ob = create_mesh_obj(
        f'Mirror_{side}_Glass', bm_gl, [mats['mirror']],
        parent=door_pivot, local_space=False, smooth_angle_deg=45.0
    )

    # 3) Flush wraparound amber side-repeater lens hugging the exact clamshell shoulder contour (ZERO floating nub!)
    bm_sig = bmesh.new()
    sv_sig = -0.56
    su_edge = ((1.0 - (abs(sv_sig) ** 2.0) ** 2.0) ** 0.5) ** 0.52  # exact superellipse edge at sv_sig (~0.974)
    # Trace cleanly along front shoulder -> outer corner -> outer flank right at shell surface (+1.5 mm proud!)
    sig_stations = [
        (0.35, 0.78, -0.090),
        (0.55, 0.85, -0.082),
        (0.76, 0.92, -0.072),
        (0.92, 0.97, -0.056),
        (1.00, 1.012, -0.036),
        (1.00, 1.012, -0.016),
    ]
    sig_pts = []
    for u_frac, sc_s, dy_s in sig_stations:
        su_s = sx * (su_edge * u_frac)
        sig_pts.append(_m_pt(su_s, sv_sig, sc_s, dy_s))
    add_tube_along_curve(bm_sig, sig_pts, 0.0062, segs=8, mat_idx=0, cap_ends=True, aspect=(0.58, 1.65))
    bmesh.ops.recalc_face_normals(bm_sig, faces=bm_sig.faces)
    sig_ob = create_mesh_obj(
        f'Mirror_{side}_Signal', bm_sig, [mats['indicator']],
        parent=door_pivot, local_space=False, smooth_angle_deg=42.0
    )
    return housing_ob, glass_ob, sig_ob


def build_commercial_grab_handle(name, axis_dir, out_dir, center_world, parent_obj, surf_bvh, mats, length=0.195, with_recess=True):
    """Build a rugged matte-black commercial horizontal grab handle + dark finger cup.
    Works on cab doors, sliding doors (out_dir=+-X, axis_dir=Y), AND rear barn doors (out_dir=+Y, axis_dir=X).
    """
    ax = Vector(axis_dir).normalized()
    od = Vector(out_dir).normalized()
    up = Vector((0.0, 0.0, 1.0))
    cen0 = Vector(center_world)

    def _sample(s):
        p_t = cen0 + ax * s
        if surf_bvh is not None:
            h, _, _, _ = surf_bvh.ray_cast(p_t + od * 0.50, -od, 1.2)
            if h is not None:
                return h
        return p_t

    bm_h = bmesh.new()
    n_u = 10
    rings = []
    for i in range(n_u + 1):
        u = i / n_u
        s = (u - 0.5) * length
        surf = _sample(s)
        bow = math.sin(math.pi * u) ** 0.68
        # Solid commercial grip bowing +25 mm proud in center and anchoring -5 mm into door skin at both ends!
        standoff = -0.005 + 0.030 * bow
        thick = 0.0155 + 0.004 * (1.0 - bow)
        hz = 0.0165 * (0.90 + 0.10 * math.sin(math.pi * u))
        c_p = surf + od * standoff
        sec = []
        for k in range(8):
            a = 2.0 * math.pi * k / 8.0
            ca, sa = math.cos(a), math.sin(a)
            sec.append(c_p + od * (thick * 0.5 * ca) + up * (hz * sa))
        rings.append(sec)
    add_loft(bm_h, rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)
    bmesh.ops.remove_doubles(bm_h, verts=bm_h.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    h_ob = create_mesh_obj(
        name, bm_h, [mats['trim_black']],
        parent=parent_obj, local_space=False, smooth_angle_deg=36.0
    )

    rec_ob = None
    if with_recess:
        # Compact rounded oval finger pocket strictly tucked behind the center grip span (ZERO boxy black sticker!)
        bm_r = bmesh.new()
        n_ring = 14
        cen_s = _sample(0.0)
        ring_ou = []
        ring_in = []
        for k in range(n_ring):
            a = 2.0 * math.pi * k / n_ring
            s_k = (length * 0.28) * math.cos(a)
            dz_k = 0.0135 * math.sin(a)
            surf = _sample(s_k) + up * dz_k
            ring_ou.append(bm_r.verts.new(surf + od * 0.0012))
            ring_in.append(bm_r.verts.new(surf + od * 0.0004 - ax * (s_k * 0.16) - up * (dz_k * 0.16)))
        for k in range(n_ring):
            k2 = (k + 1) % n_ring
            f = bm_r.faces.new((ring_ou[k], ring_ou[k2], ring_in[k2], ring_in[k]))
            f.material_index = 0; f.smooth = True
        try:
            f_c = bm_r.faces.new(ring_in)
            f_c.material_index = 0; f_c.smooth = False
        except ValueError:
            pass
        bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
        rec_ob = create_mesh_obj(
            f'{name}_Recess', bm_r, [mats['trim_black']],
            parent=parent_obj, local_space=False, smooth_angle_deg=35.0
        )
    return h_ob, rec_ob


# ---------------------------------------------------------------------------
# 5. Sculpted Ergonomic Door Pull Handles + Flush Contoured Shadow Pocket
# ---------------------------------------------------------------------------

def build_photoreal_door_handle(code, sx, y_center, z_center, door_pivot, door_bvh, mats, accent_mat=None):
    """Build a sculpted curved OEM pull handle with chrome top trim inlay & flush dark cup."""
    # Raycast onto exact door panel surface along -sx*X so handle seats with sub-mm precision!
    def sample_door(y, z):
        h, n, _, _ = door_bvh.ray_cast(Vector((sx * 2.0, y, z)), Vector((-sx, 0, 0)), 3.0)
        if h is None:
            return Vector((sx * 0.915, y, z)), Vector((sx, 0, 0))
        if n is None or n.length < 1e-4:
            return h, Vector((sx, 0, 0))
        if n.x * sx < 0:
            n = -n
        return h, n.normalized()

    p_mid, n_mid = sample_door(y_center, z_center)
    L = 0.195  # realistic 195 mm executive door handle length
    y0, y1 = y_center - L * 0.50, y_center + L * 0.50

    # 1) Sculpted Ergonomic Pull Grip (`Handle_XX`, `VehiclePaint` + optional `VehicleChrome` upper accent strip)
    bm_h = bmesh.new()
    n_u = 10
    grip_rings = []
    chrome_rings = []
    emit_accent = not (accent_mat is not None and accent_mat.name == 'VehiclePaint')
    for i in range(n_u + 1):
        u = i / n_u
        yy = y0 + (y1 - y0) * u
        surf, nrm = sample_door(yy, z_center)
        # Handle bows smoothly outward by ~22 mm in the pull zone, anchoring cleanly into the door at both ends
        bow = math.sin(math.pi * u) ** 0.72
        standoff = 0.002 + 0.022 * bow
        thick_x = 0.012 + 0.005 * (1.0 - bow)
        half_z = 0.0155 * (0.86 + 0.14 * math.sin(math.pi * u))
        cen = surf + nrm * standoff
        # 8-point rounded ergonomic D-section grip
        sec = []
        for k in range(8):
            a = 2.0 * math.pi * k / 8.0
            ca, sa = math.cos(a), math.sin(a)
            dx = (thick_x * 0.55 if ca > 0 else thick_x * 0.45) * ca
            dz = half_z * sa
            sec.append(cen + nrm * dx + Vector((0, 0, dz)))
        grip_rings.append(sec)

        # Crisp thin chrome luxury accent inlay running along the upper outer ridge (u in 0.12..0.88)
        if emit_accent and 0.10 <= u <= 0.90:
            c_cen = cen + nrm * (thick_x * 0.48) + Vector((0, 0, half_z * 0.56))
            c_sec = [
                c_cen + nrm * 0.0025 + Vector((0, 0, 0.0032)),
                c_cen + nrm * 0.0025 + Vector((0, 0, -0.0032)),
                c_cen - nrm * 0.0020 + Vector((0, 0, -0.0032)),
                c_cen - nrm * 0.0020 + Vector((0, 0, 0.0032)),
            ]
            chrome_rings.append(c_sec)

    add_loft(bm_h, grip_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)
    # Key-cylinder fixed rear escutcheon cap (at aft end y1)
    p_end, n_end = sample_door(y1 + 0.012, z_center)
    add_beveled_box(
        bm_h, (0.016, 0.032, 0.028),
        p_end + n_end * 0.005, bevel=0.004, segs=1, mat_idx=0, smooth=True
    )
    bmesh.ops.remove_doubles(bm_h, verts=bm_h.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    handle_ob = create_mesh_obj(
        f'Handle_{code}', bm_h, [mats['paint']],
        parent=door_pivot, local_space=False, smooth_angle_deg=38.0
    )

    chrome_ob = None
    if emit_accent and len(chrome_rings) >= 2:
        bm_ch = bmesh.new()
        add_loft(bm_ch, chrome_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)
        chrome_ob = create_mesh_obj(
            f'Handle_{code}_Chrome', bm_ch, [accent_mat if accent_mat is not None else mats['chrome']],
            parent=door_pivot, local_space=False, smooth_angle_deg=35.0
        )

    # 2) Clean Flush Dark Shadow Cup (`Handle_XX_Recess`) — hugs door surface within 1.5 mm (NEVER pokes out!)
    bm_rec = bmesh.new()
    ny_g, nz_g = 10, 6
    grid = []
    ry_half = 0.068
    rz_half = 0.022
    for i in range(ny_g + 1):
        u = (i / ny_g) * 2.0 - 1.0  # -1..1
        row = []
        for j in range(nz_g + 1):
            v = (j / nz_g) * 2.0 - 1.0
            # Elliptical finger-cup outline
            rad2 = u * u + v * v
            scale_r = 1.0 / math.sqrt(rad2) if rad2 > 1.0 else 1.0
            uu, vv = u * scale_r, v * scale_r
            yy = y_center + uu * ry_half
            zz = z_center - 0.004 + vv * rz_half
            surf, nrm = sample_door(yy, zz)
            # Only 1.2 mm proud at perimeter, gently cupped inward at center -> clean realistic shadow bowl!
            cup = max(0.0, 1.0 - (uu * uu + vv * vv))
            pt = surf + nrm * (0.0012 - 0.0008 * cup)
            row.append(bm_rec.verts.new(pt))
        grid.append(row)
    for i in range(ny_g):
        for j in range(nz_g):
            q = (grid[i][j], grid[i + 1][j], grid[i + 1][j + 1], grid[i][j + 1])
            try:
                f = bm_rec.faces.new(q if sx > 0 else list(reversed(q)))
                f.material_index = 0
                f.smooth = True
            except ValueError:
                pass
    bmesh.ops.remove_doubles(bm_rec, verts=bm_rec.verts, dist=1e-5)
    rec_ob = create_mesh_obj(
        f'Handle_{code}_Recess', bm_rec, [mats['trim_black']],
        parent=door_pivot, local_space=False, smooth_angle_deg=40.0
    )
    return handle_ob, chrome_ob, rec_ob


# ---------------------------------------------------------------------------
# 6. Dual Aero Windshield Wipers + Shark-Fin Roof Antenna
# ---------------------------------------------------------------------------

def obj_bvh_local(ob):
    """Build an always-valid local-space BVHTree directly from mesh data (never fails on stale depsgraph)."""
    me = ob.data
    verts = [v.co.copy() for v in me.vertices]
    polys = [list(p.vertices) for p in me.polygons]
    return BVHTree.FromPolygons(verts, polys)


def build_windshield_wipers(ws_obj, mats):
    """Build realistic cowl-mounted articulated dual aero beam wipers conforming to Windscreen."""
    ws_bvh = obj_bvh_local(ws_obj)
    mw = ws_obj.matrix_world
    inv = mw.inverted()
    bb = [mw @ Vector(c) for c in ws_obj.bound_box]
    x_min = min(p.x for p in bb)
    x_max = max(p.x for p in bb)
    y_bot = min(p.y for p in bb)
    z_bot = min(p.z for p in bb)

    def sample_ws(x, y):
        # Cast ray straight down from above windscreen
        o_loc = inv @ Vector((x, y, z_bot + 1.2))
        d_loc = (inv.to_3x3() @ Vector((0, 0, -1))).normalized()
        h, n, _, _ = ws_bvh.ray_cast(o_loc, d_loc, 2.0)
        if h is not None:
            wh = mw @ h
            wn = (mw.to_3x3().inverted().transposed() @ n).normalized()
            if wn.z < 0:
                wn = -wn
            return wh, wn
        return Vector((x, y, z_bot + 0.015)), Vector((0, -0.5, 0.866)).normalized()

    bm = bmesh.new()
    # 0=VehicleTrimBlack (cowl grille + wiper arms), 1=VehicleTyre (rubber blades)
    # Recessed dark matte slotted windshield cowl panel tucked cleanly under hood trailing edge!
    cowl_rings = []
    for i in range(15):
        t = -1.0 + 2.0 * (i / 14.0)
        xx = t * (x_max - 0.03)
        surf_c, nrm_c = sample_ws(xx, y_bot + 0.008)
        cowl_rings.append([
            Vector((xx, surf_c.y - 0.052, surf_c.z - 0.024)),
            Vector((xx, surf_c.y + 0.010, surf_c.z - 0.004)),
            Vector((xx, surf_c.y + 0.010, surf_c.z - 0.014)),
            Vector((xx, surf_c.y - 0.052, surf_c.z - 0.034)),
        ])
    add_loft(bm, cowl_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)

    # Low-profile aero beam wipers tucked ~18 mm lower into the glass base cowl!
    wipers = [
        # (pivot_x, pivot_y, blade_x0, blade_x1, blade_y0, blade_y1)
        (0.50, y_bot - 0.030, 0.01, 0.55, y_bot + 0.026, y_bot + 0.006),
        (-0.04, y_bot - 0.030, -0.55, -0.06, y_bot + 0.012, y_bot + 0.032),
    ]
    for px, py, bx0, bx1, by0, by1 in wipers:
        p_piv, n_piv = sample_ws(px, y_bot + 0.004)
        p_piv = Vector((px, py + 0.006, p_piv.z - 0.024))
        add_cylinder(bm, 0.011, 0.009, 0.013, p_piv, axis='Z', segs=10, mat_idx=0)

        bxm = (bx0 + bx1) * 0.5
        bym = (by0 + by1) * 0.5
        p_mid, n_mid = sample_ws(bxm, bym)
        p_elbow, n_elbow = sample_ws(px * 0.55 + bxm * 0.45, py * 0.25 + bym * 0.75)
        arm_pts = [
            p_piv + Vector((0, 0, 0.004)),
            p_elbow + n_elbow * 0.009,
            p_mid + n_mid * 0.011,
        ]
        add_tube_along_curve(bm, arm_pts, [0.0060, 0.0048, 0.0044], segs=6, mat_idx=0, aspect=(1.4, 0.65))
        add_beveled_box(bm, (0.034, 0.012, 0.009), p_mid + n_mid * 0.009, bevel=0.002, segs=1, mat_idx=0)

        blade_pts_top = []
        blade_pts_bot = []
        n_b = 10
        for i in range(n_b + 1):
            t = i / n_b
            xx = bx0 + (bx1 - bx0) * t
            yy = by0 + (by1 - by0) * t + 0.006 * math.sin(math.pi * t)
            surf, nrm = sample_ws(xx, yy)
            blade_pts_bot.append(surf + nrm * 0.0018)
            blade_pts_top.append(surf + nrm * 0.0095)
        add_tube_along_curve(bm, blade_pts_top, 0.0038, segs=6, mat_idx=0, aspect=(0.75, 1.35))
        add_tube_along_curve(bm, blade_pts_bot, 0.0018, segs=5, mat_idx=1, aspect=(0.6, 1.2))

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return create_mesh_obj('Wiper_Assembly', bm, [mats['trim_black'], mats['tyre']], smooth_angle_deg=35.0)


def build_shark_fin_antenna(body_bvh, y_pos, mats, fin_mat=None):
    """Build a sleek aerodynamic teardrop shark-fin roof antenna on centerline."""
    h, n, _, _ = body_bvh.ray_cast(Vector((0.0, y_pos, 3.0)), Vector((0, 0, -1)), 5.0)
    if h is None:
        return None
    z0 = h.z - 0.004  # embed base 4 mm flush into roof curvature
    bm = bmesh.new()
    # Sweep longitudinal stations from leading tip (y - 0.085) to trailing edge (y + 0.080)
    stations = [
        # (dy, half_w_base, half_w_top, height)
        (-0.088, 0.004, 0.001, 0.005),
        (-0.060, 0.017, 0.004, 0.019),
        (-0.020, 0.027, 0.006, 0.036),
        (0.025,  0.031, 0.006, 0.052),
        (0.062,  0.026, 0.005, 0.062),
        (0.080,  0.014, 0.003, 0.055),
        (0.085,  0.004, 0.001, 0.006),
    ]
    rings = []
    for dy, wb, wt, hh in stations:
        # Match local roof slope
        hs, _, _, _ = body_bvh.ray_cast(Vector((0.0, y_pos + dy, 3.0)), Vector((0, 0, -1)), 5.0)
        zb = (hs.z - 0.004) if hs is not None else z0
        ring = [
            Vector((-wb, y_pos + dy, zb)),
            Vector((-wb * 0.72, y_pos + dy, zb + hh * 0.45)),
            Vector((-wt, y_pos + dy, zb + hh * 0.96)),
            Vector((0.0, y_pos + dy, zb + hh)),
            Vector((wt, y_pos + dy, zb + hh * 0.96)),
            Vector((wb * 0.72, y_pos + dy, zb + hh * 0.45)),
            Vector((wb, y_pos + dy, zb)),
        ]
        rings.append(ring)
    add_loft(bm, rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)
    # Thin rubber base gasket
    add_beveled_box(bm, (0.062, 0.165, 0.006), (0.0, y_pos, z0 + 0.004), bevel=0.002, segs=1, mat_idx=1)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return create_mesh_obj(
        'RoofAntenna', bm,
        [fin_mat if fin_mat is not None else mats['trim_gloss'], mats['trim_black']],
        smooth_angle_deg=38.0
    )


# ---------------------------------------------------------------------------
# 7. Photoreal 3D Honeycomb Grille Screen Builder
# ---------------------------------------------------------------------------

def build_hex_mesh_panel(bm, x0, x1, z0, z1, y_fn, cell=0.020, depth=0.012, rib_ratio=0.24, mat_idx=0, dir_y=1.0, poly_filter=None):
    """Build a crisp, triangle-efficient 3D recessed hexagonal honeycomb mesh screen curving via y_fn(x, z)."""
    dx = cell * 1.5
    dz = cell * math.sqrt(3.0) * 0.5
    rw = cell * rib_ratio
    ix = 0
    x = x0 + cell * 0.5
    while x <= x1 - cell * 0.4:
        z = z0 + cell * 0.5 + (dz if ix % 2 else 0.0)
        while z <= z1 - cell * 0.4:
            if poly_filter is None or poly_filter(x, z):
                yf = y_fn(x, z)
                yb = yf + dir_y * depth
                outer = []
                inner = []
                for k in range(6):
                    a = k * math.pi / 3.0
                    ca, sa = math.cos(a), math.sin(a)
                    ox, oz = x + cell * ca, z + cell * sa
                    ix_, iz_ = x + (cell - rw) * ca, z + (cell - rw) * sa
                    outer.append(bm.verts.new((ox, yf, oz)))
                    inner.append(bm.verts.new((ix_, yb, iz_)))  # angled 3D chamfered hex recess funnel!
                for k in range(6):
                    k2 = (k + 1) % 6
                    try:
                        f1 = bm.faces.new((outer[k], outer[k2], inner[k2], inner[k]))
                        f1.material_index = mat_idx
                        f1.smooth = False
                    except ValueError:
                        pass
            z += 2.0 * dz
        x += dx
        ix += 1


# ---------------------------------------------------------------------------
# 8. Photoreal Multi-Element Bi-LED Matrix Headlamp Builder
# ---------------------------------------------------------------------------

def build_photoreal_headlamp(side, sx, lens_obj, housing_obj, mats):
    """Replace crude floating dots inside Lamp_Head_L/R with a multi-element bi-LED headlamp.

    Strictly scans the REAL [z_lo(x), z_hi(x)] lens silhouette via BVH so EVERY internal shroud,
    projector, DRL light guide, and amber turn strip sits cleanly BEHIND the glass with ZERO protrusion!
    """
    lens_bvh = obj_bvh_local(lens_obj)
    mw = lens_obj.matrix_world
    inv = mw.inverted()
    bb = [mw @ Vector(c) for c in lens_obj.bound_box]
    x_in = min(abs(p.x) for p in bb)
    x_out = max(abs(p.x) for p in bb)
    z_lo_bb = min(p.z for p in bb)
    z_hi_bb = max(p.z for p in bb)
    y_front = min(p.y for p in bb)

    def hit_lens(abs_x, z):
        x = sx * abs_x
        o_loc = inv @ Vector((x, y_front - 0.5, z))
        d_loc = (inv.to_3x3() @ Vector((0, 1, 0))).normalized()
        h, _, _, _ = lens_bvh.ray_cast(o_loc, d_loc, 1.5)
        return (mw @ h) if h is not None else None

    def lens_z_span(abs_x):
        """Find exact (z_min, z_max, y_mid) where the real Lamp_Head glass exists at abs_x."""
        hits = []
        for k in range(31):
            zz = z_lo_bb + (z_hi_bb - z_lo_bb) * (k / 30.0)
            p = hit_lens(abs_x, zz)
            if p is not None:
                hits.append((zz, p.y))
        if not hits:
            return None
        return hits[0][0], hits[-1][0], hits[len(hits) // 2][1]

    def sample_inside(abs_x, z_frac, inset_y=0.020, z_margin=0.011):
        span = lens_z_span(abs_x)
        if span is None:
            return None
        z0, z1, ym = span
        if z1 - z0 < z_margin * 2.0:
            zz = (z0 + z1) * 0.5
        else:
            zz = (z0 + z_margin) + (z1 - z0 - 2.0 * z_margin) * z_frac
        p = hit_lens(abs_x, zz)
        yy = p.y if p is not None else ym
        return Vector((sx * abs_x, yy + inset_y, zz))

    if housing_obj is not None:
        housing_obj.data.materials.clear()
        housing_obj.data.materials.append(mats['trim_black'])

    lens_obj.data.materials.clear()
    lens_obj.data.materials.append(mats['head_lens'])
    for p in lens_obj.data.polygons:
        p.use_smooth = True

    bm = bmesh.new()
    # Mats: 0=VehicleTrimBlack (dark satin optical mask & gasket), 1=VehicleLampReflector (precision circular chrome shrouds),
    #       2=VehicleTrimGloss (deep dark optical projector barrels & iris), 3=VehicleHeadlamp (recessed bi-LED core pupil),
    #       4=VehicleDRL (single clean sweeping DRL light-guide), 5=VehicleIndicator (recessed amber turn strip)

    w = x_out - x_in

    # 0) Sculpted dark satin-black internal housing mask backing + thin crisp lens perimeter gasket!
    # Gives rich modern luxury dark-chamber contrast instead of flat grey/chrome box clutter!
    mask_top = []
    mask_bot = []
    gasket_top = []
    gasket_bot = []
    for k in range(13):
        t = k / 12.0
        ax = x_in + 0.008 + (w - 0.024) * t
        sp = lens_z_span(ax)
        if sp is None:
            continue
        z0s, z1s, ym = sp
        pt_top = hit_lens(ax, z1s - 0.003)
        pt_bot = hit_lens(ax, z0s + 0.003)
        yt = pt_top.y if pt_top else ym
        yb = pt_bot.y if pt_bot else ym
        mask_top.append(Vector((sx * ax, yt + 0.048, z1s - 0.004)))
        mask_bot.append(Vector((sx * ax, yb + 0.048, z0s + 0.004)))
        gasket_top.append(Vector((sx * ax, yt + 0.005, z1s - 0.002)))
        gasket_bot.append(Vector((sx * ax, yb + 0.005, z0s + 0.002)))
    if len(mask_top) >= 2:
        add_loft(bm, [mask_top, mask_bot], mat_idx=0, cap_start=False, cap_end=False, smooth=True)
    if len(gasket_top) >= 2:
        add_tube_along_curve(bm, gasket_top, 0.0026, segs=5, mat_idx=0)
        add_tube_along_curve(bm, gasket_bot, 0.0026, segs=5, mat_idx=0)

    # 1) Dual Precision-Machined Circular Bi-LED Projector Modules STRICTLY INSIDE Headlamp Glass!
    modules = [
        # (u_x, proj_r, yaw_deg)
        (0.28, 0.0155, 5.0),   # inner high-beam bi-LED
        (0.61, 0.0168, 12.0),  # outer low-beam bi-LED
    ]
    for u_x, pr, yaw_deg in modules:
        ax = x_in + w * u_x
        span = lens_z_span(ax)
        if span is None:
            continue
        z0, z1, ym = span
        # Strictly clamp projector + outer bezel radius well below lens vertical height (ZERO top poke-through!)
        pr = min(pr, (z1 - z0) * 0.21)
        zz = z0 + (z1 - z0) * 0.46
        p_hit = hit_lens(ax, zz)
        center = Vector((sx * ax, (p_hit.y if p_hit else ym) + 0.054, zz))
        rot = Matrix.Rotation(math.radians(-sx * yaw_deg), 3, 'Z')

        # Deep dark gloss-black sculpted cone bezel (`VehicleTrimGloss`) strictly inside lens span!
        bezel_rings = []
        for rad_s, dy in ((pr * 1.36, 0.014), (pr * 1.28, -0.004), (pr * 1.12, -0.009), (pr * 1.02, 0.006)):
            bezel_rings.append([
                center + rot @ Vector((rad_s * math.cos(2 * math.pi * k / 18), dy, rad_s * math.sin(2 * math.pi * k / 18)))
                for k in range(18)
            ])
        add_loft(bm, bezel_rings, mat_idx=2, cap_start=False, cap_end=True, smooth=True)

        # Crisp precision circular chrome projector accent ring (`VehicleLampReflector`)
        c_pts = [
            center + rot @ Vector((pr * 1.15 * math.cos(2 * math.pi * k / 20), -0.0095, pr * 1.15 * math.sin(2 * math.pi * k / 20)))
            for k in range(21)
        ]
        add_tube_along_curve(bm, c_pts, 0.0022, segs=6, mat_idx=1, cap_ends=False)

        # Recessed bi-LED lens dome: dark smoked iris ring on Optics + crisp glowing bi-LED core on
        # dedicated `Lamp_Head_{side}_Core` (`VehicleHeadlamp` ONLY -> survives LOD1/LOD2 100% guaranteed!)
        dome_rings = []
        for d_i in range(5):
            ang = (math.pi * 0.48) * (d_i / 4.0)
            rr = max(0.001, pr * math.cos(ang))
            yy = -0.005 - pr * 0.36 * math.sin(ang)
            dome_rings.append([
                center + rot @ Vector((rr * math.cos(2 * math.pi * k / 16), yy, rr * math.sin(2 * math.pi * k / 16)))
                for k in range(16)
            ])
        # Outer dark smoked iris ring (s_i=0) stays in bm (`VehicleTrimGloss`)
        r0 = [bm.verts.new(p) for p in dome_rings[0]]
        r1 = [bm.verts.new(p) for p in dome_rings[1]]
        for k in range(16):
            k2 = (k + 1) % 16
            f = bm.faces.new((r0[k], r0[k2], r1[k2], r1[k]))
            f.material_index = 2
            f.smooth = True
        # Glowing bi-LED core dome (s_i>=1) goes into dedicated bm_core (`VehicleHeadlamp` ONLY!)
        if 'bm_core' not in locals():
            bm_core = bmesh.new()
        rv_c = [[bm_core.verts.new(p) for p in r] for r in dome_rings[1:]]
        for s_i in range(len(rv_c) - 1):
            ra, rb = rv_c[s_i], rv_c[s_i + 1]
            for k in range(16):
                k2 = (k + 1) % 16
                f = bm_core.faces.new((ra[k], ra[k2], rb[k2], rb[k]))
                f.material_index = 0
                f.smooth = True

    # 2) Signature Executive Sweeping LED DRL Light-Guide with Crisp UPWARD Outer-Corner L-Hook (`TARGET PHOTO 1`!)
    drl_pts = []
    # Sweeps cleanly along the lower lens border then kicks crisply UPWARD around the outer headlamp corner!
    for k in range(13):
        t = k / 12.0
        ax = x_in + 0.022 + (w - 0.068) * t
        zf = 0.14 + 0.06 * ((1.0 - t) ** 2.6) + 0.06 * (t ** 1.4)
        p = sample_inside(ax, zf, inset_y=0.020, z_margin=0.009)
        if p is not None:
            drl_pts.append(p)
    # Crisp upward outer-corner L-hook sweep climbing gracefully toward upper-outer headlamp tip!
    for k in range(1, 6):
        u = k / 5.0
        ax = x_out - 0.046 + 0.022 * u
        zf = 0.22 + 0.58 * (u ** 0.92)
        p = sample_inside(ax, zf, inset_y=0.022, z_margin=0.010)
        if p is not None:
            drl_pts.append(p)
    if len(drl_pts) >= 2:
        add_tube_along_curve(bm, drl_pts, 0.0044, segs=8, mat_idx=3, aspect=(1.0, 0.85))

    # 3) Symmetric Recessed Amber Outer Turn Signal Strip (`VehicleIndicator`) strictly inside outer corner!
    ind_pts = []
    for k in range(6):
        t = 0.74 + 0.19 * (k / 5.0)
        p = sample_inside(x_in + w * t, 0.56, inset_y=0.022, z_margin=0.012)
        if p is not None:
            ind_pts.append(p)
    if len(ind_pts) >= 2:
        add_tube_along_curve(bm, ind_pts, 0.0040, segs=6, mat_idx=4, aspect=(0.8, 1.25))

    if 'bm_core' in locals() and len(bm_core.verts) > 0:
        bmesh.ops.remove_doubles(bm_core, verts=bm_core.verts, dist=1e-5)
        create_mesh_obj(
            f'Lamp_Head_{side}_Core', bm_core,
            [mats['head_emit']],
            smooth_angle_deg=45.0
        )

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return create_mesh_obj(
        f'Lamp_Head_{side}_Optics', bm,
        [mats['trim_black'], mats['reflector'], mats['trim_gloss'],
         mats['drl'], mats['indicator']],
        smooth_angle_deg=35.0
    )


# ---------------------------------------------------------------------------
# 9. Photoreal Layered 3D Unified Taillamp Builder (Strictly BVH-Clamped!)
# ---------------------------------------------------------------------------

def build_photoreal_taillamp(side, sx, outer_lens, outer_housing, inner_lens, inner_housing, trunk_pivot, mats):
    """Build cohesive layered 3D flagship OLED/LED taillamps seamless across the trunk seam,
    strictly clamped INSIDE the real ruby lens silhouette (ZERO corner protrusion, ZERO ladder look!).
    """
    for lo in (outer_lens, inner_lens):
        if lo is not None:
            lo.data.materials.clear()
            lo.data.materials.append(mats['tail_lens'])
            for p in lo.data.polygons:
                p.use_smooth = True

    for ho in (outer_housing, inner_housing):
        if ho is not None:
            ho.data.materials.clear()
            ho.data.materials.append(mats['trim_black'])

    def make_lens_scanner(lens_ob):
        bvh = obj_bvh_local(lens_ob)
        mw = lens_ob.matrix_world
        inv = mw.inverted()
        bb = [mw @ Vector(c) for c in lens_ob.bound_box]
        y_max = max(p.y for p in bb)
        x_max = max(abs(p.x) for p in bb)
        z_lo = min(p.z for p in bb)
        z_hi = max(p.z for p in bb)

        def hit_rear(abs_x, z):
            o_loc = inv @ Vector((sx * abs_x, y_max + 0.5, z))
            d_loc = (inv.to_3x3() @ Vector((0, -1, 0))).normalized()
            h, _, _, _ = bvh.ray_cast(o_loc, d_loc, 1.5)
            return (mw @ h) if h is not None else None

        def hit_side(y, z):
            o_loc = inv @ Vector((sx * (x_max + 0.5), y, z))
            d_loc = (inv.to_3x3() @ Vector((-sx, 0, 0))).normalized()
            h, _, _, _ = bvh.ray_cast(o_loc, d_loc, 1.5)
            return (mw @ h) if h is not None else None

        def z_span_rear(abs_x):
            hits = []
            for k in range(25):
                zz = z_lo + (z_hi - z_lo) * (k / 24.0)
                p = hit_rear(abs_x, zz)
                if p is not None:
                    hits.append((zz, p.y))
            if not hits:
                return None
            return hits[0][0], hits[-1][0], hits[len(hits) // 2][1]

        return hit_rear, hit_side, z_span_rear, bb

    hit_ro, hit_so, span_o, bb_out = make_lens_scanner(outer_lens)
    ox0 = min(abs(p.x) for p in bb_out) + 0.012
    ox1 = max(abs(p.x) for p in bb_out) - 0.026
    oz0 = min(p.z for p in bb_out)
    oz1 = max(p.z for p in bb_out)
    oh = oz1 - oz0

    # Shared seamless horizontal light-blade heights aligned 0.0 mm across outer & inner trunk seam!
    z_hi = oz0 + oh * 0.72
    z_lo_red = oz0 + oh * 0.47
    z_turn = oz0 + oh * 0.27  # exact shared lower horizontal bar (0.888 on sedan, 0.859 on hatchback!)

    # ---- OUTER TAILLAMP CLUSTER (body-mounted) ----
    bm_out = bmesh.new()
    # Mats: 0=VehicleTaillamp, 1=VehicleTrimGloss (smoked internal optical bezel/channel!), 2=VehicleIndicator, 3=VehicleTrimBlack

    pts_top = []
    pts_bot = []
    mask_top = []
    mask_bot = []
    for k in range(11):
        t = k / 10.0
        ax = ox0 + (ox1 - ox0) * t
        sp = span_o(ax)
        if sp is None:
            continue
        z0s, z1s, _ = sp
        zt = min(z_hi + 0.003 * (t ** 1.4), z1s - 0.014)
        zb = max(z_lo_red + 0.002 * (t ** 1.4), z0s + 0.014)
        pt = hit_ro(ax, zt)
        pb = hit_ro(ax, zb)
        if pt is not None:
            # Strictly inset >= 20 mm behind lens rear & >= 20 mm inboard of side shoulder -> ZERO corner clipping!
            y_safe = pt.y - 0.020
            x_safe = sx * ax
            ps_chk = hit_so(y_safe, zt)
            if ps_chk is not None and abs(x_safe) > abs(ps_chk.x) - 0.018:
                x_safe = sx * (abs(ps_chk.x) - 0.018)
            pts_top.append(Vector((x_safe, y_safe, zt)))
            mask_top.append(Vector((x_safe, y_safe - 0.010, min(z1s - 0.006, zt + 0.016))))
        if pb is not None:
            y_safe = pb.y - 0.020
            x_safe = sx * ax
            ps_chk = hit_so(y_safe, zb)
            if ps_chk is not None and abs(x_safe) > abs(ps_chk.x) - 0.018:
                x_safe = sx * (abs(ps_chk.x) - 0.018)
            pts_bot.append(Vector((x_safe, y_safe, zb)))
            mask_bot.append(Vector((x_safe, y_safe - 0.010, max(z0s + 0.006, zb - 0.022))))

    # Wrap cleanly around the side quarter flank USING side raycasts strictly inset 22 mm!
    y_out_min = min(p.y for p in bb_out) + 0.065
    y_corner = (pts_top[-1].y - 0.018) if pts_top else 2.31
    for k in range(1, 5):
        t = k / 4.0
        yy = y_corner - (y_corner - y_out_min) * t
        pt = hit_so(yy, z_hi + 0.003)
        pb = hit_so(yy, z_lo_red + 0.002)
        if pt is not None:
            pts_top.append(Vector((pt.x - sx * 0.022, yy, z_hi + 0.003)))
        if pb is not None:
            pts_bot.append(Vector((pb.x - sx * 0.022, yy, z_lo_red + 0.002)))

    # Deep smoked satin-black internal optical chamber mask behind OLED ribbons (replaces bright glaring reflector bar!)
    if len(mask_top) >= 2 and len(mask_bot) == len(mask_top):
        add_loft(bm_out, [mask_top, mask_bot], mat_idx=1, cap_start=False, cap_end=False, smooth=True)

    # Smooth sculpted twin ruby OLED light blades + crisp dark-chrome chamber divider visible through smoked crystal!
    if len(pts_top) >= 2:
        add_tube_along_curve(bm_out, pts_top, 0.0056, segs=8, mat_idx=0, aspect=(0.75, 1.40))
    if len(pts_bot) >= 2:
        add_tube_along_curve(bm_out, pts_bot, 0.0050, segs=8, mat_idx=0, aspect=(0.75, 1.38))
        # Subtle smoked-chrome optical divider bar catching crisp 3D internal highlights between the ruby blades!
        mid_pts = [((a + b) * 0.5) + Vector((0, -0.005, 0)) for a, b in zip(pts_top, pts_bot)]
        if len(mid_pts) >= 2:
            add_tube_along_curve(bm_out, mid_pts, 0.0024, segs=6, mat_idx=3, aspect=(0.8, 1.1))
    if pts_top and pts_bot:
        add_tube_along_curve(bm_out, [pts_top[-1], (pts_top[-1] + pts_bot[-1]) * 0.5, pts_bot[-1]], 0.0046, segs=6, mat_idx=0)

    # Continuous slim horizontal amber turn strip (`VehicleIndicator`) aligned cleanly to inner trunk reverse bar!
    pts_ind = []
    for k in range(8):
        t = 0.02 + 0.72 * (k / 7.0)
        ax = ox0 + (ox1 - ox0) * t
        p = hit_ro(ax, z_turn)
        if p is not None:
            pts_ind.append(Vector((sx * ax, p.y - 0.020, z_turn)))
    if len(pts_ind) >= 2:
        add_tube_along_curve(bm_out, pts_ind, 0.0036, segs=6, mat_idx=2, aspect=(0.75, 1.2))

    bmesh.ops.remove_doubles(bm_out, verts=bm_out.verts, dist=1e-5)
    out_ob = create_mesh_obj(
        f'Lamp_Tail_{side}_Optics', bm_out,
        [mats['tail_emit'], mats['trim_gloss'], mats['indicator'], mats['metal_dark']],
        smooth_angle_deg=35.0
    )

    # ---- INNER TRUNK TAILLAMP CLUSTER (parented to Trunk!) ----
    in_ob = None
    if inner_lens is not None:
        hit_ri, _, span_i, bb_in = make_lens_scanner(inner_lens)
        ix0 = min(abs(p.x) for p in bb_in) + 0.014
        ix1 = max(abs(p.x) for p in bb_in) - 0.008

        bm_in = bmesh.new()
        pts_itop, pts_ibot, pts_irev = [], [], []
        imask_top, imask_bot = [], []
        for k in range(7):
            t = k / 6.0
            ax = ix0 + (ix1 - ix0) * t
            pt = hit_ri(ax, z_hi)
            pb = hit_ri(ax, z_lo_red)
            pr = hit_ri(ax, z_turn)
            if pt is not None:
                pts_itop.append(Vector((sx * ax, pt.y - 0.014, z_hi)))
                imask_top.append(Vector((sx * ax, pt.y - 0.025, z_hi + 0.014)))
            if pb is not None:
                pts_ibot.append(Vector((sx * ax, pb.y - 0.014, z_lo_red)))
                imask_bot.append(Vector((sx * ax, pb.y - 0.025, z_turn - 0.008)))
            if pr is not None and t >= 0.16:
                pts_irev.append(Vector((sx * ax, pr.y - 0.015, z_turn)))

        if len(imask_top) >= 2 and len(imask_bot) == len(imask_top):
            add_loft(bm_in, [imask_top, imask_bot], mat_idx=1, cap_start=False, cap_end=False, smooth=True)
        if len(pts_itop) >= 2:
            add_tube_along_curve(bm_in, pts_itop, 0.0056, segs=8, mat_idx=0, aspect=(0.75, 1.40))
        if len(pts_ibot) >= 2:
            add_tube_along_curve(bm_in, pts_ibot, 0.0050, segs=8, mat_idx=0, aspect=(0.75, 1.38))
        if pts_itop and pts_ibot:
            add_tube_along_curve(bm_in, [pts_itop[0], pts_ibot[0]], 0.0046, segs=6, mat_idx=0)
        if len(pts_irev) >= 2:
            add_tube_along_curve(bm_in, pts_irev, 0.0038, segs=6, mat_idx=2, aspect=(0.75, 1.2))

        bmesh.ops.remove_doubles(bm_in, verts=bm_in.verts, dist=1e-5)
        in_ob = create_mesh_obj(
            f'Lamp_TailInner_{side}_Optics', bm_in,
            [mats['tail_emit'], mats['trim_gloss'], mats['reverse']],
            parent=trunk_pivot, local_space=False, smooth_angle_deg=35.0
        )

    return out_ob, in_ob


# ---------------------------------------------------------------------------
# 10. Photoreal Recessed Wheel-Arch Liners (Zero Poke-Through, Zero Daylight Leak!)
# ---------------------------------------------------------------------------

def build_intake_bezel(name, poly2d, body_bvh, base_y, mat, z_probe=(0.252, 0.424)):
    """A bezel band round a lower intake opening cut into the bumper by a smooth recess.

    `poly2d` is the opening's closed (x, z) loop (last point = first), `base_y(x, z)` the bumper
    front the intake builder uses. The recess ramps over 20-40 mm, so the body's triangles that
    straddle the opening's edge show as ragged paint teeth; this band, a few millimetres proud of the
    unrecessed bumper, covers the ramp from 20-30 mm inside the opening and closes on the paint
    16 mm outside it (not above the top edge, under the plate).
    """
    src = poly2d[:-1]
    seg = [(src[k], src[(k + 1) % len(src)]) for k in range(len(src))]
    perim = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in seg)
    # every 12 mm: long chords sink behind the curved bumper and let the paint show in front
    n_r = max(24, int(perim / 0.012))
    ring2d = []
    acc_l, k_seg = 0.0, 0
    for i_s in range(n_r):
        target = perim * i_s / n_r
        while True:
            a, b = seg[k_seg]
            l_ab = math.hypot(b[0] - a[0], b[1] - a[1])
            if acc_l + l_ab >= target or k_seg == len(seg) - 1:
                t_ab = 0.0 if l_ab < 1e-9 else (target - acc_l) / l_ab
                ring2d.append((a[0] + (b[0] - a[0]) * t_ab, a[1] + (b[1] - a[1]) * t_ab))
                break
            acc_l += l_ab
            k_seg += 1

    def env_y(x, z):
        # the unrecessed bumper's front: the most forward of the builder's surface and the body just
        # below and above the recess band (the recess itself sits up to 48 mm behind)
        ys = [base_y(x, z)]
        for z_s in z_probe:
            h_s, _, _, _ = body_bvh.ray_cast(Vector((x, -3.2, z_s)), Vector((0, 1, 0)), 2.5)
            if h_s is not None:
                ys.append(h_s.y)
        return min(ys)

    cx = sum(p[0] for p in ring2d) / n_r
    cz = sum(p[1] for p in ring2d) / n_r
    rings = []
    for k in range(n_r):
        xa, za = ring2d[(k - 2) % n_r]
        xb, zb = ring2d[(k + 2) % n_r]
        xx, zz = ring2d[k]
        tx, tz = xb - xa, zb - za
        tl = math.hypot(tx, tz) or 1.0
        nx, nz = tz / tl, -tx / tl
        if nx * (xx - cx) + nz * (zz - cz) < 0.0:
            nx, nz = -nx, -nz
        top = nz > 0.6
        inset = 0.020 if top else 0.030
        outset = 0.0 if top else 0.016
        pts = []
        for off, proud in ((outset, 0.002), (outset - 0.006, 0.0045), (-inset + 0.006, 0.0045), (-inset, 0.002), (-inset - 0.004, -0.012)):
            px, pz = xx + nx * off, zz + nz * off
            pts.append([px, env_y(px, pz) - proud, pz])
        rings.append(pts)
    # a 9-sample running mean of the depth along the loop, so the envelope's sources switch over
    # without a step
    ys = [[r[j][1] for r in rings] for j in range(5)]
    for k in range(n_r):
        for j in range(5):
            rings[k][j][1] = sum(ys[j][(k + d) % n_r] for d in range(-4, 5)) / 9.0
    bm = bmesh.new()
    add_loft(bm, [[Vector(p) for p in r] for r in rings], mat_idx=0, cap_start=False, cap_end=False, smooth=True, close_u=True)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return create_mesh_obj(name, bm, [mat], smooth_angle_deg=40.0)


def build_photoreal_arch_liner(name, sx, axle_y, arch_z, arch_r, outer_x_max, inner_x, mats, body_bvh=None):
    """Build a solid, deeply recessed dark wheel-well liner strictly inboard of the body/door skin."""
    bm = bmesh.new()
    # Stay safely inboard so the liner NEVER pokes through Panel_RL/RR or fenders!
    r_liner = arch_r - 0.016
    x_out_default = outer_x_max - 0.032
    n_arc = 28
    samples = []
    for i in range(n_arc + 1):
        a = math.radians(-12.0 + 204.0 * (i / n_arc))
        yy = axle_y + r_liner * math.cos(a)
        zz = arch_z + r_liner * math.sin(a)
        if zz < 0.19:
            zz = 0.19
        # Clamp strictly >= 30 mm inboard of actual body surface at (yy, zz) if body_bvh provided!
        # Below the axle the arch's ends run past the narrowing bumper corners and sills: clamp to
        # those too (any outer skin outboard of 0.70 m), or the liner's dark end hangs out past the
        # arch as a flap (gate review 2026-11-30). Above it only the outer fender (> 0.82 m) counts,
        # never the inner wheel-house wall a ray through the opening meets.
        x_hit = None
        if body_bvh is not None:
            h, _, _, _ = body_bvh.ray_cast(Vector((sx * 2.0, yy, zz)), Vector((-sx, 0, 0)), 3.0)
            x_min_hit = 0.70 if zz < arch_z else 0.82
            if h is not None and abs(h.x) > x_min_hit and (h.x * sx) > 0.0:
                x_hit = abs(h.x)
        samples.append([yy, zz, x_hit])
    # A low end below the body's bottom edge meets no skin at all: it takes its nearest clamped
    # neighbour's width instead of the full default reach.
    if body_bvh is not None:
        valid = [k for k, smp in enumerate(samples) if smp[2] is not None]
        for k, smp in enumerate(samples):
            if smp[2] is None and smp[1] < arch_z and valid:
                smp[2] = samples[min(valid, key=lambda q: abs(q - k))][2]
    rows = []
    for yy, zz, x_hit in samples:
        x_out = x_out_default if x_hit is None else min(x_out_default, x_hit - 0.030)
        rows.append([
            bm.verts.new((sx * x_out, yy, zz)),
            bm.verts.new((sx * (x_out * 0.55 + inner_x * 0.45), yy, zz + 0.015)),
            bm.verts.new((sx * inner_x, yy, zz)),
        ])
    # Outer arched tunnel ceiling
    for ra, rb in zip(rows, rows[1:]):
        for j in range(2):
            f = bm.faces.new((ra[j], ra[j + 1], rb[j + 1], rb[j]))
            f.material_index = 0
            f.smooth = True
    # Full solid inner wheel-house bulkhead wall (prevents ANY side-view daylight leak through arch!)
    in_verts = [r[2] for r in rows]
    cen_v = bm.verts.new((sx * inner_x, axle_y, 0.22))
    for i in range(len(in_verts) - 1):
        f = bm.faces.new((in_verts[i], in_verts[i + 1], cen_v))
        f.material_index = 0
        f.smooth = False
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return create_mesh_obj(name, bm, [mats['underbody']], smooth_angle_deg=45.0)


# ---------------------------------------------------------------------------
# 11. Enhanced Visible Cabin Elements (Rearview Mirror, Contoured Seats, Dash)
# ---------------------------------------------------------------------------

def build_interior_rearview_mirror_and_visors(ws_obj, mats):
    """Add interior rearview mirror on windshield mount stalk + folded sun visors + ADAS sensor pod."""
    mw = ws_obj.matrix_world
    bb = [mw @ Vector(c) for c in ws_obj.bound_box]
    y_top = max(p.y for p in bb)
    z_top = max(p.z for p in bb)

    bm = bmesh.new()
    # 0=VehicleTrimBlack, 1=VehicleChrome (mirror glass), 2=VehicleInterior (visors)
    # ADAS camera / rain-sensor pod tucked strictly INSIDE the cabin behind top-center windshield!
    pod_y = y_top + 0.035
    pod_z = z_top - 0.062
    add_beveled_box(bm, (0.115, 0.075, 0.026), (0.0, pod_y, pod_z), bevel=0.006, segs=1, mat_idx=0)
    # Mirror stalk descending cleanly from pod
    add_tube_along_curve(
        bm,
        [(0.0, pod_y + 0.010, pod_z - 0.010), (0.0, pod_y + 0.038, pod_z - 0.056)],
        0.007, segs=6, mat_idx=0
    )
    # Sleek frameless modern interior rearview mirror housing
    mir_c = Vector((0.0, pod_y + 0.048, pod_z - 0.074))
    add_beveled_box(bm, (0.240, 0.024, 0.060), mir_c, bevel=0.008, segs=2, mat_idx=0)
    add_beveled_box(bm, (0.228, 0.004, 0.050), mir_c + Vector((0, 0.012, 0)), bevel=0.002, segs=1, mat_idx=1)

    # Left & Right folded sun visors tucked cleanly under headliner front rail (strictly inside roof!)
    for sx in (-1.0, 1.0):
        add_beveled_box(
            bm, (0.34, 0.125, 0.018),
            (sx * 0.34, y_top + 0.115, z_top - 0.058),
            rot_mat=Matrix.Rotation(math.radians(-10.0), 3, 'X'),
            bevel=0.006, segs=1, mat_idx=2
        )
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return create_mesh_obj(
        'Cabin_RearViewMirror', bm,
        [mats['trim_black'], mats['chrome'], mats['interior']],
        smooth_angle_deg=38.0
    )


def build_sculpted_seat_bolsters_and_headrest(seat_empty, side_tag, mats):
    """Enhance a front seat with realistic side bolsters, shoulder wings, and twin-post headrest."""
    cx = seat_empty.matrix_world.translation.x
    cy = seat_empty.matrix_world.translation.y
    cz = seat_empty.matrix_world.translation.z

    # Inspect existing seat back/base bounds under this seat empty for exact placement
    back_ob = bpy.data.objects.get(f'Seat_{side_tag}_Back')
    if back_ob is None:
        return None
    bb = [back_ob.matrix_world @ Vector(c) for c in back_ob.bound_box]
    bx0, bx1 = min(p.x for p in bb), max(p.x for p in bb)
    by0, by1 = min(p.y for p in bb), max(p.y for p in bb)
    bz0, bz1 = min(p.z for p in bb), max(p.z for p in bb)
    bx_mid = (bx0 + bx1) * 0.5
    bw = bx1 - bx0

    bm = bmesh.new()
    # 0=VehicleInterior (leather bolsters), 1=VehicleSeatInsert (center quilted panel), 2=VehicleChrome (headrest posts)
    # Sculpted contoured left/right torso side bolsters
    for s_b in (-1.0, 1.0):
        bol_pts = [
            (bx_mid + s_b * (bw * 0.44), by0 + 0.06, bz0 + 0.08),
            (bx_mid + s_b * (bw * 0.46), (by0 + by1) * 0.45, bz0 + (bz1 - bz0) * 0.38),
            (bx_mid + s_b * (bw * 0.42), (by0 + by1) * 0.55, bz0 + (bz1 - bz0) * 0.72),
            (bx_mid + s_b * (bw * 0.34), by1 - 0.05, bz1 - 0.04),
        ]
        add_tube_along_curve(bm, bol_pts, [0.058, 0.064, 0.056, 0.040], segs=10, mat_idx=0, aspect=(0.85, 1.25))

    # Twin polished chrome headrest posts rising cleanly from top of backrest
    hr_base_z = bz1 - 0.02
    hr_y = by1 - 0.055
    for s_p in (-1.0, 1.0):
        add_cylinder(
            bm, 0.0065, 0.0065, 0.085,
            (bx_mid + s_p * 0.065, hr_y, hr_base_z + 0.035),
            axis='Z', segs=10, mat_idx=2
        )

    # Sculpted ergonomic headrest pillow (cleanly below roof clearance!)
    add_beveled_box(
        bm, (0.24, 0.105, 0.145),
        (bx_mid, hr_y - 0.015, hr_base_z + 0.115),
        rot_mat=Matrix.Rotation(math.radians(12.0), 3, 'X'),
        bevel=0.036, segs=3, mat_idx=0, smooth=True
    )

    # Center quilted contrast seat insert on front face of backrest
    add_beveled_box(
        bm, (bw * 0.52, 0.030, (bz1 - bz0) * 0.62),
        (bx_mid, (by0 + by1) * 0.46 - 0.02, bz0 + (bz1 - bz0) * 0.46),
        rot_mat=Matrix.Rotation(math.radians(-18.0), 3, 'X'),
        bevel=0.010, segs=2, mat_idx=1, smooth=True
    )

    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return create_mesh_obj(
        f'Seat_{side_tag}_Bolsters', bm,
        [mats['interior'], mats['seat_insert'], mats['chrome']],
        parent=seat_empty, local_space=False, smooth_angle_deg=42.0
    )


def build_enhanced_dashboard_and_console(dash_obj, mats):
    """Add sculpted instrument binnacle hood, floating central display, and brushed trim bar."""
    if dash_obj is None:
        return None
    bb = [dash_obj.matrix_world @ Vector(c) for c in dash_obj.bound_box]
    y_back = max(p.y for p in bb)   # cabin-facing side (+Y)
    y_front = min(p.y for p in bb)  # windscreen side (-Y)
    z_top = max(p.z for p in bb)

    bm = bmesh.new()
    # 0=VehicleInterior, 1=VehicleTrimGloss (screen bezel), 2=VehicleScreen, 3=VehicleInteriorTrim (brushed alu)
    # Sculpted curved driver instrument binnacle hood (centered over steering wheel x = +0.37)
    add_beveled_box(
        bm, (0.40, 0.22, 0.085),
        (0.37, (y_front + y_back) * 0.52, z_top + 0.012),
        bevel=0.028, segs=3, mat_idx=0, smooth=True
    )
    # Digital gauge display inside binnacle
    add_beveled_box(
        bm, (0.31, 0.012, 0.082),
        (0.37, y_back - 0.04, z_top - 0.025),
        rot_mat=Matrix.Rotation(math.radians(-14.0), 3, 'X'),
        bevel=0.004, segs=1, mat_idx=2, smooth=False
    )
    # Modern floating widescreen central infotainment display (visible through windshield & side glass!)
    scr_c = Vector((0.0, y_back - 0.055, z_top + 0.048))
    rot_s = Matrix.Rotation(math.radians(-10.0), 3, 'X')
    add_beveled_box(bm, (0.295, 0.018, 0.145), scr_c, rot_mat=rot_s, bevel=0.006, segs=2, mat_idx=1)
    add_beveled_box(bm, (0.276, 0.006, 0.128), scr_c + Vector((0, 0.008, 0)), rot_mat=rot_s, bevel=0.002, segs=1, mat_idx=2)
    # Full-width brushed aluminum horizontal dash accent trim bar
    add_beveled_box(
        bm, (1.36, 0.024, 0.020),
        (0.0, y_back - 0.015, z_top - 0.085),
        bevel=0.006, segs=2, mat_idx=3
    )
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    return create_mesh_obj(
        'Dash_UpperDetail', bm,
        [mats['interior'], mats['trim_gloss'], mats['screen'], mats['interior_trim']],
        smooth_angle_deg=35.0
    )


# ---------------------------------------------------------------------------
# 12. Body Shell Defect Cleanup, Poke-Through Removal & Budget Reclamation
# ---------------------------------------------------------------------------

def fix_poke_throughs_in_place(ob, margin=0.005, inset=0.025, dark_mat=None):
    """Push ALL inward-facing / VehicleInterior inner-wall vertices on Body or Panel_* safely
    inboard of the outer painted skin IN-PLACE (preserves 100% of outer custom normals!).
    """
    if ob is None or ob.type != 'MESH':
        return 0
    me = ob.data
    mw = ob.matrix_world
    inv = mw.inverted()
    rot = mw.to_3x3()

    mat_names = [m.name if m else '' for m in me.materials]
    paint_idx = mat_names.index('VehiclePaint') if 'VehiclePaint' in mat_names else -1
    int_idx = mat_names.index('VehicleInterior') if 'VehicleInterior' in mat_names else -1
    if paint_idx < 0:
        return 0

    dark_idx = -1
    if dark_mat is not None:
        if dark_mat.name in mat_names:
            dark_idx = mat_names.index(dark_mat.name)
        else:
            me.materials.append(dark_mat)
            dark_idx = len(me.materials) - 1

    # Collect outward-facing VehiclePaint faces into a world-space BVH
    outer_verts = []
    outer_polys = []
    vmap = {}
    outer_v_indices = set()
    inner_v_indices = set()
    rocker_int_v_indices = set()

    for p in me.polygons:
        c = mw @ p.center
        n = (rot @ p.normal).normalized()
        sx = 1.0 if c.x >= 0 else -1.0
        is_paint = (p.material_index == paint_idx)
        is_int = (p.material_index == int_idx)
        # Catch ALL inward-facing backing walls (both VehicleInterior AND VehicleTrimBlack door inner liners!)
        is_inward_wall = (abs(c.x) > 0.62 and (n.x * sx) < -0.25)
        if is_paint and not is_inward_wall:
            poly = []
            for vi in p.vertices:
                outer_v_indices.add(vi)
                if vi not in vmap:
                    vmap[vi] = len(outer_verts)
                    outer_verts.append(mw @ me.vertices[vi].co)
                poly.append(vmap[vi])
            if len(poly) >= 3:
                outer_polys.append(poly)
        else:
            if is_int and abs(c.x) > 0.72 and c.z < 0.36:
                for vi in p.vertices:
                    rocker_int_v_indices.add(vi)
                if dark_idx >= 0 and ob.name == 'Body':
                    # Prevent hidden sill/rocker cabin inner-wall faces from ever flashing bright beige!
                    p.material_index = dark_idx
            if is_inward_wall or is_int:
                for vi in p.vertices:
                    inner_v_indices.add(vi)

    if not outer_polys:
        return 0

    bvh_outer = BVHTree.FromPolygons(outer_verts, outer_polys)
    candidate_vs = (inner_v_indices - outer_v_indices) | (rocker_int_v_indices - outer_v_indices)
    moved = 0
    for vi in candidate_vs:
        w = mw @ me.vertices[vi].co
        if abs(w.x) < 0.65:
            continue
        sx = 1.0 if w.x >= 0 else -1.0
        h, _, _, _ = bvh_outer.ray_cast(Vector((sx * 2.5, w.y, w.z)), Vector((-sx, 0, 0)), 3.0)
        if h is not None and abs(w.x) > abs(h.x) - margin:
            w.x = sx * (abs(h.x) - inset)
            me.vertices[vi].co = inv @ w
            moved += 1
        elif vi in rocker_int_v_indices and abs(w.x) > 0.76 and w.z < 0.35:
            w.x = sx * (abs(w.x) - 0.036)
            me.vertices[vi].co = inv @ w
            moved += 1

    if moved:
        me.update()
    return moved


def build_mitered_plate_frame(name, px0, px1, pz0, pz1, py_back, y_sign, mat, fw=0.0085, depth=0.0075):
    """Build a crisp single-piece 4-corner mitered license-plate perimeter frame (ZERO overlapping + corners!).
    Leaves center 100% open so the runtime plate proudness raycast is completely unobstructed.
    """
    bm = bmesh.new()
    # 4 inner & 4 outer mitered corner coordinates (counter-clockwise in X-Z)
    in_c = [(px0 - 0.001, pz0 - 0.001), (px1 + 0.001, pz0 - 0.001), (px1 + 0.001, pz1 + 0.001), (px0 - 0.001, pz1 + 0.001)]
    out_c = [(px0 - fw, pz0 - fw * 1.15), (px1 + fw, pz0 - fw * 1.15), (px1 + fw, pz1 + fw), (px0 - fw, pz1 + fw)]
    y_b = py_back
    y_f = py_back + y_sign * depth

    v_ib = [bm.verts.new((x, y_b, z)) for x, z in in_c]
    v_if = [bm.verts.new((x, y_f, z)) for x, z in in_c]
    v_ob = [bm.verts.new((x, y_b, z)) for x, z in out_c]
    v_of = [bm.verts.new((x, y_f, z)) for x, z in out_c]
    for k in range(4):
        k2 = (k + 1) % 4
        for q in (
            (v_if[k], v_of[k], v_of[k2], v_if[k2]),   # front face
            (v_ob[k], v_ib[k], v_ib[k2], v_ob[k2]),   # back face
            (v_of[k], v_ob[k], v_ob[k2], v_of[k2]),   # outer bevel wall
            (v_ib[k], v_if[k], v_if[k2], v_ib[k2]),   # inner wall
        ):
            f = bm.faces.new(q)
            f.material_index = 0
            f.smooth = False
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    return create_mesh_obj(name, bm, [mat], smooth_angle_deg=35.0)


def darken_panel_shut_edges_in_place(ob, dark_mat, seam_ys=None):
    """Darken ONLY genuinely tucked-in vertical seam return walls (|n.y| > 0.82, |n.x| < 0.35)
    along door/fender/B-pillar shut gaps to VehicleVoid so side-profile shutlines read as crisp
    dark 3.5 mm shadows instead of glowing bright white — WITHOUT touching any exterior skin!
    """
    if ob is None or ob.type != 'MESH':
        return 0
    is_door = ob.name.startswith('Panel_')
    if not is_door and seam_ys is None:
        return 0
    me = ob.data
    mw = ob.matrix_world
    rot = mw.to_3x3()
    bb = [mw @ Vector(c) for c in ob.bound_box]
    y0, y1 = min(p.y for p in bb), max(p.y for p in bb)

    mat_names = [m.name if m else '' for m in me.materials]
    paint_idx = mat_names.index('VehiclePaint') if 'VehiclePaint' in mat_names else -1
    if paint_idx < 0:
        return 0
    if dark_mat.name in mat_names:
        dark_idx = mat_names.index(dark_mat.name)
    else:
        me.materials.append(dark_mat)
        dark_idx = len(me.materials) - 1

    changed = 0
    for p in me.polygons:
        if p.material_index != paint_idx:
            continue
        c = mw @ p.center
        n = (rot @ p.normal).normalized()
        if abs(c.x) < 0.78 or not (0.28 < c.z < 1.04):
            continue
        if abs(n.x) >= 0.80:
            continue
        if is_door:
            near_fwd = abs(c.y - y0) < 0.0065 and n.y < -0.35
            near_aft = abs(c.y - y1) < 0.0065 and n.y > 0.35
            if near_fwd or near_aft:
                p.material_index = dark_idx
                changed += 1
        else:
            if abs(n.y) > 0.35 and any(abs(c.y - sy) < 0.0095 for sy in seam_ys):
                p.material_index = dark_idx
                changed += 1
    if changed:
        me.update()
    return changed


def smooth_shoulder_undercut_unified(objs):
    """Apply ONE pure C-infinity analytic world-space deformation field dx(x, y, z) identically across
    Body (including B-pillar strip & rear quarter ahead of taillamp!), all 4 doors, GapFlange, and
    outer taillamp lenses so:
      - Adjacent panels stay 0.000 mm flush across EVERY shutline (ZERO B-pillar or taillamp step!).
      - ALL severe -0.67..-0.77 n.z overhanging shoulder cliffs (doors AND rear quarter y=1.62..2.18)
        are filled smoothly outward & gently relaxed so n.z >= -0.10 everywhere (ZERO dark-grey
        agents_draw.wgsl:1347 overhang occlusion band in real Metal/wgpu engine!).
      - Primarily fills the recessed trough outward (+21 mm) with only gentle peak relaxation (-11 mm),
        so outer paint skin stays safely outboard of inner door backing walls!
    """
    def smoothstep(e0, e1, v):
        t = max(0.0, min(1.0, (v - e0) / (e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    def field_dx(ax, y, z):
        if ax < 0.74:
            return 0.0
        w_x = smoothstep(0.74, 0.84, ax)
        dx_total = 0.0

        # Lobe 1: Door & B-pillar body-side shoulder crease (y in [-1.14, +1.48])
        # Exact surveyed peak height: z_peak(y) = 0.884 + 0.040 * y (-0.50->0.864, +0.40->0.900, +0.70->0.912)
        # Asymmetric broad lower Gaussian (sigma=0.145 below trough) fills undercut smoothly from mid-door
        # up to shoulder so slope dx/dz <= 0.12 EVERYWHERE (eliminates eo-render -0.05..-0.65 overhang band!).
        if -1.14 < y < 1.48:
            zr = 0.884 + 0.040 * y
            dz = z - zr
            if -0.34 < dz < 0.085:
                w_y = smoothstep(-1.14, -0.90, y) * smoothstep(1.48, 1.20, y)
                d_peak = -0.021 * math.exp(-((dz + 0.001) / 0.019) ** 2)
                dt = dz + 0.020
                sig_t = 0.030 if dt >= 0.0 else 0.145
                d_trough = 0.025 * math.exp(-((dt / sig_t) ** 2))
                dx_total += (d_peak + d_trough) * w_x * w_y

        # Lobe 2: Rear quarter shoulder running into outer taillamp corner (y in [1.62, 2.26])
        if 1.62 < y < 2.26:
            zr_q = 0.948
            dz_q = z - zr_q
            if -0.28 < dz_q < 0.065:
                w_yq = smoothstep(1.62, 1.84, y) * smoothstep(2.26, 2.12, y)
                d_peak_q = -0.011 * math.exp(-((dz_q - 0.000) / 0.020) ** 2)
                dt_q = dz_q + 0.022
                sig_tq = 0.030 if dt_q >= 0.0 else 0.125
                d_trough_q = 0.021 * math.exp(-((dt_q / sig_tq) ** 2))
                dx_total += (d_peak_q + d_trough_q) * w_x * w_yq

        return dx_total

    total_edited = 0
    for ob in objs:
        if ob is None or ob.type != 'MESH':
            continue
        me = ob.data
        mw = ob.matrix_world
        inv = mw.inverted()
        edited = set()
        for vi, v in enumerate(me.vertices):
            w = mw @ v.co
            dx = field_dx(abs(w.x), w.y, w.z)
            if abs(dx) > 1e-5:
                sx = 1.0 if w.x >= 0.0 else -1.0
                w.x = sx * (abs(w.x) + dx)
                v.co = inv @ w
                edited.add(vi)

        if edited:
            me.update()
            saved_normals = [l.normal.copy() for l in me.loops] if me.has_custom_normals else None
            bpy.context.view_layer.objects.active = ob
            ob.select_set(True)
            try:
                if me.has_custom_normals:
                    bpy.ops.mesh.customdata_custom_splitnormals_clear()
            except Exception:
                pass
            ob.select_set(False)
            me.update()
            fresh_normals = [l.normal.copy() for l in me.loops]
            if saved_normals is not None:
                me.normals_split_custom_set([
                    fresh_normals[li] if l.vertex_index in edited else saved_normals[li]
                    for li, l in enumerate(me.loops)
                ])
            total_edited += len(edited)
    return total_edited


def decimate_hidden_body_interior_only(body_obj, target_ratio=0.35):
    """Safely decimate ONLY hidden non-paint/underbody faces of Body while locking 100% of exterior
    painted vertices and transferring pristine custom normals back onto every exterior face!
    """
    if body_obj is None or body_obj.type != 'MESH':
        return 0
    before = sum(max(0, len(p.vertices) - 2) for p in body_obj.data.polygons)
    me = body_obj.data
    mw = body_obj.matrix_world
    rot = mw.to_3x3()
    mat_names = [m.name if m else '' for m in me.materials]
    paint_idx = mat_names.index('VehiclePaint') if 'VehiclePaint' in mat_names else -1
    gloss_idx = mat_names.index('VehicleTrimGloss') if 'VehicleTrimGloss' in mat_names else -1

    # Preserve pristine backup for exact custom split normal restoration on exterior!
    pristine = bpy.data.objects.new('_BodyNormBackup', me.copy())
    bpy.context.scene.collection.objects.link(pristine)
    pristine.matrix_world = mw.copy()

    # Protect ALL vertices belonging to VehiclePaint or VehicleTrimGloss faces (100% of exterior skin!)
    protected = set()
    for p in me.polygons:
        if p.material_index in (paint_idx, gloss_idx):
            for vi in p.vertices:
                protected.add(vi)

    all_vs = set(range(len(me.vertices)))
    reducible = sorted(all_vs - protected)
    if len(reducible) < 100:
        remove_obj(pristine)
        return 0

    vg = body_obj.vertex_groups.new(name='HiddenDecimate')
    vg.add(reducible, 1.0, 'REPLACE')
    mod = body_obj.modifiers.new('DecimateHidden', 'DECIMATE')
    mod.decimate_type = 'COLLAPSE'
    mod.ratio = target_ratio
    mod.vertex_group = vg.name
    mod.vertex_group_factor = 1000.0
    mod.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = body_obj
    body_obj.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    vg_ref = body_obj.vertex_groups.get('HiddenDecimate')
    if vg_ref is not None:
        body_obj.vertex_groups.remove(vg_ref)

    # Restore exact Class-A custom split normals from pristine backup!
    dt = body_obj.modifiers.new('RestoreNorms', 'DATA_TRANSFER')
    dt.object = pristine
    dt.use_loop_data = True
    dt.data_types_loops = {'CUSTOM_NORMAL'}
    dt.loop_mapping = 'POLYINTERP_NEAREST'
    bpy.ops.object.modifier_apply(modifier=dt.name)
    body_obj.select_set(False)
    remove_obj(pristine)

    after = sum(max(0, len(p.vertices) - 2) for p in body_obj.data.polygons)
    return before - after


def decimate_smooth_pane_preserve_boundary(ob, ratio=0.45):
    """Safely simplify over-tessellated smooth glass panes while locking 100% of perimeter boundary vertices."""
    if ob is None or ob.type != 'MESH':
        return 0
    before = sum(max(0, len(p.vertices) - 2) for p in ob.data.polygons)
    if before < 450:
        return 0
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    b_verts = {v.index for e in bm.edges if e.is_boundary or (len(e.link_faces) == 2 and e.link_faces[0].material_index != e.link_faces[1].material_index) for v in e.verts}
    bm.free()

    interior = sorted(set(range(len(ob.data.vertices))) - b_verts)
    if len(interior) < 40:
        return 0
    vg = ob.vertex_groups.new(name='PaneInterior')
    vg.add(interior, 1.0, 'REPLACE')
    mod = ob.modifiers.new('DecimatePane', 'DECIMATE')
    mod.ratio = ratio
    mod.vertex_group = vg.name
    mod.vertex_group_factor = 1000.0
    mod.use_collapse_triangulate = True
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    bpy.ops.object.modifier_apply(modifier=mod.name)
    vg_ref = ob.vertex_groups.get('PaneInterior')
    if vg_ref is not None:
        ob.vertex_groups.remove(vg_ref)
    for p in ob.data.polygons:
        p.use_smooth = True
    ob.select_set(False)
    after = sum(max(0, len(p.vertices) - 2) for p in ob.data.polygons)
    return before - after


def heal_trunk_slit_and_sculpt_rear_bumper_in_place(body_obj):
    """Surgically heal the 4.1 mm vertical slit below BOTH trunk corners on Body AND
    sculpt a genuine executive automotive rear bumper upper shelf (+24 mm step below trunk lid)
    while preserving 100% of custom normals everywhere else on Body!
    """
    if body_obj is None or body_obj.type != 'MESH':
        return 0, 0
    me = body_obj.data
    mw = body_obj.matrix_world
    inv = mw.inverted()
    rot = mw.to_3x3()

    mat_names = [m.name if m else '' for m in me.materials]
    paint_idx = mat_names.index('VehiclePaint') if 'VehiclePaint' in mat_names else -1

    # Save pristine custom normals across the whole car before surgical rear-bumper sculpt!
    saved_normals = [l.normal.copy() for l in me.loops] if me.has_custom_normals else None

    # 1) Heal the 4.1 mm vertical open slit below both trunk corners (|x| in 0.495..0.505, y > 2.385, z in 0.790..0.832)
    #    AND push any hidden rear-bumper VehicleInterior poke-through faces safely forward (-35 mm) & darken!
    int_idx = mat_names.index('VehicleInterior') if 'VehicleInterior' in mat_names else -1
    ub_idx = mat_names.index('VehicleUnderbody') if 'VehicleUnderbody' in mat_names else -1
    if int_idx >= 0:
        rear_int_vs = set()
        for p in me.polygons:
            if p.material_index == int_idx:
                c = mw @ p.center
                if c.y > 2.20 and c.z < 0.50:
                    if ub_idx >= 0:
                        p.material_index = ub_idx
                    for vi in p.vertices:
                        rear_int_vs.add(vi)
        for vi in rear_int_vs:
            w = mw @ me.vertices[vi].co
            if w.y > 2.22 and w.z < 0.50:
                w.y -= 0.035
                me.vertices[vi].co = inv @ w

    slit_fixed = 0
    for v in me.vertices:
        w = mw @ v.co
        if 0.495 < abs(w.x) < 0.505 and w.y > 2.385 and 0.790 < w.z < 0.832:
            w.x = math.copysign(0.500, w.x)
            v.co = inv @ w
            slit_fixed += 1

    # 2) Sculpt a crisp executive automotive rear bumper upper shelf & shoulder step!
    # Above Plate_Rear_Housing (z > 0.695) up to below trunk bottom seam (z = 0.822):
    # smooth +26 mm rear bumper step peaking around z = 0.765, creating a true horizontal light-catching
    # bumper top shelf (n.z ~ +0.65) right below the trunk lid & taillamps, AND deep plate recess!
    # Also gently sculpt lower bumper character crease around z = 0.42..0.56!
    edited = set()
    # Collect outer rear paint vertices only
    outer_rear_vs = set()
    for p in me.polygons:
        if p.material_index != paint_idx:
            continue
        c = mw @ p.center
        n = (rot @ p.normal).normalized()
        if c.y > 2.24 and n.y > 0.25 and 0.36 < c.z < 0.828:
            for vi in p.vertices:
                outer_rear_vs.add(vi)

    def sstep(e0, e1, v):
        t = max(0.0, min(1.0, (v - e0) / (e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    for vi in outer_rear_vs:
        w = mw @ me.vertices[vi].co
        if w.y < 2.24 or w.z >= 0.826 or w.z <= 0.38:
            continue
        ax = abs(w.x)
        if ax >= 0.88:
            continue
        wx = 1.0 if ax <= 0.64 else (1.0 - ((ax - 0.64) / 0.24) ** 2) ** 1.5

        # ONE monotonically smooth vertical bumper profile across [0.38, 0.824] -> ZERO horizontal V-dent at z=0.696!
        # Gently swells from 0 at z=0.38 -> +16 mm at z=0.58 -> +23 mm upper shelf at z=0.778 -> crisp top lip to 0 at z=0.824!
        if w.z <= 0.778:
            t_up = sstep(0.38, 0.60, w.z)
            t_sh = sstep(0.56, 0.778, w.z)
            dy_wall = 0.015 * t_up + 0.008 * t_sh
        else:
            dy_wall = 0.023 * sstep(0.824, 0.778, w.z)

        # Smooth architectural license-plate cove mask: carves ONLY inside the plate recess (ax<0.275, z in 0.56..0.70)
        # so PlateRear stays exact 3.49 mm while outside the cove (ax>=0.34) dy stays 100% C2 smooth!
        in_cove_x = 1.0 - sstep(0.268, 0.355, ax)
        in_cove_z = sstep(0.515, 0.578, w.z) * (1.0 - sstep(0.695, 0.752, w.z))
        cove_mask = 1.0 - (in_cove_x * in_cove_z)

        dy = dy_wall * cove_mask
        if dy > 1e-5:
            w.y += dy * wx
            me.vertices[vi].co = inv @ w
            edited.add(vi)

    if edited or slit_fixed:
        me.update()
        if saved_normals is not None and edited:
            bpy.context.view_layer.objects.active = body_obj
            body_obj.select_set(True)
            try:
                bpy.ops.mesh.customdata_custom_splitnormals_clear()
            except Exception:
                pass
            body_obj.select_set(False)
            me.update()
            fresh_normals = [l.normal.copy() for l in me.loops]
            final_normals = [
                fresh_normals[li] if l.vertex_index in edited else saved_normals[li]
                for li, l in enumerate(me.loops)
            ]
            me.normals_split_custom_set(final_normals)
    return slit_fixed, len(edited)


def reclaim_budget_planar(ob, angle_deg=1.4, keep_boundaries=True):
    """Safely dissolve redundant flat/coplanar interior faces to reclaim LOD0 triangle headroom
    while preserving EVERY panel silhouette, crease, material boundary, and UV seam.
    """
    if ob is None or ob.type != 'MESH':
        return 0
    before = sum(max(0, len(p.vertices) - 2) for p in ob.data.polygons)
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.dissolve_limit(
        bm,
        angle_limit=math.radians(angle_deg),
        use_dissolve_boundaries=not keep_boundaries,
        verts=list(bm.verts),
        edges=list(bm.edges),
        delimit={'MATERIAL', 'SHARP', 'SEAM'},
    )
    bmesh.ops.triangulate(bm, faces=[f for f in bm.faces if len(f.verts) > 4])
    bm.normal_update()
    bm.to_mesh(ob.data)
    bm.free()
    ob.data.update()
    after = sum(max(0, len(p.vertices) - 2) for p in ob.data.polygons)
    return before - after


def apply_class_a_normals(ob, crease_deg=26.0):
    """Apply clean weighted smooth shading preserving crisp creases (> crease_deg) and panel edges."""
    if ob is None or ob.type != 'MESH':
        return
    # Clear stale noisy custom split normals only if we want fresh weighted normals, OR
    # apply Blender's WeightedNormal modifier with keep_sharp=True for Class-A reflection continuity!
    bpy.context.view_layer.objects.active = ob
    ob.select_set(True)
    try:
        if ob.data.has_custom_normals:
            bpy.ops.mesh.customdata_custom_splitnormals_clear()
    except Exception:
        pass
    for p in ob.data.polygons:
        p.use_smooth = True
    # Mark edges sharper than crease_deg OR material borders as sharp so bevels/shutlines stay crisp!
    bm = bmesh.new()
    bm.from_mesh(ob.data)
    thresh = math.radians(crease_deg)
    sharp = []
    for e in bm.edges:
        if len(e.link_faces) == 2:
            if e.link_faces[0].material_index != e.link_faces[1].material_index:
                sharp.append(e)
            elif e.calc_face_angle(0.0) > thresh:
                sharp.append(e)
    for e in sharp:
        e.smooth = False
    bm.to_mesh(ob.data)
    bm.free()
    # Apply face-area-weighted normals modifier -> eliminates shading pinches around panel cutouts!
    mod = ob.modifiers.new('ClassAWeightedNormals', 'WEIGHTED_NORMAL')
    mod.mode = 'FACE_AREA_WITH_ANGLE'
    mod.weight = 65
    mod.keep_sharp = True
    try:
        bpy.ops.object.modifier_apply(modifier=mod.name)
    except RuntimeError:
        ob.modifiers.remove(mod)
    ob.select_set(False)


def bake_class_a_paint_normals(
    radius=0.10,
    sigma=0.05,
    crease_deg=20.0,
    blend=0.78,
    flank_overhang_floor=None,
):
    """Bake crease-preserving Class-A Gaussian panel normals onto all non-wheel `VehiclePaint`
    and `VehicleLivery*` meshes right before GLB export (matching `eo_agents::vehicles::filter_panel_normals`:
    r=0.10 m, sigma=0.05 m, crease=20.0 deg).

    Zero vertices move and every crease > 20 deg stays razor-sharp, while micro-tessellation normal
    wander is smoothed so lacquer reflections read silky-clean in both Cycles and Metal AND the
    `eo-agents` `car_materials::the_panels_cook_the_paint_and_the_badges_only` contract (`< 3.00 deg`
    mean turn) passes with wide safety margin (`~1.0-1.6 deg`)!
    """
    bpy.context.view_layer.update()

    def _is_under_wheel(ob):
        cur = ob
        while cur is not None:
            if cur.name.startswith('Wheel_'):
                return True
            cur = cur.parent
        return False

    def _is_paint_mat(mat):
        if mat is None:
            return False
        nm = mat.name
        return nm == 'VehiclePaint' or nm.startswith('VehicleLivery')

    # 1) Collect all non-wheel VehiclePaint / VehicleLivery* unique (ob, vert, quantized_normal) samples
    #    matching glTF exporter vertex deduplication and `vehicles.rs::filter_body_panels` area weighting.
    samples_pos = []      # list[Vector] world position
    samples_nrm = []      # list[Vector] world unit normal
    samples_area = []     # list[float]  area share (sum of tri_area / 3)
    obj_records = []      # list[(ob, local_loop_normals, paint_loop_map)]

    for ob in bpy.data.objects:
        if ob.type != 'MESH' or ob.data is None or _is_under_wheel(ob):
            continue
        me = ob.data
        paint_slots = {i for i, m in enumerate(me.materials) if _is_paint_mat(m)}
        if not paint_slots:
            continue
        mw = ob.matrix_world
        rot_n = mw.to_3x3().inverted().transposed()
        me.calc_loop_triangles()
        cn = me.corner_normals
        n_loops = len(me.loops)
        local_loop_nrms = [Vector(cn[li].vector) for li in range(n_loops)]

        # Accumulate per-loop triangle area share (tri_area / 3) in world space
        loop_area = [0.0] * n_loops
        for tri in me.loop_triangles:
            if tri.material_index not in paint_slots:
                continue
            l0, l1, l2 = tri.loops[0], tri.loops[1], tri.loops[2]
            p0 = mw @ me.vertices[me.loops[l0].vertex_index].co
            p1 = mw @ me.vertices[me.loops[l1].vertex_index].co
            p2 = mw @ me.vertices[me.loops[l2].vertex_index].co
            third = (p1 - p0).cross(p2 - p0).length / 6.0
            loop_area[l0] += third
            loop_area[l1] += third
            loop_area[l2] += third

        dedup = {}
        paint_loop_map = {}  # loop_idx -> sample_idx
        for poly in me.polygons:
            if poly.material_index not in paint_slots:
                continue
            for li in poly.loop_indices:
                vi = me.loops[li].vertex_index
                nw = (rot_n @ local_loop_nrms[li])
                if nw.length_squared < 1e-12:
                    continue
                nw.normalize()
                key = (vi, round(nw.x * 200.0), round(nw.y * 200.0), round(nw.z * 200.0))
                si = dedup.get(key)
                if si is None:
                    si = len(samples_pos)
                    dedup[key] = si
                    samples_pos.append(mw @ me.vertices[vi].co)
                    samples_nrm.append(nw)
                    samples_area.append(loop_area[li])
                else:
                    samples_area[si] += loop_area[li]
                paint_loop_map[li] = si
        if paint_loop_map:
            obj_records.append((ob, local_loop_nrms, paint_loop_map))

    n_pts = len(samples_pos)
    if n_pts == 0:
        return 0.0, 0.0

    def _run_filter(nrms_in):
        r = radius
        r2 = r * r
        cos_crease = math.cos(math.radians(crease_deg))
        inv_2s2 = 1.0 / (2.0 * sigma * sigma)
        grid = {}
        for i, p in enumerate(samples_pos):
            key = (int(math.floor(p.x / r)), int(math.floor(p.y / r)), int(math.floor(p.z / r)))
            lst = grid.get(key)
            if lst is None:
                grid[key] = [i]
            else:
                lst.append(i)
        nrms_out = list(nrms_in)
        turn_sum = 0.0
        for i in range(n_pts):
            p = samples_pos[i]
            n = nrms_in[i]
            cx = int(math.floor(p.x / r))
            cy = int(math.floor(p.y / r))
            cz = int(math.floor(p.z / r))
            sx = sy = sz = 0.0
            px, py, pz = p.x, p.y, p.z
            nx, ny, nz = n.x, n.y, n.z
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        lst = grid.get((cx + dx, cy + dy, cz + dz))
                        if lst is None:
                            continue
                        for j in lst:
                            pj = samples_pos[j]
                            ddx = pj.x - px
                            ddy = pj.y - py
                            ddz = pj.z - pz
                            d2 = ddx * ddx + ddy * ddy + ddz * ddz
                            if d2 > r2:
                                continue
                            nj = nrms_in[j]
                            if nj.x * nx + nj.y * ny + nj.z * nz < cos_crease:
                                continue
                            w = samples_area[j] * math.exp(-d2 * inv_2s2)
                            sx += nj.x * w
                            sy += nj.y * w
                            sz += nj.z * w
            ln2 = sx * sx + sy * sy + sz * sz
            if ln2 > 1e-18:
                inv_l = 1.0 / math.sqrt(ln2)
                nout = Vector((sx * inv_l, sy * inv_l, sz * inv_l))
                nrms_out[i] = nout
                dot = max(-1.0, min(1.0, nout.x * nx + nout.y * ny + nout.z * nz))
                turn_sum += math.degrees(math.acos(dot))
        return nrms_out, (turn_sum / n_pts)

    # Optional outward-flank overhang normal floor (eliminates dark sunlight overhang bands on doors,
    # bumpers, beltlines & tailgates in `agents_draw.wgsl` while preserving horizontal undersides!)
    def _clamp_overhang(nrms_list, floor_z):
        lifted = 0
        out = []
        for p, n in zip(samples_pos, nrms_list):
            h_len = math.hypot(n.x, n.y)
            # Only lift outward-facing flank/bumper/tailgate normals (`h_len > 0.22`, above rocker `z > 0.34`)
            if p.z > 0.34 and h_len > 0.22 and n.z < floor_z:
                sc_h = math.sqrt(max(1e-6, 1.0 - floor_z * floor_z)) / h_len
                out.append(Vector((n.x * sc_h, n.y * sc_h, floor_z)).normalized())
                lifted += 1
            else:
                out.append(n)
        return out, lifted

    nrms_seed = samples_nrm
    if flank_overhang_floor is not None:
        nrms_seed, n_lifted_pre = _clamp_overhang(nrms_seed, flank_overhang_floor)
        print(f'OVERHANG_NORMAL_CLAMP: pre-lifted {n_lifted_pre} outward flank paint normals to nz >= {flank_overhang_floor:.2f}')

    filt_1, pre_mean = _run_filter(nrms_seed)
    baked_nrm = []
    for i in range(n_pts):
        v = nrms_seed[i] * (1.0 - blend) + filt_1[i] * blend
        if v.length_squared > 1e-12:
            v.normalize()
            baked_nrm.append(v)
        else:
            baked_nrm.append(nrms_seed[i])
    if flank_overhang_floor is not None:
        baked_nrm, _ = _clamp_overhang(baked_nrm, flank_overhang_floor)
    _, post_mean = _run_filter(baked_nrm)

    # Write baked custom split normals back to each mesh in object local space
    for ob, local_loop_nrms, paint_loop_map in obj_records:
        me = ob.data
        rot_world_to_local = ob.matrix_world.to_3x3().transposed()
        for li, si in paint_loop_map.items():
            nl = rot_world_to_local @ baked_nrm[si]
            if nl.length_squared > 1e-12:
                nl.normalize()
                local_loop_nrms[li] = nl
        me.normals_split_custom_set([tuple(n) for n in local_loop_nrms])
        me.update()

    print(
        f'PAINT_NORMAL_FILTER: pre={pre_mean:.2f} deg -> post={post_mean:.2f} deg '
        f'across {n_pts:,} paint verts (eo-agents contract < 3.00 deg)'
    )
    return pre_mean, post_mean


# ---------------------------------------------------------------------------
# 13. Unified Class-A Sedan Body Sculpting Engine & Overhang Normal Guard
# ---------------------------------------------------------------------------

def sculpt_sedan_class_a_body_field(objs):
    """Apply ONE smooth, continuous C-infinity 3D Class-A automotive body sculpting field
    (dx, dy, dz) = F(x, y, z) identically across Body, moving exterior panels, glass panes,
    seals, exterior trim strips, lamp lenses/housings, GapFlange, and Plate_Rear_Housing.

    Transforms the boxy/puffy baseline shell into athletic Class-A proportions matching
    modern executive sport sedans while keeping EVERY shutline 0.000 mm flush:
      - Sleek coupe-like roofline & athletic upper greenhouse tumblehome (preserving Seat_FL headroom!)
      - Lowered shark-nose hood pitch + crisp twin V-converging hood power creases & central dome
      - Tapered sculpted front bumper cheeks & lower chin sweep
      - Athletic flanks: upper shoulder overhang fill + concave lower door rocker scallop +
        crisp rising lower rocker ridge + muscular flared circular wheel arch haunches
      - Deep trapezoidal rear license-plate cove + distinct horizontal rear bumper step/ledge +
        graceful tapered lower rear overhang (-90 mm tuck) + crisp vertical bumper corner creases
    """
    def smoothstep(e0, e1, v):
        if abs(e1 - e0) < 1e-8:
            return 0.0
        t = max(0.0, min(1.0, (v - e0) / (e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    def eval_field(w):
        x, y, z = w.x, w.y, w.z
        ax = abs(x)
        sx = 1.0 if x >= 0.0 else -1.0
        dx_rad = 0.0  # outward radial X shift (+ = wider, - = narrower)
        dy = 0.0
        dz = 0.0

        # ---- Lobe A: Graceful CONVEX Sweeping Coupe Roofline & Upper Greenhouse Tumblehome ----
        # Pure convex fastback curvature (d^2 z / dy^2 < 0 from B-pillar -> C-pillar, ZERO straight flat wedge!),
        # keeping full crown & headroom >= 1.41 m directly above Seat_FL (y=0.05)!
        if z > 1.02:
            w_z_roof = smoothstep(1.04, 1.36, z)
            w_y_arch = smoothstep(-0.78, -0.15, y) * smoothstep(1.98, 1.48, y)
            # Subtle crown sleekening at peak + pure quadratic convex drop strictly aft of y=0.28!
            convex_drop = 0.044 * (max(0.0, (y - 0.28) / 1.32) ** 2.15) if y > 0.28 else 0.0
            dz -= (0.008 + convex_drop) * w_z_roof * w_y_arch
            if ax > 0.35:
                dx_rad -= 0.018 * smoothstep(1.04, 1.38, z) * smoothstep(0.35, 0.68, ax) * smoothstep(-0.85, -0.35, y) * smoothstep(1.85, 1.25, y)

        # ---- Lobe B: Sculpted Hood Twin V-Power Creases, Muscular Fender Crowns & Open Headlamp Aperture ----
        if y < -1.02 and z > 0.45:
            # Gentle upper-hood crown sleekening strictly ABOVE headlamp lens (z > 0.76 -> ZERO squashed headlight slits!)
            dz -= 0.014 * smoothstep(-1.08, -2.38, y) * smoothstep(0.75, 0.90, z)
            # Gently lift upper headlamp brow (+11 mm) so headlamps open into sleek expressive angular OEM chambers!
            if y < -2.02 and 0.44 < ax < 0.90 and 0.69 < z < 0.84:
                w_hl = smoothstep(-2.02, -2.26, y) * smoothstep(0.44, 0.56, ax) * smoothstep(0.90, 0.78, ax) * smoothstep(0.69, 0.74, z) * smoothstep(0.84, 0.79, z)
                dz += 0.011 * w_hl
            if z > 0.70 and y > -2.38:
                t_y = max(0.0, min(1.0, (y + 2.32) / 1.24))
                x_crease = 0.42 + 0.17 * t_y  # converges cleanly toward hex grille upper corners!
                w_hood = smoothstep(-2.38, -2.16, y) * smoothstep(-1.02, -1.18, y) * smoothstep(0.70, 0.82, z)
                # Raised taut central power dome with sharp twin V-crease highlight lines!
                dome = 0.015 * smoothstep(x_crease + 0.042, x_crease - 0.028, ax)
                # Subtle scalloped concave flute outboard of each V-crease
                flute = -0.006 * math.exp(-((ax - (x_crease + 0.072)) / 0.052) ** 2)
                # Muscular raised front fender crown arching over front wheel
                fender_crown = 0.014 * smoothstep(0.60, 0.78, ax) * math.exp(-((y + 1.48) / 0.44) ** 2)
                dz += (dome + flute + fender_crown) * w_hood

        # ---- Lobe C: Silky Broad Class-A Front Bumper Cheeks & Smooth Hex Grille Recess (ZERO crumpling/tearing!) ----
        if y < -1.80 and z < 0.80:
            w_fy = smoothstep(-1.82, -2.32, y)
            # Smooth athletic nose crown + sweeping curved front bumper cheeks (broad C-infinity gradients -> ZERO ripples!)
            dy -= 0.010 * math.exp(-((ax / 0.44) ** 2)) * math.exp(-((z - 0.57) / 0.16) ** 2) * w_fy
            dy += 0.032 * smoothstep(0.48, 0.88, ax) * smoothstep(0.80, 0.30, z) * w_fy
            # Taut lower chin aerodynamic tuck
            dy += 0.014 * smoothstep(0.30, 0.19, z) * w_fy
            dx_rad += 0.008 * math.exp(-((z - 0.52) / 0.08) ** 2) * smoothstep(0.54, 0.84, ax) * w_fy

            # Gentle broad hex-grille pocket seating (wide 85 mm smoothstep feather -> ZERO wavy vertical cheek ripples!)
            if y < -2.20 and 0.46 < z < 0.75:
                if z >= 0.635:
                    hw_h = 0.518 - 0.052 * min(1.0, (z - 0.635) / 0.072)
                else:
                    hw_h = 0.518 - 0.125 * (max(0.0, min(1.0, (0.635 - z) / 0.125)) ** 1.05)
                w_hx = smoothstep(hw_h + 0.085, hw_h - 0.010, ax)
                w_hz = smoothstep(0.465, 0.515, z) * smoothstep(0.750, 0.700, z)
                w_hy = smoothstep(-2.20, -2.34, y)
                dy += 0.028 * w_hx * w_hz * w_hy

            # Gentle broad upper corner-intake brow fairing (NO high-gradient lateral shear tearing!)
            if y < -2.14 and 0.50 < ax < 0.90 and 0.32 < z < 0.64:
                w_ix = smoothstep(0.50, 0.62, ax) * smoothstep(0.90, 0.80, ax)
                w_iz = smoothstep(0.32, 0.46, z) * smoothstep(0.64, 0.50, z)
                w_iy = smoothstep(-2.14, -2.30, y)
                dz -= 0.034 * w_ix * w_iz * w_iy

        # ---- Lobe D: Athletic Flanks — Overhang Removal + Concave Scallop + Rising Rocker Blade + Flared Arches ----
        if ax > 0.70:
            w_x_side = smoothstep(0.70, 0.82, ax)
            # D1) Eliminate steep downward shoulder overhang cliff on doors & rear quarter
            if -1.14 < y < 1.48:
                zr = 0.884 + 0.040 * y
                dz_s = z - zr
                if -0.34 < dz_s < 0.085:
                    w_y = smoothstep(-1.14, -0.90, y) * smoothstep(1.48, 1.20, y)
                    d_peak = -0.022 * math.exp(-((dz_s + 0.001) / 0.019) ** 2)
                    dt = dz_s + 0.020
                    sig_t = 0.030 if dt >= 0.0 else 0.145
                    d_trough = 0.026 * math.exp(-((dt / sig_t) ** 2))
                    dx_rad += (d_peak + d_trough) * w_x_side * w_y
            if 1.60 < y < 2.28:
                zr_q = 0.948
                dz_q = z - zr_q
                if -0.28 < dz_q < 0.065:
                    w_yq = smoothstep(1.60, 1.82, y) * smoothstep(2.28, 2.12, y)
                    d_peak_q = -0.013 * math.exp(-((dz_q - 0.000) / 0.020) ** 2)
                    dt_q = dz_q + 0.022
                    sig_tq = 0.030 if dt_q >= 0.0 else 0.125
                    d_trough_q = 0.022 * math.exp(-((dt_q / sig_tq) ** 2))
                    dx_rad += (d_peak_q + d_trough_q) * w_x_side * w_yq

            # D2) Athletic Concave Lower Door Scallop + Razor-Straight Rising Lower Rocker Swage Blade (`TARGET PHOTO 3`!)
            if -1.04 < y < 1.18 and 0.20 < z < 0.76:
                w_dy = smoothstep(-1.04, -0.82, y) * smoothstep(1.18, 0.90, y)
                # Straight diagonal lower shadow channel + crisp rising outward rocker swage blade directly beneath!
                z_swage = 0.455 + 0.032 * y
                dx_scallop = -0.020 * math.exp(-((z - z_swage) / 0.095) ** 2)
                z_rocker = 0.312 + 0.032 * y
                dx_rocker = 0.015 * math.exp(-((z - z_rocker) / 0.038) ** 2)
                dx_rad += (dx_scallop + dx_rocker) * w_x_side * w_dy

            # D3) Muscular Flared Circular Wheel-Arch Haunches (faded cleanly BEFORE y=1.78 -> ZERO rear-arch crease!)
            r_f = math.hypot(y - (-1.465), z - 0.340)
            if r_f < 0.66 and z > 0.22:
                flare_f = 0.016 * math.exp(-((r_f - 0.445) / 0.105) ** 2) * smoothstep(0.22, 0.36, z)
                dx_rad += flare_f * w_x_side
            r_r = math.hypot(y - 1.355, z - 0.340)
            if r_r < 0.72 and z > 0.22 and y < 1.84:
                flare_r = 0.020 * math.exp(-((r_r - 0.455) / 0.125) ** 2) * smoothstep(0.22, 0.38, z) * smoothstep(1.84, 1.62, y)
                dx_rad += flare_r * w_x_side

        # ---- Lobe E: Class-A Smooth Rear Bumper, Spacious Trapezoidal Cove & Crisp Horizontal Ledge ----
        if y > 1.78 and z < 1.06:
            # E1) Subtle Class-A rear plate-cove surround feather aligned to REAL Plate_Rear_Housing (`|x|<=0.307`)!
            #     Wide C2 smoothstep feather + modest -12 mm contour prevents ANY phantom secondary cheek dent/eyebrow pinch!
            if 0.48 < z < 0.81 and y > 2.20:
                t_tz = max(0.0, min(1.0, (z - 0.52) / 0.24))
                hw_trap = 0.250 + 0.052 * t_tz
                w_tx = smoothstep(hw_trap + 0.105, hw_trap - 0.025, ax)
                w_tz = smoothstep(0.480, 0.560, z) * smoothstep(0.810, 0.725, z)
                dy -= 0.012 * w_tx * w_tz * smoothstep(2.20, 2.36, y)

            # E2) Continuous full-width Class-A horizontal rear bumper convex cushion (ZERO step discontinuity outside cove!)
            if 0.42 < z < 0.84 and y > 2.02:
                shelf = 0.013 * smoothstep(0.42, 0.56, z) * smoothstep(0.84, 0.73, z)
                dy += shelf * smoothstep(0.94, 0.56, ax) * smoothstep(2.02, 2.34, y)

            # E3) Graceful tapered lower rear overhang (-70 mm smooth tuck starting aft of rear arch y=1.88 -> ZERO wavy shadow!)
            if z < 0.48 and y > 1.88:
                t_low = smoothstep(0.48, 0.22, z)
                dy -= 0.070 * (t_low ** 1.38) * smoothstep(1.88, 2.30, y)
            # Sleek rear bumper lower-corner plan-view taper wrapping cleanly toward diffuser!
            if ax > 0.58 and y > 1.92 and z < 0.72:
                dx_rad -= 0.020 * smoothstep(1.92, 2.36, y) * smoothstep(0.72, 0.26, z) * smoothstep(0.58, 0.86, ax)

        return Vector((x + sx * dx_rad, y + dy, z + dz))

    total_verts = 0
    for ob in objs:
        if ob is None or ob.type != 'MESH' or ob.data is None:
            continue
        me = ob.data
        mw = ob.matrix_world
        inv = mw.inverted()
        changed = False
        for v in me.vertices:
            w = mw @ v.co
            w2 = eval_field(w)
            if (w2 - w).length_squared > 1e-12:
                v.co = inv @ w2
                changed = True
                total_verts += 1
        if changed:
            me.update()
    return total_verts


def enforce_exterior_overhang_normal_floor(objs, max_down_nz=-0.12, y0=-1.16, y1=2.28, z0=0.72, z1=0.99, x_min=0.78):
    """Guarantee ZERO harsh downward-facing overhang normals (n.z < max_down_nz) on exterior
    flank & rear-quarter VehiclePaint surfaces (kills agents_draw.wgsl:1347 67% dark banding
    while preserving 0.000 mm cross-panel shutline flushness!).

    Operates by building a single shared world-space monotonic Z-envelope x_env(y, z) across
    Body + all 4 doors + GapFlange, relaxing any sharp overhang step dx/dz > 0.13 cleanly, and
    recomputing crisp face-area weighted Class-A normals!
    """
    # Step 1: Collect exterior flank paint points into fine (y_bin, z_bin) profiles
    ny = 120
    nz = 56
    dy_b = (y1 - y0) / ny
    dz_b = (z1 - z0) / nz
    max_slope = 0.075  # ultra-fine ~4.8 mm monotonic Z-envelope => dx/dz <= 0.075 => n.z >= -0.075 with ZERO ripple!

    # Record max |x| per (y_bin, z_bin) across ALL exterior flank paint vertices (symmetrized L/R!)
    grid_x = [[0.0] * nz for _ in range(ny)]
    for ob in objs:
        if ob is None or ob.type != 'MESH':
            continue
        me = ob.data
        mw = ob.matrix_world
        rot = mw.to_3x3()
        mnames = [m.name if m else '' for m in me.materials]
        if 'VehiclePaint' not in mnames:
            continue
        pidx = mnames.index('VehiclePaint')
        ext_vs = set()
        for p in me.polygons:
            if p.material_index != pidx:
                continue
            c = mw @ p.center
            n = (rot @ p.normal).normalized()
            sx = 1.0 if c.x >= 0 else -1.0
            if abs(c.x) > x_min and n.x * sx > 0.15:
                for vi in p.vertices:
                    ext_vs.add(vi)
        for vi in ext_vs:
            w = mw @ me.vertices[vi].co
            if y0 <= w.y < y1 and z0 <= w.z < z1:
                iy = min(ny - 1, max(0, int((w.y - y0) / dy_b)))
                iz = min(nz - 1, max(0, int((w.z - z0) / dz_b)))
                if abs(w.x) > grid_x[iy][iz]:
                    grid_x[iy][iz] = abs(w.x)

    # Step 2: Enforce smooth top-down monotonic envelope: going downward from ridge peak,
    # x_floor(z_below) >= x_above - max_slope * dz (fills tiny sharp undercut shelves smoothly!)
    env_x = [row[:] for row in grid_x]
    for iy in range(ny):
        # Smooth upward-to-downward sweep: ensure x never drops faster than max_slope * dz going down!
        for iz in range(nz - 2, -1, -1):
            if env_x[iy][iz + 1] > x_min and env_x[iy][iz] > x_min:
                req_x = env_x[iy][iz + 1] - max_slope * dz_b
                if env_x[iy][iz] < req_x:
                    env_x[iy][iz] = req_x
    # Smooth lightly along Y (3-tap kernel) so adjacent door/Body bins are C1 continuous!
    env_smooth = [row[:] for row in env_x]
    for _ in range(2):
        tmp = [row[:] for row in env_smooth]
        for iy in range(1, ny - 1):
            for iz in range(nz):
                vals = [v for v in (tmp[iy - 1][iz], tmp[iy][iz], tmp[iy + 1][iz]) if v > x_min]
                if vals:
                    env_smooth[iy][iz] = 0.5 * tmp[iy][iz] + 0.5 * (sum(vals) / len(vals))

    # Step 3: Apply the EXACT SAME monotonic delta identically to Body, doors, GapFlange & Tail lenses!
    lifted = 0
    for ob in objs:
        if ob is None or ob.type != 'MESH':
            continue
        me = ob.data
        mw = ob.matrix_world
        inv = mw.inverted()
        mnames = [m.name if m else '' for m in me.materials]
        # Skip inner backing faces on Body/doors so we only lift outer skin & rolled shut edges!
        inner_only = set()
        if 'VehiclePaint' in mnames:
            pidx = mnames.index('VehiclePaint')
            rot = mw.to_3x3()
            paint_vs = set()
            for p in me.polygons:
                if p.material_index == pidx:
                    c = mw @ p.center
                    n = (rot @ p.normal).normalized()
                    sx = 1.0 if c.x >= 0 else -1.0
                    if n.x * sx > -0.10:
                        for vi in p.vertices:
                            paint_vs.add(vi)
            inner_only = set(range(len(me.vertices))) - paint_vs

        changed = False
        for vi, v in enumerate(me.vertices):
            if vi in inner_only:
                continue
            w = mw @ v.co
            if abs(w.x) < x_min or not (y0 <= w.y < y1 and z0 <= w.z < z1):
                continue
            # Bilinear sample env_smooth & grid_x
            fy = (w.y - y0) / dy_b - 0.5
            fz = (w.z - z0) / dz_b - 0.5
            iy0 = max(0, min(ny - 2, int(math.floor(fy))))
            iz0 = max(0, min(nz - 2, int(math.floor(fz))))
            ty = max(0.0, min(1.0, fy - iy0))
            tz = max(0.0, min(1.0, fz - iz0))
            c00 = env_smooth[iy0][iz0]
            c10 = env_smooth[iy0 + 1][iz0]
            c01 = env_smooth[iy0][iz0 + 1]
            c11 = env_smooth[iy0 + 1][iz0 + 1]
            if min(c00, c10, c01, c11) < x_min:
                continue
            target_ax = (
                (1 - ty) * (1 - tz) * c00 + ty * (1 - tz) * c10 +
                (1 - ty) * tz * c01 + ty * tz * c11
            )
            # Smooth fade near z0/z1 edges
            wz_fade = min(1.0, (w.z - z0) / 0.06, (z1 - w.z) / 0.03)
            # Pull BOTH recessed undercuts outward AND tiny protruding sharp ridge vertices gently onto env_smooth!
            if abs(target_ax - abs(w.x)) > 1e-4:
                new_ax = abs(w.x) + (target_ax - abs(w.x)) * wz_fade
                sx = 1.0 if w.x >= 0 else -1.0
                w.x = sx * new_ax
                v.co = inv @ w
                changed = True
                lifted += 1
        if changed:
            me.update()

    # Step 4: Damped 10-iteration CONTINUOUS BILINEAR shared-world-space face-overhang relaxation!
    y_in0, y_in1 = y0 + 0.10, y1 - 0.06
    z_in0, z_in1 = z0 + 0.03, z1 - 0.01
    for _it in range(10):
        acc_sum = [[0.0] * nz for _ in range(ny)]
        acc_cnt = [[0] * nz for _ in range(ny)]
        any_bad = False
        for ob in objs:
            if ob is None or ob.type != 'MESH':
                continue
            me = ob.data
            mw = ob.matrix_world
            rot = mw.to_3x3()
            mnames = [m.name if m else '' for m in me.materials]
            if 'VehiclePaint' not in mnames:
                continue
            pidx = mnames.index('VehiclePaint')
            for p in me.polygons:
                if p.material_index != pidx:
                    continue
                c = mw @ p.center
                n = (rot @ p.normal).normalized()
                sx = 1.0 if c.x >= 0 else -1.0
                if abs(c.x) < x_min + 0.02 or not (y_in0 < c.y < y_in1 and z_in0 < c.z < z_in1):
                    continue
                if n.x * sx > 0.15 and n.z < max_down_nz:
                    any_bad = True
                    excess = (max_down_nz - n.z)
                    step = min(0.0026, 0.0050 * excess)
                    for vi in p.vertices:
                        wv = mw @ me.vertices[vi].co
                        if y0 <= wv.y < y1 and z0 <= wv.z < z1:
                            iy = min(ny - 1, max(0, int((wv.y - y0) / dy_b)))
                            iz = min(nz - 1, max(0, int((wv.z - z0) / dz_b)))
                            sign_z = -1.0 if wv.z > c.z else 1.0
                            acc_sum[iy][iz] += sign_z * step
                            acc_cnt[iy][iz] += 1
        if not any_bad:
            break
        dx_grid = [[(acc_sum[iy][iz] / acc_cnt[iy][iz]) if acc_cnt[iy][iz] > 0 else 0.0 for iz in range(nz)] for iy in range(ny)]
        tmp = [row[:] for row in dx_grid]
        for iy in range(1, ny - 1):
            for iz in range(nz):
                dx_grid[iy][iz] = 0.18 * tmp[iy - 1][iz] + 0.64 * tmp[iy][iz] + 0.18 * tmp[iy + 1][iz]
        for ob in objs:
            if ob is None or ob.type != 'MESH':
                continue
            me = ob.data
            mw = ob.matrix_world
            inv = mw.inverted()
            changed_it = False
            for v in me.vertices:
                wv = mw @ v.co
                if abs(wv.x) < x_min or not (y_in0 < wv.y < y_in1 and z_in0 < wv.z < z_in1):
                    continue
                fy = (wv.y - y0) / dy_b - 0.5
                fz = (wv.z - z0) / dz_b - 0.5
                iy0 = max(0, min(ny - 2, int(math.floor(fy))))
                iz0 = max(0, min(nz - 2, int(math.floor(fz))))
                ty = max(0.0, min(1.0, fy - iy0))
                tz = max(0.0, min(1.0, fz - iz0))
                d = (
                    (1 - ty) * (1 - tz) * dx_grid[iy0][iz0] + ty * (1 - tz) * dx_grid[iy0 + 1][iz0] +
                    (1 - ty) * tz * dx_grid[iy0][iz0 + 1] + ty * tz * dx_grid[iy0 + 1][iz0 + 1]
                )
                if abs(d) > 1e-5:
                    sx = 1.0 if wv.x >= 0 else -1.0
                    wv.x = sx * (abs(wv.x) + d)
                    v.co = inv @ wv
                    changed_it = True
                    lifted += 1
            if changed_it:
                me.update()
    return lifted


# ---------------------------------------------------------------------------
# 14. Reusable Class-A Hatchback Family Sculpting & Components (`#4-#6`)
# ---------------------------------------------------------------------------

def sculpt_hatch_class_a_body_field(objs, arch_flare_gain=1.0, rear_tuck=0.022, roof_crown=0.011):
    """Apply ONE smooth C-infinity 3D Class-A European 5-door hatchback sculpting field
    identically across Body, moving doors, HoodSkin, TrunkSkin, glass, lamps & GapFlange
    (shared across `compactHatch`, `compactHatchSport`, and `compactHatchCross`!):
      - Preserves & gently crowns roof height (+roof_crown over Seat_FL -> headroom >= 0.92 m!)
      - Twin V-converging hood power creases, athletic nose pitch & muscular front fender crowns
      - Crisp taut rising shoulder character line sweeping through door handles into taillights
      - Concave lower door rocker scallop above a taut protruding lower sill blade
      - Muscular circular wheel-arch haunches centered on exact axles (Y=-1.170 & Y=+1.390, Z=0.315)
      - Smooth broad rear bumper cheeks & refined lower rear overhang tuck
    """
    def smoothstep(e0, e1, v):
        if abs(e1 - e0) < 1e-8:
            return 0.0
        t = max(0.0, min(1.0, (v - e0) / (e1 - e0)))
        return t * t * (3.0 - 2.0 * t)

    def eval_field(w):
        x, y, z = w.x, w.y, w.z
        ax = abs(x)
        sx = 1.0 if x >= 0.0 else -1.0
        dx_rad = 0.0
        dy = 0.0
        dz = 0.0

        # ---- Lobe A: Gentle Convex Hatchback Roof Crown (LIFTS headroom over Seat_FL >= 0.92 m!) ----
        if z > 1.06:
            w_z = smoothstep(1.06, 1.35, z)
            w_y = smoothstep(-0.60, -0.08, y) * smoothstep(1.52, 1.15, y)
            # Subtle convex crown peak (+roof_crown at center -> guarantees Seat_FL headroom >= 0.92 m!)
            dz += roof_crown * smoothstep(0.68, 0.20, ax) * w_z * w_y
            # Refined upper greenhouse tumblehome
            if ax > 0.36:
                dx_rad -= 0.011 * smoothstep(1.06, 1.36, z) * smoothstep(0.36, 0.70, ax) * smoothstep(-0.62, -0.15, y) * smoothstep(1.56, 1.15, y)

        # ---- Lobe B: Taut Twin V-Hood Power Creases & Muscular Front Fender Crowns ----
        if y < -0.88 and z > 0.45:
            # Gentle aerodynamic nose slope strictly above upper grille (z > 0.72)
            dz -= 0.010 * smoothstep(-0.95, -2.00, y) * smoothstep(0.71, 0.88, z)
            if z > 0.66 and y > -2.01:
                t_y = max(0.0, min(1.0, (y + 1.98) / 1.08))
                x_crease = 0.36 + 0.14 * t_y  # V-converging toward upper grille corners
                w_hood = smoothstep(-2.01, -1.82, y) * smoothstep(-0.88, -1.04, y) * smoothstep(0.66, 0.78, z)
                dome = 0.013 * smoothstep(x_crease + 0.038, x_crease - 0.025, ax)
                flute = -0.005 * math.exp(-((ax - (x_crease + 0.068)) / 0.048) ** 2)
                fender_crown = 0.013 * smoothstep(0.56, 0.74, ax) * math.exp(-((y + 1.18) / 0.38) ** 2)
                dz += (dome + flute + fender_crown) * w_hood

        # ---- Lobe C: Smooth Front Bumper Cheeks & Lower Chin Aero Tuck ----
        if y < -1.55 and z < 0.76:
            w_fy = smoothstep(-1.58, -1.96, y)
            dy -= 0.008 * math.exp(-((ax / 0.42) ** 2)) * math.exp(-((z - 0.54) / 0.14) ** 2) * w_fy
            dy += 0.022 * smoothstep(0.46, 0.84, ax) * smoothstep(0.76, 0.28, z) * w_fy
            dy += 0.010 * smoothstep(0.28, 0.18, z) * w_fy

        # ---- Lobe D: Taut European Hatchback Flanks (Shoulder Crease + Concave Rocker + Flared Arches) ----
        if ax > 0.66:
            w_xs = smoothstep(0.66, 0.78, ax)
            # D1) Crisp rising shoulder character crease sweeping smoothly from front fender into taillights
            #     (fades smoothly out to y=1.88 so rear quarter ahead of taillight has ZERO inflection ripple!)
            if -1.00 < y < 1.88 and 0.60 < z < 1.02:
                w_sy = smoothstep(-1.00, -0.75, y) * smoothstep(1.88, 1.56, y)
                z_sh = 0.862 + 0.034 * ((y + 0.20) / 1.50)
                dx_rad += 0.009 * math.exp(-((z - z_sh) / 0.048) ** 2) * w_xs * w_sy
            # D2) Concave lower door scallop + crisp taut lower rocker sill blade (`ref_compacthatch_side.jpg`!)
            if -0.78 < y < 1.18 and 0.19 < z < 0.72:
                w_dy = smoothstep(-0.78, -0.58, y) * smoothstep(1.18, 0.94, y)
                z_sc = 0.455 + 0.022 * y
                dx_sc = -0.014 * math.exp(-((z - z_sc) / 0.088) ** 2)
                z_rk = 0.292 + 0.016 * y
                dx_rk = 0.011 * math.exp(-((z - z_rk) / 0.036) ** 2)
                dx_rad += (dx_sc + dx_rk) * w_xs * w_dy
            # D3) Muscular flared circular wheel-arch haunches (`Y=-1.170` & `Y=+1.390`, `Z=0.315`)
            #     Plus gentle front wheel-arch opening lowering (-38 mm at 90deg) so front wheel gap
            #     matches the taut rear arch stance (~55 mm above 0.315 m tire, ZERO door/hood seam shift!)
            r_f = math.hypot(y - (-1.170), z - 0.315)
            if r_f < 0.60 and z > 0.20:
                dx_rad += (0.013 * arch_flare_gain) * math.exp(-((r_f - 0.405) / 0.092) ** 2) * smoothstep(0.20, 0.34, z) * w_xs
                if r_f > 0.33 and 0.32 < z < 0.80 and -1.62 < y < -0.75:
                    s_top = max(0.0, (z - 0.315) / max(r_f, 1e-4))
                    w_arch = smoothstep(0.56, 0.41, r_f) * smoothstep(0.80, 0.72, z) * smoothstep(-0.75, -0.85, y) * smoothstep(-1.62, -1.50, y) * smoothstep(0.70, 0.80, ax)
                    dz -= 0.044 * (s_top ** 1.25) * w_arch
            r_r = math.hypot(y - 1.390, z - 0.315)
            if r_r < 0.62 and z > 0.20 and y < 1.82:
                dx_rad += (0.016 * arch_flare_gain) * math.exp(-((r_r - 0.415) / 0.105) ** 2) * smoothstep(0.20, 0.34, z) * smoothstep(1.82, 1.60, y) * w_xs

        # ---- Lobe E: Upright Sculpted Tailgate Step & Rear Bumper Lower Taper ----
        if y > 1.56 and z < 0.98:
            # Subtle athletic lower rear bumper tuck & corner plan taper
            if z < 0.46 and y > 1.65:
                t_low = smoothstep(0.46, 0.20, z)
                dy -= rear_tuck * (t_low ** 1.30) * smoothstep(1.65, 1.98, y)
            if ax > 0.56 and y > 1.68 and z < 0.72:
                dx_rad -= 0.014 * smoothstep(1.68, 2.00, y) * smoothstep(0.72, 0.24, z) * smoothstep(0.56, 0.84, ax)

        return Vector((x + sx * dx_rad, y + dy, z + dz))

    total_verts = 0
    for ob in objs:
        if ob is None or ob.type != 'MESH' or ob.data is None:
            continue
        me = ob.data
        mw = ob.matrix_world
        inv = mw.inverted()
        changed = False
        for v in me.vertices:
            w = mw @ v.co
            w2 = eval_field(w)
            if (w2 - w).length_squared > 1e-12:
                v.co = inv @ w2
                changed = True
                total_verts += 1
        if changed:
            me.update()
    return total_verts


def build_hatch_rolled_arch_lips(body_bvh, mats, front_ay=-1.170, rear_ay=1.390, az=0.315, arch_r=0.346, lip_mat=None):
    """Build 48-seg flush rolled sheet-metal wheel-arch eyebrows (`ArchLipF/R_L/R`) for the
    hatchback family (`#4-#6`), tracing the EXACT sculpted `Body` wheel-cutout boundary radius
    at every angle via radial raycast so there is ZERO air gap between `ArchLip` and `Body`!
    """
    remove_by_prefix(('ArchLipF_', 'ArchLipR_'))
    mat_use = lip_mat if lip_mat is not None else mats['paint']
    specs = (
        ('ArchLipF_L',  1.0, front_ay, az, -2.0, 182.0),
        ('ArchLipF_R', -1.0, front_ay, az, -2.0, 182.0),
        ('ArchLipR_L',  1.0, rear_ay,  az, -2.0, 182.0),
        ('ArchLipR_R', -1.0, rear_ay,  az, -2.0, 182.0),
    )
    for nm, sx, ay, az_c, a0_deg, a1_deg in specs:
        n_arc = 48
        raw_r = []
        raw_x_rim = []
        raw_x_mid = []
        raw_x_out = []
        angles = [math.radians(a0_deg + (a1_deg - a0_deg) * (i / n_arc)) for i in range(n_arc + 1)]
        for ang in angles:
            uy, uz = math.cos(ang), math.sin(ang)
            found_r = None
            fx_rim = fx_mid = fx_out = None
            # Scan radially outward from wheel center to locate exact outer painted Body arch rim (skipping inner liner wall at x~0.83)!
            for k_r in range(72):
                rp = 0.340 + k_r * 0.0022
                zp_cur = az_c + uz * rp
                x_thresh = 0.858 if zp_cur > 0.32 else (0.810 + 0.048 * max(0.0, (zp_cur - 0.18) / 0.14))
                h, _, _, _ = body_bvh.ray_cast(Vector((sx * 2.0, ay + uy * rp, zp_cur)), Vector((-sx, 0, 0)), 3.0)
                if h is not None and abs(h.x) > x_thresh:
                    found_r = rp
                    fx_rim = abs(h.x)
                    h_m, _, _, _ = body_bvh.ray_cast(Vector((sx * 2.0, ay + uy * (rp + 0.007), az_c + uz * (rp + 0.007))), Vector((-sx, 0, 0)), 3.0)
                    h_o, _, _, _ = body_bvh.ray_cast(Vector((sx * 2.0, ay + uy * (rp + 0.016), az_c + uz * (rp + 0.016))), Vector((-sx, 0, 0)), 3.0)
                    fx_mid = abs(h_m.x) if (h_m is not None and abs(h_m.x) > x_thresh - 0.012) else fx_rim
                    fx_out = abs(h_o.x) if (h_o is not None and abs(h_o.x) > x_thresh - 0.020) else fx_mid
                    fx_rim = max(fx_rim, fx_mid)
                    break
            raw_r.append(found_r if found_r is not None else max(arch_r, 0.360))
            raw_x_rim.append(fx_rim if fx_rim is not None else 0.885)
            raw_x_mid.append(fx_mid if fx_mid is not None else 0.885)
            raw_x_out.append(fx_out if fx_out is not None else 0.884)
        sm_r = raw_r[:]
        sm_xr, sm_xm, sm_xo = raw_x_rim[:], raw_x_mid[:], raw_x_out[:]
        for _ in range(4):
            tr, txr, txm, txo = sm_r[:], sm_xr[:], sm_xm[:], sm_xo[:]
            for i in range(1, n_arc):
                sm_r[i]  = 0.25 * tr[i - 1]  + 0.50 * tr[i]  + 0.25 * tr[i + 1]
                sm_xr[i] = 0.25 * txr[i - 1] + 0.50 * txr[i] + 0.25 * txr[i + 1]
                sm_xm[i] = 0.25 * txm[i - 1] + 0.50 * txm[i] + 0.25 * txm[i + 1]
                sm_xo[i] = 0.25 * txo[i - 1] + 0.50 * txo[i] + 0.25 * txo[i + 1]

        bm = bmesh.new()
        rings = []
        for i, ang in enumerate(angles):
            uy, uz = math.cos(ang), math.sin(ang)
            re = sm_r[i]
            xr, xm, xo = sm_xr[i], sm_xm[i], sm_xo[i]
            z_tip = az_c + re * uz
            t_low = max(0.0, min(1.0, (0.33 - z_tip) / 0.10))
            end_fade = 0.0045 * (t_low * t_low)
            # CRITICAL SHADER INVARIANT (`agents_draw.wgsl:1347`):
            #   Strip j=0 (inward wheelwell underside return) uses `VehicleTrimBlack` (mat_idx=1) -> NEVER dark paint ring!
            #   Strips j=1,2 (visible outer rolled eyebrow cheek) use `VehiclePaint` (mat_idx=0) tracing true local
            #   fender curvature (`xr`, `xm`, `xo`) so even steep front-bumper taper stays 100% smooth with ZERO sawtooth!
            prof = [
                (re - 0.014, xr - 0.0200 - end_fade),
                (re - 0.002, xr + 0.0020 - end_fade),
                (re + 0.007, xm + 0.0018 - end_fade),
                (re + 0.016, xo - 0.0010 - end_fade),
            ]
            rings.append([bm.verts.new(Vector((sx * xx, ay + uy * rr, az_c + uz * rr))) for rr, xx in prof])
        for ra, rb in zip(rings, rings[1:]):
            for j in range(len(ra) - 1):
                quad = (ra[j], ra[j + 1], rb[j + 1], rb[j]) if sx > 0 else (ra[j], rb[j], rb[j + 1], ra[j + 1])
                f = bm.faces.new(quad)
                f.material_index = 1 if j == 0 else 0
                f.smooth = True
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        # Split edge between inner dark wheelwell return (mat 1) and outer painted eyebrow (mat 0) so
        # smooth vertex normals on `VehiclePaint` NEVER average with the downward-facing underside flange!
        split_edges = [
            e for e in bm.edges
            if len(e.link_faces) == 2 and e.link_faces[0].material_index != e.link_faces[1].material_index
        ]
        if split_edges:
            bmesh.ops.split_edges(bm, edges=split_edges)
        create_mesh_obj(nm, bm, [mat_use, mats['trim_black']], smooth_angle_deg=42.0)


def build_hatch_roof_spoiler(trunk_pivot, body_bvh, mats, sport_ext=0.0, spoiler_mat=None):
    """Build a sleek flush contoured hatchback roof-edge spoiler (`HatchSpoiler`, preserved on
    LOD0/1/2!) + integrated recessed LED CHMSL (`Lamp_CHMSL`) parented to `Trunk`!
    """
    remove_by_prefix(('Spoiler', 'HatchSpoiler', 'Lamp_CHMSL'))
    top_mat = spoiler_mat if spoiler_mat is not None else mats['paint']
    bm = bmesh.new()
    # Mats: 0=top_mat (body-color or gloss top airfoil), 1=VehicleTrimGloss (underside & side end-strakes)
    n_x = 24
    rings = []
    for i in range(n_x + 1):
        t = -1.0 + 2.0 * (i / n_x)
        xx = t * 0.615
        ax = abs(t)
        # Sample exact sculpted roof/tailgate top crown near Trunk hinge (`y=1.40`)
        h_f, _, _, _ = body_bvh.ray_cast(Vector((xx, 1.405, 1.8)), Vector((0, 0, -1)), 1.0)
        z_lead = (h_f.z + 0.001) if h_f is not None else (1.418 - 0.038 * (ax * ax))
        # Sleek gentle convex roof sweep tapering gracefully outboard (`ref_compacthatch_rear34.jpg`!)
        y_lead = 1.398 + 0.032 * (ax * ax)
        chord = (0.175 + sport_ext) * (1.0 - 0.24 * (ax ** 2.2))
        y_trail = y_lead + chord
        z_trail = z_lead - 0.020 + (0.010 * (sport_ext / 0.05) if sport_ext > 0 else 0.0) - 0.012 * (ax * ax)
        thick_f = 0.022 * (1.0 - 0.20 * (ax * ax))
        thick_r = 0.014 * (1.0 - 0.25 * (ax * ax))
        rings.append([
            Vector((xx, y_lead,          z_lead)),
            Vector((xx, y_lead + chord * 0.55, z_lead - 0.006 - 0.006 * (ax * ax))),
            Vector((xx, y_trail,         z_trail)),
            Vector((xx, y_trail - 0.004, z_trail - thick_r)),
            Vector((xx, y_lead + 0.020,  z_lead - thick_f)),
        ])
    # Loft top faces in top_mat (0), underside faces in gloss black (1)!
    r_vs = [[bm.verts.new(p) for p in r] for r in rings]
    m_p = len(r_vs[0])
    for i in range(len(r_vs) - 1):
        ra, rb = r_vs[i], r_vs[i + 1]
        for j in range(m_p):
            j2 = (j + 1) % m_p
            f = bm.faces.new((ra[j], rb[j], rb[j2], ra[j2]))
            f.material_index = 0 if j in (0, 1, 2) else 1
            f.smooth = True
    # Cap left & right ends
    for end_r, rev in ((r_vs[0], True), (r_vs[-1], False)):
        try:
            f = bm.faces.new(list(reversed(end_r)) if rev else end_r)
            f.material_index = 0
            f.smooth = False
        except ValueError:
            pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    create_mesh_obj(
        'HatchSpoiler', bm, [top_mat, mats['trim_gloss']],
        parent=trunk_pivot, local_space=False, smooth_angle_deg=36.0
    )

    # Integrated high-mount LED CHMSL recessed neatly under center trailing brow of HatchSpoiler!
    bm_ch = bmesh.new()
    h_c, _, _, _ = body_bvh.ray_cast(Vector((0.0, 1.405, 1.8)), Vector((0, 0, -1)), 1.0)
    z_c = ((h_c.z + 0.001) if h_c is not None else 1.418) - 0.028
    y_c = 1.398 + (0.175 + sport_ext) - 0.018
    add_beveled_box(bm_ch, (0.260, 0.016, 0.012), (0.0, y_c - 0.004, z_c), bevel=0.002, segs=1, mat_idx=0)
    add_beveled_box(bm_ch, (0.244, 0.006, 0.007), (0.0, y_c + 0.003, z_c), bevel=0.001, segs=1, mat_idx=1)
    create_mesh_obj(
        'Lamp_CHMSL', bm_ch, [mats['trim_black'], mats['tail_emit']],
        parent=trunk_pivot, local_space=False, smooth_angle_deg=35.0
    )


def build_hatch_sport_wing_spoiler(trunk_pivot, body_bvh, mats):
    """Build a raised gloss-black motorsport two-piece roof-edge wing spoiler (`HatchSpoiler`,
    preserved on LOD0/1/2!) with sculpted side end-plates, open airflow slot, twin central
    stanchions, and integrated recessed red LED CHMSL (`Lamp_CHMSL`) parented to `Trunk`!
    Matches `ref_compacthatchsport_{front34,rear34,side}.jpg`!
    """
    remove_by_prefix(('Spoiler', 'HatchSpoiler', 'Lamp_CHMSL'))
    bm = bmesh.new()
    bm_sup = bmesh.new()
    # Mats: 0=VehicleTrimGloss (gloss-black airfoil wing & end-plates), 1=VehicleTrimBlack

    def roof_z_at(xx, yy=1.402):
        h, _, _, _ = body_bvh.ray_cast(Vector((xx, yy, 1.9)), Vector((0, 0, -1)), 1.2)
        if h is not None:
            return h.z
        ax = abs(xx) / 0.62
        return 1.392 - 0.036 * (ax * ax)

    # 1) Main gloss-black motorsport airfoil wing (`HatchSpoiler` — clean symmetric 4-point closed
    #    airfoil prism with gloss top + satin-black underside so `build_lods.py` material-boundary
    #    protection preserves BOTH left & right wing halves cleanly and high above the roof on LOD2!)
    n_x = 14
    wing_rings = []
    for i in range(n_x + 1):
        t = -1.0 + 2.0 * (i / n_x)
        xx = t * 0.620
        ax = abs(t)
        zl = roof_z_at(xx, 1.402)
        y_le = 1.442 + 0.036 * (ax * ax)
        chord_w = 0.202 * (1.0 - 0.16 * (ax ** 2.2))
        y_te = y_le + chord_w
        z_le = zl + 0.036 - 0.014 * (ax * ax)
        z_te = z_le + 0.018 - 0.006 * (ax * ax)
        th_le = 0.019 * (1.0 - 0.16 * ax * ax)
        th_te = 0.0095
        wing_rings.append([
            Vector((xx, y_le,         z_le)),
            Vector((xx, y_te,         z_te)),
            Vector((xx, y_te - 0.004, z_te - th_te)),
            Vector((xx, y_le + 0.012, z_le - th_le)),
        ])
    r_vs = [[bm.verts.new(p) for p in r] for r in wing_rings]
    for i in range(len(r_vs) - 1):
        ra, rb = r_vs[i], r_vs[i + 1]
        for j in range(4):
            j2 = (j + 1) % 4
            f = bm.faces.new((ra[j], rb[j], rb[j2], ra[j2]))
            f.material_index = 0 if j in (0, 1) else 1
            f.smooth = True
    for end_r, rev in ((r_vs[0], True), (r_vs[-1], False)):
        try:
            f = bm.faces.new(list(reversed(end_r)) if rev else end_r)
            f.material_index = 1
            f.smooth = False
        except ValueError:
            pass
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    create_mesh_obj(
        'HatchSpoiler', bm, [mats['trim_gloss'], mats['trim_black']],
        parent=trunk_pivot, local_space=False, smooth_angle_deg=35.0
    )

    # 2) Sculpted curved satin-black outer side end-plates & twin inner aero stanchions (`Spoiler_Supports` —
    #    satin `trim_black` + subtle outward 3D bevel curvature kills flat silver softbox glare on LOD0/1!)
    for sx in (-1.0, 1.0):
        z_r = roof_z_at(sx * 0.600, 1.405)
        ep_rings = []
        # 3-station gently curved outer endplate (inner wall -> contoured bevel crest -> tucked outer rim)
        for dx_e, sc_z, dy_e in ((0.592, 0.94, 0.004), (0.614, 1.00, 0.000), (0.624, 0.88, -0.006)):
            x_pl = sx * dx_e
            ep_rings.append([
                Vector((x_pl, 1.422 + dy_e, z_r - 0.022 * sc_z)),
                Vector((x_pl, 1.428 + dy_e, z_r + 0.018 * sc_z)),
                Vector((x_pl, 1.484 + dy_e, z_r + 0.028 * sc_z)),
                Vector((x_pl, 1.648 + dy_e, z_r + 0.036 * sc_z)),
                Vector((x_pl, 1.638 + dy_e, z_r - 0.022 * sc_z)),
                Vector((x_pl, 1.542 + dy_e, z_r - 0.044 * sc_z)),
            ])
        if sx < 0:
            ep_rings = list(reversed(ep_rings))
        add_loft(bm_sup, ep_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)

    for sx in (-1.0, 1.0):
        xc = sx * 0.235
        zr = roof_z_at(xc, 1.402)
        st_rings = []
        for dx_s in (-0.011, 0.011):
            st_rings.append([
                Vector((xc + dx_s, 1.448, zr - 0.024)),
                Vector((xc + dx_s, 1.538, zr - 0.020)),
                Vector((xc + dx_s, 1.548, zr + 0.040)),
                Vector((xc + dx_s, 1.458, zr + 0.036)),
            ])
        add_loft(bm_sup, st_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=False)

    bmesh.ops.remove_doubles(bm_sup, verts=bm_sup.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_sup, faces=bm_sup.faces)
    create_mesh_obj(
        'Spoiler_Supports', bm_sup, [mats['trim_black']],
        parent=trunk_pivot, local_space=False, smooth_angle_deg=42.0
    )

    # Integrated recessed red LED CHMSL tucked snugly against the underside of HatchSpoiler (`z_le - 0.008`)
    # so it NEVER floats detached above the roof edge on LOD2!
    bm_ch = bmesh.new()
    z_c = roof_z_at(0.0, 1.402) + 0.026
    y_c = 1.535
    add_beveled_box(bm_ch, (0.240, 0.016, 0.011), (0.0, y_c - 0.004, z_c), bevel=0.002, segs=1, mat_idx=0)
    add_beveled_box(bm_ch, (0.226, 0.006, 0.0065), (0.0, y_c + 0.003, z_c), bevel=0.001, segs=1, mat_idx=1)
    create_mesh_obj(
        'Lamp_CHMSL', bm_ch, [mats['trim_black'], mats['tail_emit']],
        parent=trunk_pivot, local_space=False, smooth_angle_deg=35.0
    )


def build_hatch_rear_wiper(trunk_pivot, rear_win_ob, mats):
    """Build a sleek matte-black OEM rear hatchback tailgate wiper (`RearWiper_Assembly`,
    parented to `Trunk`) tucked horizontally along the bottom of `RearWindow`!
    """
    remove_by_prefix(('RearWiper_',))
    if rear_win_ob is None:
        return
    rw_bvh = obj_bvh_local(rear_win_ob)
    mw = rear_win_ob.matrix_world
    inv = mw.inverted()
    bb = [mw @ Vector(c) for c in rear_win_ob.bound_box]
    z_bot = min(p.z for p in bb) + 0.016

    def glass_pt(xx, zz, lift=0.008):
        h, n, _, _ = rw_bvh.ray_cast(inv @ Vector((xx, 3.0, zz)), (inv.to_3x3() @ Vector((0, -1, 0))).normalized(), 2.5)
        if h is not None:
            wh = mw @ h
            wn = (mw.to_3x3() @ n).normalized()
            if wn.y < 0:
                wn = -wn
            return wh + wn * lift
        return Vector((xx, 1.815, zz))

    bm = bmesh.new()
    # Sleek tapered black cap pivot hub at center-bottom of RearWindow
    p0 = glass_pt(0.0, z_bot - 0.008, lift=0.004)
    add_cylinder(bm, 0.018, 0.015, 0.022, p0 + Vector((0, 0.006, 0)), axis='Y', segs=14, mat_idx=0)
    # Sculpted wiper arm sweeping cleanly right-to-center (`x = 0.0 -> -0.34`, tucked cleanly!)
    arm_pts = [glass_pt(-0.32 * (k / 7.0), z_bot + 0.014 * (k / 7.0), lift=0.014) for k in range(8)]
    add_tube_along_curve(bm, arm_pts, [0.0105 - 0.0045 * (k / 7.0) for k in range(8)], segs=6, mat_idx=0, aspect=(1.5, 0.7))
    # Slim rubber blade hugging RearWindow surface
    blade_pts = [glass_pt(-0.07 - 0.31 * (k / 7.0), z_bot + 0.005 + 0.012 * (k / 7.0), lift=0.005) for k in range(8)]
    add_tube_along_curve(bm, blade_pts, 0.0052, segs=6, mat_idx=0, aspect=(0.75, 1.4))
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    create_mesh_obj(
        'RearWiper_Assembly', bm, [mats['trim_black']],
        parent=trunk_pivot, local_space=False, smooth_angle_deg=35.0
    )


# ---------------------------------------------------------------------------
# Modular Photoreal Police Upfit Hardware (Reusable: #9 patrolSuv & #18 patrolSedan!)
# ---------------------------------------------------------------------------

def build_police_lightbar(
    body_bvh,
    mats,
    y_center=0.40,
    width=1.18,
    bar_depth=0.235,
    bar_height=0.050,
    roof_z_fallback=1.638,
):
    """Build an ultra-low-profile aerodynamic California municipal patrol LED roof lightbar
    matching `ref_patrolsuv_{front34,rear34,side}.jpg` with clean LOD0/1/2 mesh partitioning:
      - `EmergencyBarBase`: slim extruded matte-black chassis + gutter mounting feet (48t L1 / 12t L2)
      - `EmergencyBarRed0/1`: driver-side (+X) sculpted red TIR LED lens pods (`VehicleEmergencyRed`)
      - `EmergencyBarBlue0/1`: passenger-side (-X) sculpted blue TIR LED lens pods (`VehicleEmergencyBlue`)
      - `EmergencyBarClear` + `EmergencyBarCore`: center clear takedown lens + parabolic TIR optics
      - `Lightbar_Optics_Foot`: LOD0 close-up internal LED divider slats, roof-rail strap clamps & top trim
        (auto-dropped cleanly on LOD1/LOD2 via `_Foot` suffix so LOD2 stays sleek & spike-free!)
    """
    remove_by_prefix(('EmergencyBar', 'Lightbar_'))

    def _roof_z(xx, yy):
        h, _, _, _ = body_bvh.ray_cast(Vector((xx, yy, 2.5)), Vector((0, 0, -1)), 2.0)
        if h is not None and 1.15 < h.z < 1.90:
            return h.z
        return roof_z_fallback - 0.065 * (xx * xx)

    z_mid = _roof_z(0.0, y_center)
    z_base = z_mid + 0.026
    z_top = z_base + bar_height
    hw = width * 0.5

    def _half_depth(ax):
        # Aerodynamic subtle taper toward outer swept corner pods
        u = max(0.0, min(1.0, (ax - hw * 0.58) / max(1e-4, hw * 0.42)))
        return bar_depth * 0.5 * (1.0 - 0.22 * (u * u))

    # 1) `EmergencyBarBase` (matte-black extruded aluminum lower chassis + sturdy low-drag mounting feet)
    bm_base = bmesh.new()
    base_rings = []
    n_bx = 12
    for k in range(n_bx + 1):
        u = -1.0 + 2.0 * (k / n_bx)
        xx = u * (hw + 0.008)
        hd = _half_depth(abs(xx)) + 0.005
        # Sleek thin chamfered extruded aluminum tray (11 mm thick)
        base_rings.append([
            Vector((xx, y_center - hd * 0.90, z_base - 0.008)),
            Vector((xx, y_center - hd,        z_base + 0.002)),
            Vector((xx, y_center - hd * 0.94, z_base + 0.007)),
            Vector((xx, y_center + hd * 0.94, z_base + 0.007)),
            Vector((xx, y_center + hd,        z_base + 0.002)),
            Vector((xx, y_center + hd * 0.90, z_base - 0.008)),
        ])
    add_loft(bm_base, base_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)

    # Sturdy angled matte-black roof stanchion feet seating cleanly INTO roof ditch (ZERO floating gap!)
    for sx in (1.0, -1.0):
        x_ft_in = sx * (hw - 0.105)
        x_ft_ou = sx * (hw - 0.032)
        z_r_in = _roof_z(x_ft_in, y_center)
        z_r_ou = _roof_z(x_ft_ou, y_center)
        for dy_f in (-0.068, 0.068):
            f_rings = [
                [
                    Vector((x_ft_in, y_center + dy_f - 0.022, z_r_in - 0.014)),
                    Vector((x_ft_ou, y_center + dy_f - 0.022, z_r_ou - 0.014)),
                    Vector((x_ft_ou, y_center + dy_f + 0.022, z_r_ou - 0.014)),
                    Vector((x_ft_in, y_center + dy_f + 0.022, z_r_in - 0.014)),
                ],
                [
                    Vector((x_ft_in - sx * 0.008, y_center + dy_f - 0.020, z_base - 0.004)),
                    Vector((x_ft_ou - sx * 0.014, y_center + dy_f - 0.020, z_base - 0.004)),
                    Vector((x_ft_ou - sx * 0.014, y_center + dy_f + 0.020, z_base - 0.004)),
                    Vector((x_ft_in - sx * 0.008, y_center + dy_f + 0.020, z_base - 0.004)),
                ],
            ]
            if sx < 0:
                f_rings = [list(reversed(r)) for r in f_rings]
            add_loft(bm_base, f_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=False)

    bmesh.ops.remove_doubles(bm_base, verts=bm_base.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_base, faces=bm_base.faces)
    create_mesh_obj('EmergencyBarBase', bm_base, [mats['trim_black']], smooth_angle_deg=36.0)

    # Helper: build one sleek aerodynamic chamfered polycarbonate lens pod between x0 and x1
    def _build_lens_pod(name, x0, x1, mat_obj, is_outer_end=False):
        bm_p = bmesh.new()
        xs = [x0 + (x1 - x0) * (k / 4.0) for k in range(5)]
        rings = []
        for k, xx in enumerate(xs):
            hd = _half_depth(abs(xx))
            # Subtle crown + sleek end bevel on outermost corner pods
            end_drop = 0.006 if (is_outer_end and ((x1 > 0 and k == 4) or (x0 < 0 and k == 0))) else 0.0
            zt = z_top - end_drop
            zm = z_base + 0.005 + (zt - (z_base + 0.005)) * 0.56
            zb = z_base + 0.005
            rings.append([
                Vector((xx, y_center - hd * 0.94, zb)),
                Vector((xx, y_center - hd * 1.02, zm)),
                Vector((xx, y_center - hd * 0.80, zt)),
                Vector((xx, y_center + hd * 0.80, zt)),
                Vector((xx, y_center + hd * 1.02, zm)),
                Vector((xx, y_center + hd * 0.94, zb)),
            ])
        add_loft(bm_p, rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)
        bmesh.ops.remove_doubles(bm_p, verts=bm_p.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
        ob_p = create_mesh_obj(name, bm_p, [mat_obj], smooth_angle_deg=48.0)
        apply_class_a_normals(ob_p, crease_deg=48.0)

    # 2) Driver-side (+X) Red & Passenger-side (-X) Blue aerodynamic LED pods + Center Clear Takedown Lens
    #    Clean single-material pods -> 100% crisp red-white-blue silhouette on LOD0, LOD1 (48t), AND LOD2 (12t)!
    _build_lens_pod('EmergencyBarRed0',   0.148,  0.372, mats['emerg_red'], is_outer_end=False)
    _build_lens_pod('EmergencyBarRed1',   0.376,  hw,    mats['emerg_red'], is_outer_end=True)
    _build_lens_pod('EmergencyBarBlue0', -0.372, -0.148, mats['emerg_blue'], is_outer_end=False)
    _build_lens_pod('EmergencyBarBlue1', -hw,    -0.376, mats['emerg_blue'], is_outer_end=True)
    _build_lens_pod('EmergencyBarClear', -0.144,  0.144, mats.get('lens_frost', mats['head_lens']), is_outer_end=False)

    # 3) `EmergencyBarCore`: internal parabolic chrome TIR optics + crisp white center takedown LEDs
    bm_core = bmesh.new()
    # Mats: 0=VehicleLampReflector (chrome TIR buckets), 1=VehicleDRL (center takedown LED diodes)
    add_beveled_box(bm_core, (0.260, bar_depth * 0.62, bar_height * 0.52), (0.0, y_center, z_base + bar_height * 0.50), bevel=0.004, segs=1, mat_idx=0)
    for lx in (-0.088, -0.032, 0.032, 0.088):
        for sy_d in (-1.0, 1.0):
            add_beveled_box(
                bm_core, (0.040, 0.008, 0.015),
                (lx, y_center + sy_d * (bar_depth * 0.34), z_base + bar_height * 0.52),
                bevel=0.001, segs=1, mat_idx=1
            )
    bmesh.ops.remove_doubles(bm_core, verts=bm_core.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_core, faces=bm_core.faces)
    create_mesh_obj('EmergencyBarCore', bm_core, [mats['reflector'], mats['drl']], smooth_angle_deg=35.0)

    # 4) `Lightbar_Optics_Foot`: LOD0 close-up detail (auto-dropped cleanly on LOD1/LOD2!)
    #    Crisp dark vertical module dividers, slender brushed-metal roof-rail strap hooks (`ref_patrolsuv_side.jpg`!),
    #    subtle horizontal TIR Fresnel optic ribs & dark top center cap spine!
    bm_det = bmesh.new()
    # Mats: 0=VehicleTrimBlack (dividers, top cap, bezel ribs), 1=VehicleChrome (sleek aluminum roof gutter strap hooks!)
    # Slim dark aluminum top spine plate running across the center crown of the lightbar
    sp_rings = []
    for k in range(9):
        u = -1.0 + 2.0 * (k / 8.0)
        xx = u * (hw - 0.012)
        hd_s = _half_depth(abs(xx)) * 0.58
        sp_rings.append([
            Vector((xx, y_center - hd_s, z_top - 0.001)),
            Vector((xx, y_center - hd_s * 0.88, z_top + 0.0035)),
            Vector((xx, y_center + hd_s * 0.88, z_top + 0.0035)),
            Vector((xx, y_center + hd_s, z_top - 0.001)),
        ])
    add_loft(bm_det, sp_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=False)

    # Crisp dark vertical module bulkhead dividers separating TIR LED optics segments
    for dx in (-0.48, -0.374, -0.26, -0.146, 0.0, 0.146, 0.26, 0.374, 0.48):
        hd_d = _half_depth(abs(dx)) + 0.004
        add_beveled_box(
            bm_det, (0.0065, hd_d * 2.04, bar_height + 0.002),
            (dx, y_center, z_base + bar_height * 0.50 + 0.002),
            bevel=0.001, segs=1, mat_idx=0
        )

    # Sleek satin-chrome/metal gutter mounting strap brackets hugging roof rail (`ref_patrolsuv_side.jpg`!)
    for sx in (1.0, -1.0):
        x_s0 = sx * (hw - 0.055)
        x_s1 = sx * (hw + 0.022)
        x_s2 = sx * (hw + 0.058)
        z_r0 = _roof_z(x_s0, y_center)
        z_r1 = _roof_z(x_s1, y_center)
        z_r2 = _roof_z(x_s2, y_center)
        s_pts = [
            Vector((x_s0, y_center, z_base - 0.005)),
            Vector((x_s1, y_center, z_r1 + 0.008)),
            Vector((x_s2, y_center, z_r2 - 0.018)),
        ]
        s_rings = []
        for p in s_pts:
            r_s = [
                Vector((p.x, p.y - 0.028, p.z + 0.004)),
                Vector((p.x, p.y + 0.028, p.z + 0.004)),
                Vector((p.x, p.y + 0.028, p.z - 0.003)),
                Vector((p.x, p.y - 0.028, p.z - 0.003)),
            ]
            if sx < 0:
                r_s = list(reversed(r_s))
            s_rings.append(r_s)
        add_loft(bm_det, s_rings, mat_idx=1, cap_start=True, cap_end=True, smooth=False)

    bmesh.ops.remove_doubles(bm_det, verts=bm_det.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_det, faces=bm_det.faces)
    create_mesh_obj('Lightbar_Optics_Foot', bm_det, [mats['trim_black'], mats['chrome']], smooth_angle_deg=35.0)


def build_police_pushbar(
    body_bvh,
    mats,
    x_upright=0.335,
    y_clear=0.042,
    z_bot=0.275,
    z_top=0.880,
    z_cross_high=0.842,
    z_cross_low=0.676,
    z_cross_chin=0.336,
    wing_x_outer=0.918,
    wing_y_rear=-1.925,
    wing_z_hi=0.542,
    wing_z_lo=0.482,
    include_wings=True,
):
    """Build a heavy-duty matte-black powder-coated steel wrap-around California PIT pushbar
    matching `ref_patrolsuv_front34.jpg` & `ref_patrolsuv_side.jpg` (100% reusable for `#18 patrolSedan`!):
      - `PushBarUpright_L/R`: laser-cut contoured heavy steel uprights (`far_rules`: 12t L2, 48t L1!)
      - `PushBarPad_L/R`: thick grooved black rubber impact bumper pads (`VehicleTyre`)
      - `PushBarCrossHigh`, `PushBarCrossLow`: stout horizontal crossbars cleanly framing `PlateFront`!
      - `PushBarWing_L/R`: iconic twin-tier wrap-around tubular steel PIT bumper wing guards
      - `PushBarStay_L/R`: sturdy chassis-rail lower mounting stays tucked cleanly under the front bumper
      - `PushBarLampRed`, `PushBarLampBlue`: 4 crisp compact LED strobe modules (upper & lower crossbars,
        driver `+X` red, passenger `-X` blue -> preserves `VehicleEmergencyRed/Blue` cleanly!)
    """
    remove_by_prefix(('PushBar', 'WingGuard_'))

    def _nose_y(xx, zz, fallback=-2.260):
        h, _, _, _ = body_bvh.ray_cast(Vector((xx, -3.5, zz)), Vector((0, 1, 0)), 2.5)
        if h is not None and h.y < -1.55:
            return h.y
        return fallback

    # Sample exact contoured upright front curve hugging real nose with crisp `y_clear` stand-off!
    up_zs = [z_bot, 0.34, 0.45, 0.58, 0.72, 0.82, z_top]
    up_ys_base = []
    for zz in up_zs:
        yl = _nose_y(x_upright, zz, fallback=-2.255)
        yr = _nose_y(-x_upright, zz, fallback=-2.255)
        y_m = min(yl, yr)
        # Smooth realistic upright contour: slight forward lean at bumper nose (`z=0.55`), slight aft rake at top!
        up_ys_base.append(y_m - y_clear)
    # 2-pass smooth upright profile
    for _ in range(2):
        tmp = up_ys_base[:]
        for k in range(1, len(up_ys_base) - 1):
            up_ys_base[k] = 0.25 * tmp[k - 1] + 0.50 * tmp[k] + 0.25 * tmp[k + 1]

    def _up_y_at(zz):
        if zz <= up_zs[0]:
            return up_ys_base[0]
        if zz >= up_zs[-1]:
            return up_ys_base[-1]
        for k in range(len(up_zs) - 1):
            if up_zs[k] <= zz <= up_zs[k + 1]:
                t = (zz - up_zs[k]) / max(1e-5, up_zs[k + 1] - up_zs[k])
                return up_ys_base[k] + (up_ys_base[k + 1] - up_ys_base[k]) * t
        return up_ys_base[2]

    # 1) `PushBarUpright_L/R` (contoured heavy steel plates with bevelled edges) + `PushBarPad_L/R` (rubber push pads)
    for side, sx in (('L', 1.0), ('R', -1.0)):
        bm_u = bmesh.new()
        xc = sx * x_upright
        u_rings = []
        for k, zz in enumerate(up_zs):
            yf = _up_y_at(zz)
            depth_u = 0.068 if (0.34 <= zz <= 0.78) else 0.056
            hw_u = 0.022 if k < len(up_zs) - 1 else 0.019
            ring = [
                Vector((xc - hw_u,          yf + 0.006,       zz)),
                Vector((xc - hw_u * 0.72,   yf,               zz)),
                Vector((xc + hw_u * 0.72,   yf,               zz)),
                Vector((xc + hw_u,          yf + 0.006,       zz)),
                Vector((xc + hw_u,          yf + depth_u,     zz)),
                Vector((xc - hw_u,          yf + depth_u,     zz)),
            ]
            u_rings.append(ring)
        add_loft(bm_u, u_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=False)
        bmesh.ops.remove_doubles(bm_u, verts=bm_u.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_u, faces=bm_u.faces)
        create_mesh_obj(f'PushBarUpright_{side}', bm_u, [mats['trim_black']], smooth_angle_deg=32.0)

        # Thick sculpted heavy rubber push-bumper impact pad (`VehicleTyre`) hugging front of upright!
        bm_p = bmesh.new()
        p_rings = []
        pad_zs = [z_bot + 0.025, 0.38, 0.50, 0.62, 0.74, z_top - 0.022]
        for k, zz in enumerate(pad_zs):
            yf = _up_y_at(zz)
            pro = 0.014 if (0 < k < len(pad_zs) - 1) else 0.009
            hw_p = 0.0235
            ring = [
                Vector((xc - hw_p,        yf + 0.004, zz)),
                Vector((xc - hw_p * 0.78, yf - pro,   zz)),
                Vector((xc + hw_p * 0.78, yf - pro,   zz)),
                Vector((xc + hw_p,        yf + 0.004, zz)),
            ]
            p_rings.append(ring)
        add_loft(bm_p, p_rings, mat_idx=0, cap_start=True, cap_end=True, smooth=True)
        bmesh.ops.remove_doubles(bm_p, verts=bm_p.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_p, faces=bm_p.faces)
        create_mesh_obj(f'PushBarPad_{side}', bm_p, [mats['tyre']], smooth_angle_deg=42.0)

        # Sturdy lower steel chassis frame mounting stays tucking solidly behind front bumper lip!
        bm_st = bmesh.new()
        y_st0 = _up_y_at(z_bot + 0.025) + 0.032
        y_st1 = _nose_y(xc, z_bot + 0.02, fallback=-2.20) + 0.140
        add_beveled_box(
            bm_st, (0.036, abs(y_st1 - y_st0), 0.034),
            (xc, 0.5 * (y_st0 + y_st1), z_bot + 0.024),
            bevel=0.004, segs=1, mat_idx=0
        )
        # Upper grille-bracket tie tab anchoring top of upright cleanly to radiator support behind grille!
        y_gt0 = _up_y_at(z_cross_high) + 0.032
        y_gt1 = _nose_y(xc, z_cross_high, fallback=-2.22) + 0.030
        add_beveled_box(
            bm_st, (0.028, abs(y_gt1 - y_gt0), 0.022),
            (xc, 0.5 * (y_gt0 + y_gt1), z_cross_high - 0.004),
            bevel=0.003, segs=1, mat_idx=0
        )
        bmesh.ops.remove_doubles(bm_st, verts=bm_st.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_st, faces=bm_st.faces)
        create_mesh_obj(f'PushBarStay_{side}', bm_st, [mats['trim_black']], smooth_angle_deg=35.0)

    # 2) `PushBarCrossHigh` & `PushBarCrossLow`: stout horizontal tubular steel crossbars
    #    Leaves `PlateFront` (`z = 0.505..0.652`) 100% open & unobstructed!
    def _build_crossbar(name, z_bars):
        bm_c = bmesh.new()
        for zb, rad_b in z_bars:
            yc = _up_y_at(zb) + 0.028
            pts_c = [
                Vector((-x_upright + 0.006, yc - 0.006 * math.cos(0.5 * math.pi * (u)), zb))
                for u in (-1.0, -0.5, 0.0, 0.5, 1.0)
            ]
            # Correct exact X interpolation across [-x_upright, +x_upright]
            pts_c = [
                Vector(((-x_upright + 0.004) + (2.0 * (x_upright - 0.004)) * (k / 6.0),
                        yc - 0.008 * math.sin(math.pi * (k / 6.0)),
                        zb))
                for k in range(7)
            ]
            add_tube_along_curve(bm_c, pts_c, rad_b, segs=12, mat_idx=0, cap_ends=True)
        bmesh.ops.remove_doubles(bm_c, verts=bm_c.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
        create_mesh_obj(name, bm_c, [mats['trim_black']], smooth_angle_deg=48.0)

    _build_crossbar('PushBarCrossHigh', [(z_cross_high, 0.019)])
    _build_crossbar('PushBarCrossLow', [(z_cross_low, 0.019), (z_cross_chin, 0.017)])

    # 3) `PushBarWing_L/R` (clean single smooth wrap-around upper steel rail -> ZERO spikes on LOD1/LOD2!) +
    #    `PushBarWing_L/R_Clamp` (parallel lower wing rail + vertical gusset + end loop -> full twin-tier PIT bar on LOD0,
    #    auto-dropped cleanly on LOD1/LOD2 via `_Clamp` suffix!)
    if include_wings:
        for side, sx in (('L', 1.0), ('R', -1.0)):
            bm_w = bmesh.new()
            bm_wc = bmesh.new()
            # Start cleanly off the FRONT face of PushBarUpright (`+0.006`) and densely raycast-clear BOTH
            # `wing_z_hi` AND `wing_z_lo` across 14 stations so the twin PIT tubes NEVER clip the front bumper cheek!
            y_start = _up_y_at(wing_z_hi) + 0.006
            raw_pts = [
                (x_upright + 0.000, y_start),
                (x_upright + 0.100, y_start + 0.002),
                (x_upright + 0.200, y_start + 0.008),
                (x_upright + 0.300, y_start + 0.022),
                (x_upright + 0.390, y_start + 0.052),
                (x_upright + 0.465, y_start + 0.100),
                (x_upright + 0.525, y_start + 0.165),
                (wing_x_outer - 0.032, y_start + 0.240),
                (wing_x_outer - 0.006, y_start + 0.325),
                (wing_x_outer,      max(wing_y_rear, y_start + 0.415)),
            ]
            wing_xy = []
            for k_pt, (ax, yy) in enumerate(raw_pts):
                # Enforce strict >= 36 mm forward & >= 32 mm lateral clearance off real Body at BOTH bar heights!
                for zz_chk in (wing_z_lo, wing_z_hi):
                    h_f, _, _, _ = body_bvh.ray_cast(Vector((sx * ax, -3.5, zz_chk)), Vector((0, 1, 0)), 2.5)
                    if h_f is not None and h_f.y < -1.65:
                        yy = min(yy, h_f.y - 0.036)
                    h_s, _, _, _ = body_bvh.ray_cast(Vector((sx * 2.0, yy, zz_chk)), Vector((-sx, 0, 0)), 3.0)
                    if h_s is not None and abs(h_s.x) > 0.72:
                        ax = max(ax, abs(h_s.x) + 0.032)
                wing_xy.append((sx * ax, yy))
            # 2-pass smooth fairing while preserving outer clearance envelope
            for _ in range(2):
                tmp = wing_xy[:]
                for k in range(1, len(wing_xy) - 1):
                    px_s = 0.25 * tmp[k - 1][0] + 0.50 * tmp[k][0] + 0.25 * tmp[k + 1][0]
                    py_s = 0.25 * tmp[k - 1][1] + 0.50 * tmp[k][1] + 0.25 * tmp[k + 1][1]
                    # Never smooth inward into the bumper cheek!
                    wing_xy[k] = (
                        sx * max(abs(px_s), abs(tmp[k][0]) - 0.004),
                        min(py_s, tmp[k][1] + 0.004),
                    )
            pts_hi = [Vector((px, py, wing_z_hi)) for px, py in wing_xy]
            pts_lo = [Vector((px, py, wing_z_lo)) for px, py in wing_xy]
            # Primary clean single tubular wing bar on `PushBarWing_L/R` (zero spikes at 48t L1 & 20t L2!)
            add_tube_along_curve(bm_w, pts_hi, 0.0165, segs=10, mat_idx=0, cap_ends=True)
            bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts, dist=1e-5)
            bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
            create_mesh_obj(f'PushBarWing_{side}', bm_w, [mats['trim_black']], smooth_angle_deg=48.0)

            # Secondary lower parallel wing bar + smooth outer C-loop + gusset strut on `PushBarWing_L/R_Clamp` (LOD0!)
            p_end_hi, p_end_lo = pts_hi[-1], pts_lo[-1]
            p_mid_end = 0.5 * (p_end_hi + p_end_lo) + Vector((0.0, 0.016, 0.0))
            add_tube_along_curve(bm_wc, pts_lo + [p_mid_end, p_end_hi], 0.0160, segs=10, mat_idx=0, cap_ends=True)
            add_tube_along_curve(bm_wc, [pts_lo[5], pts_hi[5]], 0.0125, segs=8, mat_idx=0, cap_ends=True)
            p_tie_in = Vector((p_mid_end.x - sx * 0.075, p_mid_end.y + 0.042, p_mid_end.z))
            add_tube_along_curve(bm_wc, [p_mid_end, p_tie_in], 0.011, segs=8, mat_idx=0, cap_ends=True)
            bmesh.ops.remove_doubles(bm_wc, verts=bm_wc.verts, dist=1e-5)
            bmesh.ops.recalc_face_normals(bm_wc, faces=bm_wc.faces)
            create_mesh_obj(f'WingGuard_{side}_Clamp', bm_wc, [mats['trim_black']], smooth_angle_deg=48.0)

    # 4) `PushBarLampRed` (+X driver) & `PushBarLampBlue` (-X passenger):
    #    4 crisp compact dual-tier high-intensity LED strobe lightheads mounted cleanly on upper & lower crossbars!
    for name, sx, em_mat in (
        ('PushBarLampRed',   1.0, mats['emerg_red']),
        ('PushBarLampBlue', -1.0, mats['emerg_blue']),
    ):
        bm_l = bmesh.new()
        # Mats: 0=VehicleTrimBlack (slim anodized housing bezel), 1=VehicleEmergencyRed/Blue (crisp LED lens)
        for z_bar, x_off, z_off in (
            (z_cross_high, 0.175, -0.002),  # upper crossbar LED strobe
            (z_cross_low,  0.195,  0.024),  # lower crossbar top-mounted LED strobe (`ref_patrolsuv_front34.jpg`!)
        ):
            yl = _up_y_at(z_bar) + 0.016 - 0.008 * math.sin(math.pi * 0.25)
            xc_l = sx * x_off
            zc_l = z_bar + z_off
            add_beveled_box(bm_l, (0.082, 0.024, 0.024), (xc_l, yl, zc_l), bevel=0.003, segs=1, mat_idx=0)
            add_beveled_box(bm_l, (0.070, 0.010, 0.015), (xc_l, yl - 0.010, zc_l), bevel=0.002, segs=1, mat_idx=1)
        bmesh.ops.remove_doubles(bm_l, verts=bm_l.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_l, faces=bm_l.faces)
        create_mesh_obj(name, bm_l, [mats['trim_black'], em_mat], smooth_angle_deg=35.0)


def build_police_spotlight(
    body_bvh,
    mats,
    a_pillar_y=-0.735,
    a_pillar_z=1.220,
    lamp_radius=0.068,
):
    """Build an authentic driver-side (+X) A-pillar Unity-style police search spotlight matching
    `ref_patrolsuv_{front34,rear34,side}.jpg` using exact `build_lods.py` mesh names:
      - `SpotlightHousing`: deep gloss-black aerodynamic teardrop bucket (`VehicleTrimGloss`, kept L0/1/2!)
      - `SpotlightReflector`: chrome bezel ring, parabolic mirror reflector & clear glass lens (auto-dropped L1/2!)
      - `SpotlightCollar`: angled chrome pass-through shaft + matte-black rubber A-pillar gasket collar (auto-dropped L1/2!)
      - `SpotlightHandle`: interior adjustment pistol-grip handle tucked inside driver A-pillar (auto-dropped L1/2!)
    """
    remove_by_prefix(('Spotlight',))

    # Raycast driver (+X) A-pillar surface cleanly so mounting collar seats with ZERO gap!
    h_ap, _, _, _ = body_bvh.ray_cast(Vector((2.0, a_pillar_y, a_pillar_z)), Vector((-1, 0, 0)), 2.5)
    ap_x = h_ap.x if (h_ap is not None and 0.55 < h_ap.x < 0.88) else 0.715
    p_mount = Vector((ap_x, a_pillar_y, a_pillar_z))
    # Position lamp bucket cleanly outboard & slightly forward/up of A-pillar (clear of hood & mirror!)
    p_lamp = Vector((ap_x + 0.098, a_pillar_y - 0.072, a_pillar_z + 0.044))

    # 1) `SpotlightHousing`: sleek 16-segment aerodynamic parabolic gloss-black teardrop pod + integrated dark
    #    A-pillar mounting post & recessed concave dark front cup (kept solidly anchored & smoothly dark on LOD1/LOD2,
    #    NEVER floating and NEVER a flat bright-grey stop-sign hexagon!)
    bm_h = bmesh.new()
    # Mats: 0=VehicleTrimGloss (gloss-black teardrop bucket + dark concave inner cup), 1=VehicleTrimBlack (A-pillar post)
    R = lamp_radius
    prof_h = [
        (R * 0.98, -0.018),
        (R * 1.03, -0.007),
        (R * 1.04,  0.014),
        (R * 0.95,  0.044),
        (R * 0.72,  0.074),
        (R * 0.38,  0.091),
        (0.004,     0.097),
    ]
    n_seg_h = 16
    rings_h = []
    for rr, dy in prof_h:
        rings_h.append([
            bm_h.verts.new(p_lamp + Vector((rr * math.cos(2.0 * math.pi * k / n_seg_h), dy, rr * math.sin(2.0 * math.pi * k / n_seg_h))))
            for k in range(n_seg_h)
        ])
    for ra, rb in zip(rings_h, rings_h[1:]):
        for k in range(n_seg_h):
            k2 = (k + 1) % n_seg_h
            f = bm_h.faces.new((ra[k], ra[k2], rb[k2], rb[k]))
            f.material_index = 0; f.smooth = True
    try:
        bm_h.faces.new(list(reversed(rings_h[-1]))).material_index = 0
    except ValueError:
        pass
    # Recessed dark concave interior cup (`dy = +0.006 .. +0.014`, strictly behind LOD0 `SpotlightReflector` mirror dish!)
    # Guarantees a sleek rounded dark spotlight pod on LOD1/LOD2 with ZERO flat bright-grey polygon face!
    cup_r1 = [
        bm_h.verts.new(p_lamp + Vector((R * 0.88 * math.cos(2.0 * math.pi * k / n_seg_h), -0.004, R * 0.88 * math.sin(2.0 * math.pi * k / n_seg_h))))
        for k in range(n_seg_h)
    ]
    cup_r2 = [
        bm_h.verts.new(p_lamp + Vector((R * 0.45 * math.cos(2.0 * math.pi * k / n_seg_h),  0.010, R * 0.45 * math.sin(2.0 * math.pi * k / n_seg_h))))
        for k in range(n_seg_h)
    ]
    for k in range(n_seg_h):
        k2 = (k + 1) % n_seg_h
        f_r = bm_h.faces.new((rings_h[0][k2], rings_h[0][k], cup_r1[k], cup_r1[k2]))
        f_r.material_index = 0; f_r.smooth = True
        f_c = bm_h.faces.new((cup_r1[k2], cup_r1[k], cup_r2[k], cup_r2[k2]))
        f_c.material_index = 0; f_c.smooth = True
    try:
        f_fc = bm_h.faces.new(cup_r2)
        f_fc.material_index = 0; f_fc.smooth = True
    except ValueError:
        pass
    # Solid lower swivel yoke + integrated dark A-pillar mounting post seated deep into A-pillar (`-28 mm` inboard!)
    # Cleanly coaxial inside LOD0 `SpotlightCollar` so LOD1/LOD2 stay 100% solidly anchored to the A-pillar!
    p_yoke = p_lamp + Vector((-0.020, 0.022, -R * 1.00))
    add_cylinder(bm_h, 0.015, 0.013, 0.032, p_lamp + Vector((-0.020, 0.022, -R * 0.88)), axis='Z', segs=8, mat_idx=0)
    add_tube_along_curve(
        bm_h,
        [p_mount + Vector((-0.028, 0.015, -0.008)), p_mount + Vector((0.006, -0.003, 0.001)), p_yoke],
        [0.016, 0.011, 0.0082], segs=8, mat_idx=1, cap_ends=True
    )
    bmesh.ops.remove_doubles(bm_h, verts=bm_h.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    ob_h = create_mesh_obj('SpotlightHousing', bm_h, [mats['trim_gloss'], mats['trim_black']], smooth_angle_deg=58.0)
    apply_class_a_normals(ob_h, crease_deg=58.0)

    # 2) `SpotlightReflector`: gleaming chrome retaining bezel + recessed chrome parabolic reflector + clear glass lens
    bm_r = bmesh.new()
    # Mats: 0=VehicleChrome (retaining bezel ring), 1=VehicleLampReflector (mirror dish + bulb cap), 2=VehicleHeadlampLens (domed glass!)
    n_seg = 24
    bez_prof = [
        (R * 1.03, -0.014),
        (R * 1.04, -0.022),
        (R * 0.94, -0.024),
        (R * 0.90, -0.015),
    ]
    r_bez = []
    for rr, dy in bez_prof:
        r_bez.append([
            bm_r.verts.new(p_lamp + Vector((rr * math.cos(2.0 * math.pi * k / n_seg), dy, rr * math.sin(2.0 * math.pi * k / n_seg))))
            for k in range(n_seg)
        ])
    for ra, rb in zip(r_bez, r_bez[1:]):
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            f = bm_r.faces.new((ra[k], ra[k2], rb[k2], rb[k]))
            f.material_index = 0; f.smooth = True

    # Parabolic internal mirror dish (strictly in front of `SpotlightHousing` inner cup `dy=+0.010`!)
    dish_prof = [
        (R * 0.90, -0.015),
        (R * 0.68, -0.006),
        (R * 0.38,  0.001),
        (0.010,     0.004),
    ]
    r_dish = []
    for rr, dy in dish_prof:
        r_dish.append([
            bm_r.verts.new(p_lamp + Vector((rr * math.cos(2.0 * math.pi * k / n_seg), dy, rr * math.sin(2.0 * math.pi * k / n_seg))))
            for k in range(n_seg)
        ])
    for ra, rb in zip(r_dish, r_dish[1:]):
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            f = bm_r.faces.new((ra[k2], ra[k], rb[k], rb[k2]))
            f.material_index = 1; f.smooth = True
    add_cylinder(bm_r, 0.010, 0.008, 0.016, p_lamp + Vector((0.0, -0.004, 0.0)), axis='Y', segs=12, mat_idx=1)

    # Clear curved glass spotlight lens
    lens_prof = [
        (R * 0.92, -0.019),
        (R * 0.66, -0.026),
        (R * 0.34, -0.030),
        (0.004,    -0.032),
    ]
    r_ln = []
    for rr, dy in lens_prof:
        r_ln.append([
            bm_r.verts.new(p_lamp + Vector((rr * math.cos(2.0 * math.pi * k / n_seg), dy, rr * math.sin(2.0 * math.pi * k / n_seg))))
            for k in range(n_seg)
        ])
    for ra, rb in zip(r_ln, r_ln[1:]):
        for k in range(n_seg):
            k2 = (k + 1) % n_seg
            f = bm_r.faces.new((ra[k], ra[k2], rb[k2], rb[k]))
            f.material_index = 2; f.smooth = True
    bmesh.ops.remove_doubles(bm_r, verts=bm_r.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_r, faces=bm_r.faces)
    create_mesh_obj('SpotlightReflector', bm_r, [mats['chrome'], mats['reflector'], mats['head_lens']], smooth_angle_deg=54.0)

    # 3) `SpotlightCollar`: articulated gleaming chrome pass-through shaft + matte-black rubber A-pillar grommet collar
    #    Wraps cleanly AROUND the integrated dark inner post of `SpotlightHousing` -> zero gap on LOD0/1/2!
    bm_c = bmesh.new()
    p_in = p_mount + Vector((-0.055, 0.028, -0.018))
    add_tube_along_curve(bm_c, [p_in, p_mount + Vector((0.008, -0.004, 0.001)), p_yoke], 0.0098, segs=12, mat_idx=0, cap_ends=True)
    # Tapered matte-black rubber mounting collar seated deep INTO A-pillar (`-34 mm` inboard to `+10 mm` outboard!)
    add_tube_along_curve(
        bm_c,
        [p_mount + Vector((-0.034, 0.018, -0.010)), p_mount + Vector((0.010, -0.005, 0.002))],
        [0.022, 0.014], segs=14, mat_idx=1, cap_ends=True
    )
    bmesh.ops.remove_doubles(bm_c, verts=bm_c.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_c, faces=bm_c.faces)
    create_mesh_obj('SpotlightCollar', bm_c, [mats['chrome'], mats['trim_black']], smooth_angle_deg=45.0)

    # 4) `SpotlightHandle`: sleek interior ergonomic adjustment grip tucked inside driver A-pillar
    bm_hd = bmesh.new()
    add_tube_along_curve(bm_hd, [p_in, p_in + Vector((-0.032, 0.032, -0.022)), p_in + Vector((-0.042, 0.046, -0.068))], [0.012, 0.014, 0.011], segs=10, mat_idx=0, cap_ends=True)
    bmesh.ops.remove_doubles(bm_hd, verts=bm_hd.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_hd, faces=bm_hd.faces)
    create_mesh_obj('SpotlightHandle', bm_hd, [mats['trim_black']], smooth_angle_deg=45.0)


def build_police_antennas_and_partition(
    body_bvh,
    mats,
    whip_xy=((0.24, 1.06), (-0.24, 1.06)),
    whip_height=0.33,
    partition_y=0.35,
    part_x_half=0.64,
    part_z_bot=0.64,
    part_z_top=1.50,
):
    """Build dual rear roof NMO patrol communications whip antennas (`RoofAntennaBase_L/R`,
    `RoofAntennaWhip_L/R`) AND an authentic dark tubular-frame diamond wire-mesh interior
    prisoner partition (`Partition`, auto-dropped cleanly on LOD1/LOD2!) visible through the cabin windows!
    """
    remove_by_prefix(('RoofAntennaBase_', 'RoofAntennaWhip_', 'Partition'))

    def _roof_z(xx, yy):
        h, _, _, _ = body_bvh.ray_cast(Vector((xx, yy, 2.5)), Vector((0, 0, -1)), 2.0)
        return h.z if (h is not None and 1.15 < h.z < 1.90) else 1.630

    # 1) Dual rear roof NMO coax antenna bases + slender aft-raked tapered black steel whips (`ref_patrolsuv_*.jpg`!)
    for idx, (ax, ay) in enumerate(whip_xy):
        tag = 'L' if ax >= 0 else 'R'
        rz = _roof_z(ax, ay)
        bm_b = bmesh.new()
        add_cylinder(bm_b, 0.017, 0.014, 0.014, (ax, ay, rz + 0.004), axis='Z', segs=14, mat_idx=0)
        add_cylinder(bm_b, 0.011, 0.008, 0.018, (ax, ay, rz + 0.017), axis='Z', segs=12, mat_idx=0)
        bmesh.ops.remove_doubles(bm_b, verts=bm_b.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_b, faces=bm_b.faces)
        create_mesh_obj(f'RoofAntennaBase_{tag}', bm_b, [mats['trim_black']], smooth_angle_deg=40.0)

        bm_w = bmesh.new()
        pts_w = [
            Vector((ax, ay,        rz + 0.024)),
            Vector((ax, ay + 0.010, rz + 0.024 + whip_height * 0.50)),
            Vector((ax, ay + 0.024, rz + 0.024 + whip_height)),
        ]
        add_tube_along_curve(bm_w, pts_w, [0.0034, 0.0024, 0.0014], segs=6, mat_idx=0, cap_ends=True)
        bmesh.ops.remove_doubles(bm_w, verts=bm_w.verts, dist=1e-5)
        bmesh.ops.recalc_face_normals(bm_w, faces=bm_w.faces)
        create_mesh_obj(f'RoofAntennaWhip_{tag}', bm_w, [mats['trim_black']], smooth_angle_deg=45.0)

    # 2) Visible Interior Tubular Steel & Diamond Wire-Mesh Prisoner Partition (`Partition`, LOD0 only!)
    #    Positioned cleanly behind front seats so diamond lattice reads crisply through side & front glass!
    bm_pt = bmesh.new()
    # Outer perimeter tubular steel roll-bar frame (follows upper cabin roof taper cleanly!)
    x_top_hw = part_x_half * 0.84
    frame_loop = [
        Vector((-part_x_half, partition_y, part_z_bot)),
        Vector((-part_x_half, partition_y, part_z_bot + 0.42)),
        Vector((-x_top_hw,    partition_y, part_z_top)),
        Vector(( x_top_hw,    partition_y, part_z_top)),
        Vector(( part_x_half, partition_y, part_z_bot + 0.42)),
        Vector(( part_x_half, partition_y, part_z_bot)),
    ]
    add_tube_along_curve(bm_pt, frame_loop, 0.015, segs=8, mat_idx=0, cap_ends=True)
    # Horizontal mid crossbar dividing lower solid kick bulkhead from upper diamond security wire-mesh!
    z_mesh_lo = part_z_bot + 0.36
    z_mesh_hi = part_z_top - 0.02
    add_tube_along_curve(
        bm_pt,
        [Vector((-part_x_half, partition_y, z_mesh_lo)), Vector((part_x_half, partition_y, z_mesh_lo))],
        0.013, segs=6, mat_idx=0, cap_ends=True
    )
    # Lower matte-black solid polycarbonate/steel kick bulkhead below seatback height
    add_beveled_box(
        bm_pt, (part_x_half * 1.94, 0.014, z_mesh_lo - part_z_bot),
        (0.0, partition_y, 0.5 * (part_z_bot + z_mesh_lo)),
        bevel=0.002, segs=1, mat_idx=0
    )

    # Crisp diagonal diamond wire-mesh bars across the upper window zone (`z_mesh_lo .. z_mesh_hi`)!
    def _part_hw(zz):
        t = max(0.0, min(1.0, (zz - (part_z_bot + 0.42)) / max(1e-4, part_z_top - (part_z_bot + 0.42))))
        return part_x_half * (1.0 - t) + x_top_hw * t

    mesh_h = z_mesh_hi - z_mesh_lo
    spacing = 0.095
    for sgn in (1.0, -1.0):
        # Line family: x - sgn * (z - z_mesh_lo) = c
        c_val = -part_x_half - mesh_h
        while c_val <= part_x_half + mesh_h:
            # Intersect diagonal line with trapezoid [z_mesh_lo, z_mesh_hi] & |x| <= _part_hw(z)
            samples = []
            for k in range(13):
                zz = z_mesh_lo + mesh_h * (k / 12.0)
                xx = c_val + sgn * (zz - z_mesh_lo)
                if abs(xx) <= _part_hw(zz) - 0.012:
                    samples.append(Vector((xx, partition_y, zz)))
            if len(samples) >= 2:
                add_tube_along_curve(bm_pt, [samples[0], samples[-1]], 0.0036, segs=4, mat_idx=0, cap_ends=False)
            c_val += spacing

    # Interior rear-door side-window diamond security screens (`x = ±0.64, y = 0.42..1.05, z = 1.18..1.48`,
    # matching `ref_patrolsuv_side.jpg` & `ref_patrolsuv_rear34.jpg` — clearly visible through rear door glass!)
    sy0, sy1 = partition_y + 0.06, partition_y + 0.68
    sz0, sz1 = max(1.17, part_z_top - 0.32), part_z_top - 0.01
    for sx_sc in (1.0, -1.0):
        def _side_x(zz):
            t = max(0.0, min(1.0, (zz - sz0) / max(1e-4, sz1 - sz0)))
            return sx_sc * (part_x_half * (1.04 - 0.16 * t))
        # Slim outer frame around rear window screen
        sc_frame = [
            Vector((_side_x(sz0), sy0, sz0)),
            Vector((_side_x(sz1), sy0, sz1)),
            Vector((_side_x(sz1), sy1, sz1)),
            Vector((_side_x(sz0), sy1, sz0)),
            Vector((_side_x(sz0), sy0, sz0)),
        ]
        add_tube_along_curve(bm_pt, sc_frame, 0.0065, segs=4, mat_idx=0, cap_ends=False)
        # Diagonal diamond wire-mesh security bars visible in side profile!
        s_sp = 0.078
        sh = sz1 - sz0
        for sgn in (1.0, -1.0):
            c_s = sy0 - sh
            while c_s <= sy1 + sh:
                pts_s = []
                for k in range(9):
                    zz = sz0 + sh * (k / 8.0)
                    yy = c_s + sgn * (zz - sz0)
                    if sy0 + 0.008 <= yy <= sy1 - 0.008:
                        pts_s.append(Vector((_side_x(zz), yy, zz)))
                if len(pts_s) >= 2:
                    add_tube_along_curve(bm_pt, [pts_s[0], pts_s[-1]], 0.0030, segs=4, mat_idx=0, cap_ends=False)
                c_s += s_sp

    bmesh.ops.remove_doubles(bm_pt, verts=bm_pt.verts, dist=1e-5)
    bmesh.ops.recalc_face_normals(bm_pt, faces=bm_pt.faces)
    create_mesh_obj('Partition', bm_pt, [mats['trim_black']], smooth_angle_deg=35.0)
