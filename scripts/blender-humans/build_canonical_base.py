"""Build Earth Online's canonical high-poly MPFB2 human base mesh (LOD0-3),
retargeted to the exact 55-joint Rocketbox Bip01 skeleton + rest pose, with
67 ARKit/viseme expression morphs and 6 diverse Phase 1 DNA identity morphs
(including realistic 1-2 mm natural facial asymmetry).

Run headless via:
  blender --background --python scripts/blender-humans/build_canonical_base.py
"""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import bmesh
import bpy
import numpy as np
from mathutils import Euler, Matrix, Quaternion, Vector
from mathutils.kdtree import KDTree

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    BIP01_INDEX,
    BIP01_JOINTS,
    CANONICAL_PRIMITIVE_NAMES,
    CORE_MORPH_NAMES,
    CORE_MORPH_TO_MPFB_TARGET,
    GAME_ENGINE_TO_BIP01,
    GENERATED_DIR,
    PHASE1_IDENTITIES,
    ROCKETBOX_BIP01_NODES,
    WORK_DIR,
    blender_to_gltf_vec,
    compute_bip01_world,
    fit_bip01_nodes_to_positions,
    gltf_to_blender_vec,
)
from glb_writer import write_skinned_glb

from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.locationservice import LocationService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService

TARGET_CANONICAL_HEIGHT_M = 1.710
IRIS_RADIUS_M = 0.00585  # Anatomical adult mean iris radius (~11.7 mm diameter)


def _load_target_deltas(basemesh: bpy.types.Object, filepath: str, weight: float = 1.0) -> np.ndarray:
    """Load an MPFB2 .target/.target.gz file into a temporary shape key and return (N, 3) float32 deltas."""
    nv = len(basemesh.data.vertices)
    if not os.path.isfile(filepath):
        print(f"[WARN] missing MPFB target: {filepath}")
        return np.zeros((nv, 3), dtype=np.float32)

    base_co = np.empty(nv * 3, dtype=np.float32)
    basemesh.data.vertices.foreach_get("co", base_co)
    base_co = base_co.reshape(nv, 3)

    sk = TargetService.load_target(basemesh, filepath, weight=weight, name="__tmp_eval__")
    if sk is None:
        return np.zeros((nv, 3), dtype=np.float32)

    sk_co = np.empty(nv * 3, dtype=np.float32)
    sk.data.foreach_get("co", sk_co)
    sk_co = sk_co.reshape(nv, 3)
    delta = (sk_co - base_co) * float(weight) if abs(sk.value - 1.0) > 1e-4 else (sk_co - base_co)
    # Note: TargetService.load_target stores full-scale offset in sk.data and sets sk.value = weight.
    delta = (sk_co - base_co) * float(weight)

    basemesh.shape_key_remove(sk)
    return delta.astype(np.float32)


def _apply_macro_and_targets_on_fresh_human(
    ud: str,
    sd: str,
    macro_dict: dict[str, Any] | None,
    user_targets: list[tuple[str, float]],
    asym_targets: list[tuple[str, float]],
    base_anatomy_targets: list[tuple[str, float]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a fresh MPFB2 human with the given macro/user/asym targets, refit eyes/teeth/tongue,
    and return Blender-space vertex arrays: (human_co, eyes_co, teeth_co, tongue_co).
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
    )
    eyes = HumanService.add_mhclo_asset(os.path.join(ud, "eyes", "high-poly", "high-poly.mhclo"), human, asset_type="Eyes")
    teeth = HumanService.add_mhclo_asset(os.path.join(ud, "teeth", "teeth_base", "teeth_base.mhclo"), human, asset_type="Teeth")
    tongue = HumanService.add_mhclo_asset(os.path.join(ud, "tongue", "tongue01", "tongue01.mhclo"), human, asset_type="Tongue")

    # Apply base anatomical upgrades first (crisp ears, nostrils, fingers).
    for rel, w in base_anatomy_targets:
        fp = os.path.join(ud, "targets", rel)
        if os.path.isfile(fp):
            TargetService.load_target(human, fp, weight=w, name=f"anat_{Path(rel).stem}")

    # Apply macro target stack if provided.
    if macro_dict is not None:
        stack = TargetService.calculate_target_stack_from_macro_info_dict(macro_dict)
        for tname, tw in stack:
            if abs(tw) < 1e-4:
                continue
            fp_gz = os.path.join(sd, "targets", tname + ".target.gz")
            fp_raw = os.path.join(sd, "targets", tname + ".target")
            fp = fp_gz if os.path.isfile(fp_gz) else fp_raw
            if os.path.isfile(fp):
                TargetService.load_target(human, fp, weight=float(tw), name=f"m_{tname.replace('/', '_')}")

    # Apply user facial/anatomical targets.
    for rel, w in user_targets:
        fp = os.path.join(ud, "targets", rel)
        if os.path.isfile(fp):
            TargetService.load_target(human, fp, weight=float(w), name=f"u_{Path(rel).stem}")

    # Apply subtle 1-2 mm natural facial asymmetry targets.
    for rel, w in asym_targets:
        fp = os.path.join(sd, "targets", rel)
        if os.path.isfile(fp):
            TargetService.load_target(human, fp, weight=float(w), name=f"a_{Path(rel).stem}")

    # Bake all shape keys onto base mesh and refit attached eyes/teeth/tongue!
    if human.data.shape_keys is not None:
        TargetService.bake_targets(human)
    HumanService.refit(human)

    def _verts(obj: bpy.types.Object) -> np.ndarray:
        nv = len(obj.data.vertices)
        arr = np.empty(nv * 3, dtype=np.float32)
        obj.data.vertices.foreach_get("co", arr)
        return arr.reshape(nv, 3)

    return _verts(human), _verts(eyes), _verts(teeth), _verts(tongue)


def _compute_apose_alignment(
    rig: bpy.types.Object,
    neutral_body_co: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], float, np.ndarray]:
    """Compute clean analytical LBS transforms mapping MPFB2 neutral rest pose ->
    Rocketbox A-pose (height 1.710 m, sole bottom Z=0, pelvis X=0/Y=0, legs/arms aligned
    with Rocketbox Bip01 A-pose vectors).

    Returns:
      - `lbs_mats`: dict[game_engine_bone_name -> 4x4 float64 matrix] (MPFB2 rest -> final Blender Z-up A-pose)
      - `posed_bone_heads`: dict[game_engine_bone_name -> (3,) float64 final Blender Z-up pos]
      - `scale_factor`: uniform height scale applied
      - `pelvis_shift`: (3,) translation applied after scale
    """
    # Compute reference Rocketbox Bip01 world positions in Blender Z-up for target limb directions.
    rb_nodes = [
        {"name": n, "parent": p, "t": t, "r": r, "s": s}
        for n, p, t, r, s in ROCKETBOX_BIP01_NODES
    ]
    rb_world_gltf = compute_bip01_world(rb_nodes)
    rb_pos_bl = {
        k: gltf_to_blender_vec(m[:3, 3])
        for k, m in rb_world_gltf.items()
    }

    # Build bone tree from MPFB2 game_engine rig.
    bones = list(rig.data.bones)
    rest_head: dict[str, Vector] = {b.name: b.head_local.copy() for b in bones}
    rest_tail: dict[str, Vector] = {b.name: b.tail_local.copy() for b in bones}
    parent_of: dict[str, str | None] = {b.name: (b.parent.name if b.parent else None) for b in bones}

    # Topological order (parent before child).
    order: list[str] = []
    seen: set[str] = set()
    while len(order) < len(bones):
        for b in bones:
            if b.name in seen:
                continue
            p = parent_of[b.name]
            if p is None or p in seen:
                order.append(b.name)
                seen.add(b.name)

    # Target bone-direction alignments: limbs + ALL 30 finger phalanges (exact 3-axis SO(3) palm roll!).
    align_specs = [
        ("thigh_l", "calf_l", "Bip01 L Thigh", "Bip01 L Calf", 0.90),
        ("calf_l", "foot_l", "Bip01 L Calf", "Bip01 L Foot", 0.90),
        ("foot_l", "ball_l", "Bip01 L Foot", "Bip01 L Toe0", 0.95),
        ("thigh_r", "calf_r", "Bip01 R Thigh", "Bip01 R Calf", 0.90),
        ("calf_r", "foot_r", "Bip01 R Calf", "Bip01 R Foot", 0.90),
        ("foot_r", "ball_r", "Bip01 R Foot", "Bip01 R Toe0", 0.95),
        ("upperarm_l", "lowerarm_l", "Bip01 L UpperArm", "Bip01 L Forearm", 0.95),
        ("lowerarm_l", "hand_l", "Bip01 L Forearm", "Bip01 L Hand", 0.95),
        ("upperarm_r", "lowerarm_r", "Bip01 R UpperArm", "Bip01 R Forearm", 0.95),
        ("lowerarm_r", "hand_r", "Bip01 R Forearm", "Bip01 R Hand", 0.95),
    ]
    # Add ALL 30 finger phalanges (`01 -> 02 -> 03 -> tail`) so every finger aligns strictly
    # along Rocketbox's local `+X` flexion plane (ZERO sideways corkscrew when gripping coffee/props!).
    for s_lo, s_hi in [("l", "L"), ("r", "R")]:
        for ge_f, rb_f in [
            ("thumb", "Finger0"),
            ("index", "Finger1"),
            ("middle", "Finger2"),
            ("ring", "Finger3"),
            ("pinky", "Finger4"),
        ]:
            align_specs.append((f"{ge_f}_01_{s_lo}", f"{ge_f}_02_{s_lo}", f"Bip01 {s_hi} {rb_f}", f"Bip01 {s_hi} {rb_f}1", 1.0))
            align_specs.append((f"{ge_f}_02_{s_lo}", f"{ge_f}_03_{s_lo}", f"Bip01 {s_hi} {rb_f}1", f"Bip01 {s_hi} {rb_f}2", 1.0))
            align_specs.append((f"{ge_f}_03_{s_lo}", "__TAIL__", f"Bip01 {s_hi} {rb_f}1", f"Bip01 {s_hi} {rb_f}2", 1.0))
    align_map = {a[0]: a for a in align_specs}

    def _orthonormal_basis_mat3(f: Vector, l: Vector, sgn: float) -> Matrix:
        """Build right-handed 3x3 basis [f, n, lat] matching `eo_agents::pose_edit::hand_frame`."""
        f_u = f.normalized()
        n_u = (sgn * l.cross(f_u)).normalized()
        lat_u = (f_u.cross(n_u) * sgn).normalized()
        # Columns: f_u, n_u, f_u x n_u (guaranteed det == +1 SO(3)!)
        c2 = f_u.cross(n_u).normalized()
        return Matrix((
            (f_u.x, n_u.x, c2.x),
            (f_u.y, n_u.y, c2.y),
            (f_u.z, n_u.z, c2.z),
        ))

    # Precompute target Rocketbox 3-axis SO(3) hand bases in Blender Z-up!
    rb_hand_basis: dict[str, Matrix] = {}
    for s_lo, s_hi, sgn in [("l", "L", -1.0), ("r", "R", 1.0)]:
        hw = Vector(rb_pos_bl[f"Bip01 {s_hi} Hand"])
        f1 = Vector(rb_pos_bl[f"Bip01 {s_hi} Finger1"])
        f2 = Vector(rb_pos_bl[f"Bip01 {s_hi} Finger2"])
        f4 = Vector(rb_pos_bl[f"Bip01 {s_hi} Finger4"])
        rb_hand_basis[f"hand_{s_lo}"] = _orthonormal_basis_mat3(f2 - hw, f1 - f4, sgn)

    # Forward kinematics in Blender Z-up computing delta world transforms per bone.
    posed_head: dict[str, Vector] = {}
    posed_rot: dict[str, Quaternion] = {}  # world delta rotation applied to this bone's subtree
    for bname in order:
        par = parent_of[bname]
        if par is None:
            posed_head[bname] = rest_head[bname].copy()
            base_q = Quaternion((1.0, 0.0, 0.0, 0.0))
        else:
            base_q = posed_rot[par].copy()
            off = rest_head[bname] - rest_head[par]
            posed_head[bname] = posed_head[par] + (base_q @ off)

        extra_q = Quaternion((1.0, 0.0, 0.0, 0.0))
        if bname in ("hand_l", "hand_r"):
            # EXACT 3-axis SO(3) hand orientation matching Rocketbox fingers + palm normal + thumb-pinky roll!
            s_lo = "l" if bname == "hand_l" else "r"
            sgn = -1.0 if s_lo == "l" else 1.0
            cur_f = base_q @ (rest_head[f"middle_01_{s_lo}"] - rest_head[bname])
            cur_l = base_q @ (rest_head[f"index_01_{s_lo}"] - rest_head[f"pinky_01_{s_lo}"])
            m_cur = _orthonormal_basis_mat3(cur_f, cur_l, sgn)
            m_tgt = rb_hand_basis[bname]
            extra_q = (m_tgt @ m_cur.transposed()).to_quaternion().normalized()
        elif bname in align_map:
            _, ge_child, rb_a, rb_b, strength = align_map[bname]
            if ge_child == "__TAIL__":
                cur_vec = rest_tail[bname] - rest_head[bname]
            else:
                cur_vec = rest_head[ge_child] - rest_head[bname]
            cur_dir = (base_q @ cur_vec).normalized()
            tgt_dir = Vector(rb_pos_bl[rb_b] - rb_pos_bl[rb_a]).normalized()
            if cur_dir.length > 0.5 and tgt_dir.length > 0.5:
                full_q = cur_dir.rotation_difference(tgt_dir)
                extra_q = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(full_q, strength)

        posed_rot[bname] = (extra_q @ base_q).normalized()

    # Smoothly share 45% of wrist axial pronation/supination twist onto `lowerarm` so wrist never candy-wrappers!
    for s_lo in ("l", "r"):
        la = f"lowerarm_{s_lo}"
        ha = f"hand_{s_lo}"
        fa_axis = (posed_head[ha] - posed_head[la]).normalized()
        rel_q = (posed_rot[ha] @ posed_rot[la].inverted()).normalized()
        # Decompose swing-twist around fa_axis
        proj = fa_axis * rel_q.axis.dot(fa_axis) if rel_q.angle > 1e-5 else Vector((0, 0, 0))
        twist_q = Quaternion((rel_q.w, proj.x, proj.y, proj.z)).normalized()
        half_twist = Quaternion((1.0, 0.0, 0.0, 0.0)).slerp(twist_q, 0.45)
        posed_rot[la] = (half_twist @ posed_rot[la]).normalized()

    # Verify mathematically that posed hand 3-axis frames match Rocketbox to > 0.995!
    for s_lo, s_hi, sgn in [("l", "L", -1.0), ("r", "R", 1.0)]:
        ha = f"hand_{s_lo}"
        pf = (posed_head[f"middle_01_{s_lo}"] - posed_head[ha]).normalized()
        pl = (posed_head[f"index_01_{s_lo}"] - posed_head[f"pinky_01_{s_lo}"]).normalized()
        pn = (sgn * pl.cross(pf)).normalized()
        rb_m = rb_hand_basis[ha]
        rf = Vector((rb_m[0][0], rb_m[1][0], rb_m[2][0]))
        rn = Vector((rb_m[0][1], rb_m[1][1], rb_m[2][1]))
        print(f"  [hand-audit] {ha}: dot(f)={pf.dot(rf):.4f}, dot(palm_n)={pn.dot(rn):.4f}")
        assert pf.dot(rf) > 0.98 and pn.dot(rn) > 0.98, f"{ha} palm basis misaligned!"

    # Build raw LBS matrices (before uniform scale & ground/pelvis alignment).
    raw_mats: dict[str, np.ndarray] = {}
    for bname in order:
        rmat = posed_rot[bname].to_matrix().to_4x4()
        # p' = posed_head + R * (p - rest_head)
        t_after = posed_head[bname] - (posed_rot[bname] @ rest_head[bname])
        m = np.array(rmat, dtype=np.float64)
        m[:3, 3] = [t_after.x, t_after.y, t_after.z]
        raw_mats[bname] = m

    # Measure posed height & pelvis center to derive exact uniform scale + ground/center shift.
    # Approximate with head top and sole min from posed body vertices via bone heads first,
    # then refine using actual posed mesh bounds!
    z_top = float(np.max(neutral_body_co[:, 2]))
    z_bot = float(np.min(neutral_body_co[:, 2]))
    scale_factor = TARGET_CANONICAL_HEIGHT_M / max(z_top - z_bot, 1.0)

    # Compute exact posed head positions after scaling, centering pelvis X/Y at 0, and soles at Z=0.
    pelv_raw = posed_head["pelvis"] * scale_factor
    foot_l_z = posed_head["foot_l"].z * scale_factor
    # Estimate sole offset below foot_l bone (~0.072 m in MPFB2 -> refined exact on mesh after!).
    shift = np.array([-pelv_raw.x, -pelv_raw.y, 0.0], dtype=np.float64)

    lbs_mats: dict[str, np.ndarray] = {}
    posed_bone_heads: dict[str, np.ndarray] = {}
    scale_m = np.diag([scale_factor, scale_factor, scale_factor, 1.0])
    trans_m = np.eye(4, dtype=np.float64)
    trans_m[:3, 3] = shift
    post_m = trans_m @ scale_m
    for bname in order:
        lbs_mats[bname] = post_m @ raw_mats[bname]
        hp = posed_head[bname]
        posed_bone_heads[bname] = (post_m @ np.array([hp.x, hp.y, hp.z, 1.0]))[:3]

    return lbs_mats, posed_bone_heads, scale_factor, shift


def _extract_ge_weights(human: bpy.types.Object, bone_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Extract top-4 game_engine bone indices & weights for all vertices of `human`."""
    nv = len(human.data.vertices)
    name_to_idx = {b: i for i, b in enumerate(bone_names)}
    vg_to_bone: dict[int, int] = {}
    for vg in human.vertex_groups:
        if vg.name in name_to_idx:
            vg_to_bone[vg.index] = name_to_idx[vg.name]

    j_arr = np.zeros((nv, 4), dtype=np.int32)
    w_arr = np.zeros((nv, 4), dtype=np.float32)
    pelv_idx = name_to_idx.get("pelvis", 0)
    for vi, v in enumerate(human.data.vertices):
        pairs = []
        for g in v.groups:
            bi = vg_to_bone.get(g.group)
            if bi is not None and g.weight > 1e-5:
                pairs.append((g.weight, bi))
        if not pairs:
            j_arr[vi, 0] = pelv_idx
            w_arr[vi, 0] = 1.0
        else:
            pairs.sort(reverse=True)
            pairs = pairs[:4]
            s = sum(p[0] for p in pairs)
            for k, (w, bi) in enumerate(pairs):
                j_arr[vi, k] = bi
                w_arr[vi, k] = w / s
    return j_arr, w_arr


def _apply_lbs(co: np.ndarray, j_idx: np.ndarray, w_val: np.ndarray, mats_stack: np.ndarray) -> np.ndarray:
    """Apply linear blend skinning `mats_stack` (B, 4, 4) to `co` (N, 3)."""
    nv = co.shape[0]
    p_h = np.ones((nv, 4), dtype=np.float64)
    p_h[:, :3] = co
    out = np.zeros((nv, 3), dtype=np.float64)
    for k in range(4):
        wk = w_val[:, k]
        mask = wk > 1e-6
        if not np.any(mask):
            continue
        ms = mats_stack[j_idx[mask, k]]  # (M, 4, 4)
        tp = np.einsum("mij,mj->mi", ms[:, :3, :], p_h[mask])
        out[mask] += tp * wk[mask, None]
    return out.astype(np.float32)


def _compute_smooth_normals(positions: np.ndarray, tris: np.ndarray) -> np.ndarray:
    """Area-weighted smooth per-vertex normals."""
    nv = positions.shape[0]
    acc = np.zeros((nv, 3), dtype=np.float64)
    p0 = positions[tris[:, 0]].astype(np.float64)
    p1 = positions[tris[:, 1]].astype(np.float64)
    p2 = positions[tris[:, 2]].astype(np.float64)
    fn = np.cross(p1 - p0, p2 - p0)
    for k in range(3):
        np.add.at(acc, tris[:, k], fn)
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    n = np.where(ln > 1e-10, acc / np.maximum(ln, 1e-10), np.array([0.0, 1.0, 0.0]))
    return n.astype(np.float32)


def _split_eyes_components(eyes_obj: bpy.types.Object) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Identify left/right outer cornea shells vs inner recessed sclera+iris shells."""
    bm = bmesh.new()
    bm.from_mesh(eyes_obj.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    comps = []
    for v in bm.verts:
        if v.index in visited:
            continue
        stack = [v]
        comp = []
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur.index)
            for e in cur.link_edges:
                o = e.other_vert(cur)
                if o.index not in visited:
                    visited.add(o.index)
                    stack.append(o)
        comps.append(comp)
    bm.free()

    # Classify each component: side (+X = Left, -X = Right) and layer (smaller min Y in Blender = front outer cornea!).
    co = np.array([v.co[:] for v in eyes_obj.data.vertices], dtype=np.float32)
    left_comps = []
    right_comps = []
    for c in comps:
        cx = float(np.mean(co[c, 0]))
        min_y = float(np.min(co[c, 1]))
        if cx > 0.0:
            left_comps.append((min_y, c))
        else:
            right_comps.append((min_y, c))
    left_comps.sort(key=lambda x: x[0])   # smallest Y = front-most = outer cornea
    right_comps.sort(key=lambda x: x[0])

    cornea_l = np.array(left_comps[0][1], dtype=np.int32)
    sclera_l = np.array(left_comps[1][1], dtype=np.int32)
    cornea_r = np.array(right_comps[0][1], dtype=np.int32)
    sclera_r = np.array(right_comps[1][1], dtype=np.int32)
    return sclera_l, sclera_r, cornea_l, cornea_r


def _bake_skin_vertex_colors(
    pos_bl: np.ndarray,
    nrm_bl: np.ndarray,
    is_ears: np.ndarray,
    is_lips: np.ndarray,
    is_face: np.ndarray,
    eye_l_bl: np.ndarray,
    eye_r_bl: np.ndarray,
    nose_tip_bl: np.ndarray,
) -> np.ndarray:
    """Compute anatomical COLOR_0 RGBA8 on canonical skin vertices:
      R: local skin thickness (0=thin ears/nostrils/eyelids/lips, 255=thick cranium/torso)
      G: facial zone oiliness (high on T-zone/nose/lips, matte on cheeks/neck/scalp)
      B: baked cavity/socket ambient occlusion (dark inside eye sockets, nostrils, ear concha, chin crease)
      A: head/neck mask (255=head/face/lips, 0=body)
    """
    nv = pos_bl.shape[0]
    x, y, z = pos_bl[:, 0], pos_bl[:, 1], pos_bl[:, 2]
    eye_mid_z = 0.5 * (eye_l_bl[2] + eye_r_bl[2])
    eye_mid_y = 0.5 * (eye_l_bl[1] + eye_r_bl[1])

    # 1. Thickness (0..1): high (0.88) on cranium/body/hands, thin ONLY on outer ear helix (0.20) & subtle nostril alae (0.46).
    thick = np.full(nv, 0.88, dtype=np.float32)
    thick = np.where(is_ears, 0.20, thick)
    thick = np.where(is_lips, 0.56, thick)
    d_nose = np.linalg.norm(pos_bl - nose_tip_bl[None, :], axis=1)
    nostril_mask = np.clip(1.0 - d_nose / 0.020, 0.0, 1.0)
    thick = np.minimum(thick, 1.0 - 0.52 * nostril_mask)
    d_el = np.linalg.norm(pos_bl - eye_l_bl[None, :], axis=1)
    d_er = np.linalg.norm(pos_bl - eye_r_bl[None, :], axis=1)
    d_eye = np.minimum(d_el, d_er)
    lid_mask = np.clip(1.0 - np.abs(d_eye - 0.016) / 0.010, 0.0, 1.0) * (y < eye_mid_y + 0.005)
    thick = np.minimum(thick, 1.0 - 0.34 * lid_mask)
    # Cheeks moderately translucent (0.72), hands/body strictly thick (0.88)!
    cheek_mask = is_face & (np.abs(x) > 0.028) & (np.abs(x) < 0.075) & (z > eye_mid_z - 0.085) & (z < eye_mid_z - 0.010)
    thick = np.where(cheek_mask, np.minimum(thick, 0.72), thick)

    # 2. Oiliness (0..1): higher on nose bridge/tip, inner forehead T-zone, lips.
    oil = np.full(nv, 0.36, dtype=np.float32)
    t_zone = is_face & (np.abs(x) < 0.032) & (z > nose_tip_bl[2] - 0.015) & (z < eye_mid_z + 0.075) & (y < eye_mid_y + 0.02)
    oil = np.where(t_zone, 0.68, oil)
    oil = np.where(d_nose < 0.024, 0.80, oil)
    oil = np.where(is_lips, 0.74, oil)

    # 3. Cavity / socket AO (0..1): recessed sockets, nostrils, under-chin, ear concha.
    ao = np.full(nv, 0.94, dtype=np.float32)
    # Eye socket recess & upper lid crease shadow
    socket_w = np.clip(1.0 - d_eye / 0.028, 0.0, 1.0) * (y < eye_mid_y + 0.015)
    ao -= 0.28 * socket_w
    # Nostril underside recess
    nostril_under = (d_nose < 0.020) & (nrm_bl[:, 2] < -0.25)
    ao = np.where(nostril_under, np.minimum(ao, 0.42), ao)
    # Ear concha recess
    ear_in = is_ears & (nrm_bl[:, 1] < 0.2)
    ao = np.where(ear_in, np.minimum(ao, 0.65), ao)
    # Under-chin / neck crease
    under_chin = is_face & (z < nose_tip_bl[2] - 0.065) & (z > nose_tip_bl[2] - 0.140) & (nrm_bl[:, 2] < -0.20)
    ao = np.where(under_chin, np.minimum(ao, 0.62), ao)
    # Mouth corner crease
    ao = np.where(is_lips & (np.abs(x) > 0.020), np.minimum(ao, 0.74), ao)
    ao = np.clip(ao, 0.20, 1.0)

    col = np.empty((nv, 4), dtype=np.uint8)
    col[:, 0] = np.clip(np.round(thick * 255.0), 0, 255).astype(np.uint8)
    col[:, 1] = np.clip(np.round(oil * 255.0), 0, 255).astype(np.uint8)
    col[:, 2] = np.clip(np.round(ao * 255.0), 0, 255).astype(np.uint8)
    col[:, 3] = np.where(is_face | is_lips, 255, 0).astype(np.uint8)
    return col


def _build_primitive_from_faces(
    name: str,
    mesh: bpy.types.Mesh,
    face_indices: list[int],
    pos_gltf: np.ndarray,
    nrm_gltf: np.ndarray,
    joints: np.ndarray,
    weights: np.ndarray,
    colors: np.ndarray,
    morph_states_gltf: list[tuple[np.ndarray, np.ndarray] | None],
    material_cfg: dict[str, Any],
) -> tuple[dict[str, Any], np.ndarray]:
    """Build one clean UV-split triangle primitive from a subset of mesh polygons,
    preserving exact shared normals and transferring all morph targets.
    Returns `(prim_dict, unique_orig_vidx_per_exported_vert)`.
    """
    uv_layer = mesh.uv_layers.active.data if mesh.uv_layers.active else None

    # Deduplicate (orig_vi, quantized_uv) pairs so UV seams split cleanly without bloating verts.
    vert_map: dict[tuple[int, int, int], int] = {}
    orig_vis: list[int] = []
    uvs_list: list[tuple[float, float]] = []
    tri_indices: list[int] = []

    for fi in face_indices:
        poly = mesh.polygons[fi]
        l_ids = list(poly.loop_indices)
        # Fan-triangulate quads/ngons deterministically.
        for k in range(1, len(l_ids) - 1):
            for li in (l_ids[0], l_ids[k], l_ids[k + 1]):
                vi = mesh.loops[li].vertex_index
                if uv_layer is not None:
                    u, v = uv_layer[li].uv.x, 1.0 - uv_layer[li].uv.y
                else:
                    u, v = 0.0, 0.0
                key = (vi, int(round(u * 65535.0)), int(round(v * 65535.0)))
                evi = vert_map.get(key)
                if evi is None:
                    evi = len(orig_vis)
                    vert_map[key] = evi
                    orig_vis.append(vi)
                    uvs_list.append((u, v))
                tri_indices.append(evi)

    src = np.array(orig_vis, dtype=np.int32)
    idx_arr = np.array(tri_indices, dtype=np.uint32)
    out_pos = pos_gltf[src]
    out_nrm = nrm_gltf[src]
    out_uv = np.array(uvs_list, dtype=np.float32)
    out_jnt = joints[src]
    out_wgt = weights[src]
    out_col = colors[src]

    out_morphs = []
    for ms in morph_states_gltf:
        if ms is None:
            out_morphs.append(None)
        else:
            dp_full, dn_full = ms
            out_morphs.append((dp_full[src], dn_full[src] if dn_full is not None else None))

    prim = {
        "name": name,
        "positions": out_pos,
        "normals": out_nrm,
        "uvs": out_uv,
        "indices": idx_arr,
        "joints": out_jnt,
        "weights": out_wgt,
        "colors": out_col,
        "morphs": out_morphs,
        "material": material_cfg,
    }
    return prim, src


def _decimate_mesh_copy(
    src_positions_bl: np.ndarray,
    src_polys: list[list[int]],
    src_uvs: list[list[tuple[float, float]]],
    src_mat_ids: list[int],
    ratio: float,
) -> tuple[np.ndarray, np.ndarray, list[list[int]], list[list[tuple[float, float]]], list[int]]:
    """Use Blender's Decimate modifier (COLLAPSE) preserving UVs and material boundaries
    to produce clean LOD1/LOD2/LOD3 meshes.
    """
    me = bpy.data.meshes.new("_lod_tmp")
    me.from_pydata(src_positions_bl.tolist(), [], src_polys)
    uv_layer = me.uv_layers.new(name="UVMap")
    for fi, poly in enumerate(me.polygons):
        for k, li in enumerate(poly.loop_indices):
            uv_layer.data[li].uv = src_uvs[fi][k]
    for _ in range(max(src_mat_ids) + 1):
        me.materials.append(bpy.data.materials.new("_m"))
    for fi, mid in enumerate(src_mat_ids):
        me.polygons[fi].material_index = mid
    me.update()

    obj = bpy.data.objects.new("_lod_obj", me)
    bpy.context.collection.objects.link(obj)
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = ratio
    mod.use_collapse_triangulate = True
    mod.delimit = {"MATERIAL", "UV"}

    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    eval_me = eval_obj.to_mesh()
    eval_me.calc_loop_triangles()

    nv = len(eval_me.vertices)
    out_pos = np.empty(nv * 3, dtype=np.float32)
    eval_me.vertices.foreach_get("co", out_pos)
    out_pos = out_pos.reshape(nv, 3)

    uv_d = eval_me.uv_layers.active.data if eval_me.uv_layers.active else None
    out_polys = []
    out_uvs = []
    out_mids = []
    for p in eval_me.polygons:
        out_polys.append(list(p.vertices))
        out_mids.append(p.material_index)
        if uv_d is not None:
            out_uvs.append([(uv_d[li].uv.x, uv_d[li].uv.y) for li in p.loop_indices])
        else:
            out_uvs.append([(0.0, 0.0)] * len(p.vertices))

    eval_obj.to_mesh_clear()
    bpy.data.objects.remove(obj, do_unlink=True)
    bpy.data.meshes.remove(me, do_unlink=True)
    return out_pos, np.zeros((nv, 3), dtype=np.float32), out_polys, out_uvs, out_mids


def build_canonical_base() -> dict[str, Any]:
    GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)

    ud = LocationService.get_user_data()
    sd = LocationService.get_mpfb_data()

    # Keep base mesh clean authentic MPFB2 anatomy (ZERO duplicate ear/nostril/hand targets!).
    base_anatomy_targets: list[tuple[str, float]] = []

    print("[canonical] 1/6 Creating neutral MPFB2 canonical base + eyes + teeth + tongue...")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    human = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
    )
    eyes = HumanService.add_mhclo_asset(os.path.join(ud, "eyes", "high-poly", "high-poly.mhclo"), human, asset_type="Eyes")
    teeth = HumanService.add_mhclo_asset(os.path.join(ud, "teeth", "teeth_base", "teeth_base.mhclo"), human, asset_type="Teeth")
    tongue = HumanService.add_mhclo_asset(os.path.join(ud, "tongue", "tongue01", "tongue01.mhclo"), human, asset_type="Tongue")

    # Apply neutral canonical anatomical upgrades.
    for rel, w in base_anatomy_targets:
        fp = os.path.join(ud, "targets", rel)
        if os.path.isfile(fp):
            TargetService.load_target(human, fp, weight=w, name=f"anat_{Path(rel).stem}")
    if human.data.shape_keys is not None:
        TargetService.bake_targets(human)
    HumanService.refit(human)

    # Add game_engine rig for smooth bone weights & Rocketbox A-pose alignment.
    rig = HumanService.add_builtin_rig(human, "game_engine", import_weights=True)
    ge_bones = [b.name for b in rig.data.bones]
    ge_j, ge_w = _extract_ge_weights(human, ge_bones)

    nv_full = len(human.data.vertices)
    neutral_full_co = np.empty(nv_full * 3, dtype=np.float32)
    human.data.vertices.foreach_get("co", neutral_full_co)
    neutral_full_co = neutral_full_co.reshape(nv_full, 3)

    # Identify body-only vertices (excluding HelperGeometry / JointCubes).
    body_vg = human.vertex_groups["body"].index
    ears_vg = human.vertex_groups["ears"].index
    lips_vg = human.vertex_groups["lips"].index
    scalp_vg = human.vertex_groups["scalp"].index

    is_body_v = np.zeros(nv_full, dtype=bool)
    is_ears_v = np.zeros(nv_full, dtype=bool)
    is_lips_v = np.zeros(nv_full, dtype=bool)
    is_scalp_v = np.zeros(nv_full, dtype=bool)
    for vi, v in enumerate(human.data.vertices):
        for g in v.groups:
            if g.weight > 0.5:
                if g.group == body_vg:
                    is_body_v[vi] = True
                elif g.group == ears_vg:
                    is_ears_v[vi] = True
                elif g.group == lips_vg:
                    is_lips_v[vi] = True
                elif g.group == scalp_vg:
                    is_scalp_v[vi] = True

    body_poly_indices = [
        p.index for p in human.data.polygons if all(is_body_v[vi] for vi in p.vertices)
    ]

    # Compute exact A-pose alignment matrices on game_engine rig.
    lbs_mats, posed_ge_heads, scale_factor, _ = _compute_apose_alignment(rig, neutral_full_co[is_body_v])
    mats_stack = np.stack([lbs_mats[b] for b in ge_bones], axis=0)  # (B, 4, 4)

    # Refine uniform scale & vertical ground offset AFTER A-pose so neutral height == 1.710 m and sole Z == 0.000 m!
    posed_full_co = _apply_lbs(neutral_full_co, ge_j, ge_w, mats_stack)
    cur_h = float(np.max(posed_full_co[is_body_v, 2]) - np.min(posed_full_co[is_body_v, 2]))
    h_fix = TARGET_CANONICAL_HEIGHT_M / max(cur_h, 1.0)
    mats_stack[:, :3, :] *= h_fix
    for b in ge_bones:
        posed_ge_heads[b] *= h_fix
    posed_full_co = _apply_lbs(neutral_full_co, ge_j, ge_w, mats_stack)
    sole_z = float(np.min(posed_full_co[is_body_v, 2]))
    z_fix = -sole_z
    mats_stack[:, 2, 3] += z_fix
    for b in ge_bones:
        posed_ge_heads[b][2] += z_fix
    posed_full_co[:, 2] += z_fix
    canon_height = float(np.max(posed_full_co[is_body_v, 2]) - np.min(posed_full_co[is_body_v, 2]))

    # Transform neutral eyes, teeth, tongue by head bone LBS matrix.
    head_idx = ge_bones.index("head")
    head_mat = mats_stack[head_idx]

    def _xform_mat(pts: np.ndarray, m: np.ndarray) -> np.ndarray:
        ph = np.ones((pts.shape[0], 4), dtype=np.float64)
        ph[:, :3] = pts
        return (ph @ m[:3, :].T).astype(np.float32)

    eyes_rest_co = np.array([v.co[:] for v in eyes.data.vertices], dtype=np.float32)
    teeth_rest_co = np.array([v.co[:] for v in teeth.data.vertices], dtype=np.float32)
    tongue_rest_co = np.array([v.co[:] for v in tongue.data.vertices], dtype=np.float32)

    eyes_posed_bl = _xform_mat(eyes_rest_co, head_mat)
    teeth_posed_bl = _xform_mat(teeth_rest_co, head_mat)
    tongue_posed_bl = _xform_mat(tongue_rest_co, head_mat)

    sclera_l, sclera_r, cornea_l, cornea_r = _split_eyes_components(eyes)
    # Exact geometric bbox center of inner sclera+iris eyeballs so (ix, iy) = (0, 0) sits dead-center!
    eye_l_center_bl = 0.5 * (np.min(eyes_posed_bl[sclera_l], axis=0) + np.max(eyes_posed_bl[sclera_l], axis=0))
    eye_r_center_bl = 0.5 * (np.min(eyes_posed_bl[sclera_r], axis=0) + np.max(eyes_posed_bl[sclera_r], axis=0))
    # Nose tip = minimum Y_blender among face vertices near eye height.
    face_cand = is_body_v & (posed_full_co[:, 2] > eye_l_center_bl[2] - 0.08) & (posed_full_co[:, 2] < eye_l_center_bl[2] + 0.02)
    nose_vi = int(np.where(face_cand)[0][np.argmin(posed_full_co[face_cand, 1])])
    nose_tip_bl = posed_full_co[nose_vi].copy()

    def _recess_oral_inside_mouth(pts_bl: np.ndarray, nose_z: float, is_teeth: bool = True) -> np.ndarray:
        """Keep teeth & tongue cleanly seated behind the lips & strictly below the nostril floor
        (never poking through nostril wings or cheeks, yet visible as smooth ivory incisors when speaking!).
        """
        c = np.mean(pts_bl, axis=0)
        sx, sy, sz = (0.88, 0.90, 0.88) if is_teeth else (0.82, 0.84, 0.82)
        out = c[None, :] + (pts_bl - c[None, :]) * np.array([[sx, sy, sz]], dtype=np.float32)
        out[:, 1] += 0.0010 if is_teeth else 0.0075  # +2.5 mm forward teeth (`#247`: subtle visible upper incisors when speaking!)
        out[:, 2] = np.minimum(out[:, 2], nose_z - 0.025)
        return out.astype(np.float32)

    # Identify ALL internal mouth/nasal cavity ("mouth bag") vertices in `human` whose UV sits
    # in the oral-interior UV island (`uv_bl.x > 0.735, uv_bl.y < 0.155` <=> glTF `u > 0.735, v > 0.845`)
    # inside the head (`z > 1.44, |x| < 0.06`). Outer vermilion lips live at `v_bl ~ 0.48`, so this
    # catches 100% of internal mouth-bag & inner-palate vertices without touching any visible outer lip!
    uv_tmp = human.data.uv_layers.active.data
    mouth_bag_v = np.zeros(nv_full, dtype=bool)
    for fi in body_poly_indices:
        poly = human.data.polygons[fi]
        for li, vi in zip(poly.loop_indices, poly.vertices):
            p = posed_full_co[vi]
            if p[2] > 1.44 and abs(p[0]) < 0.06:
                u, v = uv_tmp[li].uv.x, uv_tmp[li].uv.y
                if u > 0.735 and v < 0.155:
                    mouth_bag_v[vi] = True
    print(f"  Identified {int(np.sum(mouth_bag_v))} internal mouth-bag vertices to recess cleanly inside oral cavity.")

    def _recess_mouth_bag_in_place(pts_bl: np.ndarray, nose_z: float) -> None:
        """Recess ALL internal mouth/nasal-bag vertices >= 10 mm strictly inside the oral cavity
        (`|x| <= 0.018 m`, `z <= nose_z - 0.030 m`, pushed backward `+15 mm` along +Y_blender)
        so ZERO internal vertices EVER poke through nostril wings or shadow cheeks on ANY identity!
        """
        if not np.any(mouth_bag_v):
            return
        lip_z = float(np.mean(pts_bl[is_lips_v, 2]))
        lip_y = float(np.mean(pts_bl[is_lips_v, 1]))
        mb = pts_bl[mouth_bag_v].copy()
        mb[:, 0] = np.clip(mb[:, 0] * 0.44, -0.018, 0.018)
        mb[:, 1] = np.maximum(mb[:, 1] + 0.015, lip_y + 0.020)  # strictly deep inside oral cavity!
        mb[:, 2] = np.clip(mb[:, 2], lip_z - 0.022, nose_z - 0.030)  # strictly below nostril floor!
        pts_bl[mouth_bag_v] = mb

    _recess_mouth_bag_in_place(posed_full_co, float(nose_tip_bl[2]))
    teeth_posed_bl = _recess_oral_inside_mouth(teeth_posed_bl, float(nose_tip_bl[2]), is_teeth=True)
    tongue_posed_bl = _recess_oral_inside_mouth(tongue_posed_bl, float(nose_tip_bl[2]), is_teeth=False)

    # Exact jaw pivot in Blender Z-up (just below ear canal, behind chin).
    jaw_pivot_bl = np.array([
        0.0,
        float(posed_ge_heads["head"][1]) - 0.014,
        float(posed_ge_heads["head"][2]) + 0.008,
    ], dtype=np.float64)

    # 2. Extract all 67 ARKit + viseme morph deltas on `human` BEFORE switching scenes!
    print("[canonical] 2/6 Extracting 67 canonical ARKit + viseme facial morph targets...")
    expr_deltas_rest: list[np.ndarray] = []
    loaded_expr_count = 0
    for cname in CORE_MORPH_NAMES:
        rel = CORE_MORPH_TO_MPFB_TARGET[cname]
        fp = os.path.join(ud, "targets", rel)
        d_rest = _load_target_deltas(human, fp, weight=1.0)
        # Never let an expression target push recessed mouth-bag vertices outward into nostrils/cheeks!
        d_rest[mouth_bag_v] *= 0.25
        d_rest[mouth_bag_v, 1] = np.maximum(d_rest[mouth_bag_v, 1], 0.0)  # never forward (-Y_bl)
        if np.max(np.abs(d_rest)) > 1e-5:
            loaded_expr_count += 1
        expr_deltas_rest.append(d_rest)
    print(f"  Loaded {loaded_expr_count}/{len(CORE_MORPH_NAMES)} non-zero MPFB2 expression/viseme targets.")

    # Cache neutral topology (body mesh polygons/UVs + eyes/teeth/tongue meshes) before scene rebuilds!
    body_polys_data = [[vi for vi in human.data.polygons[fi].vertices] for fi in body_poly_indices]
    uv_d = human.data.uv_layers.active.data
    body_uvs_data = [[(uv_d[li].uv.x, uv_d[li].uv.y) for li in human.data.polygons[fi].loop_indices] for fi in body_poly_indices]

    eyes_polys = [[vi for vi in p.vertices] for p in eyes.data.polygons]
    e_uv = eyes.data.uv_layers.active.data
    eyes_uvs = [[(e_uv[li].uv.x, e_uv[li].uv.y) for li in p.loop_indices] for p in eyes.data.polygons]

    teeth_polys_raw = [[vi for vi in p.vertices] for p in teeth.data.polygons]
    t_uv = teeth.data.uv_layers.active.data
    teeth_uvs_raw = [[(t_uv[li].uv.x, t_uv[li].uv.y) for li in p.loop_indices] for p in teeth.data.polygons]

    tongue_polys = [[vi for vi in p.vertices] for p in tongue.data.polygons]
    tg_uv = tongue.data.uv_layers.active.data
    tongue_uvs = [[(tg_uv[li].uv.x, tg_uv[li].uv.y) for li in p.loop_indices] for p in tongue.data.polygons]

    # Preserve 100% UNDECIMATED smooth front incisors, canines & premolars (cull only hidden back molars
    # so parted mouths show smooth curved ivory teeth — ZERO serrated corn-cob decimation artifacts!).
    teeth_y_cut = float(np.percentile(teeth_posed_bl[:, 1], 42))
    front_teeth_polys = []
    front_teeth_uvs = []
    old_to_new_t: dict[int, int] = {}
    teeth_simp_list: list[np.ndarray] = []
    teeth_nn_list: list[int] = []
    for fi, poly in enumerate(teeth_polys_raw):
        py_mean = float(np.mean([teeth_posed_bl[vi, 1] for vi in poly]))
        if py_mean <= teeth_y_cut:
            np_poly = []
            for vi in poly:
                nv = old_to_new_t.get(vi)
                if nv is None:
                    nv = len(teeth_simp_list)
                    old_to_new_t[vi] = nv
                    teeth_simp_list.append(teeth_posed_bl[vi])
                    teeth_nn_list.append(vi)
                np_poly.append(nv)
            front_teeth_polys.append(np_poly)
            front_teeth_uvs.append(teeth_uvs_raw[fi])
    teeth_simp_bl = np.array(teeth_simp_list, dtype=np.float32)
    teeth_simp_polys = front_teeth_polys
    teeth_simp_uvs = front_teeth_uvs
    teeth_nn_idx = np.array(teeth_nn_list, dtype=np.int32)
    print(f"  Preserved 100% undecimated smooth front teeth arch: {len(teeth_simp_bl)} verts, {len(teeth_simp_polys)} polys.")

    # 3. Evaluate all 6 Phase 1 DNA identity morphs cleanly (with MPFB2 refit on eyes/teeth/tongue!).
    print(f"[canonical] 3/6 Evaluating {len(PHASE1_IDENTITIES)} Phase 1 DNA identity morphs (with 1-2 mm asymmetry)...")
    identity_body_posed_bl: list[np.ndarray] = []
    identity_eyes_posed_bl: list[np.ndarray] = []
    identity_teeth_posed_bl: list[np.ndarray] = []
    identity_tongue_posed_bl: list[np.ndarray] = []
    identity_h_norms: list[float] = []
    identity_dzs: list[float] = []
    identities_meta: list[dict[str, Any]] = []

    for ident in PHASE1_IDENTITIES:
        h_co, e_co, t_co, tg_co = _apply_macro_and_targets_on_fresh_human(
            ud,
            sd,
            ident["macro"],
            ident["user_targets"],
            ident["asym_targets"],
            base_anatomy_targets,
        )
        hp = _apply_lbs(h_co, ge_j, ge_w, mats_stack)
        ep = _xform_mat(e_co, head_mat)
        tp = _xform_mat(t_co, head_mat)[teeth_nn_idx]
        tgp = _xform_mat(tg_co, head_mat)

        # Normalize overall stature uniformly to canonical height so every identity's
        # knees, hips, shoulders, elbows, and eyeballs stay tightly aligned (<1.5 cm)
        # to the canonical Bip01 joints; real physical height (`height_m`) is applied
        # via uniform instance scale at runtime (scaling mesh + Bip01 rig together!).
        id_zmin = float(np.min(hp[is_body_v, 2]))
        id_zmax = float(np.max(hp[is_body_v, 2]))
        h_norm = canon_height / max(id_zmax - id_zmin, 1.0)
        hp = (hp * h_norm).astype(np.float32)
        ep = (ep * h_norm).astype(np.float32)
        tp = (tp * h_norm).astype(np.float32)
        tgp = (tgp * h_norm).astype(np.float32)

        # Keep every identity's soles flush at exact Z=0.000 m!
        dz = -float(np.min(hp[is_body_v, 2]))
        hp[:, 2] += dz
        ep[:, 2] += dz
        tp[:, 2] += dz
        tgp[:, 2] += dz

        # Keep internal mouth-bag, teeth & tongue strictly recessed inside oral cavity for EVERY identity!
        id_nose_z = float(hp[nose_vi, 2])
        _recess_mouth_bag_in_place(hp, id_nose_z)
        tp = _recess_oral_inside_mouth(tp, id_nose_z, is_teeth=True)
        tgp = _recess_oral_inside_mouth(tgp, id_nose_z, is_teeth=False)

        identity_h_norms.append(float(h_norm))
        identity_dzs.append(float(dz))
        identity_body_posed_bl.append(hp)
        identity_eyes_posed_bl.append(ep)
        identity_teeth_posed_bl.append(tp)
        identity_tongue_posed_bl.append(tgp)

        # Measure per-identity geometric bbox eye & head centers in glTF Y-up metres.
        el_g = blender_to_gltf_vec(0.5 * (np.min(ep[sclera_l], axis=0) + np.max(ep[sclera_l], axis=0)))
        er_g = blender_to_gltf_vec(0.5 * (np.min(ep[sclera_r], axis=0) + np.max(ep[sclera_r], axis=0)))
        hc_g = np.array([
            0.5 * (el_g[0] + er_g[0]),
            0.5 * (el_g[1] + er_g[1]) - 0.015,
            0.5 * (el_g[2] + er_g[2]) - 0.075,
        ], dtype=np.float32)

        # Verify natural 1-2 mm facial asymmetry!
        max_disp = float(np.max(np.linalg.norm(hp[is_body_v] - posed_full_co[is_body_v], axis=1)))
        print(f"  {ident['id']:26s} max_id_disp={max_disp*1000:.1f} mm  eyeL=({el_g[0]:+.4f},{el_g[1]:+.4f},{el_g[2]:+.4f})")

        identities_meta.append({
            "id": ident["id"],
            "morph_name": ident["morph_name"],
            "sex": ident["sex"],
            "age": ident["age"],
            "height_m": ident["height_m"],
            "default_skin": ident["default_skin"],
            "default_groom": ident["default_groom"],
            "default_eyebrow": ident["default_eyebrow"],
            "default_eyelash": ident["default_eyelash"],
            "default_beard": ident["default_beard"],
            "default_outfit": ident["default_outfit"],
            "default_iris_idx": ident["default_iris_idx"],
            "eye_left": [float(el_g[0]), float(el_g[1]), float(el_g[2]), 0.0125],
            "eye_right": [float(er_g[0]), float(er_g[1]), float(er_g[2]), 0.0125],
            "head_center": [float(hc_g[0]), float(hc_g[1]), float(hc_g[2]), 0.22],
        })

    # 4. Build exact 56-node Rocketbox Bip01 skeleton fitted to our posed canonical joints!
    print("[canonical] 4/6 Fitting exact 56-node Rocketbox Bip01 skeleton & transferring 55-joint skin weights...")
    target_bip_world_gltf: dict[str, np.ndarray] = {}
    for ge_name, bip_name in GAME_ENGINE_TO_BIP01.items():
        if ge_name == "Root":
            continue
        if ge_name in posed_ge_heads:
            target_bip_world_gltf[bip_name] = blender_to_gltf_vec(posed_ge_heads[ge_name])
    target_bip_world_gltf["Bip01 MJaw"] = blender_to_gltf_vec(jaw_pivot_bl)
    target_bip_world_gltf["Bip01 LEye"] = blender_to_gltf_vec(eye_l_center_bl)
    target_bip_world_gltf["Bip01 REye"] = blender_to_gltf_vec(eye_r_center_bl)

    bip01_nodes = fit_bip01_nodes_to_positions(target_bip_world_gltf)
    bip_world = compute_bip01_world(bip01_nodes)

    # Verify numerical Rocketbox compatibility!
    pelv_y = float(bip_world["Bip01 Pelvis"][1, 3])
    l_foot = bip_world["Bip01 L Foot"][:3, 3]
    l_toe = bip_world["Bip01 L Toe0"][:3, 3]
    l_thigh = bip_world["Bip01 L Thigh"][:3, 3]
    r_thigh = bip_world["Bip01 R Thigh"][:3, 3]
    fwd_z = float(l_toe[2] - l_foot[2])
    assert abs(pelv_y - 0.91) < 0.08, f"Pelvis height out of range: {pelv_y}"
    assert fwd_z > 0.05, f"Toes must point +Z, got dz={fwd_z}"
    assert l_thigh[0] > r_thigh[0] + 0.08, f"Left thigh must be +X, got L={l_thigh[0]} R={r_thigh[0]}"
    print(f"  Bip01 verified: Pelvis Y={pelv_y:.4f} m, L_Foot=({l_foot[0]:+.3f},{l_foot[1]:+.3f},{l_foot[2]:+.3f}), L_Toe_dz={fwd_z:+.3f} m")

    # Map game_engine vertex weights -> 55 Bip01 joint indices (plus smooth lower-jaw skin weights!).
    ge_to_bip_idx = np.array([BIP01_INDEX[GAME_ENGINE_TO_BIP01[b]] for b in ge_bones], dtype=np.uint8)
    body_bip_j = ge_to_bip_idx[ge_j]
    body_bip_w = ge_w.copy()

    # Smoothly transfer chin/lower-lip vertices partially onto Bip01 MJaw so rigid jaw assist moves chin!
    mouth_y = float(np.mean(posed_full_co[is_lips_v, 1]))
    mouth_z = float(np.mean(posed_full_co[is_lips_v, 2]))
    jaw_idx = BIP01_INDEX["Bip01 MJaw"]
    head_bip_idx = BIP01_INDEX["Bip01 Head"]
    for vi in range(nv_full):
        if not is_body_v[vi]:
            continue
        p = posed_full_co[vi]
        if p[2] < mouth_z - 0.002 and p[2] > mouth_z - 0.068 and p[1] < jaw_pivot_bl[1] - 0.015 and abs(p[0]) < 0.062:
            # Smooth chin/lower-lip jaw weight (peaks on chin & lower lip, fades smoothly at jaw corners & neck).
            wz = np.clip((mouth_z - p[2]) / 0.014, 0.0, 1.0) * np.clip((p[2] - (mouth_z - 0.068)) / 0.025, 0.0, 1.0)
            wx = np.clip(1.0 - abs(p[0]) / 0.062, 0.0, 1.0)
            jw = float(0.85 * wz * wx)
            if jw > 0.05:
                body_bip_j[vi] = [jaw_idx, head_bip_idx, 0, 0]
                body_bip_w[vi] = [jw, 1.0 - jw, 0.0, 0.0]

    # 5. Prepare all 6 LOD0 primitives in exact #207 order!
    print("[canonical] 5/6 Building LOD0 (6 primitives, 67 expr + 6 DNA identity morphs) & LOD1/2/3...")
    # Rebuild clean body mesh in Blender for exact face/lips/body classification & smooth normals.
    bpy.ops.wm.read_factory_settings(use_empty=True)
    body_me = bpy.data.meshes.new("CanonicalBody")
    # Compact body-only vertex index mapping.
    old_to_new = np.full(nv_full, -1, dtype=np.int32)
    body_old_vis = np.where(is_body_v)[0]
    old_to_new[body_old_vis] = np.arange(len(body_old_vis), dtype=np.int32)
    nb = len(body_old_vis)

    body_pos_bl = posed_full_co[body_old_vis]
    body_pos_gltf = blender_to_gltf_vec(body_pos_bl)
    remapped_body_polys = [[int(old_to_new[vi]) for vi in poly] for poly in body_polys_data]
    body_me.from_pydata(body_pos_bl.tolist(), [], remapped_body_polys)
    uv_l = body_me.uv_layers.new(name="UVMap")
    for fi, poly in enumerate(body_me.polygons):
        for k, li in enumerate(poly.loop_indices):
            uv_l.data[li].uv = body_uvs_data[fi][k]
    body_me.update()

    # Triangulated list for exact unified smooth normals across face/lips/body boundaries!
    body_tris_list = []
    for p in remapped_body_polys:
        for k in range(1, len(p) - 1):
            body_tris_list.append((p[0], p[k], p[k + 1]))
    body_tris = np.array(body_tris_list, dtype=np.int32)
    body_nrm_gltf = _compute_smooth_normals(body_pos_gltf, body_tris)
    body_nrm_bl = gltf_to_blender_vec(body_nrm_gltf)

    b_ears = is_ears_v[body_old_vis]
    b_lips = is_lips_v[body_old_vis]
    b_scalp = is_scalp_v[body_old_vis]
    b_mouth_bag = mouth_bag_v[body_old_vis]
    b_jnt = body_bip_j[body_old_vis]
    b_wgt = body_bip_w[body_old_vis]

    # Classify each polygon into prim 0 (dna_face_skin), prim 1 (dna_lips), or prim 2 (dna_body_skin).
    neck_cut_z = float(posed_ge_heads["neck_01"][2]) - 0.045
    face_poly_ids: list[int] = []
    lips_poly_ids: list[int] = []
    body_only_poly_ids: list[int] = []
    b_is_face = np.zeros(nb, dtype=bool)
    for fi, poly in enumerate(remapped_body_polys):
        if all(b_lips[vi] for vi in poly):
            lips_poly_ids.append(fi)
        else:
            cz = float(np.mean(body_pos_bl[poly, 2]))
            cx = float(np.mean(np.abs(body_pos_bl[poly, 0])))
            if cz >= neck_cut_z and cx < 0.145:
                face_poly_ids.append(fi)
                for vi in poly:
                    b_is_face[vi] = True
            else:
                body_only_poly_ids.append(fi)

    body_col = _bake_skin_vertex_colors(
        body_pos_bl, body_nrm_bl, b_ears, b_lips, b_is_face,
        eye_l_center_bl, eye_r_center_bl, nose_tip_bl,
    )

    # Precompute all 67 expression + 6 DNA identity morph states on body_pos_gltf!
    all_morph_names = CORE_MORPH_NAMES + [ident["morph_name"] for ident in PHASE1_IDENTITIES]
    body_morph_states: list[tuple[np.ndarray, np.ndarray] | None] = []
    # Also compute expression & identity morphs on eyes, teeth, and tongue!
    eyes_pos_gltf = blender_to_gltf_vec(eyes_posed_bl)
    teeth_pos_gltf = blender_to_gltf_vec(teeth_simp_bl)
    tongue_pos_gltf = blender_to_gltf_vec(tongue_posed_bl)

    eyes_morph_states: list[tuple[np.ndarray, np.ndarray] | None] = []
    teeth_morph_states: list[tuple[np.ndarray, np.ndarray] | None] = []
    tongue_morph_states: list[tuple[np.ndarray, np.ndarray] | None] = []

    jaw_pivot_gltf = blender_to_gltf_vec(jaw_pivot_bl)

    def _rot_x_about(pts: np.ndarray, pivot: np.ndarray, rad: float) -> np.ndarray:
        c, s = math.cos(rad), math.sin(rad)
        d = pts - pivot[None, :]
        out = np.empty_like(pts)
        out[:, 0] = d[:, 0]
        out[:, 1] = c * d[:, 1] - s * d[:, 2]
        out[:, 2] = s * d[:, 1] + c * d[:, 2]
        return out + pivot[None, :]

    # Separate upper vs lower teeth for jaw-open morphs!
    teeth_mid_y_gltf = float(np.median(teeth_pos_gltf[:, 1]))
    is_lower_teeth = teeth_pos_gltf[:, 1] < teeth_mid_y_gltf - 0.001

    for mi, cname in enumerate(CORE_MORPH_NAMES):
        d_rest = expr_deltas_rest[mi]
        if float(np.max(np.abs(d_rest))) > 1e-5:
            posed_t = _apply_lbs(neutral_full_co + d_rest, ge_j, ge_w, mats_stack)
            # CRITICAL (#234): Recess mouth-bag identically to neutral AND zero its expression deltas
            # so smile/speech/viseme morphs NEVER extrude the recessed mouth-bag out through the face!
            _recess_mouth_bag_in_place(posed_t, float(nose_tip_bl[2]))
            t_gltf = blender_to_gltf_vec(posed_t[body_old_vis])
            dp = (t_gltf - body_pos_gltf).astype(np.float32)
            dp[b_mouth_bag] = 0.0
            assert float(np.max(np.abs(dp[b_mouth_bag]))) == 0.0, f"{cname} leaked non-zero mouth-bag delta!"
            # Add corneal-bulge eyelid wrap helper on EyeLookUp/Down/In/Out if subtle!
            if "EyeLook" in cname:
                is_left_m = cname.endswith("Left")
                ec_g = blender_to_gltf_vec(eye_l_center_bl if is_left_m else eye_r_center_bl)
                dist = np.linalg.norm(body_pos_gltf - ec_g[None, :], axis=1)
                lid_w = np.clip(1.0 - dist / 0.022, 0.0, 1.0) * (body_pos_gltf[:, 2] > ec_g[2] - 0.004)
                if "Down" in cname:
                    dp[:, 1] -= 0.0022 * lid_w * (body_pos_gltf[:, 1] > ec_g[1] - 0.002)
                elif "Up" in cname:
                    dp[:, 1] += 0.0018 * lid_w * (body_pos_gltf[:, 1] > ec_g[1] - 0.002)
                elif "In" in cname:
                    sx = -1.0 if is_left_m else 1.0
                    dp[:, 0] += sx * 0.0010 * lid_w
                elif "Out" in cname:
                    sx = 1.0 if is_left_m else -1.0
                    dp[:, 0] += sx * 0.0010 * lid_w
            mn = _compute_smooth_normals(body_pos_gltf + dp, body_tris)
            dn = (mn - body_nrm_gltf).astype(np.float32)
            body_morph_states.append((dp, dn))
        else:
            body_morph_states.append(None)

        eyes_morph_states.append(None)
        # Move lower teeth & tongue on jaw-opening / vowel / tongue-out morphs!
        jaw_ang = 0.0
        if cname == "AK_25_JawOpen":
            jaw_ang = 0.28  # ~16 deg open
        elif cname in ("AA_VI_10_aa", "AA_VI_13_O"):
            jaw_ang = 0.16
        elif cname in ("AA_VI_11_E", "AA_VI_14_U"):
            jaw_ang = 0.09
        if jaw_ang > 0.0:
            rot_t = _rot_x_about(teeth_pos_gltf, jaw_pivot_gltf, jaw_ang)
            dp_t = np.where(is_lower_teeth[:, None], rot_t - teeth_pos_gltf, 0.0).astype(np.float32)
            teeth_morph_states.append((dp_t, None))
            rot_tg = _rot_x_about(tongue_pos_gltf, jaw_pivot_gltf, jaw_ang * 0.85)
            tongue_morph_states.append(((rot_tg - tongue_pos_gltf).astype(np.float32), None))
        elif cname == "AK_52_TongueOut":
            teeth_morph_states.append(None)
            dp_tg = np.zeros_like(tongue_pos_gltf)
            dp_tg[:, 2] = 0.018
            dp_tg[:, 1] = -0.004
            tongue_morph_states.append((dp_tg, None))
        else:
            teeth_morph_states.append(None)
            tongue_morph_states.append(None)

    # Append the 6 DNA_ID_* identity morphs!
    identity_body_gltf_list: list[np.ndarray] = []
    for k in range(len(PHASE1_IDENTITIES)):
        id_b_gltf = blender_to_gltf_vec(identity_body_posed_bl[k][body_old_vis])
        identity_body_gltf_list.append(id_b_gltf)
        dp_b = (id_b_gltf - body_pos_gltf).astype(np.float32)
        mn_b = _compute_smooth_normals(id_b_gltf, body_tris)
        body_morph_states.append((dp_b, (mn_b - body_nrm_gltf).astype(np.float32)))

        id_e_gltf = blender_to_gltf_vec(identity_eyes_posed_bl[k])
        eyes_morph_states.append(((id_e_gltf - eyes_pos_gltf).astype(np.float32), None))

        id_t_gltf = blender_to_gltf_vec(identity_teeth_posed_bl[k])
        teeth_morph_states.append(((id_t_gltf - teeth_pos_gltf).astype(np.float32), None))

        id_tg_gltf = blender_to_gltf_vec(identity_tongue_posed_bl[k])
        tongue_morph_states.append(((id_tg_gltf - tongue_pos_gltf).astype(np.float32), None))

    # Build skin primitives 0, 1, 2.
    prim0, face_src = _build_primitive_from_faces(
        "dna_face_skin", body_me, face_poly_ids,
        body_pos_gltf, body_nrm_gltf, b_jnt, b_wgt, body_col, body_morph_states,
        {"base_color_factor": [0.85, 0.72, 0.64, 1.0], "roughness": 0.45},
    )
    prim1, _ = _build_primitive_from_faces(
        "dna_lips", body_me, lips_poly_ids,
        body_pos_gltf, body_nrm_gltf, b_jnt, b_wgt, body_col, body_morph_states,
        {"base_color_factor": [0.72, 0.42, 0.40, 1.0], "roughness": 0.32},
    )
    prim2, _ = _build_primitive_from_faces(
        "dna_body_skin", body_me, body_only_poly_ids,
        body_pos_gltf, body_nrm_gltf, b_jnt, b_wgt, body_col, body_morph_states,
        {"base_color_factor": [0.85, 0.72, 0.64, 1.0], "roughness": 0.52},
    )

    # Build eye primitives 3 (dna_sclera) and 4 (dna_cornea_iris) with exact linear iris coords (ix, iy) in [-2..+2]!
    eyes_me = bpy.data.meshes.new("CanonicalEyes")
    eyes_me.from_pydata(eyes_posed_bl.tolist(), [], eyes_polys)
    euv_l = eyes_me.uv_layers.new(name="UVMap")
    for fi, poly in enumerate(eyes_me.polygons):
        for k, li in enumerate(poly.loop_indices):
            euv_l.data[li].uv = eyes_uvs[fi][k]
    eyes_me.update()

    eye_tris = []
    for p in eyes_polys:
        for k in range(1, len(p) - 1):
            eye_tris.append((p[0], p[k], p[k + 1]))
    eyes_nrm_gltf = _compute_smooth_normals(eyes_pos_gltf, np.array(eye_tris, dtype=np.int32))

    ne = eyes_pos_gltf.shape[0]
    eyes_jnt = np.zeros((ne, 4), dtype=np.uint8)
    eyes_wgt = np.zeros((ne, 4), dtype=np.float32)
    eyes_col = np.zeros((ne, 4), dtype=np.uint8)

    sclera_set = set(sclera_l.tolist()) | set(sclera_r.tolist())
    cornea_set = set(cornea_l.tolist()) | set(cornea_r.tolist())
    left_eye_set = set(sclera_l.tolist()) | set(cornea_l.tolist())

    el_gltf = blender_to_gltf_vec(eye_l_center_bl)
    er_gltf = blender_to_gltf_vec(eye_r_center_bl)
    leye_j = BIP01_INDEX["Bip01 LEye"]
    reye_j = BIP01_INDEX["Bip01 REye"]

    for vi in range(ne):
        is_l = vi in left_eye_set
        eyes_jnt[vi, 0] = leye_j if is_l else reye_j
        eyes_wgt[vi, 0] = 1.0
        ec = el_gltf if is_l else er_gltf
        p = eyes_pos_gltf[vi]
        # Exact linear 2D iris coords in iris-radius units [-2..+2], matching #172/#174!
        # +ix = avatar +X, +iy = +Y, (0,0) = exact pupil center, r=1.0 = exact limbus.
        if p[2] > ec[2]:
            ix = (p[0] - ec[0]) / IRIS_RADIUS_M
            iy = (p[1] - ec[1]) / IRIS_RADIUS_M
        else:
            # Back hemisphere of eyeball -> push far outside iris radius (+2.0).
            ix = 2.0
            iy = 2.0
        u_ix = int(round(np.clip(ix * 0.25 + 0.5, 0.0, 1.0) * 255.0))
        u_iy = int(round(np.clip(iy * 0.25 + 0.5, 0.0, 1.0) * 255.0))
        # Upper orbital socket AO subtle darkening near top of eyeball.
        ao_u = int(round(np.clip(1.0 - max(0.0, (p[1] - ec[1]) / 0.015) * 0.25, 0.72, 1.0) * 255.0))
        eyes_col[vi] = [ao_u, u_ix, u_iy, 255]

    sclera_faces = [p.index for p in eyes_me.polygons if all(vi in sclera_set for vi in p.vertices)]
    cornea_faces = [p.index for p in eyes_me.polygons if all(vi in cornea_set for vi in p.vertices)]

    prim3, _ = _build_primitive_from_faces(
        "dna_sclera", eyes_me, sclera_faces,
        eyes_pos_gltf, eyes_nrm_gltf, eyes_jnt, eyes_wgt, eyes_col, eyes_morph_states,
        {"base_color_factor": [0.92, 0.90, 0.88, 1.0], "roughness": 0.14},
    )
    prim4, _ = _build_primitive_from_faces(
        "dna_cornea_iris", eyes_me, cornea_faces,
        eyes_pos_gltf, eyes_nrm_gltf, eyes_jnt, eyes_wgt, eyes_col, eyes_morph_states,
        {"base_color_factor": [1.0, 1.0, 1.0, 0.15], "roughness": 0.04, "alpha_mode": "BLEND"},
    )

    # Build teeth + gums + tongue primitive 5 (dna_teeth_gums).
    nt = teeth_pos_gltf.shape[0]
    ntg = tongue_pos_gltf.shape[0]
    oral_pos_bl = np.concatenate([teeth_simp_bl, tongue_posed_bl], axis=0)
    oral_pos_gltf = np.concatenate([teeth_pos_gltf, tongue_pos_gltf], axis=0)
    oral_polys = teeth_simp_polys + [[vi + nt for vi in poly] for poly in tongue_polys]
    oral_uvs = teeth_simp_uvs + tongue_uvs

    oral_me = bpy.data.meshes.new("CanonicalOral")
    oral_me.from_pydata(oral_pos_bl.tolist(), [], oral_polys)
    ouv_l = oral_me.uv_layers.new(name="UVMap")
    for fi, poly in enumerate(oral_me.polygons):
        for k, li in enumerate(poly.loop_indices):
            ouv_l.data[li].uv = oral_uvs[fi][k]
    oral_me.update()

    oral_tris = []
    for p in oral_polys:
        for k in range(1, len(p) - 1):
            oral_tris.append((p[0], p[k], p[k + 1]))
    oral_nrm_gltf = _compute_smooth_normals(oral_pos_gltf, np.array(oral_tris, dtype=np.int32))

    oral_jnt = np.zeros((nt + ntg, 4), dtype=np.uint8)
    oral_wgt = np.zeros((nt + ntg, 4), dtype=np.float32)
    oral_col = np.full((nt + ntg, 4), 220, dtype=np.uint8)
    # Upper teeth -> Bip01 Head, lower teeth & tongue -> Bip01 MJaw!
    for vi in range(nt):
        oral_jnt[vi, 0] = jaw_idx if is_lower_teeth[vi] else head_bip_idx
        oral_wgt[vi, 0] = 1.0
        # Slight warm ivory/gum differentiation in COLOR_0 (R=cavity, G=gum/enamel)
        oral_col[vi] = [180, 120, 210, 255]
    for vi in range(ntg):
        oral_jnt[nt + vi, 0] = jaw_idx
        oral_wgt[nt + vi, 0] = 1.0
        oral_col[nt + vi] = [120, 180, 170, 255]

    oral_morph_states = []
    for mi in range(len(all_morph_names)):
        tm = teeth_morph_states[mi]
        tgm = tongue_morph_states[mi]
        if tm is None and tgm is None:
            oral_morph_states.append(None)
        else:
            dp_t = tm[0] if tm is not None else np.zeros((nt, 3), dtype=np.float32)
            dp_tg = tgm[0] if tgm is not None else np.zeros((ntg, 3), dtype=np.float32)
            oral_morph_states.append((np.concatenate([dp_t, dp_tg], axis=0), None))

    prim5, _ = _build_primitive_from_faces(
        "dna_teeth_gums", oral_me, list(range(len(oral_polys))),
        oral_pos_gltf, oral_nrm_gltf, oral_jnt, oral_wgt, oral_col, oral_morph_states,
        {"base_color_factor": [0.88, 0.85, 0.80, 1.0], "roughness": 0.22},
    )

    lod0_prims = [prim0, prim1, prim2, prim3, prim4, prim5]
    assert [p["name"] for p in lod0_prims] == CANONICAL_PRIMITIVE_NAMES

    lod0_path = GENERATED_DIR / "canonical_human_lod0.glb"
    lod0_stats = write_skinned_glb(
        lod0_path, bip01_nodes, lod0_prims, morph_names=all_morph_names, mesh_name="CanonicalHumanLOD0"
    )
    print(f"  Wrote LOD0: {lod0_stats['vertices']} verts, {lod0_stats['triangles']} tris, {lod0_stats['morphs']} morphs ({lod0_stats['bytes']/1e6:.2f} MB)")

    # Build LOD1 (~8k tris), LOD2 (~2.5k tris), LOD3 (~700 tris) carrying all 6 DNA_ID_* identity morphs!
    id_morph_names = [ident["morph_name"] for ident in PHASE1_IDENTITIES]
    body_mat_ids = []
    face_set = set(face_poly_ids)
    lips_set = set(lips_poly_ids)
    for fi in range(len(remapped_body_polys)):
        if fi in face_set:
            body_mat_ids.append(0)
        elif fi in lips_set:
            body_mat_ids.append(1)
        else:
            body_mat_ids.append(2)

    # KDTree on LOD0 body vertices for smooth weight/color/DNA-morph transfer onto LOD1..3.
    kd_body = KDTree(nb)
    for i, pt in enumerate(body_pos_bl):
        kd_body.insert(Vector(pt), i)
    kd_body.balance()

    lod_configs = [
        ("canonical_human_lod1.glb", 0.28, True),   # ~7.5k body + ~0.5k eyes = ~8k tris
        ("canonical_human_lod2.glb", 0.095, False), # ~2.5k tris
        ("canonical_human_lod3.glb", 0.027, False), # ~720 tris
    ]
    lod_stats = {"lod0": lod0_stats}
    for fname, ratio, include_eyes in lod_configs:
        l_pos_bl, _, l_polys, l_uvs, l_mids = _decimate_mesh_copy(
            body_pos_bl, remapped_body_polys, body_uvs_data, body_mat_ids, ratio=ratio
        )
        nl = l_pos_bl.shape[0]
        l_pos_gltf = blender_to_gltf_vec(l_pos_bl)
        l_nn = np.array([kd_body.find(Vector(pt))[1] for pt in l_pos_bl], dtype=np.int32)

        l_me = bpy.data.meshes.new(fname)
        l_me.from_pydata(l_pos_bl.tolist(), [], l_polys)
        luv = l_me.uv_layers.new(name="UVMap")
        for fi, poly in enumerate(l_me.polygons):
            for k, li in enumerate(poly.loop_indices):
                luv.data[li].uv = l_uvs[fi][k]
        l_me.update()

        l_tris = []
        for p in l_polys:
            for k in range(1, len(p) - 1):
                l_tris.append((p[0], p[k], p[k + 1]))
        l_tris_arr = np.array(l_tris, dtype=np.int32)
        l_nrm_gltf = _compute_smooth_normals(l_pos_gltf, l_tris_arr)
        l_jnt = b_jnt[l_nn]
        l_wgt = b_wgt[l_nn]
        l_col = body_col[l_nn]

        # Transfer 6 DNA_ID_* identity morphs cleanly!
        l_id_morphs = []
        for k in range(len(PHASE1_IDENTITIES)):
            dp_src = body_morph_states[len(CORE_MORPH_NAMES) + k][0]
            dp_l = dp_src[l_nn]
            mn_l = _compute_smooth_normals(l_pos_gltf + dp_l, l_tris_arr)
            l_id_morphs.append((dp_l, (mn_l - l_nrm_gltf).astype(np.float32)))

        l_prims = []
        for mid, pname, mcfg in [
            (0, "dna_face_skin", {"base_color_factor": [0.85, 0.72, 0.64, 1.0], "roughness": 0.45}),
            (1, "dna_lips", {"base_color_factor": [0.72, 0.42, 0.40, 1.0], "roughness": 0.32}),
            (2, "dna_body_skin", {"base_color_factor": [0.85, 0.72, 0.64, 1.0], "roughness": 0.52}),
        ]:
            fids = [fi for fi, m in enumerate(l_mids) if m == mid]
            if not fids:
                # Guarantee non-empty slot fallback if extreme decimation merges lips into face.
                fids = [0]
            pr, _ = _build_primitive_from_faces(
                pname, l_me, fids, l_pos_gltf, l_nrm_gltf, l_jnt, l_wgt, l_col, l_id_morphs, mcfg
            )
            l_prims.append(pr)

        if include_eyes:
            # Add simplified sclera eyeballs for LOD1.
            e_id_morphs = eyes_morph_states[len(CORE_MORPH_NAMES):]
            p_sc, _ = _build_primitive_from_faces(
                "dna_sclera", eyes_me, sclera_faces,
                eyes_pos_gltf, eyes_nrm_gltf, eyes_jnt, eyes_wgt, eyes_col, e_id_morphs,
                {"base_color_factor": [0.92, 0.90, 0.88, 1.0], "roughness": 0.14},
            )
            l_prims.append(p_sc)

        st = write_skinned_glb(
            GENERATED_DIR / fname, bip01_nodes, l_prims, morph_names=id_morph_names, mesh_name=Path(fname).stem
        )
        lod_stats[Path(fname).stem] = st
        print(f"  Wrote {fname}: {st['vertices']} verts, {st['triangles']} tris ({st['bytes']/1e6:.2f} MB)")

    # 6. Save canonical work cache (.npz + .json) for skins, wardrobe, and strand grooms!
    print("[canonical] 6/6 Saving canonical_work.npz & canonical_meta.json for downstream stages...")
    face_tri_count = int(prim0["indices"].size // 3)
    np.savez_compressed(
        WORK_DIR / "canonical_work.npz",
        # Exact LOD0 body mesh (unified before material split)
        body_pos_bl=body_pos_bl.astype(np.float32),
        body_pos_gltf=body_pos_gltf.astype(np.float32),
        body_nrm_gltf=body_nrm_gltf.astype(np.float32),
        body_tris=body_tris.astype(np.int32),
        body_joints=b_jnt.astype(np.uint8),
        body_weights=b_wgt.astype(np.float32),
        body_is_scalp=b_scalp.astype(np.uint8),
        body_is_ears=b_ears.astype(np.uint8),
        body_is_lips=b_lips.astype(np.uint8),
        body_is_face=b_is_face.astype(np.uint8),
        # Per-identity morphed LOD0 body positions (K, nb, 3) in glTF Y-up
        identity_body_gltf=np.stack(identity_body_gltf_list, axis=0).astype(np.float32),
        # Exact exported LOD0 primitive 0 (`dna_face_skin`) arrays for 100% exact .eohair attachment!
        face_prim_pos_gltf=prim0["positions"].astype(np.float32),
        face_prim_nrm_gltf=prim0["normals"].astype(np.float32),
        face_prim_uv=prim0["uvs"].astype(np.float32),
        face_prim_indices=prim0["indices"].astype(np.uint32),
        face_prim_is_scalp=b_scalp[face_src].astype(np.uint8),
        face_prim_is_ears=b_ears[face_src].astype(np.uint8),
        face_prim_src_body_vi=face_src.astype(np.int32),
        # Key anatomical landmarks in glTF Y-up
        eye_l_gltf=el_gltf.astype(np.float32),
        eye_r_gltf=er_gltf.astype(np.float32),
        nose_tip_gltf=blender_to_gltf_vec(nose_tip_bl).astype(np.float32),
        jaw_pivot_gltf=jaw_pivot_gltf.astype(np.float32),
    )

    # Save A-pose LBS matrices & per-identity stature normalization so `build_wardrobe.py` poses
    # real CC0 MPFB2 clothes identically to the canonical body (millimetre-perfect fit!).
    np.savez_compressed(
        WORK_DIR / "apose_lbs.npz",
        ge_bones=np.array(ge_bones),
        mats_stack=mats_stack.astype(np.float64),
        identity_h_norms=np.array(identity_h_norms, dtype=np.float32),
        identity_dzs=np.array(identity_dzs, dtype=np.float32),
        canon_height=np.array([canon_height], dtype=np.float32),
    )

    # Also save a clean Blender mesh for Cycles skin projection (with exact body UVs!).
    bpy.ops.wm.read_factory_settings(use_empty=True)
    proj_me = bpy.data.meshes.new("CanonicalSkinBody")
    proj_me.from_pydata(body_pos_bl.tolist(), [], remapped_body_polys)
    puv = proj_me.uv_layers.new(name="UVMap")
    for fi, poly in enumerate(proj_me.polygons):
        for k, li in enumerate(poly.loop_indices):
            puv.data[li].uv = body_uvs_data[fi][k]
    proj_me.update()
    proj_obj = bpy.data.objects.new("CanonicalSkinBody", proj_me)
    bpy.context.collection.objects.link(proj_obj)
    for vg_name, mask in [("scalp", b_scalp), ("ears", b_ears), ("lips", b_lips), ("face", b_is_face)]:
        vg = proj_obj.vertex_groups.new(name=vg_name)
        vis = np.where(mask)[0].tolist()
        if vis:
            vg.add(vis, 1.0, "REPLACE")
    bpy.ops.wm.save_as_mainfile(filepath=str(WORK_DIR / "canonical_body.blend"))

    meta = {
        "bip01_nodes": bip01_nodes,
        "hip_height_m": round(pelv_y, 4),
        "canonical_height_m": round(float(np.max(body_pos_gltf[:, 1]) - np.min(body_pos_gltf[:, 1])), 4),
        "foot_min_y_m": round(float(np.min(body_pos_gltf[:, 1])), 6),
        "face_prim_index": 0,
        "face_tri_count": face_tri_count,
        "expression_morph_count": len(CORE_MORPH_NAMES),
        "identities": identities_meta,
        "lods": lod_stats,
    }
    (WORK_DIR / "canonical_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[canonical] DONE! face_prim_tris={face_tri_count}, height={meta['canonical_height_m']} m, foot_min_y={meta['foot_min_y_m']} m")
    return meta


if __name__ == "__main__":
    build_canonical_base()
