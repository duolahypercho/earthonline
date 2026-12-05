"""Author 6 diverse realistic 3D hairstyles, 2 3D strand eyebrows, curved 3D eyelashes,
and 3 3D facial-hair grooms (short stubble, trimmed beard, full beard), exporting:
  1. Compact 16-byte-aligned binary `.eohair` GPU strand buffers (`EOHR` v1, #207/#208)
     rooted via exact `(tri_idx, bary_u, bary_v)` + orthonormal `(T, B, N)` offsets on
     canonical LOD0 primitive 0 (`dna_face_skin`), pre-sorted by spatially stratified
     `lod_priority` for zero-pop GPU distance thinning (`100% -> 50% -> 25%`).
  2. Lightweight baked far-LOD hair-card proxy GLBs (`> 16 m`) skinned to `Bip01 Head`
     with all 6 `DNA_ID_*` morph targets matching every canonical identity.

Round 3 Photoreal Fine-Strand Calibration (#227, coordinated with `eo-render`):
  - Realistic fine optical fiber radii: scalp `0.20-0.24 mm -> 0.055-0.075 mm` (NO 0.55 mm
    yarn chunks!), eyebrows `0.090-0.105 mm -> 0.025 mm` 30% slimmer & directionally feathered
    (NO Sharpie caterpillars!), eyelashes `0.068 mm` upper / `0.040 mm` lower with 50% shorter
    delicate lower wisps (NO spiky spider-legs!), stubble `1.2-1.8 mm` crisp straight slanted
    whiskers (`0.085 mm`, NO curly neck worms!), beards `0.13-0.14 mm` strictly contoured to
    the measured mandibular jawline (`chin_y = nose_y - 0.070 m`, ZERO vertical throat overhang!).
  - Non-bowl-cut asymmetric swept front fringe + dense left/right temples (kills `frame_0090` gap),
    azimuth-ordered tangle-free ponytail tie ring (kills Panel 3 crossing sticks), and slim
    jaw-hugging dark chestnut wavy bob!

Run headless via:
  blender --background --python scripts/blender-humans/export_strand_grooms.py
"""

from __future__ import annotations

import json
import math
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from common import (
    BIP01_INDEX,
    GENERATED_DIR,
    GROOM_KIND_CODE,
    PHASE1_GROOMS,
    PHASE1_IDENTITIES,
    WORK_DIR,
    encode_png_bytes,
)
from glb_writer import write_skinned_glb


# ---------------------------------------------------------------------------
# Exact canonical LOD0 prim 0 (`dna_face_skin`) triangle frames & sampling
# ---------------------------------------------------------------------------

def _compute_tri_frames(pos: np.ndarray, tris: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute exact per-triangle (p0, p1, p2, T, B, N, area) matching `people_hero_strands.wgsl`."""
    p0 = pos[tris[:, 0]].astype(np.float64)
    p1 = pos[tris[:, 1]].astype(np.float64)
    p2 = pos[tris[:, 2]].astype(np.float64)
    e1 = p1 - p0
    e2 = p2 - p0
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    area = 0.5 * area2
    N = cross / np.maximum(area2[:, None], 1e-12)
    e1_len = np.linalg.norm(e1, axis=1, keepdims=True)
    T = e1 / np.maximum(e1_len, 1e-12)
    B = np.cross(N, T)
    return p0, p1, p2, T, B, N, area


def _sample_roots_on_tris(
    tri_weights: np.ndarray,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    T: np.ndarray,
    B: np.ndarray,
    N: np.ndarray,
    count: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sample `count` area-weighted follicle roots on `dna_face_skin` triangles with
    stratified low-discrepancy quantile draws.
    """
    rng = np.random.default_rng(seed)
    w = np.maximum(tri_weights.astype(np.float64), 0.0)
    total = float(np.sum(w))
    if total <= 1e-12:
        raise RuntimeError(f"Zero total triangle sampling weight for seed={seed}")
    probs = w / total
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0

    u_sel = (np.arange(count, dtype=np.float64) + rng.random(count)) / float(count)
    tri_idx = np.searchsorted(cdf, u_sel, side="right")
    tri_idx = np.clip(tri_idx, 0, len(w) - 1).astype(np.uint32)

    r1 = np.sqrt(rng.random(count))
    r2 = rng.random(count)
    bary_u = (1.0 - r1).astype(np.float32)
    bary_v = (r1 * (1.0 - r2)).astype(np.float32)
    bary_w = (1.0 - bary_u - bary_v).astype(np.float32)

    root_pos = (
        p0[tri_idx] * bary_u[:, None]
        + p1[tri_idx] * bary_v[:, None]
        + p2[tri_idx] * bary_w[:, None]
    )
    return tri_idx, bary_u, bary_v, root_pos, T[tri_idx], B[tri_idx], N[tri_idx]


def _sample_roots_continuous(
    padded_tri_w: np.ndarray,
    eval_density_fn,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    T: np.ndarray,
    B: np.ndarray,
    N: np.ndarray,
    count: int,
    seed: int,
    oversample: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sub-millimeter continuous per-root importance/rejection sampling (`#255`):
    oversamples `count * oversample` candidate roots uniformly across a padded triangle mask,
    evaluates exact continuous anatomical density `eval_density_fn(roots, rN)` at EVERY
    interpolated 3D root point (NOT coarse ~5 mm triangle centroids!), and draws `count`
    stratified roots -> eliminates jagged triangle-edge bites on eyebrows & sharp beard edges!
    """
    n_cand = max(count * oversample, 24000)
    c_tri, c_bu, c_bv, c_roots, c_T, c_B, c_N = _sample_roots_on_tris(
        padded_tri_w, p0, p1, p2, T, B, N, n_cand, seed=seed
    )
    dens = np.maximum(eval_density_fn(c_roots, c_N).astype(np.float64), 0.0)
    tot = float(np.sum(dens))
    if tot <= 1e-12:
        raise RuntimeError(f"Zero continuous root density for seed={seed}!")
    probs = dens / tot
    cdf = np.cumsum(probs)
    cdf[-1] = 1.0
    rng = np.random.default_rng(seed + 4099)
    u_sel = (np.arange(count, dtype=np.float64) + rng.random(count)) / float(count)
    pick = np.clip(np.searchsorted(cdf, u_sel, side="right"), 0, n_cand - 1)
    return (
        c_tri[pick],
        c_bu[pick],
        c_bv[pick],
        c_roots[pick],
        c_T[pick],
        c_B[pick],
        c_N[pick],
    )


def _push_outside_head_meshes_bvh(
    pts_sub: np.ndarray,
    head_meshes: list[np.ndarray],
    face_tris: np.ndarray,
    skull_c: np.ndarray,
    min_clearance_m: float = 0.0052,
    max_search_m: float = 0.018,
    max_push_m: float = 0.012,
) -> None:
    """Push scalp control vertices strictly `>= min_clearance_m` outside EVERY aligned canonical &
    morphed head mesh using exact `mathutils.bvhtree.BVHTree` (eliminates bare top-crown scalp
    ovals on `hair_ponytail_swept` where the real East Asian cranium rises above the ellipsoid!).
    Each extra morphed head mesh is translated to share Neutral's `skull_c` so only genuine
    cranial *shape* differences (never rigid height translation!) lift the crown strands.
    """
    from mathutils import Vector
    from mathutils.bvhtree import BVHTree

    tris_list = face_tris.tolist()
    n_s, n_k, _ = pts_sub.shape
    ref_crown = head_meshes[0][head_meshes[0][:, 1] > skull_c[1] - 0.02]
    ref_c = np.mean(ref_crown, axis=0) if len(ref_crown) else skull_c
    for mi, mesh_pos in enumerate(head_meshes):
        if mi > 0:
            m_crown = mesh_pos[mesh_pos[:, 1] > float(np.max(mesh_pos[:, 1])) - 0.14]
            shift = ref_c - np.mean(m_crown, axis=0) if len(m_crown) else np.zeros(3)
            aligned = mesh_pos + shift[None, :]
        else:
            aligned = mesh_pos
        bvh = BVHTree.FromPolygons(aligned.tolist(), tris_list, all_triangles=True)
        for k in range(n_k):
            pk = pts_sub[:, k, :]
            d_sk = pk - skull_c[None, :]
            r_sk = np.linalg.norm(d_sk, axis=1)
            # Only check points strictly on upper/side/back cranium above ear-bottom (`y > skull_c.y - 0.06`)
            check_idx = np.where((r_sk < 0.145) & (pk[:, 1] > skull_c[1] - 0.065))[0]
            for si in check_idx:
                p = pk[si]
                loc, nrm, fi, d = bvh.find_nearest(Vector(p), max_search_m)
                if loc is None or fi is None:
                    continue
                rad = Vector((float(p[0] - skull_c[0]), float(p[1] - skull_c[1]), float(p[2] - skull_c[2])))
                if rad.length < 1e-5:
                    continue
                rad_u = rad.normalized()
                # Ignore inward ear-concha / nostril faces whose normal disagrees sharply with radial direction
                if abs(nrm.dot(rad_u)) < 0.35:
                    continue
                if nrm.dot(rad_u) < 0.0:
                    nrm = -nrm
                signed = float((Vector(p) - loc).dot(nrm))
                if signed < min_clearance_m:
                    need = min(min_clearance_m - signed, max_push_m)
                    pts_sub[si, k, 0] += nrm.x * need
                    pts_sub[si, k, 1] += nrm.y * need
                    pts_sub[si, k, 2] += nrm.z * need


def _push_outside_ellipsoid(
    pts: np.ndarray,
    center: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
    margin: float = 0.0025,
    bias_dir: np.ndarray | None = None,
) -> None:
    """In-place ellipsoid collision guard keeping strands strictly outside skull, face, ears, or neck."""
    d = pts - center[None, None, :]
    q = np.stack([d[..., 0] / rx, d[..., 1] / ry, d[..., 2] / rz], axis=-1)
    r = np.linalg.norm(q, axis=-1)
    inside = r < 1.0
    if np.any(inside):
        if bias_dir is not None:
            pen = (1.0 - r[inside]) * min(rx, ry, rz) + margin
            pts[inside] += bias_dir[None, :] * pen[:, None]
        else:
            scale = (1.0 + margin / min(rx, ry, rz)) / np.maximum(r[inside], 1e-4)
            d[inside] *= scale[:, None]
            pts[inside] = center[None, :] + d[inside]


def _ellipsoid_outward_normal(p: np.ndarray, center: np.ndarray, rx: float, ry: float, rz: float) -> np.ndarray:
    d = p - center[None, :]
    n = np.stack([d[:, 0] / (rx * rx), d[:, 1] / (ry * ry), d[:, 2] / (rz * rz)], axis=-1)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-6)


def _project_tangent_skull(
    pts: np.ndarray,
    flow_dir: np.ndarray,
    center: np.ndarray,
    rx: float,
    ry: float,
    rz: float,
    outward_lift: np.ndarray | float,
) -> np.ndarray:
    n_sk = _ellipsoid_outward_normal(pts, center, rx, ry, rz)
    tang = flow_dir - n_sk * np.sum(flow_dir * n_sk, axis=1, keepdims=True)
    tl = np.linalg.norm(tang, axis=1, keepdims=True)
    tang = np.where(tl > 1e-4, tang / np.maximum(tl, 1e-6), flow_dir)
    if np.ndim(outward_lift) == 1:
        out = tang + n_sk * outward_lift[:, None]
    else:
        out = tang + n_sk * float(outward_lift)
    return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-6)


def _compute_ear_centers(tc: np.ndarray, tri_ears: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    el_pts = tc[(tri_ears > 0.2) & (tc[:, 0] > 0.0)]
    er_pts = tc[(tri_ears > 0.2) & (tc[:, 0] < 0.0)]
    ear_l = 0.5 * (np.min(el_pts, axis=0) + np.max(el_pts, axis=0))
    ear_r = 0.5 * (np.min(er_pts, axis=0) + np.max(er_pts, axis=0))
    return ear_l, ear_r


# ---------------------------------------------------------------------------
# Procedural Groom Generators (glTF Y-up, +Z forward, +X left)
# ---------------------------------------------------------------------------

def _load_prim0_rig_and_morphs(glb_path: Path) -> tuple[np.ndarray, list[np.ndarray], np.ndarray]:
    """Read canonical LOD0 primitive 0 (`dna_face_skin`) positions, all 6 `DNA_ID_*` morphed
    positions, and per-triangle minimum `Bip01 Head` bone weight so grooms NEVER root on
    recessed internal mouth-bag triangles, shearing neck-seam triangles, or high-twist
    morph triangles (`#247`: eliminates rogue 25 cm horizontal wire & floating temple arcs!).
    """
    data = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", data, 12)[0]
    gltf = json.loads(data[20 : 20 + jlen])
    bin_buf = data[20 + jlen + 8 :]

    def _acc(i: int) -> np.ndarray:
        a = gltf["accessors"][i]
        bv = gltf["bufferViews"][a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        dt = {5121: np.uint8, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        cnt = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        arr = np.frombuffer(bin_buf, dtype=dt, count=a["count"] * cnt, offset=off)
        return arr.reshape(a["count"], cnt) if cnt > 1 else arr

    p0 = gltf["meshes"][0]["primitives"][0]
    pos0 = _acc(p0["attributes"]["POSITION"]).astype(np.float64)
    j0 = _acc(p0["attributes"]["JOINTS_0"])
    w0 = _acc(p0["attributes"]["WEIGHTS_0"])
    tris = _acc(p0["indices"]).reshape(-1, 3)

    head_j = BIP01_INDEX["Bip01 Head"]
    vert_head_w = np.sum(np.where(j0 == head_j, w0, 0.0), axis=-1)
    tri_min_head_w = np.min(vert_head_w[tris], axis=1).astype(np.float64)

    n_ids = len(PHASE1_IDENTITIES)
    targets = p0["targets"]
    id_positions: list[np.ndarray] = []
    for k in range(len(targets) - n_ids, len(targets)):
        dp = _acc(targets[k]["POSITION"]).astype(np.float64)
        id_positions.append(pos0 + dp)

    # Compute per-triangle minimum tangent/normal stability across ALL 6 DNA identities!
    _, _, _, T0, _, N0, _ = _compute_tri_frames(pos0, tris)
    min_frame_dot = np.ones(tris.shape[0], dtype=np.float64)
    for pid_pos in id_positions:
        _, _, _, Tk, _, Nk, _ = _compute_tri_frames(pid_pos, tris)
        dt_k = np.sum(T0 * Tk, axis=1)
        dn_k = np.sum(N0 * Nk, axis=1)
        min_frame_dot = np.minimum(min_frame_dot, np.minimum(dt_k, dn_k))

    return tri_min_head_w, id_positions, min_frame_dot


def _build_scalp_groom(
    gid: str,
    strand_count: int,
    vps: int,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    T: np.ndarray,
    B: np.ndarray,
    N: np.ndarray,
    area: np.ndarray,
    tri_scalp: np.ndarray,
    tri_ears: np.ndarray,
    tri_min_head_w: np.ndarray,
    min_frame_dot: np.ndarray,
    face_pos: np.ndarray,
    face_tris: np.ndarray,
    prim0_id_positions: list[np.ndarray],
    landmarks: dict[str, np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Generate one realistic, fine-stranded, gravity-draped, ear-safe scalp hairstyle."""
    rng = np.random.default_rng(seed)
    el = landmarks["eye_l"]
    er = landmarks["eye_r"]
    eye_y = 0.5 * (el[1] + er[1])   # ~1.6023 m
    eye_z = 0.5 * (el[2] + er[2])   # ~0.1102 m

    tc = (p0 + p1 + p2) / 3.0
    tx, ty, tz = tc[:, 0], tc[:, 1], tc[:, 2]
    ax = np.abs(tx)

    skull_c = np.array([0.0, eye_y + 0.014, eye_z - 0.082], dtype=np.float64)
    sk_rx, sk_ry, sk_rz = 0.074, 0.095, 0.096
    ear_l, ear_r = _compute_ear_centers(tc, tri_ears)

    # CRITICAL (#247/#252/#255): Exclude ALL recessed internal mouth-bag triangles (`r < 0.062` or inward N)
    # and corrupt inverted triangles (`min_frame_dot < 0.85`), while keeping full occipital/nape
    # (`tri_min_head_w >= 0.50` on tied updos) and forehead/top-crown coverage!
    is_updo = gid in ("hair_ponytail_swept", "hair_high_bun_chignon", "hair_low_chignon_bun")
    is_long_drape = gid in (
        "hair_wavy_bob",
        "hair_long_layered_waves",
        "hair_sleek_lob_center",
        "hair_french_bob_bangs",
        "hair_curly_shag_lob",
        "hair_shoulder_curtain_waves",
    )
    is_p2_scalp = gid not in (
        "hair_ponytail_swept",
        "hair_textured_fade",
        "hair_coiled_afro_taper",
        "hair_mature_side_part",
        "hair_wavy_bob",
        "hair_curly_crop",
    )
    P2_PART_CENTER: dict[str, float] = {
        "hair_long_layered_waves": 0.018,
        "hair_sleek_lob_center": -0.006,
        "hair_french_bob_bangs": -0.008,
        "hair_curly_shag_lob": 0.014,
        "hair_shoulder_curtain_waves": 0.000,
        "hair_shaggy_surfer_flow": -0.010,
        "hair_korean_two_block": 0.012,
        "hair_silver_pixie_cut": 0.032,
        "hair_side_swept_pixie": -0.034,
    }
    p2_part_c = P2_PART_CENTER.get(gid)
    d_sk_vec = tc - skull_c[None, :]
    d_sk_len = np.linalg.norm(d_sk_vec, axis=1)
    outward_ok = (d_sk_len > 0.062) & (np.sum((d_sk_vec / np.maximum(d_sk_len[:, None], 1e-6)) * N, axis=1) > 0.25)
    head_rigid_ok = tri_min_head_w >= (0.50 if is_updo else 0.75)
    frame_ok = min_frame_dot >= 0.85
    geom_safe = outward_ok & head_rigid_ok & frame_ok

    # --- 1. TRUE NATURAL ORGANIC HAIRLINE (with full temple coverage -> zero left-temple bald gap!) ---
    if gid == "hair_receding_silver_crop":
        # Authentic mature senior M-shaped receded temple hairline!
        hl_center = eye_y + 0.052
        temple_m = 0.017 * np.exp(-((ax - 0.044) / 0.017) ** 2)
    elif gid in ("hair_mature_side_part", "hair_salt_pepper_waves"):
        hl_center = eye_y + 0.047
        temple_m = 0.009 * np.exp(-((ax - 0.046) / 0.018) ** 2)
    elif gid in ("hair_textured_fade", "hair_swept_pompadour", "hair_slick_back_undercut", "hair_classic_ivy_league"):
        hl_center = eye_y + 0.044
        temple_m = 0.005 * np.exp(-((ax - 0.047) / 0.018) ** 2)
    elif is_updo or is_long_drape:
        hl_center = eye_y + 0.039
        temple_m = 0.002 * np.exp(-((ax - 0.048) / 0.018) ** 2)
    else:
        hl_center = eye_y + 0.042
        temple_m = 0.003 * np.exp(-((ax - 0.048) / 0.018) ** 2)

    temple_drop = 0.020 * np.clip((ax - 0.046) / 0.024, 0.0, 1.0)
    hl_wave = 0.0022 * np.sin(tx * 95.0 + seed * 0.13)
    hairline_y = hl_center + temple_m - temple_drop + hl_wave

    if is_p2_scalp:
        # Phase 2 strict ear-perimeter & under-earlobe guard (`#270` `macro-b` L tick & `macro-a` R temple curl):
        # keeps roots strictly outside the ear-push ellipsoid & pulls `zone_temple` behind outer eye corner!
        d_ear_l = np.linalg.norm((tc - ear_l[None, :]) / np.array([[0.021, 0.036, 0.028]]), axis=1)
        d_ear_r = np.linalg.norm((tc - ear_r[None, :]) / np.array([[0.021, 0.036, 0.028]]), axis=1)
        under_earlobe = (ax > 0.048) & (ty < eye_y - 0.016) & (tz > ear_l[2] - 0.038)
        clear_of_ears = (tri_ears < 0.12) & (d_ear_l > 1.15) & (d_ear_r > 1.15) & (~under_earlobe)
    else:
        d_ear_l = np.linalg.norm((tc - ear_l[None, :]) / np.array([[0.020, 0.032, 0.025]]), axis=1)
        d_ear_r = np.linalg.norm((tc - ear_r[None, :]) / np.array([[0.020, 0.032, 0.025]]), axis=1)
        # Trim the tiny low behind-earlobe tick (`|x|>0.048, y<eye_y-0.036, z>ear_z-0.026`, `#255` macro L/R!)
        under_earlobe = (ax > 0.048) & (ty < eye_y - 0.036) & (tz > ear_l[2] - 0.026)
        clear_of_ears = (tri_ears < 0.15) & (d_ear_l > 0.92) & (d_ear_r > 0.92) & (~under_earlobe)

    zone_crown = (ty >= hairline_y) & (tz <= eye_z + 0.028)
    zone_temple = (
        (ax > 0.044)
        & (tz < (eye_z - 0.038 if is_p2_scalp else eye_z - 0.018))
        & (tz > ear_l[2] + 0.006)
        & (ty >= (eye_y - 0.004 if is_p2_scalp else eye_y - 0.016))
        & (ty <= hairline_y + 0.032)
    )
    zone_nape = (tz <= ear_l[2] - 0.004) & (ty >= eye_y - 0.068)
    zone_mpfb = (tri_scalp > 0.25) & (ty >= eye_y - 0.068)

    scalp_mask = geom_safe & clear_of_ears & (zone_crown | zone_temple | zone_nape | zone_mpfb)

    hl_margin = np.clip((ty - hairline_y) / 0.009, 0.28, 1.0)
    front_edge_boost = np.where((tz > eye_z - 0.060) & (ty > hairline_y - 0.005) & (ty < hairline_y + 0.045), 1.65, 1.0)
    temple_boost = np.where((ax > 0.042) & (tz > ear_l[2] + 0.004) & (tz < eye_z - 0.015) & (ty > eye_y + 0.010), 1.75, 1.0)
    w_tri = area * scalp_mask.astype(np.float64) * np.where(tz > eye_z - 0.025, hl_margin, 1.0) * front_edge_boost * temple_boost

    if gid in ("hair_textured_fade", "hair_high_top_fade", "hair_slick_back_undercut", "hair_korean_two_block"):
        w_tri *= np.where(ty > eye_y + 0.046, 1.55, 0.78)
    elif gid in ("hair_mature_side_part", "hair_swept_pompadour", "hair_salt_pepper_waves"):
        w_tri *= np.where(ty > eye_y + 0.044, 1.40, 0.88)
        if is_p2_scalp:
            # Extra front-hairline density for pompadour/waves (closes starburst scalp peek in `#270` `macro-a` R!)
            w_tri *= np.where((tz > eye_z - 0.065) & (ty > hairline_y - 0.004) & (ax < 0.056), 1.65, 1.0)
    elif is_updo:
        # Lush silky density across forehead hairline + top crown + cohesive nape (`#255`)!
        w_tri *= np.where((tz > eye_z - 0.075) | (ty > eye_y + 0.044), 2.35, 1.15)
    elif is_long_drape:
        # Lush silky density right along front hairline AND top-crown part (`#270` `macro-a` L crown!)
        if is_p2_scalp:
            w_tri *= np.where((tz > eye_z - 0.115) & (ty > hairline_y - 0.004) & (ax < 0.056), 2.40, 1.0)
        else:
            w_tri *= np.where((tz > eye_z - 0.065) & (ty > hairline_y - 0.004) & (ax < 0.045), 2.15, 1.0)

    tri_idx, bu, bv, roots, rT, rB, rN = _sample_roots_on_tris(
        w_tri, p0, p1, p2, T, B, N, strand_count, seed=seed
    )

    if gid == "hair_dreadlock_crop":
        n_clumps = 96
    elif gid in ("hair_coiled_afro_taper", "hair_braided_crown_curls", "hair_high_top_fade"):
        n_clumps = 280
    else:
        n_clumps = 220
    guide_sel = rng.choice(strand_count, size=n_clumps, replace=False)
    guide_roots = roots[guide_sel]

    clump_id = np.empty(strand_count, dtype=np.int32)
    chunk = 4096
    if p2_part_c is not None:
        g_part_side = guide_roots[:, 0] >= (p2_part_c + 0.004 * np.sin(guide_roots[:, 2] * 55.0))
    for i0 in range(0, strand_count, chunk):
        i1 = min(i0 + chunk, strand_count)
        d2 = np.sum((roots[i0:i1, None, :] - guide_roots[None, :, :]) ** 2, axis=-1)
        if p2_part_c is not None:
            # Strict same-side clumping across deterministic wavy part line -> mathematically prevents
            # cross-head throat cobwebs (`#270` `macro-a` L) and cross-forehead brow clumps (`macro-b` R)!
            r_part_side = roots[i0:i1, 0] >= (p2_part_c + 0.004 * np.sin(roots[i0:i1, 2] * 55.0))
            d2 = np.where(r_part_side[:, None] == g_part_side[None, :], d2, d2 + 10.0)
        clump_id[i0:i1] = np.argmin(d2, axis=1)

    strand_seed = rng.integers(0, 256, size=strand_count, dtype=np.uint32)
    # Tighten `hair_ponytail_swept` outer back-edge flyaways per `#261` (`0.035 -> 0.012`)!
    fly_prob = 0.012 if is_updo else (0.018 if gid == "hair_buzz_cut_fade" else 0.035)
    is_flyaway = rng.random(strand_count) < fly_prob
    is_baby = (
        (roots[:, 2] > eye_z - 0.022)
        & (roots[:, 1] < eye_y + 0.051)
        & (rng.random(strand_count) < (0.14 if gid == "hair_buzz_cut_fade" else 0.22))
    )
    # Clump-coherent staggered length variation so front fringes look organically layered, NEVER bowl-cut!
    clump_len_var = rng.uniform(0.76, 1.24, size=n_clumps)
    len_jitter = clump_len_var[clump_id] * rng.uniform(0.90, 1.10, size=strand_count)
    phase_rnd = rng.uniform(0.0, 2.0 * math.pi, size=strand_count)
    clump_jitter = rng.normal(0.0, 1.0, size=(n_clumps, 3))

    if gid in ("hair_mature_side_part", "hair_receding_silver_crop", "hair_salt_pepper_waves"):
        s_prob = 0.48 if gid == "hair_receding_silver_crop" else (0.42 if gid == "hair_salt_pepper_waves" else 0.36)
        silver_mask = rng.random(strand_count) < s_prob
        mel_var = np.where(
            silver_mask,
            rng.integers(195, 246, size=strand_count),
            rng.integers(58, 122, size=strand_count),
        ).astype(np.uint32)
    elif gid == "hair_silver_pixie_cut":
        mel_var = np.clip(rng.normal(175.0, 32.0, size=strand_count), 90, 245).astype(np.uint32)
    else:
        mel_var = np.clip(rng.normal(128.0, 22.0, size=strand_count), 36, 226).astype(np.uint32)

    t_arr = np.linspace(0.0, 1.0, vps, dtype=np.float64)[None, :, None]

    # Round 3 fine realistic fiber radii (`0.19-0.24 mm` scalp -> `0.055-0.075 mm` silky gossamer tips)!
    def _trace_style(
        r_pos: np.ndarray,
        r_nrm: np.ndarray,
        l_jit: np.ndarray,
        ph: np.ndarray,
        c_jit: np.ndarray,
        fly: np.ndarray,
        baby: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float, float]:
        n = r_pos.shape[0]
        rx, ry, rz = r_pos[:, 0], r_pos[:, 1], r_pos[:, 2]
        pts = np.zeros((n, vps, 3), dtype=np.float64)
        pts[:, 0, :] = r_pos

        rad = _ellipsoid_outward_normal(r_pos, skull_c, sk_rx, sk_ry, sk_rz)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)[None, :]
        down = np.array([0.0, -1.0, 0.0], dtype=np.float64)[None, :]

        if gid == "hair_ponytail_swept":
            # Sleek, skull-hugging, tangle-free ponytail seated snugly at the occiput (`#255`):
            # - Keeps skull-hugging clamp through `u <= 0.90` (ZERO stiff diagonal rear broom wires!)
            # - Tight cohesive tie cylinder (`r = 7.0 mm`), graceful C-arc gravity drape, subtle
            #   layered front crisscross overlap, and exact BVH head-mesh shell clearance (`>= 4.8 mm`)!
            k_tie = min(7, vps - 2)
            # Seat tie band snugly at classic chic mid-occipital height (`eye_y + 0.026`, flush at rear skull!)
            tie_z = skull_c[2] - max(sk_rz + 0.002, 0.097)
            tie_center = np.array([0.0, eye_y + 0.026, tie_z], dtype=np.float64)
            az = np.arctan2(ry - tie_center[1], rx)
            tie_ring = np.stack([
                tie_center[0] + np.cos(az) * 0.0070,
                tie_center[1] + np.sin(az) * 0.0070,
                np.full(n, tie_center[2]),
            ], axis=-1)

            ear_top_y = float(ear_l[1]) + 0.036
            side_near_ear = (np.abs(rx) > 0.046) & (ry < ear_top_y + 0.004) & (rz > ear_l[2] - 0.016)
            # Subtle organic layered lateral weave so combed front strands overlap smoothly (zero comb stripes!)
            weave_x = 0.0034 * np.sin(ph * 1.9 + rx * 62.0)

            for k in range(1, vps):
                if k <= k_tie:
                    u = k / float(k_tie)
                    if k == k_tie:
                        pts[:, k, :] = tie_ring
                    else:
                        mid = 0.5 * (r_pos + tie_ring)
                        mid[:, 1] = np.where(side_near_ear, np.maximum(mid[:, 1], ear_top_y + 0.003), mid[:, 1] + 0.006)
                        d_m = mid - skull_c[None, :]
                        q_m = np.stack([d_m[:, 0] / sk_rx, d_m[:, 1] / sk_ry, d_m[:, 2] / sk_rz], axis=-1)
                        qm_l = np.linalg.norm(q_m, axis=1, keepdims=True)
                        target_r = 1.055 + 0.018 * np.clip((ry - eye_y) / 0.10, 0.0, 1.0)
                        d_m *= (np.maximum(qm_l, target_r[:, None]) / np.maximum(qm_l, 1e-4))
                        mid = skull_c[None, :] + d_m

                        p_bez = ((1.0 - u) ** 2) * r_pos + 2.0 * (1.0 - u) * u * mid + (u ** 2) * tie_ring
                        d_p = p_bez - skull_c[None, :]
                        q_p = np.stack([d_p[:, 0] / sk_rx, d_p[:, 1] / sk_ry, d_p[:, 2] / sk_rz], axis=-1)
                        qp_l = np.linalg.norm(q_p, axis=1, keepdims=True)
                        min_r = 1.045 + 0.020 * math.sin(u * math.pi)
                        max_r = 1.080 + 0.018 * u
                        clamped_r = np.clip(qp_l, min_r, max_r)
                        # Keep skull-hugging clamp engaged all the way to `u = 0.90` (kills stiff broom wires!)
                        blend_c = max(0.0, 1.0 - max(0.0, (u - 0.80) / 0.20))
                        p_clamped = skull_c[None, :] + d_p * (clamped_r / np.maximum(qp_l, 1e-4))
                        p_bez = p_bez * (1.0 - blend_c) + p_clamped * blend_c
                        p_bez[:, 0] += weave_x * math.sin(u * math.pi)
                        p_bez += c_jit * (0.0007 * math.sin(u * math.pi))
                        pts[:, k, :] = p_bez
                else:
                    v = (k - k_tie) / float(vps - 1 - k_tie)
                    # Cap max tail length (`<= 0.140 m` across 4 uniform segs -> every tail segment <= 36 mm!)
                    tail_len = np.clip(0.132 * l_jit, 0.104, 0.140)
                    # Cohesive graceful gravity drape out of tight tie band (`#261`: tightened back-edge flyaways by 30%!)
                    spread = (0.0070 + 0.0108 * (v ** 0.90)) * (1.0 + 0.014 * fly * (v ** 1.5))
                    wave_x = 0.0034 * np.sin(v * 2.8 + az * 0.4)
                    sway_x = np.cos(az) * spread + wave_x
                    # Smooth arched C-curve bending naturally downward behind the collar!
                    sway_z = -0.019 * np.sin(v * math.pi * 0.72) - 0.004 * v + np.sin(az) * spread * 0.28
                    drop_y = -tail_len * (v ** 1.05)
                    pts[:, k, 0] = tie_center[0] + sway_x + c_jit[:, 0] * 0.0014 * v
                    pts[:, k, 1] = tie_center[1] + drop_y + c_jit[:, 1] * 0.0012 * v
                    pts[:, k, 2] = tie_center[2] + sway_z + c_jit[:, 2] * 0.0012 * v

            # Uniform arc-length resample scalp (`0..k_tie`) and tail (`k_tie..vps-1`) curves
            # so EVERY segment of EVERY ponytail strand stays strictly `<= 42 mm`!
            def _resample_sub(sub_pts: np.ndarray) -> np.ndarray:
                m_k = sub_pts.shape[1]
                segs = np.linalg.norm(sub_pts[:, 1:, :] - sub_pts[:, :-1, :], axis=-1)
                cum = np.concatenate([np.zeros((sub_pts.shape[0], 1)), np.cumsum(segs, axis=1)], axis=1)
                tot = np.maximum(cum[:, -1:], 1e-6)
                u_norm = cum / tot
                out_s = np.empty_like(sub_pts)
                out_s[:, 0, :] = sub_pts[:, 0, :]
                out_s[:, -1, :] = sub_pts[:, -1, :]
                for j in range(1, m_k - 1):
                    tgt = j / float(m_k - 1)
                    idx_hi = np.clip(np.sum(u_norm < tgt, axis=1), 1, m_k - 1)
                    idx_lo = idx_hi - 1
                    rows = np.arange(sub_pts.shape[0])
                    u0 = u_norm[rows, idx_lo]
                    u1 = u_norm[rows, idx_hi]
                    alpha = np.clip((tgt - u0) / np.maximum(u1 - u0, 1e-6), 0.0, 1.0)[:, None]
                    out_s[:, j, :] = sub_pts[rows, idx_lo, :] * (1.0 - alpha) + sub_pts[rows, idx_hi, :] * alpha
                return out_s

            pts[:, : k_tie + 1, :] = _resample_sub(pts[:, : k_tie + 1, :])
            pts[:, k_tie:, :] = _resample_sub(pts[:, k_tie:, :])

            # Ultra-soft wispy hairline baby hairs tucking flush back & along temples (zero stray wires!)
            if np.any(baby):
                bm = baby
                for k in range(1, vps):
                    side_s = np.where(rx[bm] >= 0.0, 1.0, -1.0)
                    flow = np.stack([side_s * 0.35, np.full(np.sum(bm), 0.12), np.full(np.sum(bm), -0.92)], axis=-1)
                    d_b = _project_tangent_skull(pts[bm, k - 1, :], flow, skull_c, sk_rx, sk_ry, sk_rz, 0.03)
                    pts[bm, k, :] = pts[bm, k - 1, :] + d_b * (0.012 / float(vps - 1))
            stiff = np.where(baby, 0.88, 0.40).astype(np.float32)
            r_root, r_tip = 0.000242, 0.000068

        elif gid == "hair_textured_fade":
            # Modern textured side-swept SF fade (NO straight bowl-cut bangs! Swept diagonally right-and-up
            # off the forehead with staggered feathery layered locks + seamless full-temple fade!).
            top_w = np.clip((ry - (eye_y + 0.020)) / 0.056, 0.0, 1.0)
            top_s = top_w * top_w * (3.0 - 2.0 * top_w)
            is_front_edge = (rz > eye_z - 0.022) & (ry < eye_y + 0.068)
            # Front hairline curls slightly shorter & diagonally swept upward/right (zero heavy straight fringe!)
            fringe_taper = np.where(is_front_edge, 0.72 + 0.28 * np.clip((rx + 0.05) / 0.10, 0.0, 1.0), 1.0)
            length = (0.010 + 0.038 * top_s) * l_jit * fringe_taper
            length = np.where(baby, 0.011 * l_jit, length)

            for k in range(1, vps):
                tk = k / float(vps - 1)
                # Asymmetric diagonal textured sweep (+X left-to-right quiff lift at forehead, soft downward sides!)
                front_lift = np.where(is_front_edge, 0.42 * (1.0 - 0.55 * tk), 0.16 * (1.0 - 1.35 * tk))
                fx = (0.58 * top_s + 0.16 * c_jit[:, 0] * top_s)
                fy = front_lift * top_s - 0.88 * (1.0 - top_s) - 0.16 * tk
                fz = (0.28 * np.where(is_front_edge, 0.35, 1.0) * top_s) - 0.28 * (1.0 - top_s) + 0.14 * c_jit[:, 2] * top_s
                flow = np.stack([fx, fy, fz], axis=-1)
                lift = (0.24 * (1.0 - 0.65 * tk)) * top_s + 0.06 * (1.0 - top_s)
                d_dir = _project_tangent_skull(pts[:, k - 1, :], flow, skull_c, sk_rx, sk_ry, sk_rz, lift)
                step = (length / float(vps - 1))[:, None]
                tousle = 0.0020 * top_s[:, None] * np.stack([
                    np.sin(tk * 4.5 + ph),
                    np.cos(tk * 4.0 + ph) * 0.4,
                    np.cos(tk * 4.5 + ph),
                ], axis=-1)
                pts[:, k, :] = pts[:, k - 1, :] + d_dir * step + tousle * (tk * 0.42)
            stiff = np.where(top_s > 0.35, 0.76, 0.94).astype(np.float32)
            r_root, r_tip = 0.00021, 0.000060

        elif gid == "hair_coiled_afro_taper":
            # Fine sculptural tapered natural 4C coils (sleek shapely crown, close tapered temples/nape).
            crown_w = np.clip((ry - (eye_y + 0.005)) / 0.070, 0.0, 1.0)
            crown_s = crown_w * crown_w * (3.0 - 2.0 * crown_w)
            length = (0.010 + 0.030 * crown_s) * l_jit
            length = np.where(baby, 0.008 * l_jit, length)

            t1_v = np.cross(rad, np.array([[0.0, 0.0, 1.0]]))
            bad_t = np.linalg.norm(t1_v, axis=1) < 0.1
            t1_v[bad_t] = np.cross(rad[bad_t], np.array([[1.0, 0.0, 0.0]]))
            t1_v /= np.maximum(np.linalg.norm(t1_v, axis=1, keepdims=True), 1e-6)
            t2_v = np.cross(rad, t1_v)

            coil_r = (0.0026 + 0.0020 * crown_s) * (1.0 + 0.22 * fly)
            turns = 3.8 + 1.4 * crown_s
            for k in range(1, vps):
                tk = k / float(vps - 1)
                ang = ph + tk * turns * 2.0 * math.pi
                grow_dir = rad * (0.72 + 0.22 * crown_s)[:, None] + up * (0.20 * crown_s)[:, None] + down * (0.28 * (1.0 - crown_s))[:, None] + c_jit * 0.10
                grow_dir /= np.maximum(np.linalg.norm(grow_dir, axis=1, keepdims=True), 1e-6)
                spine = r_pos + grow_dir * (length * tk)[:, None]
                helix = (t1_v * np.cos(ang)[:, None] + t2_v * np.sin(ang)[:, None]) * (coil_r * (0.35 + 0.65 * tk))[:, None]
                pts[:, k, :] = spine + helix
            stiff = np.full(n, 0.80, dtype=np.float32)
            r_root, r_tip = 0.00024, 0.000080

        elif gid == "hair_mature_side_part":
            # Classic skull-hugging left side-part (`x_part = +0.036 m`) with organically woven part roots
            # (soft tanh + subtle per-strand overlap jitter -> ZERO glowing bare trench along crown!).
            x_part = 0.036 + 0.005 * np.sin(ph * 1.3)
            side_sign = np.tanh((rx - x_part) / 0.013)
            top_w = np.clip((ry - (eye_y + 0.034)) / 0.048, 0.0, 1.0)
            top_s = top_w * top_w * (3.0 - 2.0 * top_w)
            length = (0.014 + 0.044 * top_s) * l_jit
            length = np.where(baby, 0.012 * l_jit, length)

            for k in range(1, vps):
                tk = k / float(vps - 1)
                fx = side_sign * (0.68 * (1.0 - 0.55 * tk) * top_s)
                fy = (0.14 * (1.0 - 2.4 * tk) - 0.55 * tk) * top_s - 0.90 * (1.0 - top_s)
                fz = (-0.52 * top_s - 0.36 * (1.0 - top_s))
                flow = np.stack([fx, fy, fz], axis=-1) + c_jit * 0.06
                lift = (0.16 * ((1.0 - tk) ** 1.4)) * top_s + 0.03 * (1.0 - top_s)
                d_dir = _project_tangent_skull(pts[:, k - 1, :], flow, skull_c, sk_rx, sk_ry, sk_rz, lift)
                step = (length / float(vps - 1))[:, None]
                pts[:, k, :] = pts[:, k - 1, :] + d_dir * step
            stiff = np.where(top_s > 0.35, 0.68, 0.90).astype(np.float32)
            r_root, r_tip = 0.00020, 0.000055

        elif gid == "hair_wavy_bob":
            # Lush, salon-layered dark chestnut wavy bob framing the jaw cleanly with ZERO front
            # throat/clavicle cobweb strands (`night` #1, `market` #4), cohesive natural crown part
            # (zero bare forehead triangle!), and fuller lower-bob volume!
            x_part = -0.014 + 0.006 * np.sin(ph * 1.7)
            side_sign = np.where(rx >= x_part, 1.0, -1.0)
            part_soft = np.tanh((rx - x_part) / 0.015)
            height_f = np.clip((ry - (eye_y - 0.045)) / 0.165, 0.0, 1.0)
            # Soft layered salon taper (outer/lower ends feather into organic S-waves — zero blunt triangle!)
            layer_taper = 0.86 + 0.14 * np.sin(ph * 1.9 + ry * 32.0)
            length = (0.145 + 0.110 * height_f) * l_jit * layer_taper
            length = np.where(baby, 0.018 * l_jit, length)
            is_front_root = rz > eye_z - 0.065

            for k in range(1, vps):
                tk = k / float(vps - 1)
                cur = pts[:, k - 1, :]
                above_ear = np.clip((cur[:, 1] - (eye_y - 0.008)) / 0.058, 0.0, 1.0)

                need_part = is_front_root & (np.abs(cur[:, 0]) < 0.078) & (cur[:, 2] > skull_c[2] + 0.004) & (cur[:, 1] < eye_y + 0.068)
                part_w = np.where(need_part, np.clip((0.084 - np.abs(cur[:, 0])) / 0.046, 0.35, 1.0), 0.0)
                # Gentle rounded salon curl-under at the very tips (`tk > 0.65`) strictly outside throat (`|x| > 0.088`)!
                safe_tuck = (np.abs(cur[:, 0]) > 0.088) | (cur[:, 2] < eye_z - 0.058)
                inward_bob = -side_sign * 0.20 * safe_tuck.astype(np.float64) * np.clip((tk - 0.62) / 0.38, 0.0, 1.0) * (1.0 - part_w)
                lower_body = side_sign * 0.06 * np.sin(tk * math.pi) * (1.0 - above_ear)

                lat_drive = np.where(tk < 0.25, part_soft * 0.65 + side_sign * 0.35, side_sign)
                fx = lat_drive * (0.34 * ((1.0 - tk) ** 1.6) * above_ear + 1.55 * part_w) + inward_bob + lower_body
                fy = (-0.28 * above_ear - 0.98 * (1.0 - 0.42 * above_ear) - 0.36 * tk) * (1.0 - 0.55 * part_w) - 0.12 * part_w
                fz = (-0.14 * above_ear + 0.10 * (1.0 - tk) * above_ear) - 0.56 * part_w - 0.12 * (1.0 - above_ear)
                flow = np.stack([fx, fy, fz], axis=-1) + c_jit * 0.045

                d_sk = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, 0.09 * ((1.0 - tk) ** 1.5))
                d_grav = flow / np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-6)
                sk_blend = np.maximum(above_ear, part_w)
                d_dir = d_sk * sk_blend[:, None] + d_grav * (1.0 - sk_blend[:, None])
                d_dir /= np.maximum(np.linalg.norm(d_dir, axis=1, keepdims=True), 1e-6)

                step = (length / float(vps - 1))[:, None]
                pts[:, k, :] = cur + d_dir * step
                # Lush organic S-wave tips softening the lower silhouette (`market` #4)!
                wave_w = np.clip((tk - 0.24) / 0.76, 0.0, 1.0) * (1.0 - part_w)
                pts[:, k, 0] += side_sign * np.sin(tk * 2.6 * math.pi + ph * 0.55) * 0.0064 * wave_w
                pts[:, k, 2] += np.cos(tk * 2.6 * math.pi + ph * 0.55) * 0.0046 * wave_w

            stiff = np.where(baby, 0.78, 0.32).astype(np.float32)
            r_root, r_tip = 0.00023, 0.000072

        elif gid in ("hair_high_bun_chignon", "hair_low_chignon_bun"):
            # Sculptural swept-up crown topknot bun (`hair_high_bun_chignon`) or sleek low nape
            # chignon bun (`hair_low_chignon_bun`): skull-hugging Bezier sweep to tie ring + coiled
            # spiral torus-sphere bun + uniform arc-length resampling (`max_seg <= 39 mm` across all 16 IDs!).
            is_high = gid == "hair_high_bun_chignon"
            k_tie = min(8, vps - 3)
            if is_high:
                bun_c = np.array([0.0, eye_y + 0.072, skull_c[2] - 0.064], dtype=np.float64)
                tie_c = np.array([0.0, eye_y + 0.054, skull_c[2] - 0.056], dtype=np.float64)
                bun_r = 0.032
            else:
                bun_c = np.array([0.0, eye_y - 0.012, skull_c[2] - max(sk_rz + 0.020, 0.114)], dtype=np.float64)
                tie_c = np.array([0.0, eye_y - 0.008, skull_c[2] - max(sk_rz + 0.002, 0.097)], dtype=np.float64)
                bun_r = 0.030
            az = np.arctan2(ry - tie_c[1], rx)
            tie_ring = np.stack([
                tie_c[0] + np.cos(az) * 0.0085,
                tie_c[1] + np.sin(az) * 0.0085,
                np.full(n, tie_c[2]),
            ], axis=-1)
            ear_top_y = float(ear_l[1]) + 0.034
            side_near_ear = (np.abs(rx) > 0.046) & (ry < ear_top_y + 0.004) & (rz > ear_l[2] - 0.016)
            weave_x = 0.0032 * np.sin(ph * 1.9 + rx * 58.0)

            for k in range(1, vps):
                if k <= k_tie:
                    u = k / float(k_tie)
                    if k == k_tie:
                        pts[:, k, :] = tie_ring
                    else:
                        mid = 0.5 * (r_pos + tie_ring)
                        mid[:, 1] = np.where(side_near_ear, np.maximum(mid[:, 1], ear_top_y + 0.003), mid[:, 1] + 0.006)
                        d_m = mid - skull_c[None, :]
                        q_m = np.stack([d_m[:, 0] / sk_rx, d_m[:, 1] / sk_ry, d_m[:, 2] / sk_rz], axis=-1)
                        qm_l = np.linalg.norm(q_m, axis=1, keepdims=True)
                        d_m *= (np.maximum(qm_l, 1.062) / np.maximum(qm_l, 1e-4))
                        mid = skull_c[None, :] + d_m
                        p_bez = ((1.0 - u) ** 2) * r_pos + 2.0 * (1.0 - u) * u * mid + (u ** 2) * tie_ring
                        d_p = p_bez - skull_c[None, :]
                        q_p = np.stack([d_p[:, 0] / sk_rx, d_p[:, 1] / sk_ry, d_p[:, 2] / sk_rz], axis=-1)
                        qp_l = np.linalg.norm(q_p, axis=1, keepdims=True)
                        clamped_r = np.clip(qp_l, 1.045 + 0.018 * math.sin(u * math.pi), 1.080 + 0.018 * u)
                        blend_c = max(0.0, 1.0 - max(0.0, (u - 0.80) / 0.20))
                        p_bez = p_bez * (1.0 - blend_c) + (skull_c[None, :] + d_p * (clamped_r / np.maximum(qp_l, 1e-4))) * blend_c
                        p_bez[:, 0] += weave_x * math.sin(u * math.pi)
                        pts[:, k, :] = p_bez
                else:
                    v = (k - k_tie) / float(vps - 1 - k_tie)
                    # Smoothly expand coiled spiral from tie ring (`8.5 mm`) into sculptural bun (`<= 28 mm`/seg!)
                    theta = az + v * 1.05 * math.pi
                    elev = (0.18 + 0.68 * v - 0.30 * (v ** 2)) * math.pi * 0.62
                    rad_shell = (0.0085 + (bun_r - 0.0085) * math.sin(v * math.pi * 0.78)) * np.clip(l_jit, 0.88, 1.10)
                    if is_high:
                        pts[:, k, 0] = bun_c[0] + np.cos(theta) * np.sin(elev) * rad_shell + c_jit[:, 0] * 0.0014
                        pts[:, k, 1] = bun_c[1] + np.cos(elev) * rad_shell * 0.78 + c_jit[:, 1] * 0.0012
                        pts[:, k, 2] = bun_c[2] + np.sin(theta) * np.sin(elev) * rad_shell + c_jit[:, 2] * 0.0014
                    else:
                        pts[:, k, 0] = bun_c[0] + np.cos(theta) * np.sin(elev) * rad_shell + c_jit[:, 0] * 0.0014
                        pts[:, k, 1] = bun_c[1] + np.sin(theta) * np.sin(elev) * rad_shell * 0.85 + c_jit[:, 1] * 0.0012
                        pts[:, k, 2] = bun_c[2] - np.cos(elev) * rad_shell * 0.72 + c_jit[:, 2] * 0.0012

            def _res_bun(sub_pts: np.ndarray) -> np.ndarray:
                m_k = sub_pts.shape[1]
                segs = np.linalg.norm(sub_pts[:, 1:, :] - sub_pts[:, :-1, :], axis=-1)
                cum = np.concatenate([np.zeros((sub_pts.shape[0], 1)), np.cumsum(segs, axis=1)], axis=1)
                u_norm = cum / np.maximum(cum[:, -1:], 1e-6)
                out_s = np.empty_like(sub_pts)
                out_s[:, 0, :] = sub_pts[:, 0, :]
                out_s[:, -1, :] = sub_pts[:, -1, :]
                rw = np.arange(sub_pts.shape[0])
                for j in range(1, m_k - 1):
                    tgt = j / float(m_k - 1)
                    ih = np.clip(np.sum(u_norm < tgt, axis=1), 1, m_k - 1)
                    il = ih - 1
                    al = np.clip((tgt - u_norm[rw, il]) / np.maximum(u_norm[rw, ih] - u_norm[rw, il], 1e-6), 0.0, 1.0)[:, None]
                    out_s[:, j, :] = sub_pts[rw, il, :] * (1.0 - al) + sub_pts[rw, ih, :] * al
                return out_s

            pts[:, : k_tie + 1, :] = _res_bun(pts[:, : k_tie + 1, :])
            pts[:, k_tie:, :] = _res_bun(pts[:, k_tie:, :])
            if np.any(baby):
                bm = baby
                for k in range(1, vps):
                    side_s = np.where(rx[bm] >= 0.0, 1.0, -1.0)
                    flow = np.stack([side_s * 0.35, np.full(np.sum(bm), 0.14), np.full(np.sum(bm), -0.90)], axis=-1)
                    d_b = _project_tangent_skull(pts[bm, k - 1, :], flow, skull_c, sk_rx, sk_ry, sk_rz, 0.03)
                    pts[bm, k, :] = pts[bm, k - 1, :] + d_b * (0.011 / float(vps - 1))
            stiff = np.where(baby, 0.88, 0.72).astype(np.float32)
            r_root, r_tip = 0.000245, 0.000072

        elif gid in (
            "hair_long_layered_waves",
            "hair_sleek_lob_center",
            "hair_french_bob_bangs",
            "hair_curly_shag_lob",
            "hair_shoulder_curtain_waves",
        ):
            # 5 distinct Phase 2 shoulder/collarbone/bob draped styles — ALL share the rock-solid
            # throat-cleared part-and-drape silhouette solver (ZERO throat cobwebs, ZERO eye obstruction!)
            if gid == "hair_long_layered_waves":
                part_c, base_l, top_l, wave_x_a, wave_z_a, wave_f, curl_under, has_bangs = 0.018, 0.195, 0.115, 0.0085, 0.0062, 3.0, 0.12, False
            elif gid == "hair_sleek_lob_center":
                part_c, base_l, top_l, wave_x_a, wave_z_a, wave_f, curl_under, has_bangs = -0.006, 0.165, 0.095, 0.0022, 0.0018, 1.8, 0.22, False
            elif gid == "hair_french_bob_bangs":
                part_c, base_l, top_l, wave_x_a, wave_z_a, wave_f, curl_under, has_bangs = -0.008, 0.125, 0.085, 0.0042, 0.0032, 2.2, 0.30, True
            elif gid == "hair_curly_shag_lob":
                part_c, base_l, top_l, wave_x_a, wave_z_a, wave_f, curl_under, has_bangs = 0.014, 0.165, 0.095, 0.0092, 0.0076, 4.4, 0.10, False
            else:  # hair_shoulder_curtain_waves
                part_c, base_l, top_l, wave_x_a, wave_z_a, wave_f, curl_under, has_bangs = 0.000, 0.185, 0.105, 0.0074, 0.0054, 2.6, 0.16, True

            # Deterministic spatial wavy part line matching same-side clumping 100% (ZERO cross-head cobwebs!)
            x_part = part_c + 0.004 * np.sin(rz * 55.0)
            side_sign = np.where(rx >= x_part, 1.0, -1.0)
            part_soft = np.tanh((rx - x_part) / 0.020)
            height_f = np.clip((ry - (eye_y - 0.045)) / 0.165, 0.0, 1.0)
            layer_taper = 0.85 + 0.15 * np.sin(ph * 1.9 + ry * 30.0)
            is_bang = has_bangs & (rz > eye_z - 0.022) & (ry < eye_y + 0.068) & (np.abs(rx) < 0.046)
            length = np.where(is_bang, (0.036 + 0.014 * np.abs(rx) / 0.046) * np.clip(l_jit, 0.85, 1.12), (base_l + top_l * height_f) * np.clip(l_jit, 0.82, 1.15) * layer_taper)
            length = np.where(baby, 0.016 * l_jit, length)
            is_front_root = rz > eye_z - 0.065

            for k in range(1, vps):
                tk = k / float(vps - 1)
                cur = pts[:, k - 1, :]
                above_ear = np.clip((cur[:, 1] - (eye_y - 0.008)) / 0.058, 0.0, 1.0)
                need_part = (~is_bang) & is_front_root & (np.abs(cur[:, 0]) < 0.072) & (cur[:, 2] > skull_c[2] + 0.004) & (cur[:, 1] < eye_y + 0.048)
                part_w = np.where(need_part, np.clip((0.084 - np.abs(cur[:, 0])) / 0.046, 0.35, 1.0), 0.0)
                safe_tuck = (np.abs(cur[:, 0]) > 0.088) | (cur[:, 2] < eye_z - 0.058)
                inward_bob = -side_sign * curl_under * safe_tuck.astype(np.float64) * np.clip((tk - 0.62) / 0.38, 0.0, 1.0) * (1.0 - part_w)
                lower_body = side_sign * 0.07 * np.sin(tk * math.pi) * (1.0 - above_ear)

                lat_drive = np.where(tk < 0.25, part_soft * 0.65 + side_sign * 0.35, side_sign)
                fx_main = lat_drive * (0.36 * ((1.0 - tk) ** 1.6) * above_ear + 1.55 * part_w) + inward_bob + lower_body
                fy_main = (-0.28 * above_ear - 0.98 * (1.0 - 0.42 * above_ear) - 0.36 * tk) * (1.0 - 0.55 * part_w) - 0.12 * part_w
                fz_main = (-0.14 * above_ear + 0.10 * (1.0 - tk) * above_ear) - 0.56 * part_w - 0.12 * (1.0 - above_ear)
                # Wispy curtain bangs part softly outward above brow ridge (NEVER cover eyes!)
                fx = np.where(is_bang, side_sign * (0.55 + 0.45 * tk), fx_main)
                fy = np.where(is_bang, -0.82 * (1.0 - 0.25 * tk), fy_main)
                fz = np.where(is_bang, 0.22 * (1.0 - tk) - 0.12 * tk, fz_main)
                flow = np.stack([fx, fy, fz], axis=-1) + c_jit * 0.042
                # Lush root volume lift over top crown (`0.19` -> closes pale top-crown scalp spot in `#270` `macro-a` L!)
                crown_lift = (0.19 * ((1.0 - tk) ** 1.25)) * above_ear + 0.06 * (1.0 - above_ear)
                d_sk = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, crown_lift)
                d_grav = flow / np.maximum(np.linalg.norm(flow, axis=1, keepdims=True), 1e-6)
                sk_blend = np.where(is_bang, 0.85, np.maximum(above_ear, part_w))
                d_dir = d_sk * sk_blend[:, None] + d_grav * (1.0 - sk_blend[:, None])
                d_dir /= np.maximum(np.linalg.norm(d_dir, axis=1, keepdims=True), 1e-6)
                step = (length / float(vps - 1))[:, None]
                pts[:, k, :] = cur + d_dir * step
                wave_w = np.clip((tk - 0.22) / 0.78, 0.0, 1.0) * (1.0 - part_w) * (~is_bang).astype(np.float64)
                pts[:, k, 0] += side_sign * np.sin(tk * wave_f * math.pi + ph * 0.55) * wave_x_a * wave_w
                pts[:, k, 2] += np.cos(tk * wave_f * math.pi + ph * 0.55) * wave_z_a * wave_w
                # Guarantee bangs stop cleanly above brow ridge (`y >= eye_y + 0.017`)!
                if has_bangs:
                    pts[:, k, 1] = np.where(is_bang, np.maximum(pts[:, k, 1], eye_y + 0.017), pts[:, k, 1])

            stiff = np.where(baby | is_bang, 0.72, 0.30).astype(np.float32)
            r_root, r_tip = 0.000232, 0.000070

        elif gid in ("hair_high_top_fade", "hair_braided_crown_curls", "hair_dreadlock_crop"):
            # Sculptural 4C coiled high-top fade, rounded natural curly halo crown, and clumped dreadlock crop!
            t1_v = np.cross(rad, np.array([[0.0, 0.0, 1.0]]))
            bad_t = np.linalg.norm(t1_v, axis=1) < 0.1
            t1_v[bad_t] = np.cross(rad[bad_t], np.array([[1.0, 0.0, 0.0]]))
            t1_v /= np.maximum(np.linalg.norm(t1_v, axis=1, keepdims=True), 1e-6)
            t2_v = np.cross(rad, t1_v)

            if gid == "hair_high_top_fade":
                # Sharp crisp fade transition at `y = eye_y + 0.056` rising into flat-top coiled crown!
                top_w = np.clip((ry - (eye_y + 0.044)) / 0.026, 0.0, 1.0)
                top_s = top_w * top_w * (3.0 - 2.0 * top_w)
                # Sculpted flat-top ceiling at `eye_y + 0.148`!
                avail_h = np.clip((eye_y + 0.150) - ry, 0.020, 0.052)
                length = (0.0055 + (avail_h - 0.0055) * top_s) * np.clip(l_jit, 0.88, 1.12)
                length = np.where(baby, 0.005 * l_jit, length)
                coil_r = (0.0012 + 0.0026 * top_s)
                turns = 3.2 + 2.0 * top_s
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    ang = ph + tk * turns * 2.0 * math.pi
                    grow_dir = up * (0.86 * top_s)[:, None] + rad * (0.14 * top_s + 0.85 * (1.0 - top_s))[:, None] + c_jit * 0.06
                    grow_dir /= np.maximum(np.linalg.norm(grow_dir, axis=1, keepdims=True), 1e-6)
                    spine = r_pos + grow_dir * (length * tk)[:, None]
                    helix = (t1_v * np.cos(ang)[:, None] + t2_v * np.sin(ang)[:, None]) * (coil_r * (0.3 + 0.7 * tk))[:, None]
                    pts[:, k, :] = spine + helix
                stiff = np.full(n, 0.88, dtype=np.float32)
                r_root, r_tip = 0.00024, 0.000085
            elif gid == "hair_braided_crown_curls":
                # Voluminous rounded natural 4C curly halo crown!
                halo_w = np.clip((ry - (eye_y - 0.020)) / 0.075, 0.25, 1.0)
                length = (0.022 + 0.036 * halo_w) * np.clip(l_jit, 0.84, 1.16)
                length = np.where(baby, 0.009 * l_jit, length)
                coil_r = (0.0038 + 0.0022 * halo_w)
                turns = 4.6
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    ang = ph + tk * turns * 2.0 * math.pi
                    grow_dir = rad * 0.86 + up * (0.18 * halo_w)[:, None] + c_jit * 0.12
                    grow_dir /= np.maximum(np.linalg.norm(grow_dir, axis=1, keepdims=True), 1e-6)
                    spine = r_pos + grow_dir * (length * tk)[:, None]
                    helix = (t1_v * np.cos(ang)[:, None] + t2_v * np.sin(ang)[:, None]) * (coil_r * (0.35 + 0.65 * tk))[:, None]
                    pts[:, k, :] = spine + helix
                stiff = np.full(n, 0.74, dtype=np.float32)
                r_root, r_tip = 0.000245, 0.000082
            else:  # hair_dreadlock_crop
                # Distinct rope-clumped medium-short locs cascading off crown with tight tapered sides!
                top_w = np.clip((ry - (eye_y + 0.024)) / 0.052, 0.0, 1.0)
                top_s = top_w * top_w * (3.0 - 2.0 * top_w)
                length = (0.008 + 0.072 * top_s) * np.clip(l_jit, 0.82, 1.18)
                length = np.where(baby, 0.008 * l_jit, length)
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    cur = pts[:, k - 1, :]
                    rad_c = _ellipsoid_outward_normal(cur, skull_c, sk_rx, sk_ry, sk_rz)
                    flow = rad_c * (0.65 * (1.0 - 0.65 * tk)) + down * (0.45 + 0.85 * tk) + c_jit * 0.18 * top_s[:, None]
                    d_dir = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, 0.26 * (1.0 - 0.5 * tk) * top_s + 0.05)
                    ang = ph + tk * 3.6 * math.pi
                    twist = (t1_v * np.cos(ang)[:, None] + t2_v * np.sin(ang)[:, None]) * (0.0028 * top_s)[:, None]
                    pts[:, k, :] = cur + d_dir * (length / float(vps - 1))[:, None] + twist * 0.35
                stiff = np.full(n, 0.68, dtype=np.float32)
                r_root, r_tip = 0.00025, 0.000095

        elif gid in (
            "hair_korean_two_block",
            "hair_swept_pompadour",
            "hair_silver_pixie_cut",
            "hair_receding_silver_crop",
            "hair_shaggy_surfer_flow",
            "hair_buzz_cut_fade",
            "hair_slick_back_undercut",
            "hair_classic_ivy_league",
            "hair_side_swept_pixie",
            "hair_salt_pepper_waves",
        ):
            # 10 crisp, distinct short & medium SF haircuts (modern two-block, pompadour, pixies,
            # buzz fade, slick-back undercut, ivy league, shaggy surfer flow, senior crops/waves)!
            if gid == "hair_buzz_cut_fade":
                top_w = np.clip((ry - (eye_y + 0.018)) / 0.065, 0.0, 1.0)
                length = (0.0055 + 0.0055 * top_w) * np.clip(l_jit, 0.88, 1.12)
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    d_dir = rad * 0.72 + down * (0.35 * (1.0 - top_w))[:, None] + np.array([[0.0, 0.0, 0.18]]) * top_w[:, None]
                    d_dir /= np.maximum(np.linalg.norm(d_dir, axis=1, keepdims=True), 1e-6)
                    pts[:, k, :] = pts[:, k - 1, :] + d_dir * (length / float(vps - 1))[:, None]
                stiff = np.full(n, 0.98, dtype=np.float32)
                r_root, r_tip = 0.000215, 0.000075

            elif gid == "hair_korean_two_block":
                # Tight tapered sides beneath a lush disconnected center-parted curtain top!
                top_w = np.clip((ry - (eye_y + 0.034)) / 0.032, 0.0, 1.0)
                top_s = top_w * top_w * (3.0 - 2.0 * top_w)
                x_part = 0.012 + 0.004 * np.sin(rz * 55.0)
                side_s = np.tanh((rx - x_part) / 0.014)
                length = (0.010 + 0.062 * top_s) * np.clip(l_jit, 0.84, 1.16)
                length = np.where(baby, 0.011 * l_jit, length)
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    cur = pts[:, k - 1, :]
                    fx = side_s * (0.72 * top_s) + 0.12 * c_jit[:, 0] * top_s
                    fy = (-0.52 - 0.55 * tk) * top_s - 0.92 * (1.0 - top_s)
                    fz = (0.36 * (1.0 - 0.65 * tk) * np.where(rz > skull_c[2], 1.0, -0.8)) * top_s - 0.25 * (1.0 - top_s)
                    flow = np.stack([fx, fy, fz], axis=-1)
                    d_dir = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, 0.20 * (1.0 - 0.6 * tk) * top_s + 0.03)
                    pts[:, k, :] = cur + d_dir * (length / float(vps - 1))[:, None]
                    # Keep parted bangs clear above eye line!
                    pts[:, k, 1] = np.where((cur[:, 2] > eye_z - 0.025) & (np.abs(cur[:, 0]) < 0.045), np.maximum(pts[:, k, 1], eye_y + 0.016), pts[:, k, 1])
                stiff = np.where(top_s > 0.35, 0.62, 0.94).astype(np.float32)
                r_root, r_tip = 0.000215, 0.000058

            elif gid in ("hair_swept_pompadour", "hair_slick_back_undercut", "hair_salt_pepper_waves"):
                is_pomp = gid == "hair_swept_pompadour"
                is_wave = gid == "hair_salt_pepper_waves"
                top_w_y = np.clip((ry - (eye_y + (0.032 if is_wave else 0.040))) / 0.038, 0.0, 1.0)
                # Keep the ENTIRE front-center hairline (`|rx| < 0.056, rz > skull_c.z`) sweeping cleanly
                # UP-and-BACK into the quiff/pompadour instead of diverging downward (`#270` `macro-a` R starburst!)
                front_x = 1.0 - np.clip((np.abs(rx) - 0.044) / 0.022, 0.0, 1.0)
                front_z = np.clip((rz - (skull_c[2] - 0.015)) / 0.042, 0.0, 1.0)
                top_w = np.maximum(top_w_y, front_x * front_z)
                top_s = top_w * top_w * (3.0 - 2.0 * top_w)
                side_l = 0.020 if is_wave else 0.010
                top_l = 0.062 if is_pomp else (0.072 if gid == "hair_slick_back_undercut" else 0.056)
                length = (side_l + top_l * top_s) * np.clip(l_jit, 0.86, 1.15)
                length = np.where(baby, 0.011 * l_jit, length)
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    cur = pts[:, k - 1, :]
                    front_f = np.clip((rz - (skull_c[2] - 0.01)) / 0.07, 0.0, 1.0)
                    # Stylish cohesive diagonal quiff sweep (`+0.24` across front crown -> zero center starburst!)
                    diag_sweep = (0.24 if is_pomp else (0.14 if is_wave else 0.08)) * top_s
                    fx = (0.10 * np.sign(rx) * (1.0 - top_s) + diag_sweep + 0.10 * c_jit[:, 0] * top_s)
                    fy = ((0.64 * front_f * (1.0 - 1.25 * tk) if is_pomp else 0.24 * (1.0 - 1.35 * tk)) - 0.28 * tk) * top_s - 0.88 * (1.0 - top_s)
                    fz = (-0.90 * top_s - 0.36 * (1.0 - top_s))
                    flow = np.stack([fx, fy, fz], axis=-1)
                    lift = ((0.38 * front_f + 0.16) * (1.0 - 0.52 * tk) if is_pomp else 0.16 * (1.0 - 0.55 * tk)) * top_s + 0.03
                    d_dir = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, lift)
                    pts[:, k, :] = cur + d_dir * (length / float(vps - 1))[:, None]
                    if is_wave:
                        pts[:, k, 0] += np.sin(tk * 2.8 * math.pi + ph) * 0.0036 * top_s * tk
                stiff = np.where(top_s > 0.35, 0.70, 0.94).astype(np.float32)
                r_root, r_tip = 0.000215, 0.000058

            elif gid in ("hair_silver_pixie_cut", "hair_side_swept_pixie"):
                # Feathered feminine pixie cuts (opposite side parts, lush soft crown sweep, tapered nape!)
                x_part = (0.032 if gid == "hair_silver_pixie_cut" else -0.034) + 0.004 * np.sin(rz * 55.0)
                side_sign = np.tanh((rx - x_part) / 0.014)
                top_w = np.clip((ry - (eye_y + 0.012)) / 0.062, 0.0, 1.0)
                top_s = top_w * top_w * (3.0 - 2.0 * top_w)
                length = (0.016 + (0.056 if gid == "hair_silver_pixie_cut" else 0.048) * top_s) * np.clip(l_jit, 0.84, 1.16)
                length = np.where(baby, 0.012 * l_jit, length)
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    cur = pts[:, k - 1, :]
                    fx = side_sign * (0.78 * (1.0 - 0.40 * tk) * top_s) + 0.10 * c_jit[:, 0] * top_s
                    fy = (-0.18 - 0.65 * tk) * top_s - 0.92 * (1.0 - top_s)
                    fz = (0.14 * np.where(rz > skull_c[2], 1.0, -1.0) - 0.32 * tk) * top_s - 0.32 * (1.0 - top_s)
                    flow = np.stack([fx, fy, fz], axis=-1)
                    d_dir = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, 0.22 * (1.0 - 0.55 * tk) * top_s + 0.04)
                    pts[:, k, :] = cur + d_dir * (length / float(vps - 1))[:, None]
                    pts[:, k, 1] = np.where((cur[:, 2] > eye_z - 0.025) & (np.abs(cur[:, 0]) < 0.045), np.maximum(pts[:, k, 1], eye_y + 0.016), pts[:, k, 1])
                stiff = np.where(top_s > 0.35, 0.64, 0.88).astype(np.float32)
                r_root, r_tip = 0.000210, 0.000056

            elif gid == "hair_shaggy_surfer_flow":
                # Relaxed California ear-length layered surfer flow swept casually outward & back
                # cleanly ABOVE the eyebrows (`#270` `macro-b` R: ZERO stray forehead/brow clumps!).
                x_part = -0.010 + 0.004 * np.sin(rz * 55.0)
                side_sign = np.where(rx >= x_part, 1.0, -1.0)
                height_f = np.clip((ry - (eye_y - 0.030)) / 0.140, 0.0, 1.0)
                length = (0.068 + 0.058 * height_f) * np.clip(l_jit, 0.82, 1.18)
                length = np.where(baby, 0.014 * l_jit, length)
                is_front_surf = rz > eye_z - 0.062
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    cur = pts[:, k - 1, :]
                    need_sweep = is_front_surf & (np.abs(cur[:, 0]) < 0.066) & (cur[:, 2] > skull_c[2] + 0.005)
                    sw_w = np.where(need_sweep, np.clip((0.072 - np.abs(cur[:, 0])) / 0.040, 0.45, 1.0), 0.0)
                    fx = side_sign * (0.52 * (1.0 - 0.25 * tk) + 0.95 * sw_w) + 0.09 * c_jit[:, 0] * (1.0 - 0.7 * sw_w)
                    fy = (-0.42 - 0.62 * tk) * (1.0 - 0.72 * sw_w) - 0.06 * sw_w + 0.05 * c_jit[:, 1]
                    fz = (-0.58 - 0.18 * tk) - 0.38 * sw_w + 0.06 * c_jit[:, 2] * (1.0 - 0.7 * sw_w)
                    flow = np.stack([fx, fy, fz], axis=-1)
                    d_dir = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, 0.18 * (1.0 - 0.45 * tk))
                    pts[:, k, :] = cur + d_dir * (length / float(vps - 1))[:, None]
                    pts[:, k, 0] += side_sign * np.sin(tk * 2.4 * math.pi + ph) * 0.0044 * tk * (1.0 - sw_w)
                    # Guarantee ZERO surfer strands dip onto the forehead center or eyebrows!
                    pts[:, k, 1] = np.where(
                        (pts[:, k, 2] > skull_c[2] + 0.012) & (np.abs(pts[:, k, 0]) < 0.058),
                        np.maximum(pts[:, k, 1], eye_y + 0.025),
                        pts[:, k, 1],
                    )
                stiff = np.full(n, 0.48, dtype=np.float32)
                r_root, r_tip = 0.000220, 0.000062

            else:  # hair_receding_silver_crop & hair_classic_ivy_league
                is_ivy = gid == "hair_classic_ivy_league"
                top_w = np.clip((ry - (eye_y + 0.032)) / 0.044, 0.0, 1.0)
                top_s = top_w * top_w * (3.0 - 2.0 * top_w)
                length = (0.010 + (0.026 if is_ivy else 0.018) * top_s) * np.clip(l_jit, 0.86, 1.14)
                length = np.where(baby, 0.009 * l_jit, length)
                for k in range(1, vps):
                    tk = k / float(vps - 1)
                    cur = pts[:, k - 1, :]
                    is_fr = (rz > eye_z - 0.035) & (ry > eye_y + 0.035)
                    fx = (0.34 if is_ivy else -0.22) * top_s + 0.10 * c_jit[:, 0] * top_s
                    fy = (np.where(is_fr & is_ivy, 0.55, 0.10) - 0.35 * tk) * top_s - 0.88 * (1.0 - top_s)
                    fz = (0.28 * np.where(is_fr, 0.4, -0.6)) * top_s - 0.28 * (1.0 - top_s)
                    flow = np.stack([fx, fy, fz], axis=-1)
                    d_dir = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, 0.22 * (1.0 - 0.5 * tk) * top_s + 0.05)
                    pts[:, k, :] = cur + d_dir * (length / float(vps - 1))[:, None]
                stiff = np.full(n, 0.90, dtype=np.float32)
                r_root, r_tip = 0.000210, 0.000060

        else:  # hair_curly_crop
            # Cohesive full-crown bouncy curly crop: CONTINUOUS smooth curl field across the entire
            # crown (ZERO binary `rz > ...` coronal split-part line that caused Panel 2's crown crack!)
            # with overlapping staggered clumps & tousled natural ringlets!
            top_w = np.clip((ry - (eye_y + 0.014)) / 0.060, 0.0, 1.0)
            top_s = top_w * top_w * (3.0 - 2.0 * top_w)
            is_front_edge = (rz > eye_z - 0.030) & (ry < eye_y + 0.070)
            fringe_var = np.where(is_front_edge, 0.68 + 0.32 * np.abs(np.sin(rx * 58.0 + ph * 0.4)), 1.0)
            length = (0.016 + 0.046 * top_s) * l_jit * fringe_var
            length = np.where(baby, 0.012 * l_jit, length)

            t1_v = np.cross(rad, np.array([[0.0, 0.0, 1.0]]))
            bad_t = np.linalg.norm(t1_v, axis=1) < 0.1
            t1_v[bad_t] = np.cross(rad[bad_t], np.array([[1.0, 0.0, 0.0]]))
            t1_v /= np.maximum(np.linalg.norm(t1_v, axis=1, keepdims=True), 1e-6)
            t2_v = np.cross(rad, t1_v)

            # Smooth continuous transition down the BACK occiput (with ±16 mm per-strand overlap jitter!)
            # so EVERY crown clump overlaps smoothly with zero divergent coronal crack!
            rz_jit = rz + 0.016 * np.sin(ph * 2.1 + rx * 45.0)
            occ_t = np.clip((skull_c[2] - 0.012 - rz_jit) / 0.068, 0.0, 1.0)
            back_s = occ_t * occ_t * (3.0 - 2.0 * occ_t)
            front_s = 1.0 - back_s

            for k in range(1, vps):
                tk = k / float(vps - 1)
                cur = pts[:, k - 1, :]
                fx = (-0.22 * front_s + rad[:, 0] * 0.14 * (1.0 - 0.5 * tk)) * top_s + 0.20 * c_jit[:, 0] * top_s
                fy = (0.34 * front_s * (1.0 - 1.45 * tk) + 0.16 * back_s * (1.0 - 1.9 * tk) - 0.36 * tk) * top_s - 0.88 * (1.0 - top_s)
                fz = (0.32 * front_s - 0.26 * back_s) * top_s - 0.22 * (1.0 - top_s)
                flow = np.stack([fx, fy, fz], axis=-1)
                lift = (0.30 * (1.0 - 0.62 * tk)) * top_s + 0.08 * (1.0 - top_s)
                d_dir = _project_tangent_skull(cur, flow, skull_c, sk_rx, sk_ry, sk_rz, lift)
                step = (length / float(vps - 1))[:, None]
                ang = ph + tk * 2.5 * 2.0 * math.pi
                ringlet = (t1_v * np.cos(ang)[:, None] + t2_v * np.sin(ang)[:, None]) * (0.0052 * (0.35 + 0.65 * top_s) * (tk ** 0.72))[:, None]
                pts[:, k, :] = cur + d_dir * step + ringlet * 0.48
            stiff = np.full(n, 0.60, dtype=np.float32)
            r_root, r_tip = 0.00023, 0.000068

        return pts, stiff, r_root, r_tip

    g_pts, _, _, _ = _trace_style(
        guide_roots, rN[guide_sel], np.ones(n_clumps), phase_rnd[guide_sel], clump_jitter,
        np.zeros(n_clumps, dtype=bool), np.zeros(n_clumps, dtype=bool),
    )
    s_pts, stiff, r_root, r_tip = _trace_style(
        roots, rN, len_jitter, phase_rnd, clump_jitter[clump_id], is_flyaway, is_baby
    )

    # CRITICAL (#234/#240/#261): ZERO clump pull on short hairline baby hairs; on updos damp
    # `root_off` & `frizz` at tie ring (`hair_ponytail_swept` outer flyaways tightened 30% per `#261`!)
    if is_updo:
        k_tie_c = min(7 if gid == "hair_ponytail_swept" else 8, vps - 2)
        t_tie = k_tie_c / float(vps - 1)
        clump_pull = np.where(is_baby, 0.0, np.where(is_flyaway, 0.84, 0.56))[:, None, None] * (t_arr ** 1.10)
        off_w = np.where(t_arr <= t_tie, 0.38 * np.clip(1.0 - t_arr / max(t_tie, 1e-4), 0.0, 1.0), 0.0)
        guide_for_strand = g_pts[clump_id]
        root_off = (roots - guide_roots[clump_id])[:, None, :]
        target_clump = guide_for_strand + root_off * off_w
        pts = s_pts * (1.0 - clump_pull) + target_clump * clump_pull

        tie_damp = np.clip(np.abs(t_arr - t_tie) / 0.24, 0.0, 1.0)
        frizz_amp = np.where(is_baby, 0.0004, np.where(is_flyaway, 0.00055, 0.00048))[:, None, None] * (t_arr ** 1.15) * tie_damp
    elif gid == "hair_dreadlock_crop":
        clump_pull = np.where(is_baby, 0.0, 0.84)[:, None, None] * (t_arr ** 0.75)
        guide_for_strand = g_pts[clump_id]
        root_off = (roots - guide_roots[clump_id])[:, None, :]
        target_clump = guide_for_strand + root_off * (1.0 - 0.82 * t_arr)
        pts = s_pts * (1.0 - clump_pull) + target_clump * clump_pull
        frizz_amp = np.where(is_baby, 0.0005, 0.0012)[:, None, None] * (t_arr ** 1.1)
    else:
        clump_pull = np.where(is_baby, 0.0, np.where(is_flyaway, 0.14, 0.60))[:, None, None] * (t_arr ** 1.15)
        guide_for_strand = g_pts[clump_id]
        root_off = (roots - guide_roots[clump_id])[:, None, :]
        target_clump = guide_for_strand + root_off * (1.0 - 0.68 * t_arr)
        pts = s_pts * (1.0 - clump_pull) + target_clump * clump_pull

        frizz_amp = np.where(is_baby, 0.0006, np.where(is_flyaway, 0.0028, 0.0010))[:, None, None] * (t_arr ** 1.15)
    frizz = rng.normal(0.0, 1.0, size=(strand_count, vps, 3)) * frizz_amp
    frizz[:, 0, :] = 0.0
    pts += frizz

    # --- 2. STRICT SKULL, FACE, NECK & EAR COLLISION AVOIDANCE SDFs ---
    sk_margin = 0.0026 if is_updo else 0.0030
    _push_outside_ellipsoid(pts[:, 1:, :], skull_c, rx=sk_rx, ry=sk_ry, rz=sk_rz, margin=sk_margin)
    face_c = np.array([0.0, eye_y - 0.032, eye_z - 0.025], dtype=np.float64)
    _push_outside_ellipsoid(pts[:, 1:, :], face_c, rx=0.068, ry=0.078, rz=0.076, margin=0.0035)
    def _resample_uniform(arr: np.ndarray) -> np.ndarray:
        mk = arr.shape[1]
        sg = np.linalg.norm(arr[:, 1:, :] - arr[:, :-1, :], axis=-1)
        cm = np.concatenate([np.zeros((arr.shape[0], 1)), np.cumsum(sg, axis=1)], axis=1)
        un = cm / np.maximum(cm[:, -1:], 1e-6)
        res = np.empty_like(arr)
        res[:, 0, :] = arr[:, 0, :]
        res[:, -1, :] = arr[:, -1, :]
        rw = np.arange(arr.shape[0])
        for jj in range(1, mk - 1):
            tg = jj / float(mk - 1)
            ih = np.clip(np.sum(un < tg, axis=1), 1, mk - 1)
            il = ih - 1
            al = np.clip((tg - un[rw, il]) / np.maximum(un[rw, ih] - un[rw, il], 1e-6), 0.0, 1.0)[:, None]
            res[:, jj, :] = arr[rw, il, :] * (1.0 - al) + arr[rw, ih, :] * al
        return res

    if is_long_drape:
        if is_p2_scalp:
            # Consistent strand-wide side from exact deterministic part line (NEVER splits a strand across x=0!)
            part_x_vec = (p2_part_c if p2_part_c is not None else 0.0) + 0.004 * np.sin(roots[:, 2] * 55.0)
            bob_side = np.where(roots[:, 0] >= part_x_vec, 1.0, -1.0)[:, None]
        else:
            part_x0 = -0.016 if gid == "hair_wavy_bob" else 0.0
            bob_side = np.where(roots[:, 0] >= part_x0, 1.0, -1.0)[:, None]

        def _apply_throat_clear(arr_pts: np.ndarray) -> None:
            py_sub = arr_pts[:, 1:, 1]
            lat_base = 0.086 if is_p2_scalp else 0.076
            lat_slope = 0.022 if is_p2_scalp else 0.020
            min_lat_x = lat_base + lat_slope * np.clip((eye_y - 0.105 - py_sub) / 0.100, 0.0, 1.0)
            y_top_cut = eye_y + 0.014
            throat_win = (
                (arr_pts[:, 1:, 2] > skull_c[2] + 0.006)
                & (py_sub < y_top_cut)
                & (py_sub > eye_y - 0.380)
                & (np.abs(arr_pts[:, 1:, 0]) < min_lat_x)
            )
            if np.any(throat_win):
                if is_p2_scalp:
                    # Strictly use strand's consistent `bob_side` so smoothing/resampling NEVER bridges x=0!
                    push_side = np.broadcast_to(bob_side, arr_pts[:, 1:, 0].shape)
                else:
                    push_side = np.where(np.abs(arr_pts[:, 1:, 0]) > 0.008, np.sign(arr_pts[:, 1:, 0]), bob_side)
                arr_pts[:, 1:, 0] = np.where(throat_win, push_side * (min_lat_x + 0.003), arr_pts[:, 1:, 0])
                z_cap = (eye_z - 0.058) if is_p2_scalp else (eye_z - 0.048)
                arr_pts[:, 1:, 2] = np.where(throat_win, np.minimum(arr_pts[:, 1:, 2], z_cap), arr_pts[:, 1:, 2])

        _apply_throat_clear(pts)
        _push_outside_ellipsoid(pts[:, 1:, :], ear_l, rx=0.016, ry=0.028, rz=0.021, margin=0.0025, bias_dir=np.array([0.92, 0.15, -0.35]))
        _push_outside_ellipsoid(pts[:, 1:, :], ear_r, rx=0.016, ry=0.028, rz=0.021, margin=0.0025, bias_dir=np.array([-0.92, 0.15, -0.35]))
        if is_p2_scalp:
            # Push top-crown/upper control points >= 5.2 mm proud of Neutral + Phase 2 female/male head BVH
            # (cures pale top-crown scalp spot on ID6 `hair_long_layered_waves` in `#270` `macro-a` L!).
            non_b = ~is_baby
            sub_cr = pts[non_b, 1:6, :].copy()
            extra_heads = [face_pos.astype(np.float64)]
            for hi in (6, 8, 10):
                if hi < len(prim0_id_positions):
                    extra_heads.append(prim0_id_positions[hi])
            _push_outside_head_meshes_bvh(sub_cr, extra_heads, face_tris, skull_c, min_clearance_m=0.0052)
            pts[non_b, 1:6, :] = sub_cr
        # Smooth & uniformly arc-length resample every long-drape strand so ZERO teleport/kink segments exist!
        for _ in range(2):
            pts[:, 1:-1, :] = 0.20 * pts[:, :-2, :] + 0.60 * pts[:, 1:-1, :] + 0.20 * pts[:, 2:, :]
        pts = _resample_uniform(pts)
        if is_p2_scalp:
            _apply_throat_clear(pts)
        # Re-clamp step lengths strictly <= 0.036 m from root outward so even longest waves stay <= 42 mm across all 16 IDs!
        for kk in range(1, vps):
            dv = pts[:, kk, :] - pts[:, kk - 1, :]
            dl = np.linalg.norm(dv, axis=-1, keepdims=True)
            pts[:, kk, :] = pts[:, kk - 1, :] + dv * np.minimum(1.0, 0.036 / np.maximum(dl, 1e-6))
    elif is_updo:
        # Sleek close-hugging ear guard + EXACT BVH clearance against Neutral & ID0 East Asian
        # actual head meshes (`>= 4.6 mm` proud across crown/forehead -> ZERO bare top-crown ovals!)
        _push_outside_ellipsoid(pts[:, 1:, :], ear_l, rx=0.017, ry=0.029, rz=0.022, margin=0.0022, bias_dir=np.array([0.28, 0.68, -0.68]))
        _push_outside_ellipsoid(pts[:, 1:, :], ear_r, rx=0.017, ry=0.029, rz=0.022, margin=0.0022, bias_dir=np.array([-0.28, 0.68, -0.68]))
        k_tie_bvh = min(7 if gid == "hair_ponytail_swept" else 8, vps - 2)
        non_baby = ~is_baby
        sub_scalp = pts[non_baby, 1:k_tie_bvh, :].copy()
        _push_outside_head_meshes_bvh(
            sub_scalp,
            [face_pos.astype(np.float64), prim0_id_positions[0]],
            face_tris,
            skull_c,
            min_clearance_m=0.0046,
        )
        pts[non_baby, 1:k_tie_bvh, :] = sub_scalp
        pts[non_baby, : k_tie_bvh + 1, :] = _resample_uniform(pts[non_baby, : k_tie_bvh + 1, :])
        pts[non_baby, k_tie_bvh:, :] = _resample_uniform(pts[non_baby, k_tie_bvh:, :])
    else:
        _push_outside_ellipsoid(pts[:, 1:, :], ear_l, rx=0.019, ry=0.034, rz=0.026, margin=0.0035, bias_dir=np.array([0.36, 0.76, -0.54]))
        _push_outside_ellipsoid(pts[:, 1:, :], ear_r, rx=0.019, ry=0.034, rz=0.026, margin=0.0035, bias_dir=np.array([-0.36, 0.76, -0.54]))
        if gid in ("hair_swept_pompadour", "hair_slick_back_undercut", "hair_salt_pepper_waves", "hair_shaggy_surfer_flow"):
            # BVH front-crown & forehead clearance on Phase 2 swept styles (`#270` `macro-a` R & `macro-b` R)!
            non_b = ~is_baby
            k_end = min(5, vps)
            sub_cr = pts[non_b, 1:k_end, :].copy()
            extra_heads = [face_pos.astype(np.float64)]
            for hi in (11, 15):
                if hi < len(prim0_id_positions):
                    extra_heads.append(prim0_id_positions[hi])
            _push_outside_head_meshes_bvh(sub_cr, extra_heads, face_tris, skull_c, min_clearance_m=0.0042)
            pts[non_b, 1:k_end, :] = sub_cr
        if gid == "hair_shaggy_surfer_flow":
            # Post-clump brow-ridge clearance (`#270` `macro-b` R: ZERO stray surfer clumps over eyebrow!)
            surf_side = np.where(roots[:, 0] >= (-0.010 + 0.004 * np.sin(roots[:, 2] * 55.0)), 1.0, -1.0)[:, None]
            in_brow = (pts[:, 1:, 2] > skull_c[2] + 0.010) & (np.abs(pts[:, 1:, 0]) < 0.058) & (pts[:, 1:, 1] < eye_y + 0.025)
            if np.any(in_brow):
                pts[:, 1:, 1] = np.where(in_brow, eye_y + 0.026, pts[:, 1:, 1])
                pts[:, 1:, 0] = np.where(in_brow, surf_side * np.maximum(np.abs(pts[:, 1:, 0]), 0.052), pts[:, 1:, 0])
                pts[:, 1:, 2] = np.where(in_brow, np.minimum(pts[:, 1:, 2], eye_z - 0.020), pts[:, 1:, 2])
    neck_c = np.array([0.0, eye_y - 0.145, skull_c[2] - 0.006], dtype=np.float64)
    neck_rx = 0.068 if is_long_drape else 0.060
    neck_rz = 0.072 if is_long_drape else 0.062
    _push_outside_ellipsoid(pts[:, 1:, :], neck_c, rx=neck_rx, ry=0.105, rz=neck_rz, margin=0.0040)

    # Final post-collision segment-length guard on ALL non-updo scalp styles so NO ellipsoid push can
    # ever teleport adjacent control points across neck/ears (`max_seg <= 39 mm` across ALL 16 IDs!).
    if is_long_drape:
        for _ in range(2):
            pts[:, 1:-1, :] = 0.18 * pts[:, :-2, :] + 0.64 * pts[:, 1:-1, :] + 0.18 * pts[:, 2:, :]
        pts = _resample_uniform(pts)
        if is_p2_scalp:
            # Final strict throat & top-crown BVH clearance AFTER final smoothing/resampling
            # (guarantees ZERO buried crown points & ZERO front-throat cobwebs on ID6 `macro-a` L!)
            _apply_throat_clear(pts)
            non_b = ~is_baby
            sub_cr = pts[non_b, 1:6, :].copy()
            extra_heads = [face_pos.astype(np.float64)]
            for hi in (6, 8, 10):
                if hi < len(prim0_id_positions):
                    extra_heads.append(prim0_id_positions[hi])
            _push_outside_head_meshes_bvh(
                sub_cr, extra_heads, face_tris, skull_c,
                min_clearance_m=0.0056, max_search_m=0.032, max_push_m=0.028,
            )
            pts[non_b, 1:6, :] = sub_cr
    if gid in ("hair_high_top_fade", "hair_buzz_cut_fade", "hair_receding_silver_crop", "hair_classic_ivy_league"):
        # Cap ear-pushed low side fade segment length (`<= 3.5 mm`/seg -> ZERO protruding earlobe spikes!)
        low_side = (roots[:, 1] < eye_y + 0.032) & (np.abs(roots[:, 0]) > 0.048)
        if np.any(low_side):
            for kk in range(1, vps):
                dv = pts[low_side, kk, :] - pts[low_side, kk - 1, :]
                dl = np.linalg.norm(dv, axis=-1, keepdims=True)
                pts[low_side, kk, :] = pts[low_side, kk - 1, :] + dv * np.minimum(1.0, 0.0032 / np.maximum(dl, 1e-6))
    if not is_updo:
        for kk in range(1, vps):
            dv = pts[:, kk, :] - pts[:, kk - 1, :]
            dl = np.linalg.norm(dv, axis=-1, keepdims=True)
            pts[:, kk, :] = pts[:, kk - 1, :] + dv * np.minimum(1.0, 0.036 / np.maximum(dl, 1e-6))

    _push_outside_ellipsoid(g_pts[:, 1:, :], skull_c, rx=sk_rx, ry=sk_ry, rz=sk_rz, margin=0.0030)
    _push_outside_ellipsoid(g_pts[:, 1:, :], face_c, rx=0.068, ry=0.078, rz=0.076, margin=0.0035)
    _push_outside_ellipsoid(g_pts[:, 1:, :], neck_c, rx=neck_rx, ry=0.105, rz=neck_rz, margin=0.0040)

    # Soft fine baby hairs along the front hairline (`~0.09-0.11 mm` root -> `0.03 mm` tip)!
    # On updos, thicken front-3.5 cm & top-crown roots (`0.285 mm`) for lush non-streaky hairline!
    if is_updo:
        front_crown = (roots[:, 2] > eye_z - 0.075) | (roots[:, 1] > eye_y + 0.048)
        rr_base = np.where(front_crown, 0.000285, 0.000250)
        rr_arr = np.where(is_baby, 0.000105, rr_base).astype(np.float32)
        tr_arr = np.where(is_baby, 0.000032, 0.000072).astype(np.float32)
    else:
        rr_arr = np.where(is_baby, min(r_root * 0.44, 0.000090), r_root).astype(np.float32)
        tr_arr = np.where(is_baby, min(r_tip * 0.50, 0.000028), r_tip).astype(np.float32)

    return {
        "tri_idx": tri_idx,
        "bary_u": bu,
        "bary_v": bv,
        "roots": roots,
        "rT": rT,
        "rB": rB,
        "rN": rN,
        "pts": pts,
        "guide_pts": g_pts,
        "stiffness": stiff,
        "root_radius": rr_arr,
        "tip_radius": tr_arr,
        "clump_id": clump_id.astype(np.uint32),
        "strand_seed": strand_seed,
        "melanin_var": mel_var,
    }


def _build_eyebrow_groom(
    gid: str,
    strand_count: int,
    vps: int,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    T: np.ndarray,
    B: np.ndarray,
    N: np.ndarray,
    area: np.ndarray,
    landmarks: dict[str, np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Generate delicate, naturally arched, directionally feathered 3D eyebrow hairs
    (30% slimmer, `0.090-0.105 mm` root -> `0.025 mm` tip — ZERO Sharpie caterpillars!).
    """
    rng = np.random.default_rng(seed)
    el = landmarks["eye_l"]
    er = landmarks["eye_r"]
    eye_z = 0.5 * (el[2] + er[2])
    tc = (p0 + p1 + p2) / 3.0
    tx, ty, tz = tc[:, 0], tc[:, 1], tc[:, 2]

    is_full = gid in ("brow_full_straight", "brow_bold_dense")
    is_bold = gid == "brow_bold_dense"
    is_soft = gid == "brow_soft_feathered"
    # Sub-millimeter PER-ROOT continuous Gaussian brow sampling (`#255`: eliminates coarse ~5 mm
    # triangle-centroid jagged bites in `Panel 1` -> silky natural feathered brow arches!).
    brow_h = 0.0044 if is_bold else (0.0039 if is_full else (0.0033 if is_soft else 0.0036))
    arch_lift = 0.0030 if is_bold else (0.0036 if is_full else (0.0040 if is_soft else 0.0044))

    # Generous padded candidate triangle box so EVERY interpolated brow root is strictly inside!
    padded_w = np.zeros(len(area), dtype=np.float64)
    for ec, sign in [(el, 1.0), (er, -1.0)]:
        u_t = ((tx - ec[0]) * sign + 0.0180) / 0.046
        front_t = (tz > eye_z - 0.025) & (N[:, 2] > 0.30)
        in_pad = front_t & (u_t >= -0.18) & (u_t <= 1.18) & (np.abs(ty - (ec[1] + 0.018)) < 0.016)
        padded_w += area * in_pad.astype(np.float64)

    def _brow_root_density(pts_r: np.ndarray, nrm_r: np.ndarray) -> np.ndarray:
        rx, ry, rz = pts_r[:, 0], pts_r[:, 1], pts_r[:, 2]
        dens = np.zeros(len(rx), dtype=np.float64)
        for ec, sign in [(el, 1.0), (er, -1.0)]:
            u = ((rx - ec[0]) * sign + 0.0180) / 0.046
            in_u = (u >= 0.0) & (u <= 1.0)
            u_c = np.clip(u, 0.0, 1.0)
            arch_y = ec[1] + 0.0165 + arch_lift * np.sin(u_c * math.pi * 0.86) - 0.0026 * (u_c ** 2.15)
            med_t = np.clip(u_c / 0.28, 0.0, 1.0)
            med_smooth = med_t * med_t * (3.0 - 2.0 * med_t)
            lat_t = np.clip((1.0 - u_c) / 0.20, 0.0, 1.0)
            lat_smooth = lat_t * lat_t * (3.0 - 2.0 * lat_t)
            half_h = brow_h * (1.0 - 0.52 * (u_c ** 1.65)) * (0.45 + 0.55 * med_smooth)
            dy_signed = ry - arch_y
            dy = np.where(dy_signed > 0.0, dy_signed / np.maximum(half_h * 0.85, 1e-4), -dy_signed / np.maximum(half_h, 1e-4))
            outer_fill = 1.0 + 0.38 * np.exp(-((u_c - 0.72) / 0.22) ** 2)
            end_fade = (med_smooth ** 1.30) * (0.14 + 0.86 * lat_smooth) * outer_fill
            front_ok = (rz > eye_z - 0.020) & (nrm_r[:, 2] > 0.35)
            d_side = np.where(in_u & front_ok & (dy < 1.65), np.exp(-1.75 * dy * dy) * end_fade, 0.0)
            dens = np.maximum(dens, d_side)
        return dens

    tri_idx, bu, bv, roots, rT, rB, rN = _sample_roots_continuous(
        padded_w, _brow_root_density, p0, p1, p2, T, B, N, strand_count, seed=seed, oversample=14
    )

    sign_s = np.where(roots[:, 0] >= 0.0, 1.0, -1.0)
    ec_x = np.where(roots[:, 0] >= 0.0, el[0], er[0])
    u_s = np.clip(((roots[:, 0] - ec_x) * sign_s + 0.0180) / 0.046, 0.0, 1.0)

    # Authentic feathered brow growth: steeply upward-feathered medial hairs -> sleek lateral arch -> tapered tail!
    med_s = np.clip(u_s / 0.28, 0.0, 1.0)
    med_sm = med_s * med_s * (3.0 - 2.0 * med_s)
    ang_up = 0.96 * ((1.0 - u_s) ** 1.85) - 0.32 * (u_s ** 1.45) + rng.normal(0.0, 0.10, size=strand_count)
    length = (0.0074 if is_full else 0.0068) * (0.56 + 0.44 * med_sm) * (1.0 - 0.30 * u_s) * rng.uniform(0.78, 1.18, size=strand_count)

    pts = np.zeros((strand_count, vps, 3), dtype=np.float64)
    pts[:, 0, :] = roots
    for k in range(1, vps):
        tk = k / float(vps - 1)
        dir_x = sign_s * np.cos(ang_up)
        dir_y = np.sin(ang_up) - 0.24 * tk
        dir_z = -0.18 * u_s
        d = np.stack([dir_x, dir_y, dir_z], axis=-1)
        d_tan = d - rN * np.sum(d * rN, axis=1, keepdims=True)
        d_tan /= np.maximum(np.linalg.norm(d_tan, axis=1, keepdims=True), 1e-6)
        # Proud clean clearance (`1.05 mm`) over brow ridge across every DNA identity morph!
        lift = rN * (0.00105 * math.sin(tk * math.pi * 0.80))
        pts[:, k, :] = roots + d_tan * (length * tk)[:, None] + lift

    # Crisp natural eyebrow radii smoothly tapering thinner at inner medial head and outer lateral tail!
    end_taper = (0.52 + 0.48 * med_sm) * np.clip((1.0 - u_s) * 4.0, 0.48, 1.0)
    base_rr = 0.000134 if is_bold else (0.000118 if is_full else (0.000105 if is_soft else 0.000128))
    r_root = base_rr * end_taper
    r_tip = np.full(strand_count, 0.000034 if is_soft else 0.000036, dtype=np.float32)
    return {
        "tri_idx": tri_idx,
        "bary_u": bu,
        "bary_v": bv,
        "roots": roots,
        "rT": rT,
        "rB": rB,
        "rN": rN,
        "pts": pts,
        "stiffness": np.full(strand_count, 0.96, dtype=np.float32),
        "root_radius": r_root.astype(np.float32),
        "tip_radius": r_tip,
        "clump_id": rng.integers(0, 48, size=strand_count, dtype=np.uint32),
        "strand_seed": rng.integers(0, 256, size=strand_count, dtype=np.uint32),
        "melanin_var": np.clip(rng.normal(128.0, 22.0, size=strand_count), 52, 208).astype(np.uint32),
    }


def _build_eyelash_groom(
    gid: str,
    strand_count: int,
    vps: int,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    T: np.ndarray,
    B: np.ndarray,
    N: np.ndarray,
    area: np.ndarray,
    landmarks: dict[str, np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Generate delicate curved 3D eyelashes (`lash_curved_natural` & `lash_full_dramatic`;
    lower lashes stay ultra-delicate wisps — ZERO spiky black spider-leg combs!).
    """
    is_full_lash = gid == "lash_full_dramatic"
    rng = np.random.default_rng(seed)
    el = landmarks["eye_l"]
    er = landmarks["eye_r"]
    tc = (p0 + p1 + p2) / 3.0
    tx, ty, tz = tc[:, 0], tc[:, 1], tc[:, 2]

    # 76% upper lashes, 24% ultra-delicate fine lower lashes
    n_upper = int(round(strand_count * 0.76))
    n_lower = strand_count - n_upper

    def _lid_weights(is_upper: bool) -> np.ndarray:
        w = np.zeros(len(area), dtype=np.float64)
        for ec, sign in [(el, 1.0), (er, -1.0)]:
            dx = (tx - ec[0]) * sign
            dy = ty - ec[1]
            dz = tz - ec[2]
            in_x = (dx > -0.0125) & (dx < 0.0148)
            in_z = (dz > 0.004) & (dz < 0.019)
            u_norm = np.clip((dx + 0.0125) / 0.0273, 0.0, 1.0)
            if is_upper:
                lid_y = ec[1] + 0.001 + 0.0052 * np.sin(u_norm * math.pi)
                band = np.abs(dy - (lid_y - ec[1])) < 0.0022
            else:
                lid_y = ec[1] - 0.0015 - 0.0036 * np.sin(u_norm * math.pi)
                band = np.abs(dy - (lid_y - ec[1])) < 0.0018
            w += area * (in_x & in_z & band).astype(np.float64)
        return w

    tu, buu, bvu, ru, rTu, rBu, rNu = _sample_roots_on_tris(_lid_weights(True), p0, p1, p2, T, B, N, n_upper, seed=seed)
    tl, bul, bvl, rl, rTl, rBl, rNl = _sample_roots_on_tris(_lid_weights(False), p0, p1, p2, T, B, N, n_lower, seed=seed + 17)

    tri_idx = np.concatenate([tu, tl])
    bu = np.concatenate([buu, bul])
    bv = np.concatenate([bvu, bvl])
    roots = np.concatenate([ru, rl], axis=0)
    rT = np.concatenate([rTu, rTl], axis=0)
    rB = np.concatenate([rBu, rBl], axis=0)
    rN = np.concatenate([rNu, rNl], axis=0)
    is_up = np.zeros(strand_count, dtype=bool)
    is_up[:n_upper] = True

    sign_s = np.where(roots[:, 0] >= 0.0, 1.0, -1.0)
    ec_x = np.where(roots[:, 0] >= 0.0, el[0], er[0])
    lat_f = np.clip(((roots[:, 0] - ec_x) * sign_s + 0.0125) / 0.0273, 0.0, 1.0)
    # Refined natural lengths: upper `4.6-6.8 mm` (natural) or `5.4-7.8 mm` (full dramatic); lower delicate wisp!
    up_len = (0.0054 + 0.0024 * lat_f) if is_full_lash else (0.0046 + 0.0022 * lat_f)
    lo_len = (0.0018 + 0.0007 * lat_f) if is_full_lash else (0.0016 + 0.0007 * lat_f)
    length = np.where(is_up, up_len, lo_len) * rng.uniform(0.84, 1.14, size=strand_count)
    fan_x = sign_s * (-0.16 + 0.56 * lat_f) + rng.normal(0.0, 0.06, size=strand_count)

    pts = np.zeros((strand_count, vps, 3), dtype=np.float64)
    pts[:, 0, :] = roots
    for k in range(1, vps):
        tk = k / float(vps - 1)
        out_z = (0.84 * tk - 0.14 * tk * tk) * length
        curl_y = np.where(is_up, (-0.06 * tk + (0.74 if is_full_lash else 0.68) * (tk ** 1.85)) * length, (-0.48 * tk - 0.16 * (tk ** 1.6)) * length)
        out_x = fan_x * tk * length * 0.50
        pts[:, k, 0] = roots[:, 0] + out_x
        pts[:, k, 1] = roots[:, 1] + curl_y
        pts[:, k, 2] = roots[:, 2] + out_z

    return {
        "tri_idx": tri_idx,
        "bary_u": bu,
        "bary_v": bv,
        "roots": roots,
        "rT": rT,
        "rB": rB,
        "rN": rN,
        "pts": pts,
        "stiffness": np.full(strand_count, 0.98, dtype=np.float32),
        "root_radius": np.where(is_up, 0.000074 if is_full_lash else 0.000068, 0.000040).astype(np.float32),
        "tip_radius": np.full(strand_count, 0.000018, dtype=np.float32),
        "clump_id": rng.integers(0, 24, size=strand_count, dtype=np.uint32),
        "strand_seed": rng.integers(0, 256, size=strand_count, dtype=np.uint32),
        "melanin_var": np.full(strand_count, 108, dtype=np.uint32),
    }


def _build_facial_hair_groom(
    gid: str,
    strand_count: int,
    vps: int,
    p0: np.ndarray,
    p1: np.ndarray,
    p2: np.ndarray,
    T: np.ndarray,
    B: np.ndarray,
    N: np.ndarray,
    area: np.ndarray,
    tri_ears: np.ndarray,
    landmarks: dict[str, np.ndarray],
    seed: int,
) -> dict[str, Any]:
    """Generate razor-clean jawline-contoured 3D stubble (`1.2-1.8 mm` crisp straight whiskers),
    groomed trimmed box beard, and full mature beard with ZERO vertical throat overhang!
    """
    rng = np.random.default_rng(seed)
    el = landmarks["eye_l"]
    er = landmarks["eye_r"]
    nose = landmarks["nose_tip"]
    eye_z = 0.5 * (el[2] + er[2])

    tc = (p0 + p1 + p2) / 3.0
    tx, ty, tz = tc[:, 0], tc[:, 1], tc[:, 2]
    ax = np.abs(tx)

    mouth_y = nose[1] - 0.036
    # Measured exact bottom edge of canonical chin: `nose_y - 0.070` (~1.496 m, Z=0.129 m)!
    # Vertical throat sits BELOW `1.486 m` and BEHIND `Z < 0.082 m`!
    chin_y = nose[1] - 0.070

    # Padded lower-face/jaw/mustache candidate mask for sub-millimeter continuous per-root sampling (`#255`)!
    padded_beard = (
        (ty < nose[1] - 0.004)
        & (ty >= chin_y - 0.022)
        & (tz >= 0.040)
        & (tri_ears < 0.15)
        & (~((ax < 0.028) & (tz < 0.072) & (ty > chin_y + 0.005)))
    )
    padded_w = area * padded_beard.astype(np.float64)

    def _beard_root_density(pts_r: np.ndarray, nrm_r: np.ndarray) -> np.ndarray:
        x_r, y_r, z_r = pts_r[:, 0], pts_r[:, 1], pts_r[:, 2]
        ax_r = np.abs(x_r)
        # Smooth cheek line sloping cleanly from tragus/sideburn down to mouth commissures
        cheek_y = (mouth_y + 0.006) + 0.36 * np.clip(ax_r - 0.028, 0.0, 0.060)
        jaw_y0 = chin_y - 0.006 - 0.06 * np.clip(ax_r, 0.0, 0.068)
        jaw_z0 = 0.084 - 0.45 * np.clip(ax_r, 0.0, 0.075)

        # Smooth elliptical lip-vermilion cutout (NEVER eats mouth corners!)
        lip_r2 = (x_r / 0.0235) ** 2 + ((y_r - (mouth_y + 0.001)) / 0.0076) ** 2
        in_lips = (lip_r2 < 1.0) & (z_r > eye_z - 0.010)
        outer_f = (z_r > eye_z + 0.004) & (nrm_r[:, 2] > 0.18)

        # 1. Natural barber-sloped mustache arch
        st_top = np.minimum(
            (nose[1] - 0.0102) - 0.14 * ax_r - 6.8 * (ax_r ** 2),
            (mouth_y + 0.0258) - 0.14 * ax_r - 6.8 * (ax_r ** 2),
        )
        st_bot = mouth_y + 0.0070 - 0.18 * ax_r
        st_ok = (y_r <= st_top) & (y_r >= st_bot) & (ax_r < 0.034) & outer_f & (~in_lips)
        st_fade = np.clip((st_top - y_r) / 0.0048, 0.18, 1.0) * (0.82 + 0.18 * np.clip(ax_r / 0.008, 0.0, 1.0))

        # 2. Seamless mouth-commissure connector bridging mustache corners DOWNWARD into the box/full beard
        #    (`ax in [0.021, 0.036]`, `y in [mouth_y - 0.016, st_top]` -> kills the 10 mm bare moat in `macro` L!)
        comm_x_w = np.exp(-((ax_r - 0.0285) / 0.0080) ** 2)
        comm_ok = (
            (ax_r >= 0.019)
            & (ax_r <= 0.038)
            & (y_r <= st_top - 0.001)
            & (y_r >= mouth_y - 0.018)
            & (z_r > eye_z - 0.016)
            & (~in_lips)
        )
        comm_dens = np.where(comm_ok, 1.45 * comm_x_w * np.clip((st_top - y_r) / 0.005, 0.25, 1.0), 0.0)

        # 3. Jaw & cheek beard with soft 20 mm organic cheek-line feather (zero harsh black ink strap!)
        if gid == "beard_mustache_chevron":
            # Classic sculpted SF chevron mustache + subtle lower-lip soul patch (clean-shaven cheeks & jaw!)
            soul_ok = (ax_r < 0.011) & (y_r < mouth_y - 0.006) & (y_r > mouth_y - 0.020) & (z_r > eye_z - 0.005) & (~in_lips)
            beard_dens = np.where(soul_ok, 0.95 * np.exp(-((ax_r / 0.008) ** 2)), 0.0)
            comm_dens = np.where(comm_ok & (y_r >= mouth_y - 0.006), comm_dens * 0.75, 0.0)
            st_dens = np.where(st_ok, 2.85 * st_fade, 0.0)
            return np.maximum(np.maximum(st_dens, comm_dens), beard_dens)
        elif gid == "beard_goatee_trimmed":
            # Crisp connected mustache + mouth-commissures + sculpted chin goatee (clean-shaven cheeks!)
            goatee_w = np.clip((0.036 - ax_r) / 0.009, 0.0, 1.0)
            goatee_ok = (ax_r < 0.036) & (y_r < mouth_y - 0.004) & (y_r >= jaw_y0) & (z_r >= 0.068) & (~in_lips)
            beard_dens = np.where(goatee_ok, (0.20 + 0.80 * goatee_w) * 1.45, 0.0)
            st_dens = np.where(st_ok, 2.30 * st_fade, 0.0)
            return np.maximum(np.maximum(st_dens, comm_dens), beard_dens)
        else:
            beard_ok = (y_r < cheek_y) & (y_r >= jaw_y0) & (z_r >= jaw_z0) & (~in_lips)
            cheek_t = np.clip((cheek_y - y_r) / 0.020, 0.0, 1.0)
            cheek_f = cheek_t * cheek_t * (3.0 - 2.0 * cheek_t)
            jaw_t = np.clip((y_r - jaw_y0) / 0.009, 0.25, 1.0)
            chin_b = np.where((ax_r < 0.034) & (y_r < mouth_y - 0.007) & (y_r > chin_y - 0.004), 1.35, 1.0)
            beard_dens = np.where(beard_ok, (0.12 + 0.88 * cheek_f) * jaw_t * chin_b, 0.0)

            st_dens = np.where(st_ok, 2.15 * st_fade, 0.0)
            return np.maximum(np.maximum(st_dens, comm_dens), beard_dens)

    tri_idx, bu, bv, roots, rT, rB, rN = _sample_roots_continuous(
        padded_w, _beard_root_density, p0, p1, p2, T, B, N, strand_count, seed=seed, oversample=10
    )

    rx, ry, rz = roots[:, 0], roots[:, 1], roots[:, 2]
    in_stache = (ry > mouth_y + 0.0065) & (np.abs(rx) < 0.034) & (rz > eye_z + 0.002)
    n_stache = int(np.sum(in_stache))
    min_req_stache = 250 if gid == "beard_short_stubble" else 600
    assert n_stache >= min_req_stache, (
        f"{gid}: mustache regression! Only {n_stache} mustache roots (< {min_req_stache})!"
    )
    print(f"    [{gid}] verified outer mustache roots: {n_stache} (Y=[{ry[in_stache].min():.4f},{ry[in_stache].max():.4f}])")
    chin_w = np.clip(1.0 - np.abs(rx) / 0.044, 0.0, 1.0) * np.clip((mouth_y - ry) / 0.045, 0.0, 1.0)

    if gid == "beard_short_stubble":
        base_len = np.where(in_stache, 0.0014, 0.0014 + 0.0004 * chin_w)
        stiff_val = 0.99
        r_root, r_tip = 0.000085, 0.000035
        n_clumps = 40
    elif gid == "beard_mustache_chevron":
        base_len = np.where(in_stache, 0.0085, 0.0055)
        stiff_val = 0.90
        r_root, r_tip = 0.000135, 0.000042
        n_clumps = 64
    elif gid == "beard_goatee_trimmed":
        base_len = np.where(in_stache, 0.0068, 0.0072 + 0.0052 * chin_w)
        stiff_val = 0.88
        r_root, r_tip = 0.000132, 0.000042
        n_clumps = 85
    elif gid == "beard_trimmed_box":
        base_len = np.where(in_stache, 0.0062, 0.0068 + 0.0045 * chin_w)
        stiff_val = 0.90
        r_root, r_tip = 0.000130, 0.000042
        n_clumps = 110
    elif gid == "beard_full_groomed":
        base_len = np.where(in_stache, 0.0086, 0.0096 + 0.0088 * chin_w)
        stiff_val = 0.82
        r_root, r_tip = 0.000138, 0.000044
        n_clumps = 140
    else:  # beard_full_textured
        base_len = np.where(in_stache, 0.0095, 0.0115 + 0.0115 * chin_w)
        stiff_val = 0.78
        r_root, r_tip = 0.000140, 0.000045
        n_clumps = 150

    length = base_len * rng.uniform(0.80, 1.20, size=strand_count)
    cheek_y_r = (mouth_y + 0.006) + 0.36 * np.clip(np.abs(rx) - 0.028, 0.0, 0.060)
    # Graduate upper cheek-line length & radius smoothly (`#255` Panel 5: feathers organically into cheek skin!)
    cheek_edge_taper = np.clip((cheek_y_r - ry) / 0.022, 0.24, 1.0)
    jaw_edge_taper = np.clip((ry - (chin_y - 0.006)) / 0.014, 0.45, 1.0)
    in_comm = (np.abs(rx) >= 0.020) & (np.abs(rx) <= 0.036) & (ry >= mouth_y - 0.014) & (ry <= mouth_y + 0.010)
    length *= np.where(in_stache | in_comm, 1.0, cheek_edge_taper * jaw_edge_taper)
    r_root_arr = (r_root * np.where(in_stache | in_comm, 1.0, np.clip((cheek_y_r - ry) / 0.018, 0.58, 1.0))).astype(np.float32)

    phase_rnd = rng.uniform(0.0, 2.0 * math.pi, size=strand_count)
    pts = np.zeros((strand_count, vps, 3), dtype=np.float64)
    pts[:, 0, :] = roots
    down_v = np.array([0.0, -1.0, 0.0], dtype=np.float64)[None, :]
    lat_sign = np.where(rx >= 0.0, 1.0, -1.0)

    for k in range(1, vps):
        tk = k / float(vps - 1)
        stache_dir = np.stack([lat_sign * 0.40, -0.86 * np.ones(strand_count), 0.18 * np.ones(strand_count)], axis=-1)
        if gid == "beard_short_stubble":
            # Crisp straight slanted follicles (angled 38 deg downward along skin surface, ZERO curl!)
            jaw_dir = rN * 0.58 + down_v * 0.81
        else:
            jaw_dir = rN * (0.26 * (1.0 - 0.75 * tk)) + down_v * (0.88 + 0.30 * tk)
        d = np.where(in_stache[:, None], stache_dir, jaw_dir)
        d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6)
        if gid == "beard_short_stubble":
            pts[:, k, :] = pts[:, k - 1, :] + d * (length / float(vps - 1))[:, None]
        else:
            curl_amp = 0.0014 if gid == "beard_trimmed_box" else 0.0026
            curl = np.stack([
                np.sin(tk * 4.5 + phase_rnd),
                np.cos(tk * 3.8 + phase_rnd) * 0.30,
                np.cos(tk * 4.5 + phase_rnd),
            ], axis=-1) * (curl_amp * (tk ** 1.1))
            pts[:, k, :] = pts[:, k - 1, :] + d * (length / float(vps - 1))[:, None] + curl * 0.38

    if gid == "beard_full_textured":
        silver = rng.random(strand_count) < 0.40
        mel_var = np.where(silver, rng.integers(195, 246, size=strand_count), rng.integers(64, 132, size=strand_count)).astype(np.uint32)
    else:
        mel_var = np.clip(rng.normal(128.0, 24.0, size=strand_count), 44, 224).astype(np.uint32)

    return {
        "tri_idx": tri_idx,
        "bary_u": bu,
        "bary_v": bv,
        "roots": roots,
        "rT": rT,
        "rB": rB,
        "rN": rN,
        "pts": pts,
        "stiffness": np.full(strand_count, stiff_val, dtype=np.float32),
        "root_radius": r_root_arr,
        "tip_radius": np.full(strand_count, r_tip, dtype=np.float32),
        "clump_id": rng.integers(0, n_clumps, size=strand_count, dtype=np.uint32),
        "strand_seed": rng.integers(0, 256, size=strand_count, dtype=np.uint32),
        "melanin_var": mel_var,
    }


# ---------------------------------------------------------------------------
# `.eohair` Binary Serializer (exact #207 / #208 schema, 16-byte GPU aligned)
# ---------------------------------------------------------------------------

def _write_eohair(
    out_path: Path,
    kind_name: str,
    attach_tri_count: int,
    default_color_lin: list[float],
    gdata: dict[str, Any],
    seed: int,
) -> dict[str, Any]:
    """Pack strand data into `.eohair` binary format (EOHR v1), spatially stratifying
    and pre-sorting strands by ascending `lod_priority` for zero-pop GPU distance thinning.
    """
    tri_idx = gdata["tri_idx"].astype(np.uint32)
    bu = gdata["bary_u"].astype(np.float32)
    bv = gdata["bary_v"].astype(np.float32)
    roots = gdata["roots"]
    rT, rB, rN = gdata["rT"], gdata["rB"], gdata["rN"]
    pts = gdata["pts"]
    strand_count, vps, _ = pts.shape

    delta = pts - roots[:, None, :]
    ox = np.einsum("svc,sc->sv", delta, rT).astype(np.float32)
    oy = np.einsum("svc,sc->sv", delta, rB).astype(np.float32)
    oz = np.einsum("svc,sc->sv", delta, rN).astype(np.float32)
    t_val = np.broadcast_to(np.linspace(0.0, 1.0, vps, dtype=np.float32)[None, :], (strand_count, vps))
    ox[:, 0] = 0.0
    oy[:, 0] = 0.0
    oz[:, 0] = 0.0

    ctrl_verts = np.stack([ox, oy, oz, t_val], axis=-1).astype(np.float32)

    q_x = np.floor((roots[:, 0] + 0.25) * 400.0).astype(np.int64)
    q_y = np.floor((roots[:, 1] - 1.20) * 400.0).astype(np.int64)
    q_z = np.floor((roots[:, 2] + 0.25) * 400.0).astype(np.int64)
    spatial_order = np.lexsort((q_z, q_x, q_y))
    ranks = np.empty(strand_count, dtype=np.int64)
    ranks[spatial_order] = np.arange(strand_count, dtype=np.int64)
    phi = 0.6180339887498949
    lod_prio = ((ranks * phi + (seed % 997) * 0.001) % 1.0).astype(np.float32)

    order = np.argsort(lod_prio, kind="mergesort")
    tri_idx = tri_idx[order]
    bu = bu[order]
    bv = bv[order]
    r_rad = gdata["root_radius"][order].astype(np.float32)
    t_rad = gdata["tip_radius"][order].astype(np.float32)
    stiff = gdata["stiffness"][order].astype(np.float32)
    clump_seed_mel = (
        (gdata["clump_id"][order].astype(np.uint32) & 0xFFFF)
        | ((gdata["strand_seed"][order].astype(np.uint32) & 0xFF) << 16)
        | ((gdata["melanin_var"][order].astype(np.uint32) & 0xFF) << 24)
    )
    lod_prio = lod_prio[order]
    ctrl_verts = np.ascontiguousarray(ctrl_verts[order], dtype=np.float32)

    aabb_min = np.min(pts.reshape(-1, 3), axis=0).astype(np.float32)
    aabb_max = np.max(pts.reshape(-1, 3), axis=0).astype(np.float32)

    assert int(np.max(tri_idx)) < attach_tri_count, "tri_idx out of bounds!"
    assert np.all(np.isfinite(ctrl_verts)), "NaN/Inf in control vertices!"
    assert np.all(bu >= -1e-5) and np.all(bv >= -1e-5) and np.all(bu + bv <= 1.0 + 1e-5), "Invalid barycentric coords!"

    header = struct.pack(
        "<4s7I3f3f3f3I",
        b"EOHR",
        1,
        GROOM_KIND_CODE[kind_name],
        1,
        int(strand_count),
        int(vps),
        0,
        int(attach_tri_count),
        float(aabb_min[0]), float(aabb_min[1]), float(aabb_min[2]),
        float(aabb_max[0]), float(aabb_max[1]), float(aabb_max[2]),
        float(default_color_lin[0]), float(default_color_lin[1]), float(default_color_lin[2]),
        0, 0, 0,
    )
    assert len(header) == 80

    strand_dtype = np.dtype([
        ("tri_idx", "<u4"),
        ("bary_u", "<f4"),
        ("bary_v", "<f4"),
        ("root_radius", "<f4"),
        ("tip_radius", "<f4"),
        ("stiffness", "<f4"),
        ("clump_seed_mel", "<u4"),
        ("lod_priority", "<f4"),
    ])
    assert strand_dtype.itemsize == 32
    strands_buf = np.empty(strand_count, dtype=strand_dtype)
    strands_buf["tri_idx"] = tri_idx
    strands_buf["bary_u"] = bu
    strands_buf["bary_v"] = bv
    strands_buf["root_radius"] = r_rad
    strands_buf["tip_radius"] = t_rad
    strands_buf["stiffness"] = stiff
    strands_buf["clump_seed_mel"] = clump_seed_mel
    strands_buf["lod_priority"] = lod_prio

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(header)
        f.write(strands_buf.tobytes())
        f.write(ctrl_verts.astype("<f4").tobytes())

    return {
        "bytes": out_path.stat().st_size,
        "header_bytes": len(header),
        "strand_count": int(strand_count),
        "verts_per_strand": int(vps),
        "aabb_min": [round(float(x), 4) for x in aabb_min],
        "aabb_max": [round(float(x), 4) for x in aabb_max],
    }


# ---------------------------------------------------------------------------
# Baked Far-LOD Hair-Card Proxy Mesh (`> 16 m`)
# ---------------------------------------------------------------------------

def _generate_hair_card_textures(color_lin: list[float], seed: int) -> dict[str, bytes]:
    res = 512
    rng = np.random.default_rng(seed)
    u = np.linspace(0.0, 1.0, res, dtype=np.float32)[None, :]
    v = np.linspace(0.0, 1.0, res, dtype=np.float32)[:, None]

    alpha = np.zeros((res, res), dtype=np.float32)
    h_map = np.zeros((res, res), dtype=np.float32)
    tint = np.ones((res, res), dtype=np.float32)

    n_fibers = 46
    for fi in range(n_fibers):
        cx = (fi + 0.5) / n_fibers + rng.uniform(-0.011, 0.011)
        fw = rng.uniform(0.018, 0.034)
        tip_v = rng.uniform(0.72, 0.99)
        wave_a = rng.uniform(0.004, 0.014)
        wave_p = rng.uniform(0.0, 2.0 * math.pi)
        cx_v = cx + wave_a * np.sin(v * 5.0 + wave_p)
        dist = np.abs(u - cx_v) / (fw * (1.0 - 0.52 * v))
        prof = np.clip(1.0 - dist * dist, 0.0, 1.0)
        len_fade = np.clip((tip_v - v) / 0.16, 0.0, 1.0)
        root_fade = np.clip(v / 0.05, 0.35, 1.0)
        fa = prof * len_fade * root_fade
        shade = rng.uniform(0.78, 1.22)
        higher = fa > alpha
        tint = np.where(higher, shade, tint)
        h_map = np.maximum(h_map, fa)
        alpha = np.maximum(alpha, fa)

    r2t = 0.80 + 0.26 * v
    rgb_lin = np.array(color_lin, dtype=np.float32)[None, None, :] * (tint * r2t)[:, :, None]
    rgb_lin = np.clip(rgb_lin, 0.008, 0.95)
    rgb_srgb = np.where(rgb_lin <= 0.0031308, rgb_lin * 12.92, 1.055 * np.power(rgb_lin, 1.0 / 2.4) - 0.055)
    alb_rgba = np.empty((res, res, 4), dtype=np.uint8)
    alb_rgba[:, :, :3] = np.clip(np.round(rgb_srgb * 255.0), 0, 255).astype(np.uint8)
    alb_rgba[:, :, 3] = np.clip(np.round(np.clip(alpha * 1.45, 0.0, 1.0) * 255.0), 0, 255).astype(np.uint8)

    gx = (np.roll(h_map, -1, axis=1) - np.roll(h_map, 1, axis=1)) * 0.5
    gy = (np.roll(h_map, -1, axis=0) - np.roll(h_map, 1, axis=0)) * 0.5
    nx, ny, nz = -gx * 5.0, -gy * 2.5, np.ones_like(h_map)
    inv_l = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-12)
    nrm_u8 = np.clip(np.round((np.stack([nx * inv_l, ny * inv_l, nz * inv_l], axis=-1) * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)
    return {
        "base_png": encode_png_bytes(alb_rgba, compress_level=2),
        "normal_png": encode_png_bytes(nrm_u8, compress_level=2),
    }


def _export_hair_cards_glb(
    gid: str,
    guide_pts: np.ndarray,
    bip01_nodes: list[dict[str, Any]],
    face_pos_gltf: np.ndarray,
    identity_head_shifts: list[np.ndarray],
    color_lin: list[float],
    seed: int,
) -> dict[str, Any]:
    n_guides, vps, _ = guide_pts.shape
    n_cards = min(64, n_guides)
    sel = np.linspace(0, n_guides - 1, n_cards, dtype=np.int32)
    segs = min(6, vps)
    sample_k = np.linspace(0, vps - 1, segs, dtype=np.int32)

    head_center = np.mean(face_pos_gltf, axis=0)
    head_j = BIP01_INDEX["Bip01 Head"]

    pos_list, nrm_list, uv_list, col_list, idx_list = [], [], [], [], []
    card_w = 0.024 if gid not in ("hair_textured_fade", "hair_mature_side_part") else 0.019

    for ci, gi in enumerate(sel):
        curve = guide_pts[gi, sample_k, :]
        base_v = len(pos_list)
        for si in range(segs):
            p = curve[si]
            tan = (curve[si + 1] - p) if si < segs - 1 else (p - curve[si - 1])
            tan /= max(float(np.linalg.norm(tan)), 1e-6)
            rad = p - head_center
            rad /= max(float(np.linalg.norm(rad)), 1e-6)
            side = np.cross(tan, rad)
            sl = float(np.linalg.norm(side))
            if sl < 1e-4:
                side = np.cross(tan, np.array([0.0, 1.0, 0.0]))
                sl = max(float(np.linalg.norm(side)), 1e-6)
            side /= sl
            nrm = np.cross(side, tan)
            nrm /= max(float(np.linalg.norm(nrm)), 1e-6)
            if float(np.dot(nrm, rad)) < 0.0:
                nrm = -nrm

            t_v = si / float(segs - 1)
            hw = card_w * (0.72 + 0.28 * math.sin(t_v * math.pi * 0.85))
            pos_list.append(p - side * hw)
            pos_list.append(p + side * hw)
            nrm_list.append(nrm)
            nrm_list.append(nrm)
            uv_list.append((0.0, t_v))
            uv_list.append((1.0, t_v))
            r2t_u = int(round(t_v * 255.0))
            sid_u = (ci * 37) & 0xFF
            col_list.append((255, r2t_u, sid_u, 255))
            col_list.append((255, r2t_u, sid_u, 255))

        for si in range(segs - 1):
            a = base_v + si * 2
            idx_list.extend([a, a + 2, a + 1, a + 1, a + 2, a + 3])

    nv = len(pos_list)
    jnt_arr = np.zeros((nv, 4), dtype=np.uint8)
    jnt_arr[:, 0] = head_j
    wgt_arr = np.zeros((nv, 4), dtype=np.float32)
    wgt_arr[:, 0] = 1.0

    id_morph_names = [ident["morph_name"] for ident in PHASE1_IDENTITIES]
    morphs = [(np.broadcast_to(shift[None, :], (nv, 3)).copy(), None) for shift in identity_head_shifts]

    tex = _generate_hair_card_textures(color_lin, seed=seed)
    prim = {
        "name": f"hair_cards_{gid}",
        "positions": np.array(pos_list, dtype=np.float32),
        "normals": np.array(nrm_list, dtype=np.float32),
        "uvs": np.array(uv_list, dtype=np.float32),
        "indices": np.array(idx_list, dtype=np.uint32),
        "joints": jnt_arr,
        "weights": wgt_arr,
        "colors": np.array(col_list, dtype=np.uint8),
        "morphs": morphs,
        "material": {
            "base_color_factor": [1.0, 1.0, 1.0, 1.0],
            "roughness": 0.45,
            "alpha_mode": "MASK",
            "alpha_cutoff": 0.40,
            "double_sided": True,
            **tex,
        },
    }
    rel_glb = f"grooms/{gid}_cards.glb"
    st = write_skinned_glb(
        GENERATED_DIR / rel_glb,
        bip01_nodes,
        [prim],
        morph_names=id_morph_names,
        mesh_name=f"{gid}_cards",
    )
    return {"glb": rel_glb, **st}


def export_strand_grooms() -> list[dict[str, Any]]:
    out_dir = GENERATED_DIR / "grooms"
    out_dir.mkdir(parents=True, exist_ok=True)

    meta = json.loads((WORK_DIR / "canonical_meta.json").read_text())
    bip01_nodes = meta["bip01_nodes"]
    work = np.load(WORK_DIR / "canonical_work.npz")

    face_pos = work["face_prim_pos_gltf"]
    face_idx = work["face_prim_indices"]
    face_tris = face_idx.reshape(-1, 3)
    attach_tri_count = int(face_tris.shape[0])
    assert attach_tri_count == int(meta["face_tri_count"])

    tri_scalp = np.mean(work["face_prim_is_scalp"][face_tris], axis=1)
    tri_ears = np.mean(work["face_prim_is_ears"][face_tris], axis=1)

    p0, p1, p2, T, B, N, area = _compute_tri_frames(face_pos, face_tris)
    tri_min_head_w, prim0_id_positions, min_frame_dot = _load_prim0_rig_and_morphs(
        GENERATED_DIR / "canonical_human_lod0.glb"
    )
    assert len(tri_min_head_w) == attach_tri_count
    landmarks = {
        "eye_l": work["eye_l_gltf"].astype(np.float64),
        "eye_r": work["eye_r_gltf"].astype(np.float64),
        "nose_tip": work["nose_tip_gltf"].astype(np.float64),
        "jaw_pivot": work["jaw_pivot_gltf"].astype(np.float64),
    }

    body_pos = work["body_pos_gltf"]
    id_body = work["identity_body_gltf"]
    scalp_v = work["body_is_scalp"].astype(bool)
    identity_head_shifts = [
        (np.mean(id_body[k, scalp_v], axis=0) - np.mean(body_pos[scalp_v], axis=0)).astype(np.float32)
        for k in range(id_body.shape[0])
    ]

    eye_y_ref = 0.5 * (landmarks["eye_l"][1] + landmarks["eye_r"][1])
    eye_z_ref = 0.5 * (landmarks["eye_l"][2] + landmarks["eye_r"][2])
    skull_c_ref = np.array([0.0, eye_y_ref + 0.014, eye_z_ref - 0.082], dtype=np.float64)
    # Precompute all 16 DNA identity triangle frames ONCE for fast full-cast morph auditing!
    id_frames = [_compute_tri_frames(id_pos, face_tris) for id_pos in prim0_id_positions]

    grooms_meta: list[dict[str, Any]] = []
    card_count = 0
    for gi, gcfg in enumerate(PHASE1_GROOMS):
        gid = gcfg["id"]
        kind = gcfg["kind"]
        sc = int(gcfg["strand_count"])
        vps = int(gcfg["verts_per_strand"])
        col_lin = gcfg["default_color_lin"]
        seed = 700 + gi * 97
        print(f"[grooms] ({gi+1}/{len(PHASE1_GROOMS)}) Authoring `{gid}` ({kind}, {sc} strands x {vps} verts)...")

        if kind == "scalp_hair":
            gdata = _build_scalp_groom(
                gid, sc, vps, p0, p1, p2, T, B, N, area,
                tri_scalp, tri_ears, tri_min_head_w, min_frame_dot,
                face_pos, face_tris, prim0_id_positions, landmarks, seed
            )
            # Full 16-identity morph safety audit on EVERY scalp hairstyle (`#247`/`#262`):
            # verifies ZERO rogue wires or exploded segments across ALL 16 DNA identities!
            delta = gdata["pts"] - gdata["roots"][:, None, :]
            ox = np.einsum("svc,sc->sv", delta, gdata["rT"])
            oy = np.einsum("svc,sc->sv", delta, gdata["rB"])
            oz = np.einsum("svc,sc->sv", delta, gdata["rN"])
            t_sel = gdata["tri_idx"]
            bu_s = gdata["bary_u"][:, None]
            bv_s = gdata["bary_v"][:, None]
            bw_s = 1.0 - bu_s - bv_s
            worst_seg = 0.0
            worst_ax = 0.0
            worst_min_z = 999.0
            worst_max_z = -999.0
            is_updo_chk = gid in ("hair_ponytail_swept", "hair_high_bun_chignon", "hair_low_chignon_bun")
            seg_lim = 0.042 if is_updo_chk else 0.048
            for ki, (ip0, ip1, ip2, iT, iB, iN, _) in enumerate(id_frames):
                r_k = ip0[t_sel] * bu_s + ip1[t_sel] * bv_s + ip2[t_sel] * bw_s
                pts_k = (
                    r_k[:, None, :]
                    + ox[:, :, None] * iT[t_sel][:, None, :]
                    + oy[:, :, None] * iB[t_sel][:, None, :]
                    + oz[:, :, None] * iN[t_sel][:, None, :]
                )
                seg_max = float(np.max(np.linalg.norm(pts_k[:, 1:, :] - pts_k[:, :-1, :], axis=-1)))
                max_ax = float(np.max(np.abs(pts_k[:, :, 0])))
                min_z = float(np.min(pts_k[:, :, 2]))
                max_z = float(np.max(pts_k[:, :, 2]))
                worst_seg = max(worst_seg, seg_max)
                worst_ax = max(worst_ax, max_ax)
                worst_min_z = min(worst_min_z, min_z)
                worst_max_z = max(worst_max_z, max_z)
                assert seg_max <= seg_lim, f"{gid} id={ki}: rogue segment length {seg_max*1000:.1f} mm > {seg_lim*1000:.0f} mm!"
                if is_updo_chk:
                    assert max_ax <= 0.118, f"{gid} id={ki}: floating lateral strand |x|={max_ax:.4f} m > 0.118 m!"
                    assert max_z <= 0.148, f"{gid} id={ki}: rogue forward wire max_z={max_z:.4f} m > 0.148 m!"
            print(f"    [{gid}] {len(id_frames)}-ID morph audit PASS: max_seg={worst_seg*1000:.1f}mm<={seg_lim*1000:.0f}mm, |X|={worst_ax:.3f}m, Z=[{worst_min_z:.3f},{worst_max_z:.3f}]m!")
        elif kind == "eyebrow":
            gdata = _build_eyebrow_groom(gid, sc, vps, p0, p1, p2, T, B, N, area, landmarks, seed)
        elif kind == "eyelash":
            gdata = _build_eyelash_groom(gid, sc, vps, p0, p1, p2, T, B, N, area, landmarks, seed)
        else:
            gdata = _build_facial_hair_groom(gid, sc, vps, p0, p1, p2, T, B, N, area, tri_ears, landmarks, seed)

        eohair_rel = f"grooms/{gid}.eohair"
        eh_stats = _write_eohair(GENERATED_DIR / eohair_rel, kind, attach_tri_count, col_lin, gdata, seed)

        cards_rel = None
        cards_tris = 0
        if kind == "scalp_hair":
            c_stats = _export_hair_cards_glb(gid, gdata["guide_pts"], bip01_nodes, face_pos, identity_head_shifts, col_lin, seed)
            cards_rel = c_stats["glb"]
            cards_tris = c_stats["triangles"]
            card_count += 1

        print(
            f"  Wrote {eohair_rel}: {eh_stats['strand_count']} strands x {eh_stats['verts_per_strand']} verts "
            f"({eh_stats['bytes']/1e6:.2f} MB), Y=[{eh_stats['aabb_min'][1]:.3f},{eh_stats['aabb_max'][1]:.3f}] "
            f"X=[{eh_stats['aabb_min'][0]:.3f},{eh_stats['aabb_max'][0]:.3f}]"
            + (f", cards={cards_tris} tris" if cards_rel else "")
        )

        grooms_meta.append({
            "id": gid,
            "kind": kind,
            "eohair": eohair_rel,
            "cards_glb": cards_rel,
            "strand_count": eh_stats["strand_count"],
            "verts_per_strand": eh_stats["verts_per_strand"],
            "default_color_lin": col_lin,
            "aabb_min": eh_stats["aabb_min"],
            "aabb_max": eh_stats["aabb_max"],
        })

    (WORK_DIR / "grooms_meta.json").write_text(json.dumps(grooms_meta, indent=2))
    print(f"[grooms] DONE! Authored {len(grooms_meta)} GPU 3D strand grooms + {card_count} far-LOD card GLBs.")
    return grooms_meta


if __name__ == "__main__":
    export_strand_grooms()
