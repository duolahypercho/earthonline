// LOD0 Hero NPC GPU Compute Morph + Skinning Pass (`people_hero.rs`).
//
// Evaluates sparse fp16 ARKit + speech viseme morph target deltas (up to 67
// active weights per hero character) + 4-bone linear blend skinning from the
// 64-slot live joint palette (falling back to the baked `ag_bones` skeleton
// when a hero does not carry a live palette slot), transforms into world space,
// and Gram-Schmidt orthonormalizes smooth MikkTSpace vertex tangents against
// the deformed normal.
//
// Output lands in a compact dynamic vertex buffer (`hero_out`) read directly by
// the dedicated `people_hero_skin`, `people_hero_eye`, and `people_hero_hair`
// render pipelines — eliminating noisy screen-derivative `dpdx`/`dpdy` tangent
// seams on close-up faces and keeping Apple Metal IR well within limits.

const HERO_MORPH_WEIGHT_VECS: u32 = 17u; // 68 floats (67 ARKit+viseme weights + 1 pad)
const HERO_MAX_JOINTS: u32 = 128u;       // matches people_hero.rs HERO_MAX_JOINTS
const HERO_NO_INDEX: u32 = 0xffffffffu;

const HERO_VFLAG_HD_UV: u32 = 1u << 4u;
const HERO_VFLAG_CORNEA: u32 = 1u << 5u;
const HERO_VFLAG_HD_BODY: u32 = 1u << 6u;
const HERO_VFLAG_MICRO_GROOM: u32 = 1u << 7u;

const HERO_IFLAG_MORPHS: u32 = 1u;
const HERO_IFLAG_HD_HEAD: u32 = 2u;
const HERO_IFLAG_HERO_CAST: u32 = 4u;
const HERO_IFLAG_SEATED: u32 = 8u;
const HERO_IFLAG_IN_BORE: u32 = 256u;
const HERO_IFLAG_IS_MALE: u32 = 512u;
const HERO_IFLAG_HAS_HD_BODY: u32 = 4096u;
const HERO_IFLAG_STUBBLE: u32 = 32768u;
const HERO_IFLAG_FRECKLES: u32 = 65536u;
const HERO_IFLAG_HUMAN_DNA: u32 = 131072u;
const HERO_JOB_PORTRAIT: u32 = 1u << 30u;
const HERO_ROLE_CLOTH: u32 = 9u;

struct HeroMorphDispatch {
    // x = active hero count (<= 64), y = total output vertices to evaluate,
    // z = morph_headers length, w = first vertex of hero_extra, or HERO_NO_INDEX
    counts: vec4<u32>,
    // x = hd_body_layers (0 if no 2K body array), y = hd_head_layers (0 if no 2K head array),
    // z = fallback joint stride, w = feature flags
    baked: vec4<u32>,
    // xyz = SF world wind vector (m/s), w = elapsed time (s) for DNA secondary cloth sway
    wind_time: vec4<f32>,
};

// Matches eo_agents::AgentVertex (32 bytes), read as 8 u32 words to avoid
// packed-field alignment surprises in storage buffers.
struct RawAgentVertex {
    px: f32,
    py: f32,
    pz: f32,
    normal_snorm8: u32,
    uv_unorm16: u32,
    joints_u8: u32,
    weights_unorm8: u32,
    tag: u32,
};

// Matches people_hero::HeroVertexExtra (16 bytes).
struct HeroVertexExtra {
    tangent_snorm8: u32,
    attrs_u8: u32,
    hd_uv_unorm16: u32,
    morph_vertex: u32,
};

// Matches people_hero::HeroMorphHeader (8 bytes).
struct HeroMorphHeader {
    delta_offset: u32,
    delta_count: u32,
};

// Matches people_hero::HeroMorphDelta (16 bytes).
// Hardware fp16 unpack via `unpack2x16float`.
struct HeroMorphDelta {
    shape_and_dx: u32, // lo16 = shape index (0..66), hi16 = f16 dx
    dy_dz: u32,        // lo16 = f16 dy, hi16 = f16 dz
    dnx_dny: u32,      // lo16 = f16 dnx, hi16 = f16 dny
    dnz_pad: u32,      // lo16 = f16 dnz, hi16 = optional f16 compression
};

// Matches eo_agents::HeroInstanceData (128 bytes, locked #94).
struct HeroInstance {
    pos_scale: vec4<f32>,
    rot: vec4<f32>,
    // x = base_vertex in base_verts, y = vertex_count, z = dyn_vb_offset, w = original crowd index or standalone sentinel
    mesh_slice: vec4<u32>,
    // x = live_palette_slot (0..63 or HERO_NO_INDEX), y = joint_count, z = hd_head_layer, w = flags
    rig_info: vec4<u32>,
    // x = emotional_flush (-0.5..1.0), y = pupil_dilation (0..1), z = brow_furrow, w = smile_wrinkle
    physiology: vec4<f32>,
    // xyz = eye look-at world point, w = blink_closed (0..1)
    eye_target: vec4<f32>,
    // xyz = head inertia (m/s), w = hair_wetness (0..1)
    hair_dynamics: vec4<f32>,
    // rgb = hair melanin tint, a = tint blend
    hair_tint: vec4<f32>,
};

// Matches people_hero::HeroSkinnedVertex (80 bytes, 16-byte aligned).
struct HeroSkinnedVertex {
    world_thick: vec4<f32>,
    normal_root: vec4<f32>,
    tangent_sign: vec4<f32>,
    head_local_ao: vec4<f32>,
    uv: vec2<f32>,
    packed_tag: u32,
    hero_aux: u32,
};

// One work item mapping a contiguous output vertex span to a hero instance.
struct HeroJob {
    hero_slot: u32,
    src_base: u32,
    dst_base: u32,
    vert_count: u32,
    // Fallback baked skeleton start (in joint matrices) & joint count when not using live palette
    baked_skel: u32,
    baked_joints: u32,
    baked_frame: u32,
    pad: u32,
    // Fallback bind-space head center (from HeroModelMeta) when instance head_origin.w == 0
    head_origin: vec4<f32>,
    lid_fit: vec4<f32>,
};

@group(0) @binding(0) var<uniform> dispatch_info: HeroMorphDispatch;
@group(0) @binding(1) var<storage, read> base_verts: array<RawAgentVertex>;
@group(0) @binding(2) var<storage, read> hero_extra: array<HeroVertexExtra>;
@group(0) @binding(3) var<storage, read> morph_headers: array<HeroMorphHeader>;
@group(0) @binding(4) var<storage, read> morph_deltas: array<HeroMorphDelta>;
@group(0) @binding(5) var<storage, read> hero_instances: array<HeroInstance>;
@group(0) @binding(6) var<storage, read> hero_morph_weights: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> hero_live_bones: array<vec4<f32>>;
@group(0) @binding(8) var<storage, read> baked_bones: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> hero_jobs: array<HeroJob>;
@group(0) @binding(10) var<storage, read_write> hero_out: array<HeroSkinnedVertex>;

// Match hero_oct_encode. Rigid globe vertices share a constant basis, so
// the interpolation cannot cross an octahedral seam within a triangle.
fn sm_globe_axis(n: vec3<f32>) -> vec2<f32> {
    let p = n.xy / max(abs(n.x) + abs(n.y) + abs(n.z), 1e-6);
    if (n.z >= 0.0) {
        return p;
    }
    let s = select(vec2<f32>(-1.0), vec2<f32>(1.0), p >= vec2<f32>(0.0));
    return (vec2<f32>(1.0) - abs(p.yx)) * s;
}

fn sm_rotate_q(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn sm_unpack_snorm8x4(p: u32) -> vec4<f32> {
    let b0 = f32(bitcast<i32>(p << 24u) >> 24) / 127.0;
    let b1 = f32(bitcast<i32>((p >> 8u) << 24u) >> 24) / 127.0;
    let b2 = f32(bitcast<i32>((p >> 16u) << 24u) >> 24) / 127.0;
    let b3 = f32(bitcast<i32>(p) >> 24) / 127.0;
    return clamp(vec4<f32>(b0, b1, b2, b3), vec4<f32>(-1.0), vec4<f32>(1.0));
}

fn sm_unpack_u8x4(p: u32) -> vec4<u32> {
    return vec4<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u, (p >> 24u) & 255u);
}

fn sm_unpack_unorm8x4(p: u32) -> vec4<f32> {
    return vec4<f32>(sm_unpack_u8x4(p)) / 255.0;
}

fn sm_unpack_unorm16x2(p: u32) -> vec2<f32> {
    return vec2<f32>(f32(p & 0xffffu), f32(p >> 16u)) / 65535.0;
}

fn sm_morph_weight_raw(hero_slot: u32, shape: u32) -> f32 {
    if (shape >= 67u) {
        return 0.0;
    }
    let v = hero_morph_weights[hero_slot * HERO_MORPH_WEIGHT_VECS + (shape >> 2u)];
    return v[shape & 3u];
}

// EOH2 keeps the existing 67 expression channels. A high-bit delta
// measures either a joint solve of two controls or a half-strength
// sample of one. Evaluate identically for current and previous poses.
fn sm_morph_weight(hero_slot: u32, shape: u32) -> f32 {
    if (shape < 0x8000u) {
        return sm_morph_weight_raw(hero_slot, shape);
    }
    let a = (shape >> 8u) & 0x7fu;
    let b = shape & 0xffu;
    let wa = clamp(sm_morph_weight_raw(hero_slot, a), 0.0, 1.0);
    if (a == b) {
        return 4.0 * wa * (1.0 - wa);
    }
    return wa * clamp(sm_morph_weight_raw(hero_slot, b), 0.0, 1.0);
}

// Fetch a 3x4 affine skinning matrix (rows r0, r1, r2) from either the
// 64-slot live joint palette or the static baked skeleton buffer.
fn sm_joint_rows(live_slot: u32, joint: u32, job: HeroJob, use_live: bool) -> mat3x4<f32> {
    if (use_live && live_slot < 64u) {
        let j = min(joint, HERO_MAX_JOINTS - 1u);
        let at = (live_slot * HERO_MAX_JOINTS + j) * 3u;
        return mat3x4<f32>(hero_live_bones[at], hero_live_bones[at + 1u], hero_live_bones[at + 2u]);
    }
    if (job.baked_joints > 0u) {
        let j = min(joint, job.baked_joints - 1u);
        let at = (job.baked_skel + job.baked_frame * job.baked_joints + j) * 3u;
        if (at + 2u < arrayLength(&baked_bones)) {
            return mat3x4<f32>(baked_bones[at], baked_bones[at + 1u], baked_bones[at + 2u]);
        }
    }
    return mat3x4<f32>(
        vec4<f32>(1.0, 0.0, 0.0, 0.0),
        vec4<f32>(0.0, 1.0, 0.0, 0.0),
        vec4<f32>(0.0, 0.0, 1.0, 0.0),
    );
}

// Deterministic fallback tangent perpendicular to `n` when a mesh carries no
// precomputed MikkTSpace tangent in `hero_extra`.
fn sm_fallback_tangent(n: vec3<f32>) -> vec3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t = cross(up, n);
    let l2 = dot(t, t);
    if (l2 > 1e-8) {
        return t * inverseSqrt(l2);
    }
    return vec3<f32>(1.0, 0.0, 0.0);
}

@compute @workgroup_size(64)
fn hero_skin_morph(@builtin(global_invocation_id) gid: vec3<u32>) {
    let out_idx = gid.x;
    if (out_idx >= dispatch_info.counts.y) {
        return;
    }

    // Locate the job owning `out_idx` via binary search over strictly ascending `dst_base` jobs (<= 64).
    let job_count = dispatch_info.counts.x;
    var found = false;
    var job: HeroJob;
    var lo = 0u;
    var hi = job_count;
    while (lo < hi) {
        let mid = (lo + hi) >> 1u;
        let cand = hero_jobs[mid];
        if (out_idx < cand.dst_base) {
            hi = mid;
        } else if (out_idx >= cand.dst_base + cand.vert_count) {
            lo = mid + 1u;
        } else {
            job = cand;
            found = true;
            break;
        }
    }
    if (!found) {
        return;
    }

    let local_vi = out_idx - job.dst_base;
    let src_vi = job.src_base + local_vi;
    if (src_vi >= arrayLength(&base_verts)) {
        return;
    }

    let v = base_verts[src_vi];
    let inst = hero_instances[job.hero_slot];
    let iflags = inst.rig_info.w;

    var pos = vec3<f32>(v.px, v.py, v.pz);
    let bind_pos = pos;
    var material_pos = bind_pos;
    let n_raw = sm_unpack_snorm8x4(v.normal_snorm8).xyz;
    var nrm = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_raw), dot(n_raw, n_raw) > 1e-8);

    // Optional per-vertex hero extension (smooth MikkTSpace tangent, thickness,
    // root-to-tip / eye-pole / oiliness, strand-ID / micro-cavity AO, explicit role, HD UV, morph link).
    var tan_dir = sm_fallback_tangent(nrm);
    var tan_sign = 1.0;
    var thickness = 0.72;
    var root_to_tip = 0.5;
    var hinge_radius = 0.0;
    var has_lock_tip = false;
    var strand_id_u8 = 230u; // defaults to high cavity AO (~0.90) on non-hair when no hero_extra
    var cavity_ao = 1.0;
    var role = (v.tag >> 24u) & 15u;
    var vflags = 0u;
    var uv = sm_unpack_unorm16x2(v.uv_unorm16);
    var morph_vi = HERO_NO_INDEX;

    // Decode decoupled `(skin_layer, body_layer)` packed in `inst.rig_info.z` (#264):
    //   - `HERO_NO_INDEX` -> no HD layers
    //   - low 16 bits = `skin_layer`, high 16 bits = `0` (same as `skin_layer`, P1/Rocketbox compat)
    //     or `body_layer + 1` (Phase 2 independent skin vs wardrobe arrays).
    let raw_hd = inst.rig_info.z;
    let skin_hd_layer = select(HERO_NO_INDEX, raw_hd & 0xffffu, raw_hd != HERO_NO_INDEX);
    let body_hi = select(0u, (raw_hd >> 16u) & 0xffffu, raw_hd != HERO_NO_INDEX);
    let body_hd_layer = select(skin_hd_layer, body_hi - 1u, body_hi != 0u);

    let extra_first = dispatch_info.counts.w;
    if (src_vi >= extra_first && src_vi - extra_first < arrayLength(&hero_extra)) {
        let ex = hero_extra[src_vi - extra_first];
        let t_pack = sm_unpack_snorm8x4(ex.tangent_snorm8);
        if (dot(t_pack.xyz, t_pack.xyz) > 0.04) {
            tan_dir = normalize(t_pack.xyz);
            tan_sign = select(-1.0, 1.0, t_pack.w >= 0.0);
        }
        let attrs = sm_unpack_u8x4(ex.attrs_u8);
        has_lock_tip = (job.pad & HERO_JOB_LOCK_CLEARANCE) != 0u
            && lock_tip(attrs, v.joints_u8 & 255u, job.head_origin.w, job.head_origin.y - bind_pos.y);
        if (attrs.w == 9u && attrs.x == 149u && (job.pad & HERO_JOB_PORTRAIT) != 0u) {
            let shoe = sm_unpack_unorm16x2(ex.hd_uv_unorm16);
            material_pos.x = (shoe.x - 0.5) * 0.16;
            material_pos.z = shoe.y * 0.40 - 0.10;
        }
        thickness = f32(attrs.x) / 255.0;
        root_to_tip = f32(attrs.y) / 255.0;
        if (attrs.w == 0x52u && attrs.x == 150u && (job.pad & HERO_JOB_PORTRAIT) != 0u) {
            hinge_radius = f32(attrs.y) * 0.0005;
        }
        strand_id_u8 = attrs.z;
        let ex_role = attrs.w & 15u;
        if (ex_role != 0u) {
            role = ex_role;
        }
        vflags = attrs.w & 0xf0u;
        // Non-micro-groom eyeball vertices pack linear signed 2D iris coords `(ix, iy) in [-2..+2]`
        // in `(attrs.y, attrs.z)` -> pass `attrs.z / 255.0` UNCLAMPED in `head_local_ao.w`!
        let is_eyeball_v = (role == 4u || role == 5u) && (vflags & HERO_VFLAG_MICRO_GROOM) == 0u;
        // A calibrated portrait measures the complete range of visibility.
        // A closed recess can block the entire specular environment.
        let measured = attrs.w == 0x11u && (attrs.x == 154u || attrs.x == 157u || attrs.x == 158u);
        let visibility = f32(attrs.z) / 255.0;
        cavity_ao = select(max(visibility, 0.15), visibility, is_eyeball_v || measured);
        // HD_HEAD (bit 0) and EYES (bit 3) select optical shading for
        // authored globes. The fallback draws their crowd UVs as opaque
        // atlas surfaces. Its AO must not come from a signed iris ordinate.
        let source_globe = (attrs.w == 0x54u || attrs.w == 0x55u) && (attrs.x == 152u || attrs.x == 156u);
        if (source_globe && (dispatch_info.baked.w & 9u) != 9u) {
            vflags = 0u;
            cavity_ao = 1.0;
        }
        // Procedural 3D micro-groom strands (`HERO_VFLAG_MICRO_GROOM`: 3D flyaways, eyebrows, eyelashes)
        // pass their `groom_kind` (`attrs.x`: 1=flyaway, 2=eyebrow, 3=eyelash) in `world_thick.w = 2.0 + kind`.
        if ((vflags & HERO_VFLAG_MICRO_GROOM) != 0u) {
            thickness = 2.0 + f32(attrs.x);
        }
        // Head skin / painted eyes / hair switch to 2K/4K `hd_uv` when `h_hd_albedo` has `skin_hd_layer`;
        // body / cloth vertices marked `HERO_VFLAG_HD_BODY` switch to 2K `hd_uv` ONLY when `h_hd_body_albedo`
        // (`dispatch_info.baked.x`) has a real layer for `body_hd_layer`!
        let is_micro_groom = (vflags & HERO_VFLAG_MICRO_GROOM) != 0u;
        let is_hd_body = (vflags & HERO_VFLAG_HD_BODY) != 0u;
        let has_hd_head = dispatch_info.baked.y > 0u && skin_hd_layer < dispatch_info.baked.y;
        let has_hd_body = dispatch_info.baked.x > 0u && body_hd_layer < dispatch_info.baked.x && (iflags & HERO_IFLAG_HAS_HD_BODY) != 0u;
        let use_hd_uv = ((vflags & HERO_VFLAG_HD_UV) != 0u && select(has_hd_head, has_hd_body, is_hd_body)) || is_micro_groom;
        if (use_hd_uv) {
            uv = sm_unpack_unorm16x2(ex.hd_uv_unorm16);
            // Keep the authored chart in full precision until skinning.
            // The one-based tile is set only for the shared 4K head page.
            let tile = (job.pad >> 8u) & 31u;
            if (tile != 0u && !is_micro_groom && !is_hd_body) {
                let n = tile - 1u;
                let origin = vec2<f32>(f32(n & 3u), f32(n >> 2u));
                let inset = vec2<f32>(0.5 / 1024.0);
                uv = (origin + clamp(uv, inset, vec2<f32>(1.0) - inset)) * 0.25;
            }
        } else {
            vflags = vflags & (~(HERO_VFLAG_HD_UV | HERO_VFLAG_HD_BODY));
        }
        morph_vi = ex.morph_vertex;
    }

    // 1. Sparse fp16 ARKit + Viseme morph target evaluation (up to 67 active shapes).
    // Only face vertices use this interpolant for material response.
    let portrait_skin = (job.pad & HERO_JOB_PORTRAIT) != 0u && role == 1u;
    var compression = 0.0;
    var has_morph = 0u;
    if ((iflags & HERO_IFLAG_MORPHS) != 0u && morph_vi < dispatch_info.counts.z) {
        let hdr = morph_headers[morph_vi];
        let end = min(hdr.delta_offset + hdr.delta_count, arrayLength(&morph_deltas));
        var dp = vec3<f32>(0.0);
        var dn = vec3<f32>(0.0);
        for (var di = hdr.delta_offset; di < end; di = di + 1u) {
            let d = morph_deltas[di];
            let shape = d.shape_and_dx & 0xffffu;
            let w = sm_morph_weight(job.hero_slot, shape);
            if (abs(w) > 1e-4) {
                let dx = unpack2x16float(d.shape_and_dx).y;
                let dyz = unpack2x16float(d.dy_dz);
                let dnxy = unpack2x16float(d.dnx_dny);
                let last = unpack2x16float(d.dnz_pad);
                let dnz = last.x;
                if (portrait_skin) {
                    compression += w * last.y;
                }
                dp = dp + w * vec3<f32>(dx, dyz.x, dyz.y);
                dn = dn + w * vec3<f32>(dnxy.x, dnxy.y, dnz);
                has_morph = 1u;
            }
        }
        pos = pos + dp;
        let n_m = nrm + dn;
        if (dot(n_m, n_m) > 1e-6) {
            nrm = normalize(n_m);
        }
    }

    if (job.lid_fit.y > 0.0) {
        let part = (v.tag >> 16u) & 255u;
        if ((part >= 1u && part <= 3u) || part == 7u || part == 8u) {
            let local = bind_pos - job.head_origin.xyz + vec3f(0.0, 1.60, 0.04);
            let blink = sm_morph_weight_raw(job.hero_slot, select(24u, 23u, local.x > 0.0));
            pos += generated_lid_delta(local, part, job.lid_fit, blink);
        }
    }

    // 2. 4-bone linear blend skinning from 64-slot live joint palette (or baked fallback).
    let joints = sm_unpack_u8x4(v.joints_u8);
    let weights = sm_unpack_unorm8x4(v.weights_unorm8);
    let w_sum = weights.x + weights.y + weights.z + weights.w;
    let use_live = inst.rig_info.x < 64u;

    var sp = pos;
    var sn = nrm;
    var st = tan_dir;

    if (w_sum > 1e-4) {
        let inv_w = 1.0 / w_sum;
        let p4 = vec4<f32>(pos, 1.0);
        let n4 = vec4<f32>(nrm, 0.0);
        let t4 = vec4<f32>(tan_dir, 0.0);
        sp = vec3<f32>(0.0);
        sn = vec3<f32>(0.0);
        st = vec3<f32>(0.0);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let wk = weights[k] * inv_w;
            if (wk > 0.0) {
                let r = sm_joint_rows(inst.rig_info.x, joints[k], job, use_live);
                sp = sp + wk * vec3<f32>(dot(r[0], p4), dot(r[1], p4), dot(r[2], p4));
                sn = sn + wk * vec3<f32>(dot(r[0], n4), dot(r[1], n4), dot(r[2], n4));
                st = st + wk * vec3<f32>(dot(r[0], t4), dot(r[1], t4), dot(r[2], t4));
            }
        }
    }

    // Two joint rotations shorten a radial unit normal by the same
    // factor as the radius of the cylinder they skin. Restore that
    // lost radius along the bent normal, limiting deep flexion.
    if (hinge_radius > 0.0) {
        let stretch = length(sn);
        sp += sn * (hinge_radius * clamp(1.0 - stretch, 0.0, 0.18) / max(stretch, 0.5));
    }

    if (has_lock_tip) {
        // J_SPINE2 describes the upper torso in both the baked and live pose.
        let torso = sm_joint_rows(inst.rig_info.x, 3u, job, use_live);
        sp = lock_clearance(bind_pos, sp, job.head_origin, torso);
    }

    // 3. Transform into world space and Gram-Schmidt orthonormalize the tangent.
    let scale = max(inst.pos_scale.w, 1e-4);
    var world = inst.pos_scale.xyz + sm_rotate_q(inst.rot, sp * scale);
    var wn = sm_rotate_q(inst.rot, sn);
    wn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), dot(wn, wn) > 1e-8);
    var wt = sm_rotate_q(inst.rot, st);
    wt = wt - wn * dot(wt, wn);
    if (dot(wt, wt) > 1e-8) {
        wt = normalize(wt);
    } else {
        wt = sm_fallback_tangent(wn);
    }

    // 3b. Unified DNA GPU secondary cloth sway on loose hems, collars, sleeves & scarves:
    //     driven by per-vertex cloth flexibility (`attrs.y = root_to_tip`) & stiffness
    //     (`attrs.x = thickness`), with strict outward-normal projection so garments NEVER
    //     clip into the anatomical body mesh underneath!
    if (role == HERO_ROLE_CLOTH && (iflags & HERO_IFLAG_HUMAN_DNA) != 0u && root_to_tip > 0.01) {
        let cloth_flex = clamp(root_to_tip, 0.0, 1.0);
        let cloth_stiff = clamp(thickness, 0.05, 1.0);
        let wind = dispatch_info.wind_time.xyz;
        let t_sec = dispatch_info.wind_time.w;
        let phase = t_sec * 3.1 + world.x * 2.4 + world.z * 2.1 + bind_pos.y * 4.5;
        let flutter = 0.55 + 0.35 * sin(phase) + 0.15 * cos(phase * 1.67 + 0.9);
        let sway_w = cloth_flex * cloth_flex * (1.0 - 0.65 * cloth_stiff);
        let wind_disp = vec3<f32>(wind.x, -0.08 * length(wind.xz), wind.z) * (0.0022 * flutter);
        let inertia_disp = -inst.hair_dynamics.xyz * 0.014;
        let raw_disp = (wind_disp + inertia_disp) * sway_w;
        let dlen = length(raw_disp);
        let max_cloth_sway = 0.018;
        let clamped_disp = select(raw_disp, raw_disp * (max_cloth_sway / dlen), dlen > max_cloth_sway);
        // Project out inward displacement along the surface normal (zero cloth-body penetration!)
        let dn = dot(clamped_disp, wn);
        let safe_disp = clamped_disp - wn * min(dn + 0.0004, 0.0);
        world = world + safe_disp;
    }

    // 4. Compute exact 3D head-local anatomical coordinates (origin = bind-space eye midpoint,
    // normalized by head_h from HeroModelMeta in `job.head_origin`) before skinning so
    // facial zones/chromophores/stubble/AO stay 100% locked across all 115 Rocketbox avatars!
    let h_scale = select(0.22, job.head_origin.w, job.head_origin.w > 0.01);
    let h_center = select(vec3<f32>(0.0, 1.60, 0.04), job.head_origin.xyz, job.head_origin.w > 0.01);
    let head_local = (bind_pos - h_center) / max(h_scale, 0.10);

    // Pack output vertex attributes:
    //   out_flags bit 0 = HERO_VF_HD_UV, bit 1 = HERO_VF_CORNEA_SHELL,
    //   bit 2 = HERO_VF_HD_BODY, bit 3 = HERO_VF_HERO_CAST
    let mat_id = v.tag & 0xffffu;
    let out_flags = ((vflags >> 4u) & 7u) | (select(0u, 8u, (iflags & HERO_IFLAG_HERO_CAST) != 0u));
    let packed_tag = mat_id | ((role & 15u) << 16u) | ((out_flags & 15u) << 20u) | ((strand_id_u8 & 255u) << 24u);
    let out_layer_u32 = select(skin_hd_layer, body_hd_layer, (vflags & HERO_VFLAG_HD_BODY) != 0u);
    let hd_layer = select(0xffffu, out_layer_u32 & 0xffffu, out_layer_u32 != HERO_NO_INDEX);
    let hero_aux = (job.hero_slot & 0xffffu) | (hd_layer << 16u);

    var o: HeroSkinnedVertex;
    o.world_thick = vec4<f32>(world, thickness);
    o.normal_root = vec4<f32>(wn, select(root_to_tip, clamp(compression, -0.6, 0.6), portrait_skin));
    o.tangent_sign = vec4<f32>(wt, tan_sign);
    // Keep patterns anchored to the same rest coordinates as the crowd.
    // Preserve the existing local coordinates for ordinary claims, including
    // the standalone sentinel. Job.pad opts in the first walker too.
    // Both textile coordinates and fitted footwear are anchored to the
    // rest pose even when the registered actor occupies crowd slot zero.
    let authored = (job.pad & (1u | HERO_JOB_PORTRAIT)) != 0u;
    let use_bind = role == HERO_ROLE_CLOTH && (inst.mesh_slice.w != 0u || authored);
    o.head_local_ao = vec4<f32>(select(head_local, material_pos, use_bind), cavity_ao);
    // HeroPeopleFeatures::eye_chart is bit 14. Chart 156 reads its iris
    // from UV, leaving the former iris coordinates free. Preserve the side
    // in head_local.x and the original tangent for the sclera normal map.
    if (use_live && (job.pad & HERO_JOB_PORTRAIT) != 0u && (dispatch_info.baked.w & (1u << 14u)) != 0u
        && (role == 4u || role == 5u) && (vflags & 0xf0u) == 0x50u && u32(round(thickness * 255.0)) == 156u) {
        let r = sm_joint_rows(inst.rig_info.x, joints.x, job, true);
        let forward = sm_rotate_q(inst.rot, vec3<f32>(r[0].z, r[1].z, r[2].z));
        let right = sm_rotate_q(inst.rot, vec3<f32>(r[0].x, r[1].x, r[2].x));
        let horizontal = sm_globe_axis(right);
        o.head_local_ao = vec4<f32>(head_local.x, sm_globe_axis(forward), horizontal.y);
        o.normal_root.w = horizontal.x;
        if (body_hi != 0u) {
            // Paired heads have no separate lid shell. Project the posed globe
            // into the head frame so eye rotation cannot carry the shadow.
            let head = sm_joint_rows(inst.rig_info.x, 5u, job, true);
            let center = vec4f(h_center, 1.0);
            let delta = sp - vec3f(dot(head[0], center), dot(head[1], center), dot(head[2], center));
            let side = sign(head_local.x);
            let x = side * dot(delta, vec3f(head[0].x, head[1].x, head[2].x)) * 1000.0 - 34.0;
            let y = dot(delta, vec3f(head[0].y, head[1].y, head[2].y)) * 1000.0;
            // Projected margins in mm, measured on both eyes of the fitted
            // resident rig. The wide shape reverses 16% of the blink delta.
            let blink = sm_morph_weight_raw(job.hero_slot, select(24u, 23u, side > 0.0));
            let wide = sm_morph_weight_raw(job.hero_slot, select(36u, 35u, side > 0.0));
            let close = clamp(blink - 0.16 * wide, -0.16, 1.0);
            let upper = 3.5 + 0.065 * x - 0.031 * x * x;
            let lower = -6.46 - 0.075 * x + 0.020 * x * x;
            let seam = -6.1 + 0.016 * x * x;
            let margins = mix(vec2f(lower, upper), vec2f(seam), close);
            // The sign still identifies the eye. Interpolate the height
            // through the opening before clamping at the two banks.
            let height = (y - margins.x) / max(0.6, margins.y - margins.x);
            o.head_local_ao.x = side * (1.5 + clamp(height, -0.45, 1.45));
        }
    }
    o.uv = uv;
    o.packed_tag = packed_tag;
    o.hero_aux = hero_aux;
    hero_out[out_idx] = o;
}
