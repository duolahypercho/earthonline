// Dynamic screen-space motion vectors for LOD0 Hero NPCs (`people_hero.rs`,
// appended after `look::look_common_source()`).
//
// Drawn inside the `sky-velocity` pass (`Rg16Float`, read-only city depth,
// `GreaterEqual`, depth bias `{ constant: 4, slope_scale: 1.0, clamp: 0.0 }`).
// Reads current-frame world positions straight from `hero-skinned-vb` and
// reconstructs exact previous-frame world positions from `prev_instances`,
// `prev_morph_weights`, `prev_live_bones` (or `baked_bones`), and previous
// wind/cloth clock — emitting `(cur_uv - prev_uv)` using unjittered `skyu.vp`
// / `skyu.prev_vp` with exact 1:1 parity to `sky_velocity.wgsl` & `sky_resolve.wgsl`.
// Newly spawned / teleported / frame-0 heroes (`prev_rig.w == 0u`) set
// `prev_world = cur_world` so they emit pure camera motion with zero spawn smear.

const HERO_MORPH_WEIGHT_VECS: u32 = 17u; // 68 floats (67 ARKit+viseme weights + 1 pad)
const HERO_MAX_JOINTS: u32 = 128u;       // matches people_hero.rs HERO_MAX_JOINTS
const HERO_NO_INDEX: u32 = 0xffffffffu;

const HERO_IFLAG_MORPHS: u32 = 1u;
const HERO_IFLAG_HUMAN_DNA: u32 = 131072u;
const HERO_JOB_PORTRAIT: u32 = 1u << 30u;
const HERO_ROLE_CLOTH: u32 = 9u;

// Matches people_hero.rs::HeroVelParams (96 bytes, 16-byte aligned).
struct HeroVelParams {
    view_proj: mat4x4<f32>,
    // x = active_heroes, y = active_verts, z = morph_headers_len, w = first vertex of hero_extra, or HERO_NO_INDEX
    counts: vec4<u32>,
    // xyz = prev SF world wind vector (m/s), w = prev elapsed time (s) for DNA cloth sway
    prev_wind_time: vec4<f32>,
};

// Matches eo_agents::AgentVertex (32 bytes) & people_skin_morph.wgsl::RawAgentVertex.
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
struct HeroMorphDelta {
    shape_and_dx: u32, // lo16 = shape index (0..66), hi16 = f16 dx
    dy_dz: u32,        // lo16 = f16 dy, hi16 = f16 dz
    dnx_dny: u32,      // lo16 = f16 dnx, hi16 = f16 dny
    dnz_pad: u32,      // lo16 = f16 dnz, hi16 = optional f16 compression
};

// Matches people_hero.rs::HeroJob (64 bytes).
struct HeroJob {
    hero_slot: u32,
    src_base: u32,
    dst_base: u32,
    vert_count: u32,
    baked_skel: u32,
    baked_joints: u32,
    baked_frame: u32,
    pad: u32,
    head_origin: vec4<f32>,
    lid_fit: vec4<f32>,
};

// Matches people_hero.rs::HeroPrevInstance (64 bytes, 16-byte aligned).
struct HeroPrevInstance {
    // xyz = prev world position, w = prev scale
    pos_scale: vec4<f32>,
    // prev orientation quaternion (xyzw)
    rot: vec4<f32>,
    // x = prev_live_slot (0..63 or HERO_NO_INDEX), y = prev_morph_slot (0..63 or HERO_NO_INDEX),
    // z = prev_flags (rig_info.w), w = valid (1 = valid prev pose, 0 = first frame / spawn / teleport)
    prev_rig: vec4<u32>,
    // xyz = prev hair_dynamics inertia (m/s), w = prev_time_sec
    prev_dyn: vec4<f32>,
};

@group(0) @binding(0) var<uniform> vel_params: HeroVelParams;
@group(0) @binding(1) var<storage, read> base_verts: array<RawAgentVertex>;
@group(0) @binding(2) var<storage, read> hero_extra: array<HeroVertexExtra>;
@group(0) @binding(3) var<storage, read> morph_headers: array<HeroMorphHeader>;
@group(0) @binding(4) var<storage, read> morph_deltas: array<HeroMorphDelta>;
@group(0) @binding(5) var<storage, read> hero_jobs: array<HeroJob>;
@group(0) @binding(6) var<storage, read> baked_bones: array<vec4<f32>>;
@group(0) @binding(7) var<storage, read> prev_instances: array<HeroPrevInstance>;
@group(0) @binding(8) var<storage, read> prev_morph_weights: array<vec4<f32>>;
@group(0) @binding(9) var<storage, read> prev_live_bones: array<vec4<f32>>;

// Group 1: LookGpu::main_bind_group_layout() (look for look_common helpers + unjittered skyu.vp / skyu.prev_vp).
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(6) var<uniform> skyu: Sky;

struct HeroVelOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
};

fn hv_rotate_q(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

fn hv_unpack_snorm8x4(p: u32) -> vec4<f32> {
    let b0 = f32(bitcast<i32>(p << 24u) >> 24) / 127.0;
    let b1 = f32(bitcast<i32>((p >> 8u) << 24u) >> 24) / 127.0;
    let b2 = f32(bitcast<i32>((p >> 16u) << 24u) >> 24) / 127.0;
    let b3 = f32(bitcast<i32>(p) >> 24) / 127.0;
    return clamp(vec4<f32>(b0, b1, b2, b3), vec4<f32>(-1.0), vec4<f32>(1.0));
}

fn hv_unpack_u8x4(p: u32) -> vec4<u32> {
    return vec4<u32>(p & 255u, (p >> 8u) & 255u, (p >> 16u) & 255u, (p >> 24u) & 255u);
}

fn hv_unpack_unorm8x4(p: u32) -> vec4<f32> {
    return vec4<f32>(hv_unpack_u8x4(p)) / 255.0;
}

fn hv_prev_morph_weight_raw(morph_slot: u32, shape: u32) -> f32 {
    if (shape >= 67u) {
        return 0.0;
    }
    let idx = morph_slot * HERO_MORPH_WEIGHT_VECS + (shape >> 2u);
    if (idx >= arrayLength(&prev_morph_weights)) {
        return 0.0;
    }
    return prev_morph_weights[idx][shape & 3u];
}

// EOH2 keeps the existing 67 expression channels. A high-bit delta
// measures either a joint solve of two controls or a half-strength
// sample of one. Evaluate identically for current and previous poses.
fn hv_prev_morph_weight(morph_slot: u32, shape: u32) -> f32 {
    if (shape < 0x8000u) {
        return hv_prev_morph_weight_raw(morph_slot, shape);
    }
    let a = (shape >> 8u) & 0x7fu;
    let b = shape & 0xffu;
    let wa = clamp(hv_prev_morph_weight_raw(morph_slot, a), 0.0, 1.0);
    if (a == b) {
        return 4.0 * wa * (1.0 - wa);
    }
    return wa * clamp(hv_prev_morph_weight_raw(morph_slot, b), 0.0, 1.0);
}

fn hv_prev_joint_rows(live_slot: u32, joint: u32, job: HeroJob, use_live: bool) -> mat3x4<f32> {
    if (use_live && live_slot < 64u) {
        let j = min(joint, HERO_MAX_JOINTS - 1u);
        let at = (live_slot * HERO_MAX_JOINTS + j) * 3u;
        if (at + 2u < arrayLength(&prev_live_bones)) {
            return mat3x4<f32>(prev_live_bones[at], prev_live_bones[at + 1u], prev_live_bones[at + 2u]);
        }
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

fn hv_prev_world(cur_world: vec3<f32>, slot: u32, out_idx: u32) -> vec3<f32> {
    if (slot >= vel_params.counts.x || slot >= arrayLength(&hero_jobs) || slot >= arrayLength(&prev_instances)) {
        return cur_world;
    }
    let pi = prev_instances[slot];
    if (pi.prev_rig.w == 0u) {
        return cur_world;
    }
    let job = hero_jobs[slot];
    if (out_idx < job.dst_base) {
        return cur_world;
    }
    let local_vi = out_idx - job.dst_base;
    if (local_vi >= job.vert_count) {
        return cur_world;
    }
    let src_vi = job.src_base + local_vi;
    if (src_vi >= arrayLength(&base_verts)) {
        return cur_world;
    }

    let v = base_verts[src_vi];
    let prev_flags = pi.prev_rig.z;
    var pos = vec3<f32>(v.px, v.py, v.pz);
    let bind_pos = pos;

    var thickness = 0.72;
    var root_to_tip = 0.5;
    var hinge_radius = 0.0;
    var has_lock_tip = false;
    var role = (v.tag >> 24u) & 15u;
    var morph_vi = HERO_NO_INDEX;

    let extra_first = vel_params.counts.w;
    if (src_vi >= extra_first && src_vi - extra_first < arrayLength(&hero_extra)) {
        let ex = hero_extra[src_vi - extra_first];
        let attrs = hv_unpack_u8x4(ex.attrs_u8);
        has_lock_tip = (job.pad & HERO_JOB_LOCK_CLEARANCE) != 0u
            && lock_tip(attrs, v.joints_u8 & 255u, job.head_origin.w, job.head_origin.y - bind_pos.y);
        thickness = f32(attrs.x) / 255.0;
        root_to_tip = f32(attrs.y) / 255.0;
        if (attrs.w == 0x52u && attrs.x == 150u && (job.pad & HERO_JOB_PORTRAIT) != 0u) {
            hinge_radius = f32(attrs.y) * 0.0005;
        }
        let ex_role = attrs.w & 15u;
        if (ex_role != 0u) {
            role = ex_role;
        }
        morph_vi = ex.morph_vertex;
    }

    // Only hinge expansion and cloth contact need a previous normal.
    // The other vertices need just the morphed, skinned position.
    let cloth_sway = role == HERO_ROLE_CLOTH && (prev_flags & HERO_IFLAG_HUMAN_DNA) != 0u && root_to_tip > 0.01;
    let needs_normal = hinge_radius > 0.0 || cloth_sway;
    var nrm = vec3<f32>(0.0);
    if (needs_normal) {
        let n_raw = hv_unpack_snorm8x4(v.normal_snorm8).xyz;
        nrm = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_raw), dot(n_raw, n_raw) > 1e-8);
    }

    // 1. Previous-frame sparse fp16 ARKit + Viseme morph evaluation (1:1 with people_skin_morph.wgsl).
    let prev_morph_slot = pi.prev_rig.y;
    if ((prev_flags & HERO_IFLAG_MORPHS) != 0u
        && prev_morph_slot < 64u
        && morph_vi < vel_params.counts.z
        && morph_vi < arrayLength(&morph_headers))
    {
        let hdr = morph_headers[morph_vi];
        let end = min(hdr.delta_offset + hdr.delta_count, arrayLength(&morph_deltas));
        var dp = vec3<f32>(0.0);
        var dn = vec3<f32>(0.0);
        for (var di = hdr.delta_offset; di < end; di = di + 1u) {
            let d = morph_deltas[di];
            let shape = d.shape_and_dx & 0xffffu;
            let w = hv_prev_morph_weight(prev_morph_slot, shape);
            if (abs(w) > 1e-4) {
                let dx = unpack2x16float(d.shape_and_dx).y;
                let dyz = unpack2x16float(d.dy_dz);
                dp = dp + w * vec3<f32>(dx, dyz.x, dyz.y);
                if (needs_normal) {
                    let dnxy = unpack2x16float(d.dnx_dny);
                    let dnz = unpack2x16float(d.dnz_pad).x;
                    dn = dn + w * vec3<f32>(dnxy.x, dnxy.y, dnz);
                }
            }
        }
        pos = pos + dp;
        if (needs_normal) {
            let n_m = nrm + dn;
            if (dot(n_m, n_m) > 1e-6) {
                nrm = normalize(n_m);
            }
        }
    }

    if (job.lid_fit.y > 0.0) {
        let part = (v.tag >> 16u) & 255u;
        if ((part >= 1u && part <= 3u) || part == 7u || part == 8u) {
            let local = bind_pos - job.head_origin.xyz + vec3f(0.0, 1.60, 0.04);
            let blink = hv_prev_morph_weight_raw(prev_morph_slot, select(24u, 23u, local.x > 0.0));
            pos += generated_lid_delta(local, part, job.lid_fit, blink);
        }
    }

    // 2. Previous-frame 4-bone linear blend skinning from prev live palette (or baked fallback).
    let joints = hv_unpack_u8x4(v.joints_u8);
    let weights = hv_unpack_unorm8x4(v.weights_unorm8);
    let w_sum = weights.x + weights.y + weights.z + weights.w;
    let prev_live_slot = pi.prev_rig.x;
    let use_live = prev_live_slot < 64u;

    var sp = pos;
    var sn = nrm;
    if (w_sum > 1e-4) {
        let inv_w = 1.0 / w_sum;
        let p4 = vec4<f32>(pos, 1.0);
        let n4 = vec4<f32>(nrm, 0.0);
        sp = vec3<f32>(0.0);
        sn = vec3<f32>(0.0);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let wk = weights[k] * inv_w;
            if (wk > 0.0) {
                let r = hv_prev_joint_rows(prev_live_slot, joints[k], job, use_live);
                sp = sp + wk * vec3<f32>(dot(r[0], p4), dot(r[1], p4), dot(r[2], p4));
                if (needs_normal) {
                    sn = sn + wk * vec3<f32>(dot(r[0], n4), dot(r[1], n4), dot(r[2], n4));
                }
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
        let torso = hv_prev_joint_rows(prev_live_slot, 3u, job, use_live);
        sp = lock_clearance(bind_pos, sp, job.head_origin, torso);
    }

    // 3. Transform into previous-frame world space.
    let scale = max(pi.pos_scale.w, 1e-4);
    var pw = pi.pos_scale.xyz + hv_rotate_q(pi.rot, sp * scale);

    // 3b. Unified DNA secondary cloth sway at previous-frame wind/time & inertia (1:1 with people_skin_morph.wgsl).
    if (cloth_sway) {
        var wn = hv_rotate_q(pi.rot, sn);
        wn = select(vec3<f32>(0.0, 1.0, 0.0), normalize(wn), dot(wn, wn) > 1e-8);
        let cloth_flex = clamp(root_to_tip, 0.0, 1.0);
        let cloth_stiff = clamp(thickness, 0.05, 1.0);
        let wind = vel_params.prev_wind_time.xyz;
        let t_sec = vel_params.prev_wind_time.w;
        let phase = t_sec * 3.1 + pw.x * 2.4 + pw.z * 2.1 + bind_pos.y * 4.5;
        let flutter = 0.55 + 0.35 * sin(phase) + 0.15 * cos(phase * 1.67 + 0.9);
        let sway_w = cloth_flex * cloth_flex * (1.0 - 0.65 * cloth_stiff);
        let wind_disp = vec3<f32>(wind.x, -0.08 * length(wind.xz), wind.z) * (0.0022 * flutter);
        let inertia_disp = -pi.prev_dyn.xyz * 0.014;
        let raw_disp = (wind_disp + inertia_disp) * sway_w;
        let dlen = length(raw_disp);
        let max_cloth_sway = 0.018;
        let clamped_disp = select(raw_disp, raw_disp * (max_cloth_sway / dlen), dlen > max_cloth_sway);
        let dn = dot(clamped_disp, wn);
        let safe_disp = clamped_disp - wn * min(dn + 0.0004, 0.0);
        pw = pw + safe_disp;
    }

    return pw;
}

@vertex
fn hero_vel_vs(
    @location(0) world_thick: vec4<f32>,
    @location(6) hero_aux: u32,
    @builtin(vertex_index) out_idx: u32,
) -> HeroVelOut {
    let cur_world = world_thick.xyz;
    let slot = hero_aux & 0xffffu;
    let prev_world = hv_prev_world(cur_world, slot, out_idx);

    var out: HeroVelOut;
    // Jittered VP for exact reverse-Z depth agreement with city_pass; unjittered skyu.vp/prev_vp for MVs.
    out.clip = vel_params.view_proj * vec4<f32>(cur_world, 1.0);
    out.cur = skyu.vp * vec4<f32>(cur_world, 1.0);
    out.prev = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
    return out;
}

@fragment
fn hero_vel_fs(in: HeroVelOut) -> @location(0) vec4<f32> {
    let cw = select(1.0, in.cur.w, abs(in.cur.w) > 1e-4);
    let pw = select(1.0, in.prev.w, abs(in.prev.w) > 1e-4);
    let c = in.cur.xy / cw;
    let p = in.prev.xy / pw;
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}
