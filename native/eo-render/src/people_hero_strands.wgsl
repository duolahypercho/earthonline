// True Metal GPU 3D Strand Hair Renderer (`people_strands.rs`, `--strand-hair`).
// The measured tangent, hair material and environment response adapt UE
// 5.9.0-release HairStrandsTangent.usf and HairStrandsEnvironmentLighting.usf
// under Engine/Shaders/Private/HairStrands, revision
// 3eff67728f3af055923319b71972e86b39cc77bd, and M_hair_unified.
// Modified Code. Copyright Epic Games, Inc. All Rights Reserved.
// See THIRD_PARTY_NOTICES.md and ../../eo-agents/LICENSES/UnrealEngine-5.9.txt.
//
// Preprocessed via `#ifdef_sim`, `#ifdef_dom`, and `#ifdef_draw` so each pipeline stays
// compact and compiles cleanly on Apple Metal without IR pressure:
//   1. `sim`  (`strand_sim_cs`): skins every strand's root from live morphed/skinned LOD0
//      `hero_out` triangle `(p0, p1, p2)` + barycentrics `(bary_u, bary_v)` (inheriting 100%
//      of the facial rig, 67 ARKit expressions & 4-bone live joint skinning!), integrates
//      damped spring inertia + SF breeze sway with teleport-snap & head-sphere collision guard.
//   2. `dom`  (`strand_dom_depth_vs`, `strand_dom_accum_vs/fs`): renders a compact `256x256`
//      4-layer Deep Opacity Map from the key/sun light for soft volumetric hair-on-hair and
//      hair-on-forehead self-shadowing (zero painted helmet shadows!).
//   3. `draw` (`strand_draw_vs`, `strand_core_fs`, `strand_fringe_fs`): camera-facing tapered
//      micro-ribbons (`>= 1.1 px` AA width + physical coverage compensation), full Marschner
//      `R / TT / TRT` + Dual-Scattering + DOM transmittance + strictly energy-conserving night
//      shading!

// Shared GPU structs (all 16-byte aligned, matching `people_strands.rs`).
struct EoHairStrand {
    tri_idx: u32,
    bary_u: f32,
    bary_v: f32,
    root_radius: f32,
    tip_radius: f32,
    stiffness: f32,
    clump_seed_mel: u32,
    lod_priority: f32,
};

// One live simulated control vertex (32 bytes).
struct StrandLiveVert {
    // xyz = world position, w = world strand radius (m, LOD-mass compensated)
    pos_r: vec4<f32>,
    // xyz = unit strand tangent (root -> tip), w = normalized t in [0..1]
    tan_t: vec4<f32>,
};

// One active groom instance attached to one LOD0 hero slot (64 bytes).
struct StrandJob {
    hero_slot: u32,
    hero_dst_base: u32,
    face_first_index: u32,
    src_strand_base: u32,
    src_vert_base: u32,
    dst_vert_base: u32,
    active_strands: u32,
    verts_per_strand: u32,
    // x = kind (0=scalp,1=brow,2=lash,3=stubble,4=beard), y = radius_lod_scale, z = wetness, w = dist_m
    params: vec4<f32>,
    // rgb = linear hair base color, a = tint strength (0 = use groom default)
    color_tint: vec4<f32>,
};

#ifdef_sim
struct StrandSimUniform {
    // x = job_count, y = total_active_strands, z = frame_index, w = reset_snap (1 on cut)
    counts: vec4<u32>,
    // x = wind_x, y = wind_z, z = gust, w = time_sec
    wind_time: vec4<f32>,
    // x = dt_sec, y = damping, z = gravity_m, w = pad
    phys: vec4<f32>,
};

struct HeroInstanceSim {
    pos_scale: vec4<f32>,
    rot: vec4<f32>,
    mesh_slice: vec4<u32>,
    rig_info: vec4<u32>,
    physiology: vec4<f32>,
    eye_target: vec4<f32>,
    hair_dynamics: vec4<f32>,
    hair_tint: vec4<f32>,
};

struct HeroSkinnedVertSim {
    world_thick: vec4<f32>,
    normal_root: vec4<f32>,
    tangent_sign: vec4<f32>,
    head_local_ao: vec4<f32>,
    uv: vec2<f32>,
    packed_tag: u32,
    hero_aux: u32,
};

@group(0) @binding(0) var<uniform> sim: StrandSimUniform;
@group(0) @binding(1) var<storage, read> jobs: array<StrandJob>;
@group(0) @binding(2) var<storage, read> strands: array<EoHairStrand>;
// Packed f16x4 static control vertices (8 bytes/vert: .x = (dx, dy), .y = (dz, t)) -> 2x VRAM/BW savings!
@group(0) @binding(3) var<storage, read> control_verts: array<vec2<u32>>;
@group(0) @binding(4) var<storage, read> hero_out: array<HeroSkinnedVertSim>;
@group(0) @binding(5) var<storage, read> ag_indices: array<u32>;
@group(0) @binding(6) var<storage, read> hero_instances: array<HeroInstanceSim>;
@group(0) @binding(7) var<storage, read_write> live_verts: array<StrandLiveVert>;
@group(0) @binding(8) var<storage, read_write> prev_pos: array<vec4<f32>>;

@compute @workgroup_size(64)
fn strand_sim_cs(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g_strand = gid.x;
    if (g_strand >= sim.counts.y) {
        return;
    }

    // Locate owning job (<= 256 active strand jobs)
    let jc = sim.counts.x;
    var acc_s = 0u;
    var found = false;
    var job: StrandJob;
    var local_s = 0u;
    for (var ji = 0u; ji < jc; ji = ji + 1u) {
        let cand = jobs[ji];
        if (g_strand >= acc_s && g_strand < acc_s + cand.active_strands) {
            job = cand;
            local_s = g_strand - acc_s;
            found = true;
            break;
        }
        acc_s = acc_s + cand.active_strands;
    }
    if (!found || job.verts_per_strand < 2u) {
        return;
    }

    let st = strands[job.src_strand_base + local_s];
    let inst = hero_instances[job.hero_slot];
    let scale = max(inst.pos_scale.w, 0.25);

    // Exact #207 root triangle orthonormal frame from live morphed/skinned LOD0 `dna_face_skin`!
    let idx_base = job.face_first_index + st.tri_idx * 3u;
    let max_idx = arrayLength(&ag_indices);
    let max_hv = arrayLength(&hero_out);
    if (idx_base + 2u >= max_idx) {
        return;
    }
    let i0 = min(job.hero_dst_base + ag_indices[idx_base], max_hv - 1u);
    let i1 = min(job.hero_dst_base + ag_indices[idx_base + 1u], max_hv - 1u);
    let i2 = min(job.hero_dst_base + ag_indices[idx_base + 2u], max_hv - 1u);
    let p0 = hero_out[i0].world_thick.xyz;
    let p1 = hero_out[i1].world_thick.xyz;
    let p2 = hero_out[i2].world_thick.xyz;

    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let n_raw = cross(e1, e2);
    let n_tri = select(vec3<f32>(0.0, 1.0, 0.0), normalize(n_raw), dot(n_raw, n_raw) > 1e-12);
    let t_tri = select(vec3<f32>(1.0, 0.0, 0.0), normalize(e1), dot(e1, e1) > 1e-12);
    let b_tri = cross(n_tri, t_tri);
    let w2 = 1.0 - st.bary_u - st.bary_v;
    let root = p0 * st.bary_u + p1 * st.bary_v + p2 * w2;

    let vps = min(job.verts_per_strand, 16u);
    let dst_base = job.dst_vert_base + local_s * vps;
    let src_base = job.src_vert_base + local_s * vps;
    if (dst_base + vps > arrayLength(&live_verts)) {
        return;
    }

    // Teleport / cut / first-frame snap guard: ZERO spring explosion on camera cut or teleport!
    // Layout of `prev_pos` per strand:
    //   - `k == 0`: `vec4(prev_root_world, 1.0)` (exact root velocity + cut/teleport detection)
    //   - `k >= 1`: `vec4(prev_sway_offset_from_rest, 1.0)` (relative to moving skull frame ->
    //               0.000 mm walking/sprinting/head-turn scalp detachment!)
    let prev_root = prev_pos[dst_base];
    let snap = sim.counts.w != 0u
        || prev_root.w < 0.5
        || distance(prev_root.xyz, root) > 0.35
        || !all(prev_root == prev_root);

    let seed_u = f32((st.clump_seed_mel >> 16u) & 255u) / 255.0;
    let dt = clamp(sim.phys.x, 0.001, 0.05);
    let follow = clamp(1.0 - exp(-dt * max(sim.phys.y, 10.0)), 0.18, 0.94);
    let stiff = clamp(st.stiffness, 0.0, 1.0);
    let kind = u32(round(job.params.x));
    let can_sway = kind == 0u || (kind == 4u && stiff < 0.85);
    let rad_scale = max(job.params.y, 1.0) * scale;

    let root_delta = select(root - prev_root.xyz, vec3<f32>(0.0), snap);
    let root_vel = clamp(root_delta / dt, vec3<f32>(-3.0), vec3<f32>(3.0));
    let wind_xz = sim.wind_time.xy;
    let gust = 1.0 + 0.45 * sim.wind_time.z;
    let phase = sim.wind_time.w * (2.4 + 0.9 * seed_u) + root.x * 2.1 + root.z * 1.9 + seed_u * 6.28318;
    let flutter = 0.55 + 0.45 * sin(phase) + 0.22 * cos(phase * 1.67 + 0.9);
    let wind_vec = vec3<f32>(wind_xz.x, -0.14 * length(wind_xz), wind_xz.y) * (0.0038 * gust * flutter);
    let inertia_vec = -(inst.hair_dynamics.xyz + root_vel * 0.32) * 0.0075;

    // Conservative head-center sphere guard so flowing strands never clip inside skull!
    let head_c = inst.pos_scale.xyz + vec3<f32>(0.0, 1.58 * scale, 0.0);
    let head_r = 0.088 * scale;

    var cur_p: array<vec3<f32>, 16>;
    var cur_r: array<f32, 16>;
    var cur_t: array<f32, 16>;

    var prev_rest = root;
    for (var k = 0u; k < vps; k = k + 1u) {
        let cv_p = control_verts[src_base + k];
        let cv = vec4<f32>(unpack2x16float(cv_p.x), unpack2x16float(cv_p.y));
        // The measured EOHR profile stores local metres and radius in mm.
        // Other grooms still use normalized arc length in w.
        let measured = job.color_tint.w < 0.0;
        let t = select(clamp(cv.w, 0.0, 1.0), f32(k) / f32(vps - 1u), measured);
        let rest = root + scale * (cv.x * t_tri + cv.y * b_tri + cv.z * n_tri);
        let rad = select(max(mix(st.root_radius, st.tip_radius, pow(t, 1.25)) * rad_scale, 1.5e-5),
                         cv.w * 0.001 * scale * max(-job.color_tint.w, 1.0), measured);
        cur_r[k] = rad;
        cur_t[k] = t;

        if (k == 0u || !can_sway || snap || (measured && stiff >= 1.0)) {
            cur_p[k] = rest;
            prev_pos[dst_base + k] = select(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec4<f32>(root, 1.0), k == 0u);
        } else {
            // Keep roots & upper mids locked tight (`t^2`), allowing subtle physical tip breeze/bounce (`<= 18 mm`).
            let flex = (1.0 - stiff) * t * t;
            let disp_raw = (wind_vec + inertia_vec) * flex;
            let dlen = length(disp_raw);
            let max_d = 0.018 * scale;
            let disp = select(disp_raw, disp_raw * (max_d / dlen), dlen > max_d);

            let prev_off_raw = prev_pos[dst_base + k].xyz;
            let prev_off = select(vec3<f32>(0.0), clamp(prev_off_raw, vec3<f32>(-max_d), vec3<f32>(max_d)), all(prev_off_raw == prev_off_raw));
            let cur_off = mix(prev_off, disp, follow);
            var p = rest + cur_off;

            // Preserve exact segment length to prevent rubber-band stretching!
            let seg_len = max(distance(rest, prev_rest), 1e-4);
            let from_parent = p - cur_p[k - 1u];
            let fl = length(from_parent);
            if (fl > 1e-5) {
                p = cur_p[k - 1u] + from_parent * (seg_len / fl);
            } else {
                p = rest;
            }
            // Push cleanly outside conservative cranial core sphere if a deep sway clips inward
            let to_hc = p - head_c;
            let hdist = length(to_hc);
            let rest_hdist = length(rest - head_c);
            if (rest_hdist >= head_r && hdist < head_r && hdist > 1e-4) {
                p = head_c + to_hc * (head_r / hdist);
            }
            cur_p[k] = p;
            prev_pos[dst_base + k] = vec4<f32>(p - rest, 1.0);
        }
        prev_rest = rest;
    }

    // Write live world positions & smooth central-difference unit strand tangents
    for (var k = 0u; k < vps; k = k + 1u) {
        let p_a = cur_p[select(k - 1u, 0u, k == 0u)];
        let p_b = cur_p[min(k + 1u, vps - 1u)];
        var td = p_b - p_a;
        if (job.color_tint.w < 0.0) {
            // HairStrandsTangent MainCS. Knot spacing is adaptive. Average
            // unit segment directions so long chords do not turn the glint.
            let a = cur_p[k] - p_a;
            let b = p_b - cur_p[k];
            let bisector = a * inverseSqrt(max(dot(a, a), 1e-16))
                         + b * inverseSqrt(max(dot(b, b), 1e-16));
            if (dot(bisector, bisector) > 1e-8) { td = bisector; }
        }
        let tan = select(n_tri, normalize(td), dot(td, td) > 1e-10);
        var o: StrandLiveVert;
        o.pos_r = vec4<f32>(cur_p[k], cur_r[k]);
        o.tan_t = vec4<f32>(tan, cur_t[k]);
        live_verts[dst_base + k] = o;
    }
}
#endif_sim

#ifdef_dom
// ---- Compact 256x256 4-Layer Deep Opacity Map (DOM) Pass ----
// Deep Opacity Map uniform (96 bytes, matches `people_hero_common.wgsl`).
struct HeroStrandDomUniform {
    light_vp: mat4x4<f32>,
    // x = depth_span_m (light far - near), y = sigma_hair, z = active (1/0), w = texel_size
    params: vec4<f32>,
    // xyz = cluster center, w = cluster radius
    bounds: vec4<f32>,
};
@group(0) @binding(0) var<uniform> dom_u: HeroStrandDomUniform;
@group(0) @binding(1) var<storage, read> dom_jobs: array<StrandJob>;
@group(0) @binding(2) var<storage, read> dom_live: array<StrandLiveVert>;
@group(0) @binding(3) var dom_depth_tex: texture_depth_2d;

struct DomVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) light_z: f32,
    @location(1) edge_x: f32,
    @location(2) density: f32,
};

fn dom_strand_vertex(vi: u32, job_idx: u32, stride: u32) -> DomVertOut {
    let job = dom_jobs[job_idx];
    let vps = max(job.verts_per_strand, 2u);
    let segs = vps - 1u;
    let quad_idx = vi / 6u;
    let corner = vi % 6u;
    let s_idx = (quad_idx / segs) * stride;
    let seg = quad_idx % segs;

    var out: DomVertOut;
    out.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.light_z = 0.0;
    out.edge_x = 0.0;
    out.density = 0.0;
    if (s_idx >= job.active_strands) {
        return out;
    }

    // Quad corner layout: 0=(0,-1), 1=(0,+1), 2=(1,-1), 3=(1,-1), 4=(0,+1), 5=(1,+1)
    let is_end = select(0u, 1u, corner == 2u || corner == 3u || corner == 5u);
    let side_s = select(-1.0, 1.0, corner == 1u || corner == 4u || corner == 5u);
    let v_idx = job.dst_vert_base + s_idx * vps + seg + is_end;
    let lv = dom_live[v_idx];

    let clip_c = dom_u.light_vp * vec4<f32>(lv.pos_r.xyz, 1.0);
    let clip_t = dom_u.light_vp * vec4<f32>(lv.pos_r.xyz + lv.tan_t.xyz * 0.01, 1.0);
    let d_ndc = (clip_t.xy / max(abs(clip_t.w), 1e-5)) - (clip_c.xy / max(abs(clip_c.w), 1e-5));
    let dl = length(d_ndc);
    let perp = select(vec2<f32>(1.0, 0.0), vec2<f32>(-d_ndc.y, d_ndc.x) / dl, dl > 1e-6);

    // Ensure >= 1.1 DOM texel width so every thin strand contributes smoothly without aliasing
    let min_ndc_r = dom_u.params.w * 1.15;
    let world_ndc_r = lv.pos_r.w / max(dom_u.bounds.w, 0.5);
    let r_ndc = max(world_ndc_r, min_ndc_r);
    let cov = clamp(world_ndc_r / max(r_ndc, 1e-6), select(0.12, 0.0, job.color_tint.w < 0.0), 1.0);

    out.clip = vec4<f32>(clip_c.xy + perp * (side_s * r_ndc * clip_c.w), clip_c.z, clip_c.w);
    out.light_z = clamp(clip_c.z / max(clip_c.w, 1e-5), 0.0, 1.0);
    out.edge_x = side_s;
    out.density = cov * f32(stride) * 0.42;
    return out;
}

@vertex
fn strand_dom_depth_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ji: u32) -> @builtin(position) vec4<f32> {
    return dom_strand_vertex(vi, ji, 2u).clip;
}

@vertex
fn strand_dom_accum_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ji: u32) -> DomVertOut {
    return dom_strand_vertex(vi, ji, 2u);
}

@fragment
fn strand_dom_accum_fs(in: DomVertOut) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(dom_depth_tex));
    let px = clamp(vec2<i32>(in.clip.xy), vec2<i32>(0), dims - vec2<i32>(1));
    let z_front = textureLoad(dom_depth_tex, px, 0);
    let dz_m = max((in.light_z - z_front) * dom_u.params.x, 0.0);
    let edge = 1.0 - smoothstep(0.55, 1.0, abs(in.edge_x));
    let tau = in.density * edge;

    // Accumulate into 4 overlapping depth slabs behind `z_front`:
    // R: 0..4.5 cm, G: 4.5..11 cm, B: 11..22 cm, A: 22..44 cm
    let w0 = select(0.0, 1.0, dz_m <= 0.045);
    let w1 = select(0.0, 1.0, dz_m > 0.045 && dz_m <= 0.11);
    let w2 = select(0.0, 1.0, dz_m > 0.11 && dz_m <= 0.22);
    let w3 = select(0.0, 1.0, dz_m > 0.22 && dz_m <= 0.44);
    return vec4<f32>(w0, w1, w2, w3) * tau;
}
#endif_dom

#ifdef_draw
// ---- Camera-Facing Tapered Micro-Ribbon Marschner Draw Pass ----
// Prepended with `look_common.wgsl`, `sky_common.wgsl`, feature constants, and `people_hero_common.wgsl`
// (Group 0 = hero common resources including `h_strand_dom`, `h_strand_dom_u`; Group 1 = Look/Sky;
//  Group 2 = live strand buffers!).

@group(2) @binding(0) var<storage, read> sd_jobs: array<StrandJob>;
@group(2) @binding(1) var<storage, read> sd_strands: array<EoHairStrand>;
@group(2) @binding(2) var<storage, read> sd_live: array<StrandLiveVert>;

struct StrandDrawUniform {
    // xy = applied temporal offset in NDC, z = focal_px_y, w = core_alpha_cutoff
    screen: vec4<f32>,
};
@group(2) @binding(3) var<uniform> sd_u: StrandDrawUniform;

struct StrandVertOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_t: vec4<f32>,   // xyz = world pos, w = root_to_tip [0..1]
    @location(1) tan_edge: vec4<f32>,  // xyz = unit strand tangent, w = edge_x [-1..+1]
    @location(2) color_cov: vec4<f32>, // rgb = strand albedo, a = pixel AA coverage
    @location(3) @interpolate(flat) smeta: vec4<u32>, // slot, kind, clump_seed_mel or measured optics, wet_u16
};

const STRAND_ALPHA_R: f32 = -0.0908;
const STRAND_ALPHA_TT: f32 = 0.0454;
const STRAND_ALPHA_TRT: f32 = 0.1361;
const STRAND_CORE_CUT: f32 = 0.28;

fn sdr_gauss(x: f32, beta: f32) -> f32 {
    let b = max(beta, 0.038);
    return exp(-(x * x) / (2.0 * b * b)) / (2.5066283 * b);
}

fn sdr_fresnel(cos_t: f32) -> f32 {
    let f0 = 0.0465;
    let m = clamp(1.0 - cos_t, 0.0, 1.0);
    let m2 = m * m;
    return f0 + (1.0 - f0) * (m2 * m2 * m);
}

fn sdr_marschner(
    t: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    l: vec3<f32>,
    albedo: vec3<f32>,
    beta_r: f32,
    shift: f32,
    tt_scale: f32,
) -> vec3<f32> {
    let sin_ti = clamp(dot(l, t), -0.995, 0.995);
    let sin_to = clamp(dot(v, t), -0.995, 0.995);
    let ti = asin(sin_ti);
    let to = asin(sin_to);
    let theta_h = 0.5 * (ti + to);
    let theta_d = 0.5 * (to - ti);
    let cos_d = max(cos(theta_d), 0.05);
    let inv_cos2 = 1.0 / max(cos_d * cos_d, 0.08);

    let l_perp = l - t * sin_ti;
    let v_perp = v - t * sin_to;
    let lp2 = dot(l_perp, l_perp);
    let vp2 = dot(v_perp, v_perp);
    let cos_phi = select(0.0, clamp(dot(l_perp, v_perp) * inverseSqrt(lp2 * vp2), -1.0, 1.0), lp2 > 1e-6 && vp2 > 1e-6);

    let fres_r = sdr_fresnel(cos_d * sqrt(clamp(0.5 * (1.0 + cos_phi), 0.0, 1.0)));
    let fres_tt = sdr_fresnel(cos_d * sqrt(clamp(0.5 * (1.0 - cos_phi), 0.0, 1.0)));
    let fres_trt = sdr_fresnel(clamp(cos_d * 0.85, 0.0, 1.0));
    let col = clamp(albedo, vec3<f32>(0.014), vec3<f32>(0.95));
    let c_lum = dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
    // Subtle melanin cuticle tint on dark hair prevents uncolored frosty grey sheen at night!
    let r_tint = mix(vec3<f32>(1.0), clamp(col / max(c_lum, 0.03), vec3<f32>(0.55), vec3<f32>(1.25)), mix(0.40, 0.12, smoothstep(0.03, 0.30, c_lum)));

    let m_r = sdr_gauss(theta_h - (STRAND_ALPHA_R + shift), beta_r);
    let n_r = 0.25 * sqrt(clamp(0.5 * (1.0 + cos_phi), 0.0, 1.0));
    let lobe_r = r_tint * (fres_r * m_r * n_r * 0.26);

    let m_tt = sdr_gauss(theta_h - (STRAND_ALPHA_TT - shift * 0.5), beta_r * 0.78);
    let phi_back = acos(clamp(-cos_phi, -1.0, 1.0));
    let n_tt = exp(-(phi_back * phi_back) / 0.42) * 0.52;
    let a_tt = pow(col, vec3<f32>(0.55));
    let t_fres_tt = (1.0 - fres_tt) * (1.0 - fres_tt);
    let lobe_tt = a_tt * (t_fres_tt * m_tt * n_tt * 0.54 * tt_scale);

    let m_trt = sdr_gauss(theta_h - (STRAND_ALPHA_TRT + shift * 1.2), beta_r * 1.95);
    let n_trt = 0.22 + 0.30 * exp(-pow(cos_phi - 0.65, 2.0) / 0.28);
    let t_fres_trt = (1.0 - fres_trt) * (1.0 - fres_trt) * fres_trt;
    let a_trt = pow(col, vec3<f32>(1.15)) * t_fres_trt;
    let lobe_trt = a_trt * (m_trt * n_trt * 1.55);

    let single_raw = (lobe_r + lobe_tt + lobe_trt) * min(inv_cos2, 1.35);
    let single = single_raw / (vec3<f32>(1.0) + single_raw * 0.48);

    let wrap_nl = clamp(dot(n, l) * 0.5 + 0.5, 0.0, 1.0);
    let k_ms = clamp(0.56 + 0.54 * pow(max(c_lum, 1e-4), 0.40), 0.56, 1.04);
    let multi = (col * k_ms / HERO_PI) * (0.28 + 0.72 * wrap_nl);
    return max(single + multi, vec3<f32>(0.0));
}

@vertex
fn strand_draw_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ji: u32) -> StrandVertOut {
    return strand_vertex(vi, ji, false);
}

@vertex
fn strand_resolved_vs(@builtin(vertex_index) vi: u32, @builtin(instance_index) ji: u32) -> StrandVertOut {
    return strand_vertex(vi, ji, true);
}

@vertex
fn strand_ordered_vs(@builtin(vertex_index) vi: u32, @location(0) section: u32) -> StrandVertOut {
    let key = section & 0xffffffu;
    let part = key & 3u;
    // 15 segments per curve, in blocks of 4, 4, 4 and 3. Suppress
    // the spare quad before reading a control on the following curve.
    if (part == 3u && vi >= 18u) {
        var empty: StrandVertOut;
        empty.clip = vec4<f32>(2., 2., 0., 1.);
        return empty;
    }
    let first = (key >> 2u) * 15u + part * 4u;
    return strand_vertex(first * 6u + vi, section >> 24u, true);
}

fn strand_vertex(vi: u32, ji: u32, resolved: bool) -> StrandVertOut {
    let job = sd_jobs[ji];
    let vps = max(job.verts_per_strand, 2u);
    let segs = vps - 1u;
    let quad_idx = vi / 6u;
    let corner = vi % 6u;
    let s_idx = quad_idx / segs;
    let seg = quad_idx % segs;

    var out: StrandVertOut;
    out.clip = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    out.world_t = vec4<f32>(0.0);
    out.tan_edge = vec4<f32>(0.0, -1.0, 0.0, 0.0);
    out.color_cov = vec4<f32>(0.0);
    out.smeta = vec4<u32>(0u);
    if (s_idx >= job.active_strands) {
        return out;
    }

    let is_end = select(0u, 1u, corner == 2u || corner == 3u || corner == 5u);
    let side_s = select(-1.0, 1.0, corner == 1u || corner == 4u || corner == 5u);
    let lv = sd_live[job.dst_vert_base + s_idx * vps + seg + is_end];
    let st = sd_strands[job.src_strand_base + s_idx];
    let world_c = lv.pos_r.xyz;
    let tan = lv.tan_t.xyz;
    let t_along = lv.tan_t.w;

    let to_cam = hframe.cam_pos.xyz - world_c;
    let dist = max(length(to_cam), 0.05);
    let v_dir = to_cam / dist;
    let side_raw = cross(v_dir, tan);
    let side = select(vec3<f32>(1.0, 0.0, 0.0), normalize(side_raw), dot(side_raw, side_raw) > 1e-8);

    // Support true fine physical strand radii (`0.18-0.24 mm` scalp, `0.04-0.11 mm` brows/lashes/stubble):
    // keep scalp/beard strands opaque-core friendly (`STRAND_CORE_CUT = 0.28`) while letting gossamer
    // eyelashes, eyebrows, and fine stubble stay genuinely sub-pixel delicate with zero yarn inflation!
    let kind = u32(round(job.params.x));
    let is_fine_facial = kind == 1u || kind == 2u || kind == 3u;
    let px_r_true = lv.pos_r.w * sd_u.screen.z / dist;
    let px_r_min = select(0.54, 0.40, is_fine_facial);
    // Expand only the support by half a pixel for a unit box filter.
    let measured = job.color_tint.w < 0.0;
    let px_r = select(max(px_r_true, px_r_min), px_r_true + 0.5, measured);
    let r_world = px_r * dist / max(sd_u.screen.z, 1.0);
    let ratio = clamp(px_r_true / max(px_r, 1e-5), 0.0, 1.0);
    let cov = select(clamp(pow(ratio, 0.72), 0.32, 1.0), clamp(ratio, 0.06, 1.0), is_fine_facial);

    let world = world_c + side * (side_s * r_world);

    // Per-strand melanin & hue variation + subtle root darkening
    let seed_f = f32((st.clump_seed_mel >> 16u) & 255u) / 255.0;
    let mel_var = (f32((st.clump_seed_mel >> 24u) & 255u) - 128.0) / 128.0;
    let base_col = job.color_tint.rgb;
    let root_grad = mix(0.76, 1.06, smoothstep(0.0, 0.68, t_along));
    let var_mul = clamp(1.0 + mel_var * 0.22 + (seed_f - 0.5) * 0.14, 0.68, 1.32);
    let hue_v = mix(vec3<f32>(0.94, 0.97, 1.03), vec3<f32>(1.06, 0.98, 0.91), seed_f);
    let wet = clamp(job.params.z, 0.0, 1.0);
    let col = clamp(base_col * root_grad * var_mul * hue_v * mix(1.0, 0.66, wet), vec3<f32>(0.016, 0.014, 0.012), vec3<f32>(0.94));

    out.clip = zstab_project(world, hframe.view_proj, look.view_proj_rel, hframe.cam_pos.xyz, false, 8u, 0u);
    if (resolved) {
        // Remove only the sample added to the lens by Renderer::update.
        // The sky matrix may be absent or from a previous weather mode.
        // Keep the camera's own lens shift and the opaque depth.
        out.clip = vec4<f32>(out.clip.xy - sd_u.screen.xy * out.clip.w, out.clip.zw);
    }
    out.world_t = vec4<f32>(world, t_along);
    out.tan_edge = vec4<f32>(tan, side_s);
    out.color_cov = vec4<f32>(col, select(cov, px_r_true, measured));
    out.smeta = vec4<u32>(job.hero_slot, kind, st.clump_seed_mel, u32(round(wet * 65535.0)));
    if (measured) {
        // M_hair_unified, Seed Variations 01/02 into Calculate Base
        // Specular/Roughness. All regions inherit these defaults in the
        // verified instance. Use the native groom's stable per-curve seed.
        let a = fract((vec2<f32>(1.0, 2.0) + 32768.0 * seed_f) / 4093.0);
        let b = fract(4093.0 * (a * a));
        let variation = fract(4093.0 * (b * b));
        let specular = mix(0.4, 0.6, variation.x);
        let scene_wet = select(0.0, skyu.wet.x, sky_on(skyu.flags.x, SKY_WET));
        let moisture = saturate(max(scene_wet, wet));
        let roughness = mix(0.3, 0.5, variation.y) * sqrt(mix(1.0, 0.062 / 0.095, moisture));
        out.smeta.z = pack2x16unorm(vec2<f32>(roughness, specular));
        out.color_cov = vec4<f32>(saturate(base_col * mix(1.0, 0.66, moisture)), px_r_true);
    }
    return out;
}

fn strand_hdr(rgb: vec3<f32>) -> vec3<f32> {
    let hl = lk_luma(rgb);
    let knee = max(skyu.bloom.x * 0.85, 1.4);
    if (hl > knee) {
        let soft_l = knee + (hl - knee) / (1.0 + (hl - knee) / max(knee * 0.55, 0.4));
        return rgb * (soft_l / max(hl, 1e-4));
    }
    return rgb;
}

fn strand_measured_radiance(world: vec3<f32>, t: vec3<f32>, v: vec3<f32>,
                            color: vec3<f32>, optics: vec2<f32>, portrait: bool) -> vec3<f32> {
    let r = optics.x;
    let specular = optics.y;
    let iv = hero_eval_iv(world);
    let dist = length(hframe.cam_pos.xyz - world);
    // ReflectionEnvironmentSH projects V into the plane normal to the
    // fibre. At an end-on view any perpendicular basis is equivalent.
    let axis = select(vec3<f32>(0., 1., 0.), vec3<f32>(1., 0., 0.), abs(t.y) > 0.95);
    let perp = v - dot(t, v) * t;
    let l_env = normalize(select(cross(t, axis), perp, dot(perp, perp) > 1e-8));

    // M_hair_unified has unit transmission. The city's key already
    // accounts for sun occlusion by geometry, clouds and interiors.
    let visibility = hero_sun_vis_iv(world, l_env, dist, iv) * hero_strand_dom_vis(world);
    var radiance = look.key.xyz * visibility
        * collection_strand(t, v, look.key_dir.xyz, color, r, specular, 1.0, 0.0);
    let open = 1.0 - hero_sm_enclosure_iv(world, iv);
    let rim = look.rim.xyz * open;
    if (portrait) {
        radiance += hero_sky_fill(l_env, open) * color;
    } else if (any(rim > vec3<f32>(0.0))) {
        radiance += rim * collection_strand(t, v, look.rim_dir.xyz, color, r, specular, 1.0, 0.0);
    }
    let cl = hero_light_cluster(world);
    for (var k = 0u; k < cl.y; k++) {
        let li = sky_lights[sky_clusters[cl.x + k]];
        let delta = li.pos - world;
        let d = max(length(delta), 1e-3);
        let l = delta / d;
        let e = hero_local_light_e(li, l, d);
        if (e > 1e-4) {
            radiance += li.color * e * collection_strand(t, v, l, color, r, specular, 1.0, 0.0);
        }
    }

    // UE gathers directional radiance with area 0.2 and TT disabled.
    // Earth supplies its occluded environment and SH/volume irradiance.
    // Approximate the residual multiple scattering with native diffuse
    // fill, excluding the energy already returned by the R/TRT lobes.
    let irr = hero_indirect_irradiance_iv(world, l_env, dist, iv);
    let env = hero_env_occluded(hero_surface_env_iv(world, l_env, r, iv, true), irr);
    let response = saturate(HERO_PI * collection_strand(t, v, l_env, color, r, specular, 0.0, 0.2));
    radiance += mix(irr * color / HERO_PI, env, response);
    return hero_apply_fog_iv(world, strand_hdr(max(radiance, vec3<f32>(0.0))), iv);
}

fn strand_is_measured(in: StrandVertOut) -> bool {
    return in.smeta.y == 0u && h_strand_dom_u.params.z == 2.0 + f32(in.smeta.x);
}

fn strand_measured_coverage(in: StrandVertOut) -> f32 {
    // The knots already describe the taper. Integrate the shaft across one pixel.
    let radius = in.color_cov.a;
    let dx = abs(in.tan_edge.w) * (radius + 0.5);
    return max(0.0, min(0.5, dx + radius) - max(-0.5, dx - radius));
}

fn strand_coverage(in: StrandVertOut, measured: bool) -> f32 {
    if (measured) {
        return strand_measured_coverage(in);
    }
    let t_along = in.world_t.w;
    let kind = in.smeta.y;
    let aa_edge = 1.0 - smoothstep(0.52, 1.0, abs(in.tan_edge.w));
    let tip_fade = 1.0 - smoothstep(0.84, 1.0, t_along);
    let root_fade = select(1.0, smoothstep(0.0, 0.10, t_along), kind == 1u || kind == 3u);
    let kind_alpha = select(select(0.94, 0.74, kind == 1u || kind == 3u), 0.84, kind == 2u);
    return clamp(aa_edge * tip_fade * root_fade * in.color_cov.a * kind_alpha, 0.0, 1.0);
}

fn strand_shade(in: StrandVertOut, measured: bool) -> vec3<f32> {
    let world = in.world_t.xyz;
    let tan = normalize(in.tan_edge.xyz);
    let v = normalize(hframe.cam_pos.xyz - world);
    let inst = h_instances[in.smeta.x];
    if (measured) {
        let optics = unpack2x16unorm(in.smeta.z);
        return strand_measured_radiance(world, tan, v, in.color_cov.rgb, optics, hero_is_portrait(inst.rig_info.y));
    }
    let t_along = in.world_t.w;
    let edge_x = in.tan_edge.w;
    let kind = in.smeta.y;
    let cyl_z = sqrt(max(1.0 - edge_x * edge_x, 0.12));
    let side_raw = cross(v, tan);
    let side = select(vec3<f32>(1.0, 0.0, 0.0), normalize(side_raw), dot(side_raw, side_raw) > 1e-8);
    let n_cyl = normalize(cross(tan, side) * cyl_z + side * (edge_x * 0.68));
    // Blend cylindrical strand normal with smooth macro head-volume normal for cohesive volumetric form
    let head_c = inst.pos_scale.xyz + vec3<f32>(0.0, 1.58 * max(inst.pos_scale.w, 0.5), 0.0);
    let to_w = world - head_c;
    let n_vol = select(n_cyl, normalize(to_w), dot(to_w, to_w) > 1e-4);
    let n_shade = normalize(mix(n_cyl, n_vol, select(0.42, 0.18, kind != 0u)));

    let albedo = in.color_cov.rgb;
    let c_lum = lk_luma(albedo);
    let wet = f32(in.smeta.w) / 65535.0;
    let seed_f = f32((in.smeta.z >> 16u) & 255u) / 255.0;
    let beta_r = mix(select(0.095, 0.084, kind == 2u), 0.062, wet) * mix(0.84, 1.18, seed_f);
    let shift = (seed_f - 0.5) * 0.14;
    let sm_enc = hero_sm_enclosure(world);
    let out_w = 1.0 - sm_enc;
    let day_w = smoothstep(0.12, 0.55, lk_luma(look.key.xyz)) * out_w;

    let is_facial = kind == 1u || kind == 2u || kind == 3u;
    var tt_scale = mix(0.28, 0.85, smoothstep(0.35, 0.92, t_along));
    if (kind == 2u) {
        tt_scale = 0.10;
    } else if (kind == 1u) {
        tt_scale = 0.16;
    } else if (kind == 3u || kind == 4u) {
        tt_scale = 0.24;
    }

    // Direct sun/key light attenuated by BOTH city shadow cascade AND 4-layer DOM volumetric hair self-shadow!
    let l_key = look.key_dir.xyz;
    let vis_city = hero_sun_vis(world, n_shade);
    let vis_dom = hero_strand_dom_vis(world);
    let vis_tot = vis_city * vis_dom;
    let e_key = look.key.xyz * mix(select(0.10, 0.06, is_facial), 1.0, vis_tot) * out_w;

    var acc = e_key * sdr_marschner(tan, n_shade, v, l_key, albedo, beta_r, shift, tt_scale);

    let l_rim = look.rim_dir.xyz;
    if (hero_is_portrait(inst.rig_info.y)) {
        acc += hero_sky_fill(n_shade, out_w) * albedo;
    } else {
        acc = acc + look.rim.xyz * sdr_marschner(tan, n_shade, v, l_rim, albedo, beta_r, shift, tt_scale) * (0.32 * mix(0.10, 1.0, day_w) * out_w);
    }

    // Local clustered lights (SF streetlamps, shop windows, Bay Market LEDs):
    // Melanin-tinted silky ribbon sheen (kills frosty silver-grey night helmets on dark hair!).
    let dark_mel_w = mix(0.65, 0.28, smoothstep(0.03, 0.25, c_lum));
    let hair_hue_t = mix(vec3<f32>(1.0), clamp(albedo / max(c_lum, 0.03), vec3<f32>(0.45), vec3<f32>(1.30)), dark_mel_w);
    let dark_sheen_scale = mix(0.42, 1.0, smoothstep(0.02, 0.20, c_lum));
    let cl = hero_light_cluster(world);
    for (var k = 0u; k < cl.y; k = k + 1u) {
        let li = sky_lights[sky_clusters[cl.x + k]];
        let d = li.pos - world;
        let dist_l = max(length(d), 1e-3);
        let l = d / dist_l;
        let e = hero_local_light_e(li, l, dist_l);
        if (e <= 1e-4) {
            continue;
        }
        let bsdf_l = sdr_marschner(tan, n_shade, v, l, albedo, beta_r, shift, tt_scale);
        let th_l = 0.5 * (asin(clamp(dot(l, tan), -0.995, 0.995)) + asin(clamp(dot(v, tan), -0.995, 0.995)));
        let silky_r = sdr_gauss(th_l - (STRAND_ALPHA_R + shift), max(beta_r * 1.10, 0.11));
        let nl_l = pow(clamp(dot(n_shade, l), 0.0, 1.0), 0.70);
        let lamp_sheen = hair_hue_t * (0.0465 * silky_r * nl_l * dark_sheen_scale * select(0.14, 0.05, is_facial) * mix(1.0, 0.22, sm_enc));
        let is_int_diff = sm_enc > 0.05 && li.kind >= 4u && li.cos_outer < 0.0;
        let int_dark_damp = select(1.0, 0.25 * mix(0.55, 1.0, smoothstep(0.02, 0.20, c_lum)), is_int_diff && !HF_CROWD_LAMPS);
        let rad_raw = li.color * (e * int_dark_damp);
        let rl = lk_luma(rad_raw);
        let rad = select(rad_raw, rad_raw * (4.5 / max(rl, 1e-4)), rl > 4.5);
        acc = acc + rad * (bsdf_l + lamp_sheen);
    }
    // Cap summed multi-troffer indoor ceiling radiance so 16+ Bay Market troffers never wash
    // jet-black hair/afros into chalky grey.
    if (sm_enc > 0.05) {
        let al = lk_luma(acc);
        let int_cap = mix(0.28, 1.35, smoothstep(0.02, 0.35, c_lum));
        if (al > int_cap) {
            let soft_a = int_cap + (al - int_cap) * 0.25;
            acc = acc * (soft_a / max(al, 1e-4));
        }
    }

    // Indirect irradiance (sealed indoors by `hero_sm_enclosure`) + strictly night-safe dark hair sheen!
    let ind_irr = hero_indirect_irradiance(world, n_shade);
    let k_ms_ind = clamp(0.62 + 0.40 * pow(max(c_lum, 1e-4), 0.35), 0.62, 1.02);
    let ind_diff = ind_irr * (albedo * k_ms_ind / HERO_PI);

    let l_sky = normalize(vec3<f32>(0.0, 0.90, 0.0) + n_shade * 0.36);
    let sky_e = max(look.hemi_sky.xyz * 0.45 + look.ambient.xyz * 0.30, select(vec3<f32>(0.0020, 0.0025, 0.0035), vec3<f32>(0.0), TRUE_SOURCES));
    let sky_gain = select(mix(0.055, 0.15, day_w), 0.035, is_facial) * out_w;
    let sky_spec = sky_e * sdr_marschner(tan, n_shade, v, l_sky, albedo, max(beta_r * 1.30, 0.14), shift, tt_scale) * sky_gain;

    let t_env = normalize(v - tan * dot(v, tan));
    let r_aniso = reflect(-v, normalize(mix(n_shade, t_env, 0.55)));
    let fres_env = sdr_fresnel(max(dot(n_shade, v), 0.05));
    let env_w = clamp(fres_env * select(0.24, 0.10, is_facial), 0.006, 0.16);
    let ind_spec = hero_env_occluded(hero_env_radiance_at(world, r_aniso, 0.24), ind_irr)
        * (env_w * (0.45 + 0.55 * t_along) * mix(0.05, 0.85, day_w) * out_w)
        * mix(vec3<f32>(1.0), hair_hue_t, 0.65);

    let root_ao = mix(0.56, 1.0, smoothstep(0.0, 0.50, t_along)) * mix(0.70, 1.0, cyl_z);
    let dom_amb = mix(0.68, 1.0, vis_dom);
    let rgb = strand_hdr((acc + (ind_diff + sky_spec + ind_spec) * dom_amb) * root_ao);
    return hero_apply_fog(world, max(rgb, vec3<f32>(0.0)));
}

// Reject the other pass’s fragments before lighting. Both paths use explicit
// texture levels, so rejecting a neighbour cannot affect a surviving sample.
fn strand_core_eval(in: StrandVertOut) -> vec4<f32> {
    let measured = strand_is_measured(in);
    let alpha = strand_coverage(in, measured);
    if (alpha < select(STRAND_CORE_CUT, 0.99, measured)) {
        discard;
    }
    return vec4<f32>(strand_shade(in, measured), 1.0);
}

@fragment
fn strand_core_fs(in: StrandVertOut) -> @location(0) vec4<f32> {
    return strand_core_eval(in);
}

// Pass C2: Feathered antialiased strand edges & gossamer tips (`0.04 <= alpha < STRAND_CORE_CUT`),
// drawn with hardware ALPHA_BLENDING AFTER `ssss_v_fs` (zero SSSS bleed over forehead hairlines!).
fn strand_fringe_eval(in: StrandVertOut) -> vec4<f32> {
    let measured = strand_is_measured(in);
    let alpha = strand_coverage(in, measured);
    if (measured) {
        if (alpha >= 0.99 || alpha <= 0.0) { discard; }
        return vec4<f32>(strand_shade(in, measured), alpha);
    }
    if (alpha >= STRAND_CORE_CUT || alpha < 0.04) {
        discard;
    }
    let cov = smoothstep(0.04, STRAND_CORE_CUT, alpha);
    return vec4<f32>(strand_shade(in, measured), cov);
}

@fragment
fn strand_fringe_fs(in: StrandVertOut) -> @location(0) vec4<f32> {
    return strand_fringe_eval(in);
}
#endif_draw
