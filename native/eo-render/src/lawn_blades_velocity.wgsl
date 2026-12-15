// Standalone dynamic motion-vector shader for near-field 3D manicured lawn
// grass blades (composed in lawn_blades.rs::velocity_wgsl() with
// look_common_source(), LB_LAWN_* consts, palace turf helpers, and
// lawn_blades_shared.wgsl — zero look_light / city-shader overhead).
//
// Drawn inside `sky-velocity` (Rg16Float, read-only depth, GreaterEqual,
// depth bias { constant: 4, slope_scale: 1.0, clamp: 0.0 }). Collapses static
// legacy flowers, resting dried leaves, culled blades, and frozen frames in
// the vertex stage so VEL_NONE stays untouched.

struct LbVelFrame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    probe_info: vec4<f32>,
    copy_step: vec4<f32>,
};

@group(0) @binding(0) var<uniform> frame: LbVelFrame;
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(6) var<uniform> skyu: Sky;
@group(2) @binding(0) var<storage, read> lb_tufts: array<LbTuft>;

// Exact mirror of draw.wgsl `st_hash` / `st_noise` required by palace turf helpers.
const ST_HASH_SCALE = vec2<f32>(0.1031, 0.1030);

fn st_hash_fold(q: vec2<f32>) -> f32 {
    let r = q + dot(q, q.yx + 33.33);
    return fract((r.x + r.y) * r.x);
}

fn st_hash(p: vec2<f32>) -> f32 {
    return st_hash_fold(fract(p * ST_HASH_SCALE));
}

fn st_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let lo = fract(i * ST_HASH_SCALE);
    let hi = fract((i + vec2<f32>(1.0)) * ST_HASH_SCALE);
    let a = st_hash_fold(lo);
    let b = st_hash_fold(vec2<f32>(hi.x, lo.y));
    let c = st_hash_fold(vec2<f32>(lo.x, hi.y));
    let d = st_hash_fold(hi);
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

struct LbVelOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
    // x = t_v, y = side_u, z = s3 (b_seed), w = blade_kind (for LB_LAWN_PHOTOREAL blossom cutout)
    @location(2) cut: vec4<f32>,
};

fn lb_vel_dead() -> LbVelOut {
    var out: LbVelOut;
    out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.cur = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.prev = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.cut = vec4<f32>(0.0);
    return out;
}

@vertex
fn lawn_vel_vs(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> LbVelOut {
    let dt_s = select(0.0, skyu.taa.w, skyu.taa.y >= 0.5 && skyu.taa.w > 0.0005);
    if (ii >= arrayLength(&lb_tufts) || dt_s <= 0.0) {
        return lb_vel_dead();
    }

    let tuft = lb_tufts[ii];
    let root = tuft.pos_h.xyz;
    let tuft_h = tuft.pos_h.w;
    var n_xz: vec2<f32>;
    var edge_lean = vec2<f32>(0.0);
    if (LB_LAWN_PHOTOREAL) {
        let p4 = unpack4x8snorm(tuft.norm_xz);
        n_xz = p4.xy;
        edge_lean = p4.zw;
    } else {
        n_xz = unpack2x16snorm(tuft.norm_xz);
    }
    let edge_w = clamp(length(edge_lean), 0.0, 1.0);
    let ny = sqrt(max(1.0 - dot(n_xz, n_xz), 0.01));
    let n_terr = normalize(vec3<f32>(n_xz.x, ny, n_xz.y));
    var is_wall_foot = false;
    var wall_k = 0.0;
    var lush_ring = clamp(tuft.lush_ring, 0.0, 1.0);
    if (LB_LAWN_PHOTOREAL && tuft.lush_ring > 1.5) {
        is_wall_foot = true;
        wall_k = clamp(tuft.lush_ring - 2.0, 0.0, 1.0);
        lush_ring = mix(0.55, 0.96, wall_k);
    }
    let flush_edge_w = select(edge_w, 0.0, is_wall_foot);
    let w_scale = tuft.w_scale;
    let t_seed = tuft.seed;

    let blade_idx = vi / 15u;
    let local_vi = vi % 15u;
    let bf = f32(blade_idx);

    let s0 = fract(t_seed * 13.71 + bf * 0.2713);
    let s1 = fract(t_seed * 29.17 + bf * 0.6181);
    let s2 = fract(t_seed * 47.83 + bf * 0.1917);
    let s3 = fract(t_seed * 71.39 + bf * 0.4331);

    let p = root.xz;
    let wind_t = skyu.wet.w;
    let prev_wind_t = wind_t - dt_s;
    let wind_phase = dot(p, vec2<f32>(0.42, 0.29)) + s0 * 2.0;
    let wind_wave_cur = sin(wind_t * 2.1 + wind_phase) * 0.015;
    let wind_wave_prev = sin(prev_wind_t * 2.1 + wind_phase) * 0.015;
    if (abs(wind_wave_cur - wind_wave_prev) < 1e-7) {
        return lb_vel_dead();
    }

    let up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n_terr, 0.35));
    let ref_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.85);
    let t1 = normalize(cross(ref_axis, up));
    let t2 = cross(up, t1);

    let q = lb_warp(p);
    let dist = distance(root, frame.cam_pos.xyz);
    let palace_cut = palace_lawn_weight(root.xz);
    let arcade_lawn = PALACE_LAWN_LAYERS && palace_cut > 0.0 && palace_east(root.xz) < 0.5;
    var shoulder = 0.0;
    var gaps = 0.0;
    var resolved = 0.0;
    if (PALACE_TURF_COVER && palace_cut > 0.0 && dist < 10.5) {
        resolved = palace_cut * (1.0 - smoothstep(3.5, 10.5, dist));
        let exposure = palace_worn_turf(p, palace_east(p), palace_lawn_mix(p));
        shoulder = exposure.x * resolved;
        gaps = exposure.y * resolved;
    } else if (!PALACE_TURF_COVER && arcade_lawn && dist < 12.0) {
        let d = palace_edge_distance(root.xz);
        let r = 0.043 + 0.116 * t_seed + 0.069 * tuft.leaf_drift;
        shoulder = (1.0 - smoothstep(0.0, r, d)) * (1.0 - smoothstep(7.5, 12.0, dist));
    }

    // Legacy 5-petal flowers have no wind sway: collapse whole flower so VEL_NONE stays untouched.
    if (!LB_LAWN_PHOTOREAL) {
        let cl_a = lb_noise2(lb_turn(q, 0.42) / vec2<f32>(16.0, 5.2) + vec2<f32>(1.4, 3.8));
        let cl_b = lb_noise2(lb_turn(p, -0.35) / 2.6 + vec2<f32>(7.2, 4.1));
        let cl_drift = smoothstep(0.44, 0.72, cl_a * 0.72 + cl_b * 0.28);
        let dn_drift = smoothstep(0.56, 0.84, lb_noise2(p / 3.4 + vec2<f32>(14.7, 2.3)));
        let flower_fade = 1.0 - smoothstep(16.0, 26.0, dist);
        var is_clover = (blade_idx == 3u) && (cl_drift > 0.18) && (t_seed < 0.24 * cl_drift) && (flower_fade > 0.08);
        var is_dandelion = !is_clover && (blade_idx == 3u) && (dn_drift > 0.24) && (t_seed > 1.0 - 0.022 * dn_drift) && (flower_fade > 0.08);
        if (LB_LAWN_MIX) {
            let clump_macro = smoothstep(0.68, 0.86, lb_noise2(lb_turn(q, 0.31) / 18.0 + vec2<f32>(5.2, 11.7)));
            let clump_micro = smoothstep(0.56, 0.82, lb_noise2(p / 2.2 + vec2<f32>(3.1, 8.9)));
            let cl_patch = clump_macro * clump_micro;
            let dn_patch = smoothstep(0.72, 0.90, lb_noise2(lb_turn(q, -0.48) / 15.0 + vec2<f32>(9.4, 1.8))) * dn_drift;
            is_clover = (blade_idx == 3u) && (cl_patch > 0.22) && (t_seed < 0.18 * cl_patch) && (flower_fade > 0.08);
            is_dandelion = !is_clover && (blade_idx == 3u) && (dn_patch > 0.28) && (t_seed > 1.0 - 0.018 * dn_patch) && (flower_fade > 0.08);
        }
        if (is_clover || is_dandelion) {
            return lb_vel_dead();
        }
    }

    var kept_share = 1.0;
    var rank_keep = 1.0;
    if (LB_LAWN_KINDS || LB_LAWN_PHOTOREAL) {
        let b_rank = (bf + s0) * 0.25;
        let pr_thin_start = select(9.5, 14.5, flush_edge_w > 0.25 || wall_k > 0.25);
        let thin_start = select(5.5, pr_thin_start, LB_LAWN_PHOTOREAL);
        let thin_exp = select(0.72, 0.85, LB_LAWN_PHOTOREAL);
        kept_share = clamp(pow(thin_start / max(dist, thin_start), thin_exp), 0.25, 1.0);
        rank_keep = clamp((kept_share - b_rank) / 0.16, 0.0, 1.0);
        if (rank_keep <= 0.001) {
            return lb_vel_dead();
        }
    }

    var t_v = 0.0;
    var side_u = 0.0;
    switch local_vi {
        case 0u:  { t_v = 0.00; side_u = -1.00; }
        case 1u:  { t_v = 0.00; side_u =  1.00; }
        case 2u:  { t_v = 0.34; side_u = -0.80; }
        case 3u:  { t_v = 0.00; side_u =  1.00; }
        case 4u:  { t_v = 0.34; side_u =  0.80; }
        case 5u:  { t_v = 0.34; side_u = -0.80; }
        case 6u:  { t_v = 0.34; side_u = -0.80; }
        case 7u:  { t_v = 0.34; side_u =  0.80; }
        case 8u:  { t_v = 0.68; side_u = -0.44; }
        case 9u:  { t_v = 0.34; side_u =  0.80; }
        case 10u: { t_v = 0.68; side_u =  0.44; }
        case 11u: { t_v = 0.68; side_u = -0.44; }
        case 12u: { t_v = 0.68; side_u = -0.44; }
        case 13u: { t_v = 0.68; side_u =  0.44; }
        default:  { t_v = 1.00; side_u =  0.00; }
    }

    let fan_az = t_seed * 6.2831853 + bf * 1.5707963 + (s0 - 0.5) * 1.25;
    let off_r = mix(0.014, 0.056, s1) * min(w_scale, 1.65);
    let off_dir = t1 * cos(fan_az) + t2 * sin(fan_az);
    var root_blade = root + off_dir * off_r - n_terr * 0.024;

// sf:NATURAL_GRASS-
    let flow_ang = lb_noise2(p * 0.09 + vec2<f32>(3.1, 7.4)) * 6.2831853;
    let flow_vec = t1 * cos(flow_ang) + t2 * sin(flow_ang);
// sf:end
// sf:NATURAL_GRASS+
    let growth = unpack4x8unorm(tuft.growth);
    let lay = vec3<f32>(growth.x, 0.0, growth.y);
    let flow_vec = (lay - up * dot(up, lay)) * (2.0 * growth.z - 1.0);
// sf:end

    var raw_lean = off_dir * 0.84 + flow_vec * 0.38;
    var crown_r = s1;
// sf:NATURAL_GRASS-
    let tuft_sp = lb_noise2(p / 0.68 + vec2<f32>(3.4, 7.1));
// sf:end
// sf:NATURAL_GRASS+
    let tuft_sp = growth.w;
// sf:end
    let fade_far = smoothstep(14.0, 32.0, dist);
    let wear_thin = tuft.wear.x;
    let wear_bare = tuft.wear.y;
    var is_med_vs = false;
    if (LB_LAWN_PHOTOREAL) {
        is_med_vs = lb_is_median(p);
        let off_pr = mix(0.008, 0.036, s1) * min(w_scale, 1.55);
        let off_xz = off_dir.xz * off_pr;
        let off_y = -(n_terr.x * off_xz.x + n_terr.z * off_xz.y) / max(n_terr.y, 0.35);
        let sink_m = mix(0.008, 0.022, fade_far);
        root_blade = root + vec3<f32>(off_xz.x, off_y, off_xz.y) - n_terr * sink_m;
        let to_crown = tuft.to_crown;
        let c_dist = length(to_crown);
        crown_r = clamp(c_dist / 0.11, 0.0, 1.0);
        let pull_xz = to_crown * (0.16 * (1.0 - fade_far * 0.75));
        let pull_y = -(n_terr.x * pull_xz.x + n_terr.z * pull_xz.y) / max(n_terr.y, 0.35);
        root_blade = root_blade + vec3<f32>(pull_xz.x, pull_y, pull_xz.y);
        if (c_dist > 1e-4) {
            let rad_xz = -to_crown / c_dist;
            let rad_3d = normalize(vec3<f32>(rad_xz.x, -(n_terr.x * rad_xz.x + n_terr.z * rad_xz.y) / max(n_terr.y, 0.35), rad_xz.y));
            raw_lean = mix(raw_lean, rad_3d * 0.94 + flow_vec * 0.22, 0.64 * crown_r);
        }
        if (!is_wall_foot && flush_edge_w > 0.04) {
            let e_dir2 = edge_lean / max(edge_w, 1e-4);
            let spill_k = smoothstep(0.10, 0.70, flush_edge_w) * mix(0.45, 1.0, smoothstep(0.04, 0.45, s1)) * (1.0 - fade_far * 0.50);
            let fwd_xz = e_dir2 * (0.105 * spill_k);
            let fwd_y = -(n_terr.x * fwd_xz.x + n_terr.z * fwd_xz.y) / max(n_terr.y, 0.35);
            root_blade = root_blade + vec3<f32>(fwd_xz.x, fwd_y, fwd_xz.y) + up * (0.046 * spill_k);
            let jit_ang = (s0 - 0.5) * 1.15;
            let cj = cos(jit_ang);
            let sj = sin(jit_ang);
            let ej2 = vec2<f32>(e_dir2.x * cj - e_dir2.y * sj, e_dir2.x * sj + e_dir2.y * cj);
            let ej3 = normalize(vec3<f32>(
                ej2.x,
                max(-(n_terr.x * ej2.x + n_terr.z * ej2.y) / max(n_terr.y, 0.35), -0.02),
                ej2.y,
            ));
            raw_lean = mix(raw_lean, ej3, spill_k * 0.90);
        } else if (is_wall_foot && wall_k > 0.04 && edge_w > 0.02) {
            let w_dir2 = edge_lean / max(edge_w, 1e-4);
            let w_tan2 = vec2<f32>(-w_dir2.y, w_dir2.x);
            let tan_sign = select(-1.0, 1.0, s0 >= 0.5);
            let w_lean2 = normalize(w_tan2 * (tan_sign * mix(0.65, 1.0, s1)) + w_dir2 * mix(-0.35, 0.24, s2));
            let w_lean3 = normalize(vec3<f32>(w_lean2.x, 0.10, w_lean2.y));
            raw_lean = mix(raw_lean, w_lean3, wall_k * 0.78);
        }
    }
    let lean_dir = normalize(raw_lean);
    var width_dir = normalize(cross(up, lean_dir));

    let to_cam = normalize(frame.cam_pos.xyz - root_blade);
    let cam_horiz = to_cam - up * dot(to_cam, up);
    let ch_len = length(cam_horiz);
    if (ch_len > 1e-4) {
        let ch = cam_horiz / ch_len;
        let edge_on = 1.0 - smoothstep(0.0, 0.52, abs(dot(lean_dir, ch)));
        let bill_w = normalize(cross(up, ch));
        let sign_w = select(-1.0, 1.0, dot(width_dir, bill_w) >= 0.0);
        width_dir = normalize(mix(width_dir, bill_w * sign_w, edge_on * mix(0.54, 0.10, resolved)));
    }

// sf:NATURAL_GRASS-
    let dry_k = tuft.dry_k;
    let h_wave = mix(0.78, 1.24, lb_noise2(p / 3.8 + vec2<f32>(2.1, 6.7)) * 0.65 + lb_noise2(p / 9.5 + vec2<f32>(8.3, 1.9)) * 0.35);
// sf:end
// sf:NATURAL_GRASS+
    let dry_k = f32(tuft.pigment >> 15u) / 31.0;
    let h_wave = mix(0.94, 1.14, tuft_sp);
// sf:end
    var h = tuft_h * h_wave * mix(0.70, 1.18, s2) * mix(1.0, 0.68, dry_k);
    var half_w = mix(0.0062, 0.0098, s3) * w_scale;
    var bend = mix(0.54, 1.18, pow(s1, 1.25)) * h;
    var arch_drop = 0.34;
    var edge_spill = 0.0;
    if (LB_LAWN_PHOTOREAL) {
// sf:NATURAL_GRASS-
        let h_clump = tuft_sp * 0.55 + lb_noise2(p / 2.6 + vec2<f32>(9.2, 1.8)) * 0.45;
// sf:end
// sf:NATURAL_GRASS+
        let h_clump = 0.25 + tuft_sp * 0.50;
// sf:end
        let h_var = mix(0.72, 1.38, h_clump) * mix(1.16, 0.80, crown_r * crown_r);
        h = tuft_h * h_var * mix(0.84, 1.18, s2) * mix(1.0, 0.74, dry_k);
        let near_w_mul = mix(0.96, 1.24, fade_far);
        half_w = half_w * mix(0.96, 1.22, s0) * near_w_mul * (1.0 + 0.28 * flush_edge_w + 0.20 * wall_k);
        let arch_k = clamp(crown_r * 0.55 + pow(s1, 1.10) * 0.45 + wear_thin * 0.22 + wear_bare * 0.28, 0.0, 1.0);
        bend = h * select(mix(0.38, 1.38, arch_k), mix(0.30, 0.80, arch_k), is_wall_foot);
        arch_drop = select(mix(0.14, 0.42, arch_k), mix(0.10, 0.28, arch_k), is_wall_foot);
        if (!is_wall_foot && flush_edge_w > 0.04) {
            edge_spill = smoothstep(0.10, 0.70, flush_edge_w) * mix(0.45, 1.0, smoothstep(0.04, 0.45, s1)) * (1.0 - fade_far * 0.50);
            bend = bend + edge_spill * mix(0.145, 0.245, s2);
            arch_drop = mix(arch_drop, min(arch_drop + 0.10, 0.48), edge_spill);
        }
    }
    var blade_kind = 0.0;
    if (LB_LAWN_KINDS || LB_LAWN_PHOTOREAL) {
        let cov_scale = 1.0 / sqrt(kept_share);
        let smooth_grow = sqrt(rank_keep);
        h = h * smooth_grow;
        half_w = max(half_w * cov_scale * smooth_grow, dist * 0.00062);

        let kind_h = fract(t_seed * 19.37 + bf * 0.1731);
        let weed_p = smoothstep(0.64, 0.86, lb_noise2(p / 4.2 + vec2<f32>(8.1, 2.7)));
        let clover_p = tuft.clover_p;
// sf:NATURAL_GRASS-
        let straw_f_v = tuft.straw_f;
// sf:end
// sf:NATURAL_GRASS+
        let straw_f_v = dry_k;
// sf:end
        let straw_cut = select(
            clamp(0.18 + 0.34 * smoothstep(0.42, 0.80, straw_f_v), 0.16, 0.52),
            clamp(0.085 + 0.035 * smoothstep(0.38, 0.82, straw_f_v) + wear_thin * 0.12 + wear_bare * 0.34, 0.085, 0.48),
            LB_LAWN_PHOTOREAL,
        );
        let thatch_cut = select(0.15, select(clamp(0.07 + wear_thin * 0.06 + wear_bare * 0.18, 0.07, 0.28), 0.0, dist > 13.5), LB_LAWN_PHOTOREAL);

        if (LB_LAWN_PHOTOREAL) {
            let fl_fade_pr = (1.0 - smoothstep(16.0, 22.0, dist)) * smoothstep(0.76, 0.88, n_terr.y) * select(1.0, 0.0, wall_k >= 0.15);
            let dan_col = tuft.dan_col;
            let dai_col = tuft.dai_col;
            let weed_col = tuft.weed_col;
            let stalk_col = tuft.stalk_col;
            let dan_dist_prob = mix(0.010, 0.056, smoothstep(3.0, 14.0, dist)) * select(1.0, 0.35, is_med_vs);
            let dai_dist_prob = mix(0.024, 0.115, smoothstep(3.0, 14.0, dist));
            let tuft_h_dan = fract(t_seed * 37.91 + 0.137);
            let tuft_h_dai = fract(t_seed * 53.47 + 0.419);
            let tuft_h_weed = fract(t_seed * 41.23 + 0.713);
            let tuft_h_stalk = fract(t_seed * 61.19 + 0.281);
            let tuft_h_leaf = fract(t_seed * 67.31 + 0.531);

            let is_dan_tuft = fl_fade_pr > 0.08 && dan_col > 0.05 && tuft_h_dan < (dan_dist_prob * (0.85 + 0.55 * dan_col) * (1.0 + 0.25 * wear_thin));
            let is_dai_tuft = !is_dan_tuft && fl_fade_pr > 0.08 && dai_col > 0.05 && tuft_h_dai < (dai_dist_prob * (0.95 + 0.55 * dai_col));
            let weed_site = clamp(weed_col * 0.85 + wear_thin * 0.65 + max(flush_edge_w, wall_k) * 0.55, 0.0, 1.35);
            let is_weed_tuft = !is_dan_tuft && !is_dai_tuft && dist < 18.0 && weed_site > 0.16 && tuft_h_weed < (mix(0.045, 0.115, smoothstep(3.0, 12.0, dist)) * weed_site);
            let stalk_site = clamp(stalk_col * 0.85 + wall_k * 0.85 + flush_edge_w * 0.30, 0.0, 1.35);
            let is_stalk_blade = !is_dan_tuft && !is_dai_tuft && !is_weed_tuft && (blade_idx == 2u) && dist < 20.0 && stalk_site > 0.18 && tuft_h_stalk < (mix(0.032, 0.105, smoothstep(3.0, 12.0, dist)) * stalk_site);
            let leaf_drift = tuft.leaf_drift;
            let med_leaf_gate = select(1.0, select(0.16, 0.70, flush_edge_w > 0.08 || lush_ring > 0.34), is_med_vs);
            let leaf_site = clamp(
                flush_edge_w * 0.95 + wall_k * 0.45 + smoothstep(0.18, 0.56, lush_ring) * 0.72 + wear_thin * 0.55 + wear_bare * 0.65,
                0.0,
                1.35,
            ) * (0.45 + 0.65 * leaf_drift) * med_leaf_gate;
            let leaf_fade_pr = (1.0 - smoothstep(13.0, 19.5, dist)) * smoothstep(0.72, 0.88, n_terr.y);
            let drift_leaf = arcade_lawn && tuft_h_leaf < (0.011 + 0.048 * max(shoulder, wall_k)) * (0.44 + leaf_drift);
            let is_leaf_blade = !is_dan_tuft && !is_dai_tuft && !is_weed_tuft && !is_stalk_blade
                && (blade_idx == 2u) && leaf_fade_pr > 0.08 && (drift_leaf || (leaf_site > 0.14
                && tuft_h_leaf < (mix(0.048, 0.135, smoothstep(2.5, 11.0, dist)) * leaf_site)));

            if (is_dan_tuft && blade_idx == 0u) {
                blade_kind = 7.0;
                h = h * mix(1.20, 1.55, s2) * fl_fade_pr;
                bend = h * mix(0.18, 0.42, s1);
            } else if (is_dan_tuft && blade_idx > 0u) {
                blade_kind = 5.0;
                h = h * mix(0.40, 0.56, s2);
                bend = h * mix(1.55, 2.25, s1);
                half_w = half_w * mix(2.2, 2.8, s3);
                arch_drop = 0.62;
            } else if (is_dai_tuft && blade_idx == 1u) {
                blade_kind = 8.0;
                let h_mul = select(mix(0.95, 1.28, s2), mix(1.18, 1.48, s2), s3 >= 0.72);
                h = h * h_mul * fl_fade_pr;
                bend = h * mix(0.22, 0.48, s1);
            } else if (is_weed_tuft && blade_idx <= 2u) {
                blade_kind = 5.0;
                h = h * mix(0.38, 0.54, s2);
                bend = h * mix(1.60, 2.35, s1);
                half_w = half_w * mix(2.2, 3.0, s3);
                arch_drop = 0.64;
            } else if (is_stalk_blade) {
                blade_kind = 9.0;
                h = h * mix(1.45, 1.90, s2);
                bend = h * mix(0.45, 0.88, s1);
                half_w = half_w * 0.68;
                arch_drop = 0.24;
            } else if (is_leaf_blade) {
                // Resting dried fallen leaf has zero wind sway: collapse whole leaf so VEL_NONE stays untouched.
                return lb_vel_dead();
            } else if (clover_p > 0.20 && kind_h < 0.06 * clover_p) {
                blade_kind = 6.0;
                h = h * mix(0.48, 0.66, s2);
                bend = h * mix(1.0, 1.55, s1);
                half_w = half_w * 1.45;
                arch_drop = 0.44;
            } else if (kind_h < thatch_cut) {
                blade_kind = 4.0;
                h = clamp(h * mix(0.30, 0.46, s2), 0.026, 0.048);
                bend = h * mix(1.50, 2.25, s1);
                half_w = half_w * 0.80;
                arch_drop = 0.62;
            } else if (kind_h < thatch_cut + straw_cut) {
                blade_kind = 3.0;
                h = h * mix(0.70, 0.88, s2);
                bend = bend * mix(1.25, 1.50, s1);
                half_w = half_w * 0.72;
                arch_drop = min(arch_drop + 0.14, 0.56);
            }
        } else {
            if (kind_h < 0.045 * weed_p) {
                blade_kind = 5.0;
                h = h * 0.42;
                bend = h * mix(1.4, 2.0, s1);
                half_w = half_w * 1.55;
                arch_drop = 0.52;
            } else if (kind_h < thatch_cut) {
                blade_kind = 4.0;
                h = h * mix(0.36, 0.52, s2);
                bend = h * mix(1.50, 2.25, s1);
                half_w = half_w * 0.80;
                arch_drop = 0.62;
            } else if (kind_h < thatch_cut + straw_cut) {
                blade_kind = 3.0;
                h = h * 0.92;
                bend = bend * 1.28;
                half_w = half_w * 0.84;
                arch_drop = 0.40;
            }
        }
    }

    if (palace_cut > 0.0 && blade_kind < 9.5) {
        let cap = mix(0.029, 0.064, tuft_sp) * (1.0 - 0.34 * flush_edge_w);
        let east = palace_east(root.xz);
        let clipped = min(h * (0.81 + 0.18 * east), cap * (0.81 + 0.33 * s2 + east * (0.12 + 0.28 * s1)));
        h = mix(h, clipped, palace_cut);
        bend = mix(bend, min(bend, clipped * (0.54 + 0.56 * s1)), palace_cut);
        half_w *= 1.0 - (0.53 - 0.15 * east) * palace_cut * (1.0 - fade_far);
        if (CINEMATIC_SURFACES && blade_kind < 4.5) {
            let close = east * (1.0 - fade_far);
            let fan = clamp(0.65 * crown_r + 0.35 * s1, 0.0, 1.0);
            half_w *= 1.0 - close * (0.47 - 0.22 * s2);
            h *= 1.0 + close * (0.41 * s2 - 0.12);
            bend *= 1.0 + close * (0.74 * fan - 0.41);
        }
        if (PALACE_LAWN_LAYERS && blade_kind < 4.5) {
            let near_cut = palace_cut * (1.0 - fade_far);
            let scuff = max(flush_edge_w, max(wear_bare, 0.65 * wear_thin));
            let stubble = scuff * smoothstep(0.18, 0.81, t_seed);
            let tread = smoothstep(0.07, 0.69, shoulder + 0.17 * shoulder * t_seed);
            let growth = (0.80 + 0.36 * tuft_sp + 0.25 * s0 - 0.47 * stubble) * (1.0 - 0.95 * tread);
            h *= mix(1.0, growth, near_cut);
            bend *= mix(1.0, min(growth, 1.0), near_cut);
            half_w *= (1.0 - near_cut * (0.11 * crown_r + 0.28 * stubble)) * (1.0 - 0.86 * tread);
        }
    }
    if (resolved > 0.0 && blade_kind < 9.5) {
        let dry_stem = blade_kind >= 2.5 && blade_kind < 4.5;
        let loss = smoothstep(0.12 + 0.28 * t_seed, 0.86, gaps);
        let survival = 1.0 - loss * select(0.96, 0.69, dry_stem);
        let fine = mix(0.40, 0.76, s1);
        half_w *= survival * mix(1.0, fine, resolved);
        let length_scale = survival * mix(1.0, 0.77 + 0.54 * t_seed, resolved);
        h *= length_scale;
        bend *= length_scale;
        width_dir = normalize(width_dir + lean_dir * (resolved * t_v * (1.35 * s2 - 0.675)));
    }

    var cur_world: vec3<f32>;
    var prev_world: vec3<f32>;
    if (LB_LAWN_PHOTOREAL) {
        let w_mul = select(1.0, 0.35, blade_kind >= 3.5 && blade_kind < 6.5);
        let w_bend_cur = bend + wind_wave_cur * w_mul;
        let w_bend_prev = bend + wind_wave_prev * w_mul;
        if (blade_kind >= 6.5 && blade_kind < 8.5) {
            let fl_p1_cur = up * (h * 0.62) + lean_dir * (w_bend_cur * 0.24);
            let fl_p2_cur = up * (h * 0.96) + lean_dir * (w_bend_cur * 0.56);
            let fl_p1_prev = up * (h * 0.62) + lean_dir * (w_bend_prev * 0.24);
            let fl_p2_prev = up * (h * 0.96) + lean_dir * (w_bend_prev * 0.56);
            let is_dan_fl = blade_kind < 7.5;
            let fl_r = select(
                clamp(half_w * mix(2.2, 3.0, s2), 0.0085, 0.0185),
                clamp(half_w * mix(1.65, 2.35, s2), 0.0075, 0.0155),
                is_dan_fl,
            ) * mix(1.0, 1.18, fade_far);
            let fl_center_cur = root_blade + fl_p2_cur + up * (fl_r * 0.14);
            let fl_center_prev = root_blade + fl_p2_prev + up * (fl_r * 0.14);
            if (local_vi < 6u) {
                switch local_vi {
                    case 0u: { t_v = 0.00; side_u = -1.0; }
                    case 1u: { t_v = 0.00; side_u =  1.0; }
                    case 2u: { t_v = 0.76; side_u = -0.7; }
                    case 3u: { t_v = 0.00; side_u =  1.0; }
                    case 4u: { t_v = 0.76; side_u =  0.7; }
                    default: { t_v = 0.76; side_u = -0.7; }
                }
                let st = t_v / 0.76;
                let omt = 1.0 - st;
                let bez_cur = fl_p1_cur * (2.0 * omt * st) + fl_p2_cur * (st * st);
                let bez_prev = fl_p1_prev * (2.0 * omt * st) + fl_p2_prev * (st * st);
                let stem_hw = max(half_w * 0.36, dist * 0.00045);
                let stem_off = width_dir * (side_u * stem_hw);
                cur_world = root_blade + bez_cur + stem_off;
                prev_world = root_blade + bez_prev + stem_off;
            } else if (local_vi < 12u) {
                var uv_q = vec2<f32>(0.0);
                switch local_vi {
                    case 6u:  { t_v = 0.78; side_u = -1.0; uv_q = vec2<f32>(-1.0, -1.0); }
                    case 7u:  { t_v = 0.78; side_u =  1.0; uv_q = vec2<f32>( 1.0, -1.0); }
                    case 8u:  { t_v = 1.00; side_u = -1.0; uv_q = vec2<f32>(-1.0,  1.0); }
                    case 9u:  { t_v = 0.78; side_u =  1.0; uv_q = vec2<f32>( 1.0, -1.0); }
                    case 10u: { t_v = 1.00; side_u =  1.0; uv_q = vec2<f32>( 1.0,  1.0); }
                    default:  { t_v = 1.00; side_u = -1.0; uv_q = vec2<f32>(-1.0,  1.0); }
                }
                let tilt_az = s0 * 6.2831853;
                let tilt_amt = mix(0.20, 0.54, s1);
                let rand_dir = t1 * cos(tilt_az) + t2 * sin(tilt_az);
                let nat_up = normalize(up + rand_dir * tilt_amt);
                let view_k = select(0.24, 0.14, is_dan_fl);
                let fl_tilt = normalize(mix(nat_up, to_cam, view_k));
                let fl_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(fl_tilt.x) > 0.85);
                let fl_right = normalize(cross(fl_ref, fl_tilt));
                let fl_up = cross(fl_tilt, fl_right);
                let quad_off = (fl_right * uv_q.x + fl_up * uv_q.y) * fl_r;
                cur_world = fl_center_cur + quad_off;
                prev_world = fl_center_prev + quad_off;
            } else {
                t_v = 0.0;
                side_u = 0.0;
                cur_world = fl_center_cur;
                prev_world = fl_center_prev;
            }
        } else {
            let is_rosette = blade_kind >= 4.5 && blade_kind < 5.5;
            let is_stalk = blade_kind >= 8.5 && blade_kind < 9.5;
            var p1_h = select(mix(0.72, 0.82, edge_spill), 0.50, blade_kind >= 3.5 && blade_kind < 6.5);
            var p2_h = mix(max(0.84 - arch_drop, 0.22), mix(0.16, 0.36, s2), edge_spill);
            if (is_rosette) {
                p1_h = 0.38;
                p2_h = 0.14;
            } else if (is_stalk) {
                p1_h = 0.82;
                p2_h = 0.62;
            }
            let p1_k = mix(0.24, 0.36, edge_spill);
            let p1_cur = up * (h * p1_h) + lean_dir * (w_bend_cur * p1_k);
            let p2_cur = up * (h * p2_h) + lean_dir * w_bend_cur;
            let p1_prev = up * (h * p1_h) + lean_dir * (w_bend_prev * p1_k);
            let p2_prev = up * (h * p2_h) + lean_dir * w_bend_prev;
            let omt = 1.0 - t_v;
            let bez_cur = p1_cur * (2.0 * omt * t_v) + p2_cur * (t_v * t_v);
            let bez_prev = p1_prev * (2.0 * omt * t_v) + p2_prev * (t_v * t_v);
            var w_prof = 1.0;
            if (is_rosette) {
                w_prof = mix(0.48, 1.22, sin(t_v * 3.14159265));
            } else if (is_stalk) {
                w_prof = mix(1.0, 1.55, smoothstep(0.55, 0.82, t_v));
            }
            let r_base = select(root_blade, root - n_terr * mix(0.008, 0.022, fade_far) + off_dir * (0.012 * s1), is_rosette);
            let w_off = width_dir * (side_u * half_w * w_prof);
            cur_world = r_base + bez_cur + w_off;
            prev_world = r_base + bez_prev + w_off;
        }
    } else {
        let w_mul = select(1.0, 0.35, blade_kind >= 3.5);
        let arch_h = h * (t_v - arch_drop * t_v * t_v);
        let curve = t_v * sqrt(max(t_v, 1e-4));
        let arch_l_cur = (bend + wind_wave_cur * w_mul) * curve;
        let arch_l_prev = (bend + wind_wave_prev * w_mul) * curve;
        let base_off = root_blade + up * arch_h + width_dir * (side_u * half_w);
        cur_world = base_off + lean_dir * arch_l_cur;
        prev_world = base_off + lean_dir * arch_l_prev;
    }

    var out: LbVelOut;
    out.clip = frame.view_proj * vec4<f32>(cur_world, 1.0);
    out.cur = skyu.vp * vec4<f32>(cur_world, 1.0);
    out.prev = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
    out.cut = vec4<f32>(t_v, side_u, s3, blade_kind);
    return out;
}

fn lb_vel_encode(cur: vec4<f32>, prev: vec4<f32>) -> vec4<f32> {
    let cw = select(cur.w, 1.0, abs(cur.w) < 1e-6);
    let pw = select(prev.w, 1.0, abs(prev.w) < 1e-6);
    let c = cur.xy / cw;
    let p = prev.xy / pw;
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
}

// Discard-free Early-Z velocity fragment entry when LB_LAWN_PHOTOREAL is false.
@fragment
fn lawn_vel_fs(in: LbVelOut) -> @location(0) vec4<f32> {
    return lb_vel_encode(in.cur, in.prev);
}

// Photoreal velocity fragment entry matching lawn_blades_draw.wgsl wildflower head cutout.
@fragment
fn lawn_vel_pr_fs(in: LbVelOut) -> @location(0) vec4<f32> {
    if (in.cut.w >= 6.5 && in.cut.w < 8.5 && in.cut.x > 0.77) {
        let uv_fl = vec2<f32>(in.cut.y, (in.cut.x - 0.89) / 0.11);
        let r_fl = length(uv_fl);
        let ang_fl = atan2(uv_fl.y, uv_fl.x);
        let b_seed = in.cut.z;
        var shape_r: f32;
        if (in.cut.w < 7.5) {
            shape_r = 0.78 + 0.17 * cos(ang_fl * 13.0 + b_seed * 6.2831853) + 0.06 * sin(ang_fl * 23.0 - b_seed * 9.0);
        } else if (b_seed < 0.72) {
            shape_r = 0.72 + 0.22 * abs(cos(ang_fl * 4.5 + b_seed * 6.2831853));
        } else {
            shape_r = 0.78 + 0.14 * cos(ang_fl * 17.0 + b_seed * 11.0);
        }
        if (r_fl > shape_r) {
            discard;
        }
    }
    return lb_vel_encode(in.cur, in.prev);
}
