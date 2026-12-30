// Near-field 3D manicured lawn grass blades in the city pass (appended to
// `look::city_shader_source_variant_probes(Plane, Near, false)`).
//
// Group 0: minimal draw.wgsl frame + stand-in object/probe bindings for look_light.
// Group 1: the look's main bind group (`look_light`, shadows, sky, AO, fog).
// Group 2: `lb_tufts` storage buffer emitted by `lawn_blades_cull.wgsl`.
//
// Each tuft draws 60 indices (20 triangles = 4 fanned gracefully arched
// 3-segment curved blades; within 24 m inside organic sweeping clover drifts
// or rare sunny dandelion pockets, blade 3 blooms into a cupped 5-petal blossom).

@group(2) @binding(0) var<storage, read> lb_tufts: array<LbTuft>;

struct LbOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) n_terr: vec3<f32>,
    @location(2) n_blade: vec3<f32>,
    // x = v_t along blade [0..1] (or petal radius for flowers),
    // y = lush_ring [0..1] (tree/canopy moisture & border richness),
    // z = blade seed in [0..1],
    // w = flower_kind (0.0 grass blade, 1.0 white clover/daisy, 2.0 golden dandelion,
    //                  3.0 straw tuft, 4.0 curled thatch, 5.0 weed rosette, 6.0 clover cluster,
    //                  7.0 photoreal dandelion, 8.0 photoreal white daisy/puffball, 9.0 tall wild seed-stalk,
    //                  10.0 photoreal dried fallen leaf)
    @location(3) blade: vec4<f32>,
    // x = side_u (-1..+1 for V-fold midrib), y = crown_r (0..1), z = fade_far (0..1), w = tuft_sp (0..1)
    @location(4) extra: vec4<f32>,
    // x = flush_edge_w (0..1), y = wall_k (0..1) — zero when !LB_LAWN_PHOTOREAL
    @location(5) edge_info: vec2<f32>,
};

@vertex
fn lawn_vs(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> LbOut {
    return grass_live(vi, ii);
}

fn grass_live(vi: u32, ii: u32) -> LbOut {
    return grass_pose(vi, ii, frame.cam_pos.xyz, skyu.wet.w, skyu.wind);
}

fn grass_pose(vi: u32, ii: u32, grass_eye: vec3f, grass_clock: f32, grass_wind: vec4f) -> LbOut {
    var out: LbOut;
    if (ii >= arrayLength(&lb_tufts)) {
        out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
        out.world = vec3<f32>(0.0);
        out.n_terr = vec3<f32>(0.0, 1.0, 0.0);
        out.n_blade = vec3<f32>(0.0, 1.0, 0.0);
        out.blade = vec4<f32>(0.0);
        out.extra = vec4<f32>(0.0);
        out.edge_info = vec2<f32>(0.0);
        return out;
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

    let blade_idx = vi / 15u; // 0..3 (4 curved 3-segment blades per tuft)
    let local_vi = vi % 15u;  // 0..14 (5 triangles per blade)
    let bf = f32(blade_idx);

    let s0 = fract(t_seed * 13.71 + bf * 0.2713);
    let s1 = fract(t_seed * 29.17 + bf * 0.6181);
    let s2 = fract(t_seed * 47.83 + bf * 0.1917);
    let s3 = fract(t_seed * 71.39 + bf * 0.4331);

    // Phototropic upward growth axis (real hillside grass grows primarily toward the sky,
    // tilting only ~35% with slope normal — eliminates sideways-sticking spikes on steep hills).
    let up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n_terr, 0.35));
    let ref_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.85);
    let t1 = normalize(cross(ref_axis, up));
    let t2 = cross(up, t1);

    let p = root.xz;
    let q = lb_warp(p);
    let dist = distance(root, grass_eye);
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
        // Keep all vertices of each tuft on the same side of the transition.
        let d = palace_edge_distance(root.xz);
        let r = 0.043 + 0.116 * t_seed + 0.069 * tuft.leaf_drift;
        shoulder = (1.0 - smoothstep(0.0, r, d)) * (1.0 - smoothstep(7.5, 12.0, dist));
    }

    // Sweeping natural white clover / daisy ribbons & rare tiny golden dandelion flecks (0..26 m).
    let cl_a = lb_noise2(lb_turn(q, 0.42) / vec2<f32>(16.0, 5.2) + vec2<f32>(1.4, 3.8));
    let cl_b = lb_noise2(lb_turn(p, -0.35) / 2.6 + vec2<f32>(7.2, 4.1));
    var cl_drift = smoothstep(0.44, 0.72, cl_a * 0.72 + cl_b * 0.28);
    var dn_drift = smoothstep(0.56, 0.84, lb_noise2(p / 3.4 + vec2<f32>(14.7, 2.3)));
    let flower_fade = 1.0 - smoothstep(16.0, 26.0, dist);
    var is_clover = (blade_idx == 3u) && (cl_drift > 0.18) && (t_seed < 0.24 * cl_drift) && (flower_fade > 0.08);
    var is_dandelion = !is_clover && (blade_idx == 3u) && (dn_drift > 0.24) && (t_seed > 1.0 - 0.022 * dn_drift) && (flower_fade > 0.08);
    if (LB_LAWN_MIX) {
        // Coarse clumping field so flowers appear in sparse natural patches, never uniformly peppered.
        let clump_macro = smoothstep(0.68, 0.86, lb_noise2(lb_turn(q, 0.31) / 18.0 + vec2<f32>(5.2, 11.7)));
        let clump_micro = smoothstep(0.56, 0.82, lb_noise2(p / 2.2 + vec2<f32>(3.1, 8.9)));
        let cl_patch = clump_macro * clump_micro;
        let dn_patch = smoothstep(0.72, 0.90, lb_noise2(lb_turn(q, -0.48) / 15.0 + vec2<f32>(9.4, 1.8))) * dn_drift;
        is_clover = (blade_idx == 3u) && (cl_patch > 0.22) && (t_seed < 0.18 * cl_patch) && (flower_fade > 0.08);
        is_dandelion = !is_clover && (blade_idx == 3u) && (dn_patch > 0.28) && (t_seed > 1.0 - 0.018 * dn_patch) && (flower_fade > 0.08);
    }
    if (LB_LAWN_PHOTOREAL) {
        // Zero uniform single-pixel white flower dots; clover is rendered as real 3D broadleaf clusters below.
        is_clover = false;
        is_dandelion = false;
    }

    if (is_clover || is_dandelion) {
        let f_ang = t_seed * 6.2831853;
        let f_off = (t1 * cos(f_ang) + t2 * sin(f_ang)) * mix(0.016, 0.052, s0);
        let f_center = root + f_off + up * (tuft_h * mix(0.82, 1.06, s1));
        let rad = mix(0.010, 0.0165, s2) * mix(1.0, 1.55, smoothstep(5.0, 20.0, dist)) * flower_fade;
        let tilt = normalize(up + (t1 * cos(f_ang + 1.1) + t2 * sin(f_ang + 1.1)) * 0.24);
        let ft1 = normalize(cross(ref_axis, tilt));
        let ft2 = cross(tilt, ft1);

        // 5-petal cupped radial blossom using all 5 triangles (15 vertices).
        var lp = vec3<f32>(0.0);
        var radial = 0.0;
        let tri = local_vi / 3u;     // 0..4
        let corner = local_vi % 3u;  // 0 = center, 1..2 = petal rim
        if (corner > 0u) {
            let k = (tri + corner - 1u) % 5u;
            let a = f_ang + f32(k) * 1.2566371;
            let petal_r = rad * mix(0.88, 1.10, fract(s3 * 7.3 + f32(k) * 0.37));
            lp = (ft1 * cos(a) + ft2 * sin(a)) * petal_r + tilt * (petal_r * 0.24);
            radial = 1.0;
        } else {
            lp = -tilt * (rad * 0.12);
            radial = 0.0;
        }
        let world = f_center + lp;
        out.clip = zstab_project(world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);
        out.world = world;
        out.n_terr = n_terr;
        out.n_blade = tilt;
        out.blade = vec4<f32>(radial, lush_ring, s3, select(2.0, 1.0, is_clover));
        out.extra = vec4<f32>(0.0);
        out.edge_info = vec2<f32>(0.0);
        return out;
    }

    // Skip blades that have faded out before evaluating their shape and wear.
    // The legacy flower fan above has its own visibility rule.
    var kept_share = 1.0;
    var rank_keep = 1.0;
    if (LB_LAWN_KINDS || LB_LAWN_PHOTOREAL) {
        // TAA-safe sub-pixel stability: deterministic per-cell hash rank, density thinning with
        // distance, 1/sqrt(kept_share) width widening, and smooth coverage fade before drop.
        let b_rank = (bf + s0) * 0.25;
        let cg_thin_k = select(0.0, smoothstep(0.95, 0.72, n_terr.y), LB_CORRIDOR_GRASS);
        let pr_thin_start = max(select(9.5, 14.5, flush_edge_w > 0.25 || wall_k > 0.25), mix(9.5, 24.0, cg_thin_k));
        let thin_start = select(5.5, pr_thin_start, LB_LAWN_PHOTOREAL);
        let thin_exp = select(0.72, 0.85, LB_LAWN_PHOTOREAL);
        kept_share = clamp(pow(thin_start / max(dist, thin_start), thin_exp), 0.25, 1.0);
        rank_keep = clamp((kept_share - b_rank) / 0.16, 0.0, 1.0);
        if (rank_keep <= 0.001) {
            out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
            out.world = vec3<f32>(0.0);
            out.n_terr = vec3<f32>(0.0, 1.0, 0.0);
            out.n_blade = vec3<f32>(0.0, 1.0, 0.0);
            out.blade = vec4<f32>(0.0);
            out.extra = vec4<f32>(0.0);
            out.edge_info = vec2<f32>(0.0);
            return out;
        }
    }

    // Smooth 3-segment (5-triangle) gracefully arched grass blade tapering organically to a fine tip.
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

    // Organic radial clump spread (4 blades fanned with natural irregularity), sunk 2.4 cm
    // into terrain so curved hillsides and walkway transitions never show floating roots.
    let fan_az = t_seed * 6.2831853 + bf * 1.5707963 + (s0 - 0.5) * 1.25;
    let off_r = mix(0.014, 0.056, s1) * min(w_scale, 1.65);
    let off_dir = t1 * cos(fan_az) + t2 * sin(fan_az);
    var root_blade = root + off_dir * off_r - n_terr * 0.024;

    // Gentle broad hillside wind-flow field (~11 m swirl) + live breeze sway (frozen in --shots).
// sf:NATURAL_GRASS-
    let flow_ang = lb_noise2(p * 0.09 + vec2<f32>(3.1, 7.4)) * 6.2831853;
    let flow_vec = t1 * cos(flow_ang) + t2 * sin(flow_ang);
// sf:end
// sf:NATURAL_GRASS+
    // Bend in the direction of the last cut, projected onto this slope.
    // Keep the radial fan and live wind independent of the mowing direction.
    let growth = unpack4x8unorm(tuft.growth);
    let lay = vec3<f32>(growth.x, 0.0, growth.y);
    let flow_vec = (lay - up * dot(up, lay)) * (2.0 * growth.z - 1.0);
// sf:end
    let wind_t = grass_clock;
    var wind_wave = sin(wind_t * 2.1 + dot(p, vec2<f32>(0.42, 0.29)) + s0 * 2.0) * 0.015;
    if (LB_CORRIDOR_GRASS) {
        // Traveling coastal hillside breeze gust (frozen cleanly in --shots when wind_t is static).
        let gust = sin(wind_t * 1.45 + dot(p, vec2<f32>(0.21, 0.29))) * cos(wind_t * 0.72 + dot(p, vec2<f32>(-0.16, 0.24)));
        wind_wave = wind_wave + gust * (0.012 + 0.016 * smoothstep(0.985, 0.76, n_terr.y));
    }

    // Varied organic clump splay (high radial splay + soft wind sweep -> zero uniform diagonal comb ticks).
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
        // Terrain-tangent near root placement with shallow 8 mm sink (scaling to 22 mm at distance)
        // so the full arched blade base and low curled thatch sit cleanly above the earthy soil floor.
        let off_pr = mix(0.008, 0.036, s1) * min(w_scale, 1.55);
        let off_xz = off_dir.xz * off_pr;
        let off_y = -(n_terr.x * off_xz.x + n_terr.z * off_xz.y) / max(n_terr.y, 0.35);
        let sink_m = mix(0.008, 0.022, fade_far);
        root_blade = root + vec3<f32>(off_xz.x, off_y, off_xz.y) - n_terr * sink_m;
        // Domain-warped organic tuft crown clumping (~0.19 m cells): pull roots gently toward each
        // jittered tuft crown so natural inter-tuft thatch pockets open organically, and fan outer
        // rim blades radially outward into lush overarching tufts.
        let to_crown = tuft.to_crown;
        let c_dist = length(to_crown);
        crown_r = clamp(c_dist / 0.11, 0.0, 1.0);
        // Pull blade root gently toward tuft crown (strictly tangent to terrain plane).
        let pull_xz = to_crown * (0.16 * (1.0 - fade_far * 0.75));
        let pull_y = -(n_terr.x * pull_xz.x + n_terr.z * pull_xz.y) / max(n_terr.y, 0.35);
        root_blade = root_blade + vec3<f32>(pull_xz.x, pull_y, pull_xz.y);
        if (c_dist > 1e-4) {
            let rad_xz = -to_crown / c_dist;
            let rad_3d = normalize(vec3<f32>(rad_xz.x, -(n_terr.x * rad_xz.x + n_terr.z * rad_xz.y) / max(n_terr.y, 0.35), rad_xz.y));
            raw_lean = mix(raw_lean, rad_3d * 0.94 + flow_vec * 0.22, 0.64 * crown_r);
        }
        // Organic flush border grass-over-concrete overhang (10-18 cm draping clusters) vs vertical
        // retaining-wall foot tufts (leaning softly along/kissing the weathered wall base).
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
            let wall_push = select(mix(-0.35, 0.24, s2), mix(-0.48, 0.04, s2), LB_CORRIDOR_GRASS);
            let w_lean2 = normalize(w_tan2 * (tan_sign * mix(0.65, 1.0, s1)) + w_dir2 * wall_push);
            let w_lean3 = normalize(vec3<f32>(w_lean2.x, 0.10, w_lean2.y));
            raw_lean = mix(raw_lean, w_lean3, wall_k * 0.78);
        }
    }
    let lean_dir = normalize(raw_lean);
    var width_dir = normalize(cross(up, lean_dir));

    // View-angle twist prevents razor-thin edge-on blades and sub-pixel TAA shimmer.
    let to_cam = normalize(grass_eye - root_blade);
    let cam_horiz = to_cam - up * dot(to_cam, up);
    let ch_len = length(cam_horiz);
    if (ch_len > 1e-4) {
        let ch = cam_horiz / ch_len;
        let edge_on = 1.0 - smoothstep(0.0, 0.52, abs(dot(lean_dir, ch)));
        let bill_w = normalize(cross(up, ch));
        let sign_w = select(-1.0, 1.0, dot(width_dir, bill_w) >= 0.0);
        // Keep the view-facing compensation for subpixel foliage only.
        width_dir = normalize(mix(width_dir, bill_w * sign_w, edge_on * mix(0.54, 0.10, resolved)));
    }

    // Organic 3.8 m / 9.5 m growth-cluster height wave + lush-vs-trampled length variety (6..16 cm).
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
    // Diverse supple natural arch: lush overarching ribbons instead of rigid vertical spikes.
    var bend = mix(0.54, 1.18, pow(s1, 1.25)) * h;
    var arch_drop = 0.34;
    var edge_spill = 0.0;
    if (LB_LAWN_PHOTOREAL) {
        // Macro height & vigor variation + radial tuft crown height/arch profile: upright inner
        // blades transitioning into supple overarching outer ribbons that canopy-cover ~75-85%.
// sf:NATURAL_GRASS-
        let h_clump = tuft_sp * 0.55 + lb_noise2(p / 2.6 + vec2<f32>(9.2, 1.8)) * 0.45;
// sf:end
// sf:NATURAL_GRASS+
        let h_clump = 0.25 + tuft_sp * 0.50;
// sf:end
        let h_var = mix(0.72, 1.38, h_clump) * mix(1.16, 0.80, crown_r * crown_r);
        let hill_k = select(0.0, smoothstep(0.985, 0.76, n_terr.y), LB_CORRIDOR_GRASS);
        h = tuft_h * h_var * mix(0.84, 1.18, s2) * mix(1.0, mix(0.84, 1.30, s2), hill_k) * mix(1.0, 0.74, dry_k);
        // Natural lush turf blade width tapering cleanly to fine tips; widens subtly with distance.
        let near_w_mul = mix(0.96, 1.24, fade_far);
        half_w = half_w * mix(0.96, 1.22, s0) * near_w_mul * (1.0 + 0.28 * flush_edge_w + 0.20 * wall_k);
        let arch_k = clamp(crown_r * 0.55 + pow(s1, 1.10) * 0.45 + wear_thin * 0.22 + wear_bare * 0.28, 0.0, 1.0);
        bend = h * select(mix(0.38, 1.38, arch_k), mix(0.30, 0.80, arch_k), is_wall_foot);
        arch_drop = select(mix(0.14, 0.42, arch_k), mix(0.10, 0.28, arch_k), is_wall_foot);
        if (!is_wall_foot && flush_edge_w > 0.04) {
            // Irregular flush border clumps drape 10-18 cm organically over the flush
            // sidewalk/curb/walkway lip, breaking the straight polygon seam without spiky tips.
            edge_spill = smoothstep(0.10, 0.70, flush_edge_w) * mix(0.45, 1.0, smoothstep(0.04, 0.45, s1)) * (1.0 - fade_far * 0.50);
            bend = bend + edge_spill * mix(0.145, 0.245, s2);
            arch_drop = mix(arch_drop, min(arch_drop + 0.10, 0.48), edge_spill);
        }
    }
    var blade_kind = 0.0; // 0.0 live, 3.0 straw wisp, 4.0 curled thatch, 5.0 weed rosette, 6.0 clover cluster, 7.0 dandelion, 8.0 daisy/puffball, 9.0 wild seed-stalk
    if (LB_LAWN_KINDS || LB_LAWN_PHOTOREAL) {
        let cov_scale = 1.0 / sqrt(kept_share);
        let smooth_grow = sqrt(rank_keep);
        h = h * smooth_grow;
        half_w = max(half_w * cov_scale * smooth_grow, dist * 0.00062);

        // Per-cell/tuft botanical kind selection (world-locked hash + organic wind-seeded colonies).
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
            // Organic wind-seeded wildflower colonies (~14-16% total area in natural groups of 2-6 stems,
            // NEVER uniform confetti), kept cleanly away from retaining-wall bases (`wall_k < 0.15`).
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
            // Crisp scattered dried fallen leaves nestled in park-to-sidewalk seams, tree drip lines & worn patches.
            let leaf_drift = tuft.leaf_drift;
            let med_leaf_gate = select(1.0, select(0.16, 0.70, flush_edge_w > 0.08 || lush_ring > 0.34), is_med_vs);
            let leaf_site = clamp(
                flush_edge_w * select(0.95, 1.32, LB_CORRIDOR_GRASS)
                    + wall_k * select(0.45, 0.96, LB_CORRIDOR_GRASS)
                    + smoothstep(0.18, 0.56, lush_ring) * 0.72 + wear_thin * 0.55 + wear_bare * 0.65,
                0.0,
                1.35,
            ) * (0.45 + 0.65 * leaf_drift) * med_leaf_gate;
            let leaf_fade_pr = (1.0 - smoothstep(13.0, 19.5, dist)) * smoothstep(0.72, 0.88, n_terr.y);
            // Spend an existing blade on windblown litter. Sparse on the
            // grass, more frequent against the curved paving and plinths.
            let drift_leaf = arcade_lawn && tuft_h_leaf < (0.011 + 0.048 * max(shoulder, wall_k)) * (0.44 + leaf_drift);
            let is_leaf_blade = !is_dan_tuft && !is_dai_tuft && !is_weed_tuft && !is_stalk_blade
                && (blade_idx == 2u) && leaf_fade_pr > 0.08 && (drift_leaf || (leaf_site > 0.14
                && tuft_h_leaf < (mix(0.048, 0.135, smoothstep(2.5, 11.0, dist)) * leaf_site)));

            if (is_dan_tuft && blade_idx == 0u) {
                blade_kind = 7.0; // Yellow Dandelion (`Taraxacum`): upright slender stem + jagged yellow head
                h = h * mix(1.20, 1.55, s2) * fl_fade_pr;
                bend = h * mix(0.18, 0.42, s1);
            } else if (is_dan_tuft && blade_idx > 0u) {
                blade_kind = 5.0; // Basal dandelion rosette leaves hugging ground around stem
                h = h * mix(0.40, 0.56, s2);
                bend = h * mix(1.55, 2.25, s1);
                half_w = half_w * mix(2.2, 2.8, s3);
                arch_drop = 0.62;
            } else if (is_dai_tuft && blade_idx == 1u) {
                blade_kind = 8.0; // White Clover / Wild Daisy & Fluffy Dandelion Seed-Head
                let h_mul = select(mix(0.95, 1.28, s2), mix(1.18, 1.48, s2), s3 >= 0.72);
                h = h * h_mul * fl_fade_pr;
                bend = h * mix(0.22, 0.48, s1);
            } else if (is_weed_tuft && blade_idx <= 2u) {
                blade_kind = 5.0; // Clustered broadleaf rosette weed (`Plantago`/broadleaf)
                h = h * mix(0.38, 0.54, s2);
                bend = h * mix(1.60, 2.35, s1);
                half_w = half_w * mix(2.2, 3.0, s3);
                arch_drop = 0.64;
            } else if (is_stalk_blade) {
                blade_kind = 9.0; // Occasional tall wild seed-stalk / foxtail
                h = h * mix(1.45, 1.90, s2);
                bend = h * mix(0.45, 0.88, s1);
                half_w = half_w * 0.68;
                arch_drop = 0.24;
            } else if (is_leaf_blade) {
                blade_kind = 10.0; // Crisp resting dried golden-brown/russet fallen leaf (3.6-7.0 cm)
                h = h * leaf_fade_pr;
            } else if (clover_p > 0.20 && kind_h < 0.06 * clover_p) {
                blade_kind = 6.0; // subtle 3-leaf clover broadleaf cluster
                h = h * mix(0.48, 0.66, s2);
                bend = h * mix(1.0, 1.55, s1);
                half_w = half_w * 1.45;
                arch_drop = 0.44;
            } else if (kind_h < thatch_cut) {
                blade_kind = 4.0; // low horizontal curled warm-brown thatch strand weaving above soil
                h = clamp(h * mix(0.30, 0.46, s2), 0.026, 0.048);
                bend = h * mix(1.50, 2.25, s1);
                half_w = half_w * 0.80;
                arch_drop = 0.62;
            } else if (kind_h < thatch_cut + straw_cut) {
                blade_kind = 3.0; // scattered tan/ochre dry straw wisp (shorter & slenderer)
                h = h * mix(0.70, 0.88, s2);
                bend = bend * mix(1.25, 1.50, s1);
                half_w = half_w * 0.72;
                arch_drop = min(arch_drop + 0.14, 0.56);
            }
        } else {
            if (kind_h < 0.045 * weed_p) {
                blade_kind = 5.0; // flat weed rosette
                h = h * 0.42;
                bend = h * mix(1.4, 2.0, s1);
                half_w = half_w * 1.55;
                arch_drop = 0.52;
            } else if (kind_h < thatch_cut) {
                blade_kind = 4.0; // low horizontal curled warm-brown thatch strand
                h = h * mix(0.36, 0.52, s2);
                bend = h * mix(1.50, 2.25, s1);
                half_w = half_w * 0.80;
                arch_drop = 0.62;
            } else if (kind_h < thatch_cut + straw_cut) {
                blade_kind = 3.0; // dying/dead straw tuft
                h = h * 0.92;
                bend = bend * 1.28;
                half_w = half_w * 0.84;
                arch_drop = 0.40;
            }
        }
    }

    // The maintained strip along the Palace walk is clipped. Preserve
    // the growth pattern and taper the cut at traffic-worn margins.
    if (palace_cut > 0.0 && blade_kind < 9.5) {
        let cap = mix(0.029, 0.064, tuft_sp) * (1.0 - 0.34 * flush_edge_w);
        let east = palace_east(root.xz);
        let clipped = min(h * (0.81 + 0.18 * east), cap * (0.81 + 0.33 * s2 + east * (0.12 + 0.28 * s1)));
        h = mix(h, clipped, palace_cut);
        bend = mix(bend, min(bend, clipped * (0.54 + 0.56 * s1)), palace_cut);
        half_w *= 1.0 - (0.53 - 0.15 * east) * palace_cut * (1.0 - fade_far);
        if (CINEMATIC_SURFACES && blade_kind < 4.5) {
            // Fine upright inner stems and bent outer leaves. Keep the
            // original coverage of distant tufts and broadleaf silhouettes.
            let close = east * (1.0 - fade_far);
            let fan = clamp(0.65 * crown_r + 0.35 * s1, 0.0, 1.0);
            half_w *= 1.0 - close * (0.47 - 0.22 * s2);
            h *= 1.0 + close * (0.41 * s2 - 0.12);
            bend *= 1.0 + close * (0.74 * fan - 0.41);
        }
        if (PALACE_LAWN_LAYERS && blade_kind < 4.5) {
            // Irregular clipped crowns. The same tuft shares a shorter cut
            // in the worn strip, with occasional taller stems left standing.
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
        // A whole tuft recedes into the same opening as its ground sample.
        // Leave occasional dry filaments in the thin parts of a clump.
        let dry_stem = blade_kind >= 2.5 && blade_kind < 4.5;
        let loss = smoothstep(0.12 + 0.28 * t_seed, 0.86, gaps);
        let survival = 1.0 - loss * select(0.96, 0.69, dry_stem);
        let fine = mix(0.40, 0.76, s1);
        half_w *= survival * mix(1.0, fine, resolved);
        let length_scale = survival * mix(1.0, 0.77 + 0.54 * t_seed, resolved);
        h *= length_scale;
        bend *= length_scale;
        // A gentle torsion along the midrib changes the visible width and
        // the lighting normal without changing the number of vertices.
        width_dir = normalize(width_dir + lean_dir * (resolved * t_v * (1.35 * s2 - 0.675)));
    }
    var world: vec3<f32>;
    var n_face: vec3<f32>;
    if (LB_LAWN_PHOTOREAL) {
        let w_bend = bend + wind_wave * select(1.0, 0.35, blade_kind >= 3.5 && blade_kind < 6.5);
        if (blade_kind >= 6.5 && blade_kind < 8.5) {
            // Photoreal Yellow Dandelion (7.0) & White Clover/Wild Daisy/Puffball (8.0):
            // triangles 0..1 (vi 0..5) = upright slender stem; triangles 2..3 (vi 6..11) = flared
            // hybrid sky-cupped/camera-facing blossom head quad; triangle 4 (vi 12..14) = degenerate.
            let fl_p1 = up * (h * 0.62) + lean_dir * (w_bend * 0.24);
            let fl_p2 = up * (h * 0.96) + lean_dir * (w_bend * 0.56);
            let is_dan_fl = blade_kind < 7.5;
            // True SF park dandelion scale (~1.5-3.1 cm diameter, `0.0075..0.0155 m` radius) and
            // delicate white clover/wild daisy blossoms (~1.8-3.4 cm diameter).
            let fl_r = select(
                clamp(half_w * mix(2.2, 3.0, s2), 0.0085, 0.0185),
                clamp(half_w * mix(1.65, 2.35, s2), 0.0075, 0.0155),
                is_dan_fl,
            ) * mix(1.0, 1.18, fade_far);
            let fl_center = root_blade + fl_p2 + up * (fl_r * 0.14);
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
                let bez = fl_p1 * (2.0 * omt * st) + fl_p2 * (st * st);
                let stem_hw = max(half_w * 0.36, dist * 0.00045);
                world = root_blade + bez + width_dir * (side_u * stem_hw);
                let tang = normalize(fl_p1 * (2.0 * (1.0 - 2.0 * st)) + fl_p2 * (2.0 * st));
                n_face = normalize(cross(width_dir, tang) + width_dir * (side_u * 0.55));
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
                // Natural 3D sky-cupped orientation with per-flower random pitch/roll & minimal
                // camera tilt (<= 0.14 on dandelions, <= 0.24 on tiny white clover) — zero flat stickers.
                let tilt_az = s0 * 6.2831853;
                let tilt_amt = mix(0.20, 0.54, s1);
                let rand_dir = t1 * cos(tilt_az) + t2 * sin(tilt_az);
                let nat_up = normalize(up + rand_dir * tilt_amt);
                let view_k = select(0.24, 0.14, is_dan_fl);
                let fl_tilt = normalize(mix(nat_up, to_cam, view_k));
                let fl_ref = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(fl_tilt.x) > 0.85);
                let fl_right = normalize(cross(fl_ref, fl_tilt));
                let fl_up = cross(fl_tilt, fl_right);
                world = fl_center + (fl_right * uv_q.x + fl_up * uv_q.y) * fl_r;
                n_face = normalize(up * 0.72 + nat_up * 0.28);
            } else {
                t_v = 0.0;
                side_u = 0.0;
                world = fl_center;
                n_face = up;
            }
        } else if (blade_kind >= 9.5) {
            // Resting 3D dried fallen leaf (3.6-7.0 cm oval quad nestled in lower-mid grass canopy,
            // terrain-tangent with gentle organic pitch/roll curl; triangles 2..4 degenerate).
            let leaf_lift = mix(0.014, 0.036, s1) * (1.0 - wear_bare * 0.45);
            let leaf_center = root_blade + n_terr * mix(leaf_lift, 0.008, gaps);
            if (local_vi < 6u) {
                var uv_l = vec2<f32>(0.0);
                switch local_vi {
                    case 0u: { t_v = 0.00; side_u = -1.0; uv_l = vec2<f32>(-1.0, -1.0); }
                    case 1u: { t_v = 1.00; side_u = -1.0; uv_l = vec2<f32>( 1.0, -1.0); }
                    case 2u: { t_v = 0.00; side_u =  1.0; uv_l = vec2<f32>(-1.0,  1.0); }
                    case 3u: { t_v = 1.00; side_u = -1.0; uv_l = vec2<f32>( 1.0, -1.0); }
                    case 4u: { t_v = 1.00; side_u =  1.0; uv_l = vec2<f32>( 1.0,  1.0); }
                    default: { t_v = 0.00; side_u =  1.0; uv_l = vec2<f32>(-1.0,  1.0); }
                }
                let leaf_az = s0 * 6.2831853;
                let leaf_tilt = mix(0.10, 0.34, s1);
                let l_tilt_dir = t1 * cos(leaf_az + 1.1) + t2 * sin(leaf_az + 1.1);
                let leaf_n = normalize(n_terr + l_tilt_dir * leaf_tilt);
                let l_dir_raw = t1 * cos(leaf_az) + t2 * sin(leaf_az);
                let l_fwd = normalize(l_dir_raw - leaf_n * dot(l_dir_raw, leaf_n));
                let l_side = cross(leaf_n, l_fwd);
                let leaf_hx = select(mix(0.018, 0.035, s2) * mix(1.0, 1.15, fade_far), mix(0.043, 0.079, s2), arcade_lawn);
                let leaf_hy = leaf_hx * select(mix(0.42, 0.62, s3), mix(0.16, 0.29, s3), arcade_lawn);
                // Slight natural curled edge upward along margins:
                let edge_curl = (uv_l.y * uv_l.y) * leaf_hx * 0.16;
                world = leaf_center + l_fwd * (uv_l.x * leaf_hx) + l_side * (uv_l.y * leaf_hy) + leaf_n * edge_curl;
                n_face = normalize(leaf_n - l_side * (uv_l.y * 0.28));
            } else {
                t_v = 0.0;
                side_u = 0.0;
                world = leaf_center;
                n_face = n_terr;
            }
        } else {
            // Quadratic Bezier arch along t_v (0..1): rises upright from crown, crests & gracefully
            // arches outward at the upper third. Overhanging border blades rise cleanly above the
            // flush lip (`p1_h ~ 0.82`) then drape low (`p2_h ~ 0.16..0.36`) across the concrete.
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
            let p1 = up * (h * p1_h) + lean_dir * (w_bend * mix(0.24, 0.36, edge_spill));
            let p2 = up * (h * p2_h) + lean_dir * w_bend;
            let omt = 1.0 - t_v;
            let bez = p1 * (2.0 * omt * t_v) + p2 * (t_v * t_v);
            // Broadleaf rosette ovate contour (narrow petiole -> wide rounded belly) & feathery seed-stalk head flare:
            var w_prof = 1.0;
            if (is_rosette) {
                w_prof = mix(0.48, 1.22, sin(t_v * 3.14159265));
            } else if (is_stalk) {
                w_prof = mix(1.0, 1.55, smoothstep(0.55, 0.82, t_v));
            }
            // Pull broadleaf rosette leaves snugly into a shared root crown:
            let r_base = select(root_blade, root - n_terr * mix(0.008, 0.022, fade_far) + off_dir * (0.012 * s1), is_rosette);
            world = r_base + bez + width_dir * (side_u * half_w * w_prof);
            let tang = normalize(p1 * (2.0 * (1.0 - 2.0 * t_v)) + p2 * (2.0 * t_v));
            n_face = normalize(cross(width_dir, tang) + width_dir * (side_u * select(0.68, 0.42, is_rosette)));
        }
    } else {
        let arch_h = h * (t_v - arch_drop * t_v * t_v);
        let arch_l = (bend + wind_wave * select(1.0, 0.35, blade_kind >= 3.5)) * (t_v * sqrt(max(t_v, 1e-4)));
        world = root_blade + up * arch_h + lean_dir * arch_l + width_dir * (side_u * half_w);

        // Smooth analytic curved-blade normal with crisp midrib keel convexity for velvety satin sheen.
        let tang = normalize(up * max(1.0 - 2.0 * arch_drop * t_v, 0.14) + lean_dir * (1.5 * (bend / max(h, 0.01)) * sqrt(max(t_v, 1e-4))));
        n_face = normalize(cross(width_dir, tang) + width_dir * (side_u * 0.36));
    }

    out.clip = zstab_project(world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);
    out.world = world;
    out.n_terr = n_terr;
    out.n_blade = n_face;
    out.blade = vec4<f32>(t_v, lush_ring, s3, blade_kind);
// sf:NATURAL_GRASS-
    out.extra = vec4<f32>(side_u, crown_r, fade_far, tuft_sp);
// sf:end
// sf:NATURAL_GRASS+
    out.extra = vec4<f32>(side_u, crown_r, fade_far, f32(tuft.pigment));
// sf:end
    out.edge_info = vec2<f32>(flush_edge_w, wall_k);
    return out;
}

fn grass_cut(blade: vec4f, extra: vec4f) -> bool {
    if (!LB_LAWN_PHOTOREAL) { return false; }
    let t = clamp(blade.x, 0.0, 1.0);
    if (blade.w >= 9.5) {
        let x = t * 2.0 - 1.0;
        return abs(x) > 0.96 || abs(extra.x) > (1.0 - x * x) * (1.0 - 0.14 * x) * 0.92;
    }
    if (blade.w < 6.5 || blade.w >= 8.5 || t <= 0.77) { return false; }
    let uv = vec2f(extra.x, (t - 0.89) / 0.11);
    let ang_fl = atan2(uv.y, uv.x);
    let b_seed = blade.z;
    var radius: f32;
    if (blade.w < 7.5) {
        radius = 0.78 + 0.17 * cos(ang_fl * 13.0 + b_seed * 6.2831853) + 0.06 * sin(ang_fl * 23.0 - b_seed * 9.0);
    } else if (b_seed < 0.72) {
        radius = 0.72 + 0.22 * abs(cos(ang_fl * 4.5 + b_seed * 6.2831853));
    } else {
        radius = 0.78 + 0.14 * cos(ang_fl * 17.0 + b_seed * 11.0);
    }
    return length(uv) > radius;
}

fn lb_shade(in: LbOut, front: bool) -> vec4<f32> {
    let v = normalize(frame.cam_pos.xyz - in.world);
    let n_terr = normalize(in.n_terr);
    var n_blade = normalize(in.n_blade);
    if (!front) {
        n_blade = -n_blade;
    }

    let t_v = clamp(in.blade.x, 0.0, 1.0);
    let lush_ring = clamp(in.blade.y, 0.0, 1.0);
    let b_seed = in.blade.z;
    let flower_kind = in.blade.w;
    let is_flower = flower_kind > 0.5 && flower_kind < 2.5;
    let kinds_on = LB_LAWN_KINDS || LB_LAWN_PHOTOREAL;
    let is_straw_tuft = kinds_on && flower_kind >= 2.5 && flower_kind < 3.5;
    let is_thatch_strand = kinds_on && flower_kind >= 3.5 && flower_kind < 4.5;
    let is_weed_rosette = kinds_on && flower_kind >= 4.5 && flower_kind < 5.5;
    let is_clover_cluster = LB_LAWN_PHOTOREAL && flower_kind >= 5.5 && flower_kind < 6.5;
    let is_dandelion_pr = LB_LAWN_PHOTOREAL && flower_kind >= 6.5 && flower_kind < 7.5;
    let is_daisy_pr = LB_LAWN_PHOTOREAL && flower_kind >= 7.5 && flower_kind < 8.5;
    let is_seed_stalk_pr = LB_LAWN_PHOTOREAL && flower_kind >= 8.5 && flower_kind < 9.5;
    let is_fallen_leaf_pr = LB_LAWN_PHOTOREAL && flower_kind >= 9.5;
    let is_fl_pr = is_dandelion_pr || is_daisy_pr;
    let is_fl_head_pr = is_fl_pr && t_v > 0.77;
    let side_u = in.extra.x;
    let crown_r = in.extra.y;
    let fade_far = in.extra.z;
// sf:NATURAL_GRASS-
    let tuft_sp = in.extra.w;
// sf:end
// sf:NATURAL_GRASS+
    let state = u32(round(in.extra.w));
    let dry_tip = f32(state >> 15u) / 31.0;
    let tuft_sp = 1.0 - dry_tip;
// sf:end
    let flush_edge_w = select(0.0, clamp(in.edge_info.x, 0.0, 1.0), LB_LAWN_PHOTOREAL);
    let wall_k = select(0.0, clamp(in.edge_info.y, 0.0, 1.0), LB_LAWN_PHOTOREAL);
    let p = in.world.xz;

    // Real physical sky hemisphere irradiance (`hemi + ambient + lk_sh(n_terr) * env_i`, matching
    // `look_light.wgsl` so `--phys-sky` daytime frames where `hemi_sky/ambient` fade to zero get
    // full-scale sky irradiance and accurate sun-vs-overcast contrast).
    var sky_irr_pr = vec3<f32>(0.0);
    var sun_contrast_pr = 0.0;
    if (LB_LAWN_PHOTOREAL) {
        let env_i_pr = sky_w2_env(mix(look.ambient.w * look.env_class.x, 1.0, lk_phys()));
        let hemi_pr = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n_terr.y * 0.5 + 0.5);
        sky_irr_pr = max(hemi_pr + look.ambient.xyz + lk_sh(n_terr) * env_i_pr, vec3<f32>(0.0));
        let wx_ov_pr = smoothstep(0.15, 0.65, clamp(look.wx.x, 0.0, 1.0));
        sun_contrast_pr = smoothstep(0.25, 1.35, length(look.key.xyz) / max(length(sky_irr_pr), 0.05)) * (1.0 - wx_ov_pr);
    }

    // Warm sunlit California chlorophyll base: matches Mission Dolores `NT_LT_TURF` in east SF
    // while smoothly calibrating to Golden Gate Park's sunlit irrigated lawn turf (`x < -2400`)
    // so 3D GPU grass blades weave seamlessly into Conservatory & Polo Fields lawns with zero dark spikes.
    let ggp_w = smoothstep(-2400.0, -2750.0, p.x) * smoothstep(250.0, 480.0, p.y) * (1.0 - smoothstep(1450.0, 1750.0, p.y));
    var dol_base = select(vec3<f32>(0.0355, 0.0569, 0.0105), vec3<f32>(0.0475, 0.0565, 0.0108), LB_LAWN_MIX);
    var ggp_base = select(vec3<f32>(0.078, 0.116, 0.028), vec3<f32>(0.092, 0.112, 0.024), LB_LAWN_MIX);
    if (LB_LAWN_PHOTOREAL) {
        // Real SF Mission Dolores Park & Dolores St fresh medium spring-green / cool-olive
        // matched 1:1 with `landmarks_surface.wgsl` across overcast, midday sun, and golden hour.
        let dol_ov = vec3<f32>(0.0455, 0.0705, 0.0142);
        let dol_su = vec3<f32>(0.0410, 0.0695, 0.0132);
        let ggp_ov = vec3<f32>(0.0480, 0.0745, 0.0152);
        let ggp_su = vec3<f32>(0.0445, 0.0770, 0.0150);
        dol_base = mix(dol_ov, dol_su, sun_contrast_pr);
        ggp_base = mix(ggp_ov, ggp_su, sun_contrast_pr);
    }
    var alb = mix(dol_base, ggp_base, ggp_w);
    let fw_lb = length(dpdx(in.world)) + length(dpdy(in.world));
    let ultra_lb = 1.0 - smoothstep(0.0005, 0.0055, fw_lb);
// sf:NATURAL_GRASS-
    // (`--corridor-grass`) Multi-octave non-tiling macro tonal breakup across all SF parks &
    // hillside verges (Alamo Square, Golden Gate Park, Dolores Park, neighborhood slopes):
    // coprime rotated wavelengths (17.3 m, 37.1 m, 79.7 m, 149.3 m) shatter eye-level tile
    // repetition into sun-dried golden patches, rich irrigated emerald zones, shaded clover/root
    // pockets, and meandering foot-desire paths (mirrored with `lb_desire_path` in cull.wgsl).
    var cg_dry_patch = 0.0;
    var cg_emerald_zone = 0.0;
    var cg_clover_dark = 0.0;
    var cg_desire_wear = 0.0;
    if (LB_CORRIDOR_GRASS) {
        let mw_d = vec2<f32>(
            lb_noise2(lb_turn(p / 23.7, 0.41) + vec2<f32>(3.1, 17.4)),
            lb_noise2(lb_turn(p / 23.7, 1.98) + vec2<f32>(11.9, 6.2)),
        ) - 0.5;
        let pw_d = p + mw_d * 11.5;
        let m_17 = lb_noise2(lb_turn(pw_d / 17.3, 0.47) + vec2<f32>(4.3, 9.8));
        let m_37 = lb_noise2(lb_turn(pw_d / 37.1, 1.29) + vec2<f32>(13.7, 2.6));
        let m_79 = lb_noise2(lb_turn(p / 79.7, 2.11) + vec2<f32>(8.1, 19.3));
        let m_149 = lb_noise2(lb_turn(p / 149.3, 0.83) + vec2<f32>(22.4, 5.1));
        let macro_vig = m_149 * 0.28 + m_79 * 0.30 + m_37 * 0.26 + m_17 * 0.16;
        let fine_var = lb_noise2(lb_turn(p / 4.3, 1.64) + vec2<f32>(6.2, 14.9)) * 0.62
            + lb_noise2(lb_turn(p / 1.55, 2.71) + vec2<f32>(15.8, 3.7)) * 0.38;
        let dry_signal = (1.0 - macro_vig) * 0.72 + (1.0 - fine_var) * 0.28;
        cg_dry_patch = smoothstep(0.50, 0.80, dry_signal);
        let lush_signal = macro_vig * 0.70 + fine_var * 0.30;
        cg_emerald_zone = smoothstep(0.52, 0.82, lush_signal);
        let cl_mac = lb_noise2(lb_turn(pw_d / 6.7, 1.03) + vec2<f32>(11.2, 7.8)) * 0.56
            + lb_noise2(lb_turn(p / 1.95, 2.41) + vec2<f32>(3.9, 16.2)) * 0.44;
        cg_clover_dark = smoothstep(0.54, 0.80, cl_mac);
        // Mirror `lb_desire_path` from cull.wgsl so thinned meandering trails carry earthy loam/thatch.
        let r_a = lb_noise2(lb_turn(pw_d / 37.3, 0.62) + vec2<f32>(5.7, 14.3));
        let r_b = lb_noise2(lb_turn(pw_d / 61.7, 2.13) + vec2<f32>(19.2, 8.1));
        let rib = max(smoothstep(0.86, 0.985, 1.0 - abs(r_a * 2.0 - 1.0)), smoothstep(0.88, 0.99, 1.0 - abs(r_b * 2.0 - 1.0)) * 0.85);
        let occ = smoothstep(0.46, 0.74, lb_noise2(lb_turn(p / 43.1, 1.17) + vec2<f32>(8.4, 21.7)));
        let jag = 0.72 + 0.56 * lb_noise2(p / 1.45 + vec2<f32>(4.9, 12.1));
        cg_desire_wear = smoothstep(0.18, 0.82, clamp(rib * occ * jag, 0.0, 1.0)) * smoothstep(0.76, 0.93, n_terr.y);
    }
    let q = lb_warp(p);

    // Broad irrigation & soil vigor swaths (mirrored 1:1 with `nt_lawn_pattern`).
    let lush = (lb_field(q, 34.0, 0.0) - 0.5) * 2.0;
    let lush_lo = select(vec3<f32>(1.12, 1.05, 0.78), vec3<f32>(1.18, 1.03, 0.70), LB_LAWN_MIX);
    let lush_hi = select(vec3<f32>(0.76, 1.03, 0.88), vec3<f32>(0.90, 0.99, 0.82), LB_LAWN_MIX);
    alb = alb * mix(vec3<f32>(1.0), select(lush_lo, lush_hi, lush > 0.0), abs(lush) * 0.72);
    alb = alb * (1.0 + 0.17 * lush);

    // Rolling 3.5-9.5 m hillside sward undulation (mirrored 1:1 with `nt_lawn_pattern`).
    let sw_roll = lb_field(q, 9.5, 3.2) - 0.5;
    let roll_lo = select(vec3<f32>(1.10, 1.04, 0.80), vec3<f32>(1.14, 1.02, 0.74), LB_LAWN_MIX);
    let roll_hi = select(vec3<f32>(0.80, 1.04, 0.90), vec3<f32>(0.92, 1.00, 0.84), LB_LAWN_MIX);
    alb = alb * (1.0 + sw_roll * 0.22) * mix(vec3<f32>(1.0), select(roll_lo, roll_hi, sw_roll > 0.0), abs(sw_roll) * 0.65);

    // Organic lush dark-green nitrogen pockets (2.4 m & 0.78 m).
    let c_big = lb_noise2(lb_turn(p / 2.4, 0.9) + vec2<f32>(4.4, 0.7));
    let c_sm = lb_noise2(lb_turn(p / 0.78, 1.9) + vec2<f32>(9.2, 5.5));
    let clump = (c_big - 0.5) * 0.95 + (c_sm - 0.5) * 0.78;
    alb = alb * (1.0 + 0.28 * clump);
    let rich_spot = smoothstep(0.57, 0.80, c_big * 0.55 + c_sm * 0.45);
    let rich_col = select(vec3<f32>(0.68, 0.85, 0.72), vec3<f32>(0.82, 0.88, 0.72), LB_LAWN_MIX);
    alb = alb * mix(vec3<f32>(1.0), rich_col, rich_spot * 0.76);

    // Clover drifts (warmer olive-green under --lawn-mix, cooler emerald otherwise).
    let cl_field = lb_field(q, 4.8, 2.0);
    let cl = smoothstep(0.56, 0.78, cl_field);
    let cl_col = select(vec3<f32>(0.70, 0.89, 0.78), vec3<f32>(0.84, 0.91, 0.78), LB_LAWN_MIX);
    alb = alb * mix(vec3<f32>(1.0), cl_col, cl);

    // Multi-scale vitality / straw / earthy-thatch map mirrored 1:1 with `nt_lawn_pattern`.
    if (LB_LAWN_MIX) {
        let base_lum = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let st_lo = lb_field(q, 6.5, 6.0);
        let st_mi = lb_noise2(lb_turn(p / 2.2, 1.3) + vec2<f32>(7.1, 3.4));
        let st_hi = lb_noise2(lb_turn(p / 0.65, 2.4) + vec2<f32>(2.9, 8.6));
        let straw_f = st_lo * 0.56 + st_mi * 0.28 + st_hi * 0.16 - 0.14 * lush;
        let straw_w = smoothstep(0.42, 0.78, straw_f);
        let bleach_w = smoothstep(0.66, 0.90, straw_f);
        let th_f = lb_field(q, 1.8, 9.1) * 0.68 + lb_noise2(p / 0.55 + vec2<f32>(5.4, 1.2)) * 0.32;
        let thatch_w = smoothstep(0.46, 0.82, th_f - 0.12 * lush);
        let warm_straw = vec3<f32>(base_lum) * vec3<f32>(1.56, 1.26, 0.54);
        let bleached = vec3<f32>(base_lum) * vec3<f32>(1.82, 1.54, 0.78);
        let earth_thatch = vec3<f32>(base_lum) * vec3<f32>(1.24, 0.92, 0.44);
        let mix_k = select(
            1.0,
            mix(1.0, mix(0.32, 0.72, fade_far), sun_contrast_pr),
            LB_LAWN_PHOTOREAL,
        );
        let sw_k = select(0.42, mix(0.30, 0.28, sun_contrast_pr), LB_LAWN_PHOTOREAL);
        let bw_k = select(0.20, mix(0.14, 0.13, sun_contrast_pr), LB_LAWN_PHOTOREAL);
        let tw_k = select(0.20, mix(0.14, 0.13, sun_contrast_pr), LB_LAWN_PHOTOREAL);
        alb = mix(alb, warm_straw, straw_w * sw_k * mix_k);
        alb = mix(alb, bleached, bleach_w * bw_k * mix_k);
        alb = mix(alb, earth_thatch, thatch_w * tw_k * mix_k);
    } else {
        // Subtle foot-worn / sun-stressed thinning (warm golden-olive tip grain, never muddy khaki).
        let rag = (lb_field(q, 1.15, 4.0) - 0.5) * 0.24;
        let dry = smoothstep(0.66, 0.88, lb_field(q, 21.0, 6.0) + rag);
        let straw = vec3<f32>(dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722))) * vec3<f32>(1.22, 1.04, 0.62);
        alb = mix(alb, straw, dry * 0.22);
    }
// sf:end
// sf:NATURAL_GRASS+
    // Read the root's pigment instead of rebuilding spatial noise per pixel.
    let tint = vec3<f32>(f32(state & 31u), f32((state >> 5u) & 31u), f32((state >> 10u) & 31u));
    alb *= tint * 0.05;
// sf:end

    // Direct sun visibility: drives cool forest-emerald shadow deepening (matching `nt_turf`),
    // soft shaded-slope AO (zero dark hatch ticks!), and dual-lobe sunlit translucency + satin sheen.
    let sun_l = look.key_dir.xyz;
    let high_sun_pr = smoothstep(0.45, 0.72, sun_l.y);
    // The directional key also needs the unbiased map value at low sun.
    lk_sun_pre = lk_shadow(in.world, n_terr);
    var s_vis = 0.0;
    if (sun_l.y > 0.02) {
        s_vis = lk_sun_pre * sky_cloud_transmittance(in.world);
    }

    // Darker lush grass & moisture rings around palm/tree trunk bases, under canopies,
    // and right along concrete walkway borders where runoff collects.
    let ring_col = select(
        select(vec3<f32>(0.64, 0.80, 0.66), vec3<f32>(0.78, 0.84, 0.66), LB_LAWN_MIX),
        vec3<f32>(0.76, 0.90, 0.76),
        LB_LAWN_PHOTOREAL,
    );
    let ring_w = select(0.72, mix(mix(0.08, 0.26, sun_contrast_pr), 0.58, s_vis), LB_LAWN_PHOTOREAL);
    alb = alb * mix(vec3<f32>(1.0), ring_col, lush_ring * ring_w);

    var ao: f32;
    var rough: f32;
    var shade_n: vec3<f32>;
    var rib_4k = 0.5;
    let fl_alpha = select(1.0, 0.0, grass_cut(in.blade, in.extra));
    var fl_trans = vec3<f32>(0.0);

    if (is_flower) {
        let center_k = 1.0 - smoothstep(0.0, 0.44, t_v);
        if (flower_kind < 1.5) {
            // Crisp sunlit white clover / tiny meadow daisy blossom with pale-cream heart.
            let petal_col = select(vec3<f32>(0.76, 0.76, 0.70), vec3<f32>(0.60, 0.57, 0.47), LB_LAWN_MIX);
            alb = mix(petal_col, vec3<f32>(0.68, 0.58, 0.28), center_k * 0.48);
        } else {
            // Tiny golden California dandelion / buttercup fleck.
            alb = mix(vec3<f32>(0.78, 0.58, 0.07), vec3<f32>(0.60, 0.38, 0.03), center_k * 0.48);
        }
        let fl_shade = select(vec3<f32>(0.84, 0.92, 1.02), vec3<f32>(0.96, 0.94, 0.88), LB_LAWN_MIX);
        alb = alb * mix(fl_shade, vec3<f32>(1.0), s_vis);
        ao = 0.90;
        rough = 0.66;
        shade_n = normalize(mix(n_terr, n_blade, 0.42));
    } else if (is_fl_head_pr) {
        // Photoreal wildflower blossom head cutout & shading:
        //  - 7.0: Yellow Dandelion (`Taraxacum`): jagged 13-lobe circular silhouette, warm golden-amber core -> natural dandelion yellow petals
        //  - 8.0 (< 0.72): White Clover / Wild Daisy: scalloped creamy-white/ivory petals + warm pale-yellow center dot
        //  - 8.0 (>= 0.72): Fluffy Dandelion Seed-Head: lacy airy silvery-cream pappus halo + warm-brown seed center
        let uv_fl = vec2<f32>(side_u, (t_v - 0.89) / 0.11);
        let r_fl = length(uv_fl);
        let ang_fl = atan2(uv_fl.y, uv_fl.x);
        let sun_vis_fl = s_vis * sun_contrast_pr;
        // Properly attenuate blossom heads inside deep clear-day cast shadows (while leaving
        // overcast wildflowers untouched when `sun_contrast_pr == 0`) so petals never glow neon.
        let fl_cast_sh = (1.0 - s_vis) * sun_contrast_pr;
        if (is_dandelion_pr) {
            let ray = 0.86 + 0.22 * cos(ang_fl * 13.0 + b_seed * 6.2831853);
            let core_k = 1.0 - smoothstep(0.16, 0.44, r_fl);
            // Rich warm natural golden-amber dandelion petals (not pale lemon-white):
            let petal_c = mix(vec3<f32>(0.42, 0.25, 0.014), vec3<f32>(0.50, 0.32, 0.020), b_seed) * ray;
            alb = mix(petal_c, vec3<f32>(0.24, 0.11, 0.008), core_k * 0.80);
            alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.36, 0.38, 0.32), fl_cast_sh);
            ao = mix(0.84, 0.98, smoothstep(0.0, 0.65, r_fl)) * mix(1.0, 0.68, fl_cast_sh);
            rough = 0.66;
            shade_n = normalize(mix(n_terr, n_blade, 0.35));
            fl_trans = look.key.xyz * (sun_vis_fl * 0.32 / LK_PI) * (alb * vec3<f32>(1.15, 0.96, 0.30));
        } else if (b_seed < 0.72) {
            let core_k = 1.0 - smoothstep(0.18, 0.36, r_fl);
            let groove = 0.90 + 0.14 * abs(cos(ang_fl * 4.5 + b_seed * 6.2831853));
            let ivory = mix(vec3<f32>(0.50, 0.49, 0.43), vec3<f32>(0.58, 0.56, 0.49), b_seed) * groove;
            alb = mix(ivory, vec3<f32>(0.46, 0.35, 0.055), core_k * 0.88);
            alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.44, 0.48, 0.52), fl_cast_sh);
            ao = mix(0.86, 1.00, smoothstep(0.0, 0.60, r_fl)) * mix(1.0, 0.74, fl_cast_sh);
            rough = 0.68;
            shade_n = normalize(mix(n_terr, n_blade, 0.35));
            fl_trans = look.key.xyz * (sun_vis_fl * 0.28 / LK_PI) * alb;
        } else {
            let core_k = 1.0 - smoothstep(0.14, 0.30, r_fl);
            let lacy = 0.86 + 0.20 * sin(r_fl * 22.0 + ang_fl * 9.0);
            let puff = vec3<f32>(0.46, 0.45, 0.40) * lacy;
            alb = mix(puff, vec3<f32>(0.18, 0.13, 0.06), core_k * 0.80);
            alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.46, 0.48, 0.50), fl_cast_sh);
            ao = mix(0.82, 1.02, smoothstep(0.0, 0.75, r_fl)) * mix(1.0, 0.74, fl_cast_sh);
            rough = 0.82;
            shade_n = normalize(mix(n_terr, n_blade, 0.30));
            fl_trans = look.key.xyz * (sun_vis_fl * (0.24 + 0.44 * smoothstep(0.45, 0.88, r_fl)) / LK_PI) * vec3<f32>(0.55, 0.52, 0.42);
        }
        // Subtle warm golden-hour bounce so shaded blossoms blend naturally without glowing:
        let fl_sh_w = fl_cast_sh * smoothstep(0.05, 0.25, sun_l.y) * (1.0 - high_sun_pr);
        fl_trans = fl_trans + look.key.xyz * vec3<f32>(0.10, 0.085, 0.042) * alb * (fl_sh_w / LK_PI);
    } else if (is_fallen_leaf_pr) {
        // Crisp dried California golden-brown / russet / warm-tan fallen leaf resting in border turf.
        let ux_l = t_v * 2.0 - 1.0;
        let uy_l = side_u;
        let env_l = (1.0 - ux_l * ux_l) * (1.0 - 0.14 * ux_l) * 0.92;
        let pick_l = fract(b_seed * 17.31);
        var lc = vec3<f32>(0.195, 0.108, 0.038); // dried russet-brown
        if (pick_l < 0.30) {
            lc = vec3<f32>(0.255, 0.165, 0.046); // warm golden-ochre
        } else if (pick_l > 0.78) {
            lc = vec3<f32>(0.275, 0.195, 0.092); // warm dry tan/buff
        } else if (pick_l > 0.64) {
            lc = vec3<f32>(0.125, 0.074, 0.032); // weathered chestnut-umber
        }
        let midvein = 1.0 - smoothstep(0.0, 0.11, abs(uy_l));
        let edge_age = smoothstep(0.55, 0.95, abs(uy_l) / max(env_l, 0.05));
        let mottle = 0.84 + 0.30 * lb_noise2(in.world.xz * 42.0 + vec2<f32>(b_seed * 7.3, 3.1));
        let fl_cast_sh = (1.0 - s_vis) * sun_contrast_pr;
        alb = lc * (1.0 - 0.22 * midvein) * (1.0 - 0.18 * edge_age) * mottle;
        alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.56, 0.54, 0.50), fl_cast_sh);
        ao = mix(0.76, 0.92, smoothstep(0.0, 0.75, abs(uy_l))) * mix(1.0, 0.80, fl_cast_sh);
        rough = 0.76;
        shade_n = normalize(mix(n_terr, n_blade, 0.55));
        let sun_vis_lf = s_vis * sun_contrast_pr;
        fl_trans = look.key.xyz * (sun_vis_lf * 0.12 / LK_PI) * (alb * vec3<f32>(1.15, 0.95, 0.50));
    } else {
// sf:NATURAL_GRASS-
        // Velvety botanical root-to-tip gradient: warm brown-olive roots under --lawn-mix
        // transitioning into sunlit golden-olive tips (and fresh SF medium green under --lawn-photoreal).
        var root_tint = select(vec3<f32>(0.90, 0.94, 0.80), vec3<f32>(0.94, 0.88, 0.66), LB_LAWN_MIX);
        var tip_tint = select(vec3<f32>(1.28, 1.32, 0.66), vec3<f32>(1.26, 1.20, 0.62), LB_LAWN_MIX);
        if (LB_LAWN_PHOTOREAL) {
            let rt_ov = vec3<f32>(0.94, 0.98, 0.80);
            let tt_ov = vec3<f32>(1.12, 1.22, 0.92);
            // Midday shade: cool-emerald blades; low-sun afternoon shade: rich fresh medium-green moss.
            let rt_sh = mix(vec3<f32>(0.90, 0.98, 0.70), vec3<f32>(0.88, 0.90, 0.66), high_sun_pr);
            let tt_sh = mix(vec3<f32>(1.00, 1.18, 0.76), vec3<f32>(0.82, 1.18, 0.82), high_sun_pr);
            // Fresh sunlit SF spring-green gradient keeping natural golden sunlit warmth on tips.
            let rt_su = mix(vec3<f32>(0.88, 0.96, 0.70), vec3<f32>(1.00, 1.08, 0.66), high_sun_pr);
            let tt_su = mix(vec3<f32>(1.08, 1.20, 0.66), vec3<f32>(1.24, 1.32, 0.62), high_sun_pr);
            root_tint = mix(rt_ov, mix(rt_sh, rt_su, s_vis), sun_contrast_pr);
            tip_tint = mix(tt_ov, mix(tt_sh, tt_su, s_vis), sun_contrast_pr);
        }
        alb = alb * mix(root_tint, tip_tint, smoothstep(0.0, 0.86, t_v));
        if (LB_CORRIDOR_GRASS) {
            // Citywide non-tiling California coastal lawn palette across Alamo Square, Golden Gate
            // Park, Dolores Park, and residential hillside verges:
            //   1. Repair clay-tinted steep hillside vertices into coastal olive-sage,
            //   2. Break lime-green uniformity into broad sun-dried golden patches, rich irrigated
            //      emerald zones, shaded clover/root darkening, and meandering worn desire paths,
            //   3. Seat flush walkway/curb lips & retaining-wall bases into organic damp mulch/humus.
            let cg_hill = smoothstep(0.96, 0.74, n_terr.y);
            let cg_lum = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let clay_fix = (1.0 - smoothstep(1.01, 1.14, alb.g / max(alb.r, 1e-4))) * cg_hill;
            alb = mix(alb, vec3<f32>(min(cg_lum, 0.14)) * vec3<f32>(0.76, 1.02, 0.52), clay_fix * 0.86);

            // Sun-dried patches: warm golden-straw on sunny east-SF hills (Alamo Square, Dolores),
            // calibrated cooler toward fog-irrigated SF olive-emerald in Golden Gate Park (`ggp_w`)
            // so Polo Fields & Conservatory lawns keep rich non-tiling mottling without drought-yellow cast.
            let dry_lum = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
            let dry_gold_east = vec3<f32>(dry_lum) * mix(vec3<f32>(1.28, 1.06, 0.52), vec3<f32>(1.52, 1.24, 0.56), smoothstep(0.25, 0.92, t_v));
            let dry_olive_ggp = vec3<f32>(dry_lum) * mix(vec3<f32>(0.92, 1.06, 0.66), vec3<f32>(1.06, 1.12, 0.66), smoothstep(0.25, 0.92, t_v));
            let dry_gold = mix(dry_gold_east, dry_olive_ggp, ggp_w * 0.82);
            let dry_w_cg = cg_dry_patch * mix(0.24, 0.54, smoothstep(0.18, 0.90, t_v)) * mix(1.0, 0.60, ggp_w) * (1.0 - 0.35 * cg_emerald_zone);
            alb = mix(alb, dry_gold, dry_w_cg);

            // Rich irrigated deep-emerald zones (cooler chlorophyll depth in swales & watered turf).
            let emerald_tint = mix(vec3<f32>(0.74, 0.92, 0.78), vec3<f32>(0.84, 0.98, 0.82), smoothstep(0.20, 0.88, t_v));
            alb = alb * mix(vec3<f32>(1.0), emerald_tint, cg_emerald_zone * mix(0.62, 0.76, ggp_w));

            // Shaded clover pockets & deep humus-olive root darkening (eliminates flat lime carpet).
            let clover_tint = mix(vec3<f32>(0.70, 0.84, 0.74), vec3<f32>(0.84, 0.94, 0.80), smoothstep(0.15, 0.85, t_v));
            alb = alb * mix(vec3<f32>(1.0), clover_tint, cg_clover_dark * 0.44);

            // Organic worn foot-desire paths (subtler olive-tan wear on irrigated GGP park turf
            // so wide fields never develop stark brown bald ridges).
            if (cg_desire_wear > 0.01) {
                let dp_lum = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
                let dp_loam_east = vec3<f32>(dp_lum) * mix(vec3<f32>(1.26, 0.96, 0.50), vec3<f32>(1.56, 1.26, 0.64), smoothstep(0.15, 0.85, t_v));
                let dp_loam_ggp = vec3<f32>(dp_lum) * mix(vec3<f32>(0.98, 1.02, 0.62), vec3<f32>(1.14, 1.12, 0.66), smoothstep(0.15, 0.85, t_v));
                let dp_loam = mix(dp_loam_east, dp_loam_ggp, ggp_w * 0.80);
                alb = mix(alb, dp_loam, cg_desire_wear * mix(0.46, 0.24, ggp_w));
            }

            // Organic humus/mulch soil root darkening at blade base & along curb/wall seams.
            let curb_seam_n = lb_noise2(p / 0.46 + vec2<f32>(8.3, 3.7));
            let curb_seam = clamp(max(flush_edge_w * 0.85, wall_k), 0.0, 1.0) * (0.55 + 0.45 * curb_seam_n);
            let root_humus = mix(vec3<f32>(0.58, 0.64, 0.46), vec3<f32>(0.42, 0.34, 0.22), curb_seam * 0.72);
            let cg_base = mix(root_humus, vec3<f32>(1.0), smoothstep(0.0, mix(0.40, 0.48, curb_seam), t_v));
            let cg_tip = mix(vec3<f32>(1.0), vec3<f32>(0.94, 0.92, 0.74), smoothstep(0.56, 0.98, t_v) * (0.48 + 0.52 * cg_hill) * s_vis * sun_contrast_pr);
            alb = alb * mix(vec3<f32>(1.0), cg_base, 0.54 + 0.32 * max(cg_hill, curb_seam)) * cg_tip;
        }

        // Individual blade diversity & Stage 5 botanical kinds (scaled by local base luminance so
        // straw/thatch blades match the terrain material 1:1 under both fair sun and overcast):
        if (LB_LAWN_PHOTOREAL) {
            // Per-tuft species hue diversity (cooler blue-green fescue vs warmer yellow-green ryegrass),
            // gentler under overcast so foreground turf blends seamlessly into cool-green hillsides.
            let sp_tint = mix(vec3<f32>(0.89, 0.98, 0.94), vec3<f32>(1.07, 1.02, 0.82), tuft_sp);
            alb = alb * mix(vec3<f32>(1.0), sp_tint, mix(0.50, 0.90, sun_contrast_pr));
        }
        let blade_lum = dot(alb, vec3<f32>(0.2126, 0.7152, 0.0722));
        alb = alb * select(mix(0.88, 1.14, b_seed), mix(0.93, 1.07, b_seed), LB_LAWN_PHOTOREAL);
        if (is_thatch_strand) {
            // Low curled warm-brown dead-thatch root strands weaving above soil
            let th_col = vec3<f32>(blade_lum) * select(
                mix(vec3<f32>(1.14, 0.86, 0.40), vec3<f32>(1.32, 1.04, 0.48), b_seed),
                mix(vec3<f32>(1.36, 0.96, 0.44), vec3<f32>(1.58, 1.14, 0.54), b_seed),
                LB_LAWN_PHOTOREAL,
            );
            alb = mix(alb * vec3<f32>(1.12, 0.92, 0.56), th_col, select(0.78, 0.84, LB_LAWN_PHOTOREAL));
        } else if (is_straw_tuft) {
            // Scattered warm tan/ochre dry straw wisps (distinct warm dry tone even in cast shadow)
            if (LB_LAWN_PHOTOREAL) {
                let die_k = smoothstep(0.06, 0.66, t_v);
                let bleach_k = smoothstep(0.55, 0.96, t_v);
                let warm_st = vec3<f32>(blade_lum) * mix(vec3<f32>(1.66, 1.26, 0.54), vec3<f32>(1.92, 1.50, 0.68), b_seed);
                let pale_st = vec3<f32>(blade_lum) * vec3<f32>(2.04, 1.66, 0.82);
                let straw_col = mix(warm_st, pale_st, bleach_k * 0.48);
                let straw_mix = mix(0.58, 0.90, die_k) * mix(0.72, 1.0, sun_contrast_pr);
                alb = mix(alb * vec3<f32>(1.18, 0.98, 0.64), straw_col, straw_mix);
            } else {
                let die_k = smoothstep(0.14, 0.78, t_v);
                let bleach_k = smoothstep(0.62, 0.98, t_v);
                let warm_st = vec3<f32>(blade_lum) * vec3<f32>(1.52, 1.24, 0.54);
                let pale_st = vec3<f32>(blade_lum) * vec3<f32>(1.76, 1.48, 0.74);
                let straw_col = mix(warm_st, pale_st, bleach_k * 0.55);
                alb = mix(alb * vec3<f32>(1.10, 1.01, 0.74), straw_col, die_k * 0.82);
            }
        } else if (is_seed_stalk_pr) {
            // Tall wild seed-stalk / foxtail: pale olive-straw stem -> warm golden-tan feathery head
            let head_k = smoothstep(0.50, 0.76, t_v);
            let notch = 0.88 + 0.24 * sin(t_v * 58.0 + b_seed * 19.0);
            let stem_col = vec3<f32>(blade_lum) * vec3<f32>(1.28, 1.24, 0.58);
            let head_col = vec3<f32>(blade_lum) * mix(vec3<f32>(1.95, 1.52, 0.62), vec3<f32>(2.25, 1.82, 0.80), b_seed) * notch;
            alb = mix(alb * vec3<f32>(1.08, 1.06, 0.74), mix(stem_col, head_col, head_k), mix(0.65, 0.92, head_k));
        } else if (is_fl_pr) {
            // Upright slender pale-olive dandelion/daisy stem (`t_v <= 0.77`)
            alb = alb * vec3<f32>(1.12, 1.08, 0.80);
        } else if (is_clover_cluster) {
            // Subtle 3-leaf clover broadleaf cluster: deeper cool-olive foliage
            alb = alb * vec3<f32>(0.80, 0.92, 0.84);
        } else if (is_weed_rosette) {
            // Broadleaf rosette weed (`Plantago`/dandelion basal leaves): darker dusty blue-olive/sage
            // with crisp paler central midrib vein shading
            if (LB_LAWN_PHOTOREAL) {
                let midrib_v = 1.0 - smoothstep(0.0, 0.18, abs(side_u));
                let margin_v = smoothstep(0.68, 1.0, abs(side_u));
                let sage = alb * vec3<f32>(0.70, 0.84, 0.74) * (1.0 - 0.14 * margin_v);
                alb = mix(sage, sage * vec3<f32>(1.24, 1.26, 1.06), midrib_v * 0.72);
            } else {
                alb = alb * vec3<f32>(0.88, 0.94, 0.76);
            }
        } else if (LB_LAWN_MIX) {
            // Even without --lawn-kinds, --lawn-mix gives realistic dry straw blades & warm tips
            if (b_seed > 0.76) {
                let straw_k = smoothstep(0.16, 0.84, t_v);
                let warm_st = vec3<f32>(blade_lum) * vec3<f32>(1.52, 1.24, 0.54);
                alb = mix(alb, warm_st, straw_k * 0.74);
            } else if (b_seed > 0.58) {
                let tip_warm = smoothstep(0.32, 0.92, t_v);
                let warm_tip = vec3<f32>(blade_lum) * vec3<f32>(1.36, 1.22, 0.50);
                alb = mix(alb, warm_tip, tip_warm * 0.46);
            } else if (b_seed < 0.16) {
                alb = alb * vec3<f32>(0.86, 0.92, 0.76);
            }
        } else {
            if (b_seed > 0.962) {
                let straw_k = smoothstep(0.14, 0.85, t_v);
                alb = mix(alb, vec3<f32>(0.175, 0.145, 0.062), straw_k * 0.78);
            } else if (b_seed > 0.910) {
                let tip_warm = smoothstep(0.30, 0.92, t_v);
                alb = mix(alb, vec3<f32>(0.095, 0.110, 0.028), tip_warm * 0.45);
            } else if (b_seed < 0.16) {
                alb = alb * vec3<f32>(0.82, 0.96, 0.82);
            }
        }

        // Match `nt_turf` sunlit warmth vs shade hue (rich natural green in overcast & cast shadow under --lawn-photoreal).
        let mv = clamp(dot(n_terr, v), 0.2, 1.0);
        let sun_k = s_vis * clamp((0.46 + 0.54 * (1.0 - mv)) * 0.74, 0.0, 1.0);
        let sun_col = select(
            vec3<f32>(1.12, 1.06, 0.76),
            mix(vec3<f32>(1.00, 1.08, 0.78), vec3<f32>(1.16, 1.20, 0.68), high_sun_pr),
            LB_LAWN_PHOTOREAL,
        );
        let sun_tint = mix(vec3<f32>(1.0), sun_col, sun_k * select(1.0, sun_contrast_pr, LB_LAWN_PHOTOREAL));
        var shade_base = select(vec3<f32>(0.84, 1.04, 1.12), vec3<f32>(1.06, 1.01, 0.82), LB_LAWN_MIX);
        if (LB_LAWN_PHOTOREAL) {
            let graz_pr = 1.0 - mv;
            // Fresh medium SF green under overcast (matching `nt_turf` `ov_hill_t` 1:1),
            // readable deep cool-emerald in midday cast shadow (preserving warm tan straw wisps),
            // and rich medium moss-green in late-afternoon low-sun shade.
            let overcast_cool = mix(
                vec3<f32>(0.96, 1.02, 0.90),
                vec3<f32>(0.95, 1.03, 0.94),
                pow(graz_pr, 2.2) * smoothstep(0.04, 0.28, mv),
            );
            let cast_high = mix(vec3<f32>(0.86, 0.94, 0.74), vec3<f32>(0.72, 1.14, 0.94), smoothstep(0.08, 0.48, t_v));
            let cast_gold = mix(vec3<f32>(0.96, 1.08, 0.78), vec3<f32>(1.02, 1.16, 0.82), smoothstep(0.08, 0.52, t_v));
            let cast_live = mix(cast_gold, cast_high, high_sun_pr);
            let cast_dry = mix(vec3<f32>(1.16, 1.04, 0.76), vec3<f32>(1.06, 0.98, 0.84), high_sun_pr);
            let cast_cool = select(cast_live, cast_dry, is_straw_tuft || is_thatch_strand || is_seed_stalk_pr);
            shade_base = mix(overcast_cool, cast_cool, sun_contrast_pr);
        }
        let shade_tint = mix(shade_base, vec3<f32>(1.0), s_vis * select(1.0, sun_contrast_pr, LB_LAWN_PHOTOREAL));
        alb = alb * sun_tint * shade_tint;

        // Grounded root-contact occlusion: velvety depth right at soil contact without dark spike pinholes.
        let root_ao = mix(mix(0.86, 0.74, s_vis), 0.86, ggp_w * 0.55);
        let trunk_ao = 1.0 - 0.14 * smoothstep(0.55, 1.0, lush_ring) * (1.0 - t_v) * s_vis;
        ao = mix(root_ao, 1.02, smoothstep(0.0, 0.68, t_v)) * trunk_ao;
        // 4K sub-mm longitudinal blade-rib variation & soft matte base -> waxy epicuticular satin sheen.
        rib_4k = select(0.5, lb_noise2(in.world.xz * 120.0 + vec2<f32>(t_v * 24.0, b_seed * 13.0)), ultra_lb > 0.01);
        alb = alb * (1.0 + (rib_4k - 0.5) * select(0.12, 0.05, LB_LAWN_PHOTOREAL) * ultra_lb);
        let base_rough = clamp(mix(0.88, 0.46, smoothstep(0.16, 1.0, t_v)) + (rib_4k - 0.5) * 0.10 * ultra_lb, 0.40, 0.94);
        rough = select(
            select(select(base_rough, 0.76, is_weed_rosette), 0.86, is_straw_tuft),
            0.92,
            is_thatch_strand,
        );
        // Slope-anchored normal with gentle blade-arch & 4K rib micro-perturbation for continuous sunlit turf.
        let n_rib = normalize(n_blade + vec3<f32>((rib_4k - 0.5) * 0.18 * ultra_lb, 0.0, (0.5 - rib_4k) * 0.18 * ultra_lb));
        shade_n = normalize(mix(n_terr, n_rib, 0.28));
        if (LB_LAWN_PHOTOREAL) {
            // Velvety inter-tuft root cavity occlusion in close-up cast shadow (`Crush < 1.5%`, softened HF),
            // moderated sunlit midday root-to-tip contrast (`day_edge` Pin 5), lifted golden-hour shade
            // (`golden_park` Pin 4), and 1:1 luminance-matched overcast AO (`overcast_seam` Pin 4).
            let sh_root_fl = mix(0.48, 0.40, high_sun_pr);
            let su_root_fl = mix(0.62, 0.66, high_sun_pr);
            let root_floor = mix(0.85, mix(sh_root_fl, su_root_fl, s_vis), sun_contrast_pr);
            let sh_ao_top = mix(1.08, 1.03, high_sun_pr);
            let su_ao_top = mix(1.08, 1.14, high_sun_pr);
            let ao_top = mix(1.06, mix(sh_ao_top, su_ao_top, s_vis), sun_contrast_pr);
            let ao_vert = mix(root_floor, ao_top, smoothstep(0.0, 0.46, t_v));
            let sh_tuft_fl = mix(0.76, 0.82, high_sun_pr);
            let su_tuft_fl = mix(0.86, 0.90, high_sun_pr);
            let tuft_occ = mix(mix(0.99, mix(sh_tuft_fl, su_tuft_fl, s_vis), sun_contrast_pr), 1.02, smoothstep(0.0, 0.52, crown_r * 0.48 + t_v * 0.82));
            let midrib_ao = 1.0 - mix(0.02, 0.05, sun_contrast_pr) * (1.0 - smoothstep(0.0, 0.28, abs(side_u)));
            // Subtle dark root-trim AO crease beneath overhanging flush-edge tufts & tight damp contact AO at vertical walls:
            let lip_ao = 1.0 - flush_edge_w * select(0.34, 0.44, LB_CORRIDOR_GRASS) * (1.0 - smoothstep(0.0, 0.42, t_v));
            let wall_ao = 1.0 - wall_k * select(0.46, 0.54, LB_CORRIDOR_GRASS) * (1.0 - smoothstep(0.0, 0.50, t_v));
            let ao_near = clamp(ao_vert * tuft_occ * midrib_ao * trunk_ao * lip_ao * wall_ao, 0.24, 1.24);
            let ao_far = mix(mix(0.98, 0.92, sun_contrast_pr), mix(1.04, 1.10, sun_contrast_pr), smoothstep(0.0, 0.45, t_v));
            ao = mix(ao_near, ao_far, fade_far);
            if (LB_CORRIDOR_GRASS) {
                // Warm humus soil / bark-mulch root collar blend at curb & retaining-wall seams
                // (eliminates sharp painted-green texture edge where sloped turf meets concrete).
                let seam_m = max(flush_edge_w, wall_k);
                if (seam_m > 0.04) {
                    let root_mulch = (1.0 - smoothstep(0.0, 0.52, t_v)) * seam_m * 0.58;
                    alb = mix(alb, vec3<f32>(blade_lum) * vec3<f32>(0.92, 0.70, 0.42), root_mulch);
                }
            }
            // Darker richer unmowed chlorophyll tone along vertical concrete retaining wall bases (`day_edge` Pin 3):
            if (wall_k > 0.01 && !is_straw_tuft && !is_seed_stalk_pr) {
                let wall_tone = mix(vec3<f32>(0.54, 0.68, 0.52), vec3<f32>(0.68, 0.80, 0.62), smoothstep(0.15, 0.90, t_v));
                alb = alb * mix(vec3<f32>(1.0), wall_tone, wall_k);
            }
            // Warm sunlit tip radiance lift (moderated on flat midday lawns & attenuated on dark wall-foot tufts).
            let tip_lift = mix(1.0, mix(1.00, mix(1.06, 1.16 * (1.0 - 0.30 * wall_k), high_sun_pr), smoothstep(0.14, 0.78, t_v)), sun_contrast_pr * s_vis);
            alb = alb * mix(tip_lift, 1.0, fade_far * 0.45);
            // Weather-aware cuticle roughness: crisp satin sunlit blades (0.46..0.60), waxy shaded
            // upper arches catching cool-sky sheen in clear cast shadow (0.54..0.78), and matte in
            // overcast (0.82..0.92) so overcast turf never frosts.
            let rough_ov = mix(0.92, 0.82, smoothstep(0.15, 0.95, t_v));
            let rough_sh = mix(0.78, 0.54, smoothstep(0.15, 0.95, t_v));
            let rough_su = mix(0.60, 0.46, smoothstep(0.15, 0.95, t_v));
            let live_rough = mix(rough_ov, mix(rough_sh, rough_su, s_vis), sun_contrast_pr);
            let pr_rough = clamp(live_rough + (rib_4k - 0.5) * 0.08 * ultra_lb, 0.42, 0.94);
            rough = select(
                select(select(pr_rough, 0.72, is_weed_rosette || is_clover_cluster), 0.88, is_straw_tuft || is_seed_stalk_pr),
                0.94,
                is_thatch_strand,
            );
            // Smooth slope-anchored normals on sunlit midday turf to eliminate 1-pixel HF noise while
            // keeping crisp curved-blade relief in close-up cast shadow (`shadow_curb` Pin 4).
            let sun_rib = mix(mix(0.30, 0.07, fade_far), mix(0.18, 0.04, fade_far), s_vis);
            let rib_w = mix(mix(0.10, 0.03, fade_far), sun_rib, sun_contrast_pr);
            shade_n = normalize(mix(n_terr, n_rib, rib_w));
        }
    }

    // Physical normal-distorted backlit subsurface translucency (`dot(V, -L + N * distort)`),
    // grazing sunlit epicuticular velvet sheen, and daytime shaded-turf bounce fill:
    var trans = fl_trans;
    if (LB_LAWN_PHOTOREAL && !is_flower && !is_fl_head_pr && !is_fallen_leaf_pr) {
        let is_dry = is_straw_tuft || is_thatch_strand;
        // 1. Physically balanced sunlit translucency, thin-blade two-sided transmission, and warm
        // golden backlit rim glow (strictly gated by `sun_contrast_pr` so overcast adds 0.0!).
        let sun_vis_pr = s_vis * sun_contrast_pr;
        if (sun_vis_pr > 0.001) {
            let back_sss = pow(clamp(dot(-v, sun_l), 0.0, 1.0), 2.4);
            let back_face_sun = max(dot(-n_blade, sun_l), 0.0);
            let leaf_trans = pow(clamp(dot(v, normalize(-sun_l + n_blade * 0.52)), 0.0, 1.0), 2.2);
            let side_sss = pow(1.0 - clamp(abs(dot(n_blade, v)), 0.0, 1.0), 1.65) * (1.0 - fade_far * 0.45);
            let wrap_sun = max((dot(n_blade, sun_l) + 0.56) / 1.56, 0.0);
            let tip_sss = smoothstep(0.08, 0.72, t_v);
            let wrap_k = mix(0.32, 0.86, high_sun_pr);
            let back_face_k = mix(0.20, 0.72, high_sun_pr);
            let side_k = mix(0.08, 0.82, high_sun_pr);
            let back_k = mix(1.05, 1.85, high_sun_pr);
            let leaf_k = mix(0.16, 0.65, high_sun_pr);
            // Luminous warm golden backlit rim boost on sloped sunlit curb transitions (`shadow_curb` Pin 1/5):
            let rim_slope = 1.0 + 0.35 * smoothstep(0.95, 0.68, n_terr.y) * high_sun_pr;
            let sss_live = mix(vec3<f32>(1.06, 1.26, 0.30), vec3<f32>(1.46, 1.52, 0.26), high_sun_pr);
            let sss_tint = select(sss_live, vec3<f32>(1.38, 1.12, 0.34), is_straw_tuft || is_seed_stalk_pr);
            let sss_k = select(1.0, select(0.46, 0.12, is_thatch_strand), is_dry) * (1.0 - 0.42 * wall_k);
            let sss_terms = wrap_k * wrap_sun + back_face_k * back_face_sun + side_k * side_sss + back_k * back_sss + leaf_k * leaf_trans;
            trans = look.key.xyz * (sun_vis_pr * tip_sss * sss_k * rim_slope * sss_terms / LK_PI) * (alb * sss_tint);
            let half_v = normalize(sun_l + v);
            let ndh = max(dot(n_blade, half_v), 0.0);
            let fres_sun = 0.04 + 0.96 * pow(1.0 - max(dot(n_blade, v), 0.0), 3.2);
            let spec_glint = fres_sun * pow(ndh, 18.0) * mix(0.14, 0.24, high_sun_pr) * select(1.0, 0.14, is_dry) * (1.0 - 0.45 * wall_k);
            let spec_col = mix(vec3<f32>(1.12, 1.12, 0.64), vec3<f32>(1.26, 1.18, 0.48), high_sun_pr);
            trans = trans + look.key.xyz * (sun_vis_pr * smoothstep(0.18, 0.82, t_v) / LK_PI) * (spec_col * spec_glint);
        }
        // 2. Delicate cool-sky waxy dielectric Fresnel ridge sheen on sky-facing grazing blade curves
        // in clear cast shadow ONLY (`sheen_gain = 0.0` in overcast; grazing-tamed so crests never frost).
        let ndv = clamp(dot(n_blade, v), 0.0, 1.0);
        let terr_ndv = clamp(dot(n_terr, v), 0.0, 1.0);
        let fres_sky = (0.04 + 0.96 * pow(1.0 - ndv, 2.8)) * smoothstep(0.08, 0.72, n_blade.y);
        let ridge_w = 0.72 + 0.48 * (1.0 - smoothstep(0.0, 0.75, abs(side_u)));
        let cuticle_w = smoothstep(0.22, 0.84, t_v) * select(1.0, 0.14, is_dry);
        let crest_tame = smoothstep(0.06, 0.32, terr_ndv) * smoothstep(0.05, 0.24, ndv);
        let rib_sheen = 0.78 + 0.36 * rib_4k;
        let sheen_gain = mix(0.12, 0.28, high_sun_pr) * sun_contrast_pr * (1.0 - s_vis);
        let sheen_col = mix(vec3<f32>(1.12, 1.04, 0.72), vec3<f32>(0.68, 1.12, 1.26), high_sun_pr);
        let sky_sheen = sky_irr_pr * sheen_col * (fres_sky * ridge_w * cuticle_w * crest_tame * rib_sheen * sheen_gain * (1.0 - fade_far * 0.75) / LK_PI);
        trans = trans + sky_sheen;
        // 3. Cast-shadow open-sky diffuse & golden-hour hillside bounce fill (`sun_contrast_pr` ONLY):
        // midday shade stays velvety emerald (`p50 ~ 48-52`) while preserving warm tan straw wisps;
        // golden-hour grazing palm shadows lift smoothly with warm golden-olive sky + hillside bounce.
        let shade_w = (1.0 - s_vis) * smoothstep(0.05, 0.25, sun_l.y) * sun_contrast_pr;
        if (shade_w > 0.001) {
            let low_sun_pr = 1.0 - high_sun_pr;
            let upper_k = smoothstep(0.14, 0.60, t_v);
            let lower_w = select((1.0 - upper_k) * smoothstep(0.04, 0.22, t_v), smoothstep(0.04, 0.28, t_v), is_thatch_strand);
            let warm_floor = sky_irr_pr * vec3<f32>(1.04, 0.90, 0.52) * alb * (0.14 * lower_w / LK_PI);
            let live_top_tint = mix(vec3<f32>(1.08, 1.24, 0.68), vec3<f32>(0.68, 1.18, 0.94), high_sun_pr);
            let dry_top_tint = mix(vec3<f32>(1.24, 1.12, 0.62), vec3<f32>(1.04, 0.94, 0.74), high_sun_pr);
            let top_tint = select(live_top_tint, dry_top_tint, is_dry || is_seed_stalk_pr);
            let high_gain = select(0.70, select(0.46, 0.25, is_thatch_strand), is_dry);
            let low_gain = select(0.70, select(0.54, 0.34, is_thatch_strand), is_dry);
            let top_gain = mix(low_gain, high_gain, high_sun_pr);
            let top_fill = sky_irr_pr * top_tint * alb * (top_gain * mix(mix(0.68, 1.0, upper_k), upper_k, high_sun_pr) / LK_PI);
            let gold_graz = 0.80 + 0.42 * (1.0 - terr_ndv);
            let gold_bounce = look.key.xyz * vec3<f32>(0.132, 0.128, 0.056) * alb * (low_sun_pr * gold_graz * mix(0.64, 1.0, upper_k) / LK_PI);
            let far_keep = mix(1.0 - fade_far * 0.08, 1.0 - fade_far * 0.22, high_sun_pr);
            trans = trans + (warm_floor + top_fill + gold_bounce) * (shade_w * far_keep) * select(1.0, 0.0, TRUE_SOURCES);
        }
        // 4. Overcast near-field SSAO & grazing-RPV canopy parity (`sun_contrast_pr == 0` ONLY):
        // compensates screen-space depth-bump AO and grazing RPV sky lift on mid-field terrain
        // so 0-14 m 3D blades merge 1:1 with the olive-khaki hillside with zero dark foreground band.
        let ov_parity_w = (1.0 - sun_contrast_pr) * (1.0 - fade_far * 0.52);
        if (ov_parity_w > 0.001) {
            let ov_graz = 1.0 - clamp(dot(n_terr, v), 0.15, 1.0);
            let ov_gain = (0.14 + 0.09 * ov_graz) * mix(0.90, 1.06, smoothstep(0.0, 0.65, t_v));
            trans = trans + sky_irr_pr * alb * (ov_gain * ov_parity_w / LK_PI);
        }
    } else if (!LB_LAWN_PHOTOREAL) {
        if (s_vis > 0.001) {
            let back_h = normalize(-sun_l + n_blade * 0.44);
            let back_sss = pow(clamp(dot(v, back_h), 0.0, 1.0), 3.0);
            let wrap_sun = max((dot(n_blade, sun_l) + 0.34) / 1.34, 0.0);
            let tip_w = select(smoothstep(0.10, 0.92, t_v), 0.64, is_flower);
            let tr_col = select(
                alb * vec3<f32>(1.24, 1.28, 0.16),
                select(vec3<f32>(0.48, 0.38, 0.06), vec3<f32>(0.48, 0.48, 0.40), flower_kind < 1.5),
                is_flower,
            );
            trans = look.key.xyz * (s_vis * tip_w * (0.22 * wrap_sun + 0.86 * back_sss) / LK_PI) * tr_col;
            if (!is_flower) {
                let half_v = normalize(sun_l + v);
                let ndh = max(dot(n_blade, half_v), 0.0);
                let fres_g = pow(1.0 - max(dot(shade_n, v), 0.0), 3.2);
                let rib_g = 0.82 + 0.36 * lb_noise2(in.world.xz * 42.0 + vec2<f32>(t_v * 10.0, b_seed * 7.0));
                let spec_glint = (0.14 + 0.46 * fres_g) * pow(ndh, 12.0) * 0.044;
                let velvet_rim = fres_g * (0.28 + 0.72 * back_sss) * 0.14 * rib_g;
                let sheen_w = smoothstep(0.22, 0.95, t_v) * (1.0 - lush_ring * 0.40);
                trans = trans + look.key.xyz * (s_vis * sheen_w / LK_PI)
                    * (vec3<f32>(1.08, 1.14, 0.84) * spec_glint + alb * vec3<f32>(1.10, 1.18, 0.42) * velvet_rim);
            }
        }
        let shade_w = (1.0 - s_vis) * smoothstep(0.05, 0.25, sun_l.y);
        if (shade_w > 0.001) {
            if (LB_LAWN_MIX) {
                // Normalize by LK_PI and gate by actual direct-sun-to-sky contrast so cast tree shadows
                // on sunny days get gentle warm canopy bounce while pure overcast (`--deck-sun`, where
                // look.key is attenuated) adds ~0 extra radiance and matches the terrain with zero seam.
                let amb_len = max(length(look.hemi_sky.xyz + look.ambient.xyz), 0.05);
                let sun_contrast = smoothstep(0.15, 1.2, length(look.key.xyz) / amb_len);
                let sky_fill = (look.hemi_sky.xyz + look.ambient.xyz) * vec3<f32>(1.08, 1.03, 0.76);
                let bounce_scale = select(0.28 * mix(0.80, 1.08, t_v), 0.20, is_flower) / LK_PI;
                trans = trans + sky_fill * alb * (bounce_scale * shade_w * sun_contrast);
            } else {
                let sky_fill = (look.hemi_sky.xyz + look.ambient.xyz) * vec3<f32>(0.88, 1.08, 0.92);
                let bounce_scale = select(0.68 * mix(0.78, 1.12, t_v), 0.45, is_flower);
                trans = trans + sky_fill * alb * (bounce_scale * shade_w);
            }
        }
    }
// sf:end
// sf:NATURAL_GRASS+
        // One blade response, driven by the root pigment and the existing
        // plant kind. Keep the cutouts, two-sided normals and cast shadows.
        let lift = smoothstep(0.02, 0.82, t_v);
        let straw = is_straw_tuft || is_thatch_strand || is_seed_stalk_pr;
        let cured = smoothstep(0.30, 0.88, dry_tip + 0.32 * (b_seed - 0.5));
        let bleach = cured * smoothstep(0.88 - 0.48 * cured, 1.0, t_v);
        let dead = select(0.72 * bleach, 0.78, straw);
        let base = alb * mix(vec3<f32>(0.88, 0.89, 0.76), vec3<f32>(1.12, 1.13, 0.94), lift);
        let hay = mix(vec3<f32>(0.104, 0.076, 0.024), vec3<f32>(0.186, 0.145, 0.056), lift);
        alb = mix(base, hay, dead) * (0.87 + 0.22 * b_seed);
        alb *= select(1.0, 0.64, is_thatch_strand);
        let seam = max(wall_k, flush_edge_w);
        ao = mix(0.62 - 0.18 * seam + 0.12 * crown_r, 1.0, lift);
        rough = mix(0.89, 0.57 + 0.25 * dead, lift);
        shade_n = normalize(mix(n_terr, n_blade, mix(0.29, 0.06, fade_far)));
    }

    // A single shadowed transmission lobe for the blades, leaving blossom
    // and fallen-leaf cutouts on their own response.
    var trans = fl_trans;
    if (!is_flower && !is_fl_head_pr && !is_fallen_leaf_pr) {
        let back = max(dot(v, -sun_l), 0.0);
        let wrap = max(0.0, 0.4 - 0.6 * dot(n_blade, sun_l));
        let thin = select(1.0, 0.3, is_straw_tuft || is_thatch_strand);
        let scatter = (0.14 * wrap + 0.45 * back * back * back) * thin * s_vis;
        trans = look.key.xyz * alb * vec3<f32>(1.13, 1.17, 0.47) * ((0.28 + 0.72 * t_v) * scatter / LK_PI);
    }
// sf:end

    var s: Surface;
    s.albedo = alb;
    s.rough = rough;
    s.metal = 0.0;
    s.ao = ao;
    s.n = shade_n;
    s.alpha = 1.0;
    s.env = 0;

    var m: Material;
    m.base = vec4<f32>(1.0);
    m.emissive = vec4<f32>(trans / max(lk_practical_gain(), 1e-4), 0.0);
    m.params = vec4<f32>(s.rough, 0.0, 1.0, 0.0);
    m.layer = 0;
    m.flags = 0u;
    m.rough_flatten = 0.0;
    m.thin_absorption = 0.0;

    let site = palace_lawn_weight(in.world.xz);
    let palace_mix = select(0.0, select(0.73 + 0.27 * site, site, CINEMATIC_SURFACES), PALACE_GARDEN_INV > 0.0);
    let lawn_stem = !is_flower && !is_fl_head_pr && !is_fallen_leaf_pr;
    if (PALACE_LAWN_LAYERS && site > 0.0 && lawn_stem) {
        // Read the ground's drying pattern in place of the original
        // palace_sward sample. Sparse patches bleach from the tips down.
        let field = palace_lawn_mix(in.world.xz);
        let east = palace_east(in.world.xz);
        let wear = max(flush_edge_w, 0.62 * wall_k);
        let stress = clamp((0.69 * field.x + 0.32 * field.y) * (1.0 - 0.56 * east) + 0.36 * wear, 0.0, 1.0);
        let straw = is_straw_tuft || is_thatch_strand || is_seed_stalk_pr;
        let dry_end = smoothstep(0.62 - 0.46 * stress, 0.98, t_v);
        let cured = smoothstep(0.82, 1.36, b_seed + 0.78 * stress);
        let dry = select(cured * (0.25 + 0.75 * dry_end), 1.0, straw);
        let green = mix(vec3<f32>(0.296, 0.303, 0.076), vec3<f32>(0.042, 0.106, 0.021), east);
        var live = mix(green, alb, select(0.07, 0.54, is_clover_cluster || is_weed_rosette));
        if (PALACE_TURF_COVER && !is_clover_cluster && !is_weed_rosette) {
            live = palace_living_leaf(east, stress, field.z, b_seed);
        }
        let hay = mix(vec3<f32>(0.245, 0.157, 0.058), vec3<f32>(0.420, 0.300, 0.135), dry_end);
        let lift = smoothstep(0.02, 0.68, t_v);
        let variation = 0.77 + 0.27 * field.z + 0.19 * b_seed;
        let leaf = mix(live, hay, dry) * variation * (0.60 + 0.55 * lift);
        s.albedo = mix(alb, leaf, site);
        s.rough = mix(rough, mix(rough, 0.86, dry), site);
        s.ao = mix(ao, 0.63 + 0.36 * lift, site);
        s.n = normalize(mix(s.n, n_terr, 0.36 * site));
        // Retain the existing two-sided sun and sky terms. Straw and
        // sheltered basal tissue transmit less light than green tips.
        let ratio = clamp(leaf / max(alb, vec3<f32>(0.024)), vec3<f32>(0.5), vec3<f32>(1.56));
        let transmission = (0.66 + 0.34 * lift) * (1.0 - 0.47 * dry) * (1.0 - 0.35 * east);
        m.emissive = vec4<f32>(m.emissive.rgb * mix(vec3<f32>(1.0), ratio * transmission, site), 0.0);
        m.params.x = s.rough;
    } else if (palace_mix > 0.0 && lawn_stem) {
        let straw = is_straw_tuft || is_thatch_strand || is_seed_stalk_pr;
        let wear = max(flush_edge_w, wall_k * 0.62);
        let pigment = palace_sward(in.world.xz, wear);
        let hay = vec3<f32>(0.39, 0.28, 0.105);
        let colour = select(pigment, hay, straw);
        let lift = smoothstep(0.02, 0.72, t_v);
        let variation = 0.79 + 0.24 * in.blade.z + 0.15 * tuft_sp;
        let east = palace_east(in.world.xz);
        let diffuse = colour * variation * (0.68 + 0.49 * lift - east * (0.26 - 0.18 * lift));
        s.albedo = mix(s.albedo, diffuse, 0.89 * palace_mix);
        s.rough = mix(s.rough, select(0.71 - 0.11 * lift, 0.84, straw), palace_mix);
        s.ao = mix(s.ao, 0.61 + 0.37 * lift, 0.80 * palace_mix);
        // Keep the normal field, cast shadows and the thin-blade light
        // transmission. Dry culms have less forward scattering.
        s.n = normalize(mix(s.n, n_terr, 0.48 * palace_mix));
        if (CINEMATIC_SURFACES && east > 0.0) {
            // The east walk has an irrigated canopy. Dry ends are sparse
            // per stem, leaving the same green field under the blade LOD.
            let bleach = smoothstep(0.84 - 0.21 * wear, 1.0, b_seed) * smoothstep(0.52, 0.98, t_v);
            let pale = vec3<f32>(0.216, 0.158, 0.075);
            let green = mix(pigment, alb, select(0.19, 0.54, is_clover_cluster || is_weed_rosette));
            let leaf = mix(green, pale, select(bleach * 0.56 * (1.0 - fade_far), 0.77, straw));
            let emergence = mix(0.49, 1.08, smoothstep(0.04, 0.84, t_v)) * (0.74 + 0.32 * tuft_sp + 0.14 * b_seed);
            s.albedo = mix(s.albedo, leaf * emergence, east);
        }
        let ratio = clamp(s.albedo / max(alb, vec3<f32>(0.024)), vec3<f32>(0.52), vec3<f32>(1.46));
        m.emissive = vec4<f32>(m.emissive.rgb * mix(vec3<f32>(1.0), ratio, palace_mix) * (1.0 - 0.45 * east), 0.0);
        m.params.x = s.rough;
    }
    if (CINEMATIC_SURFACES && !is_flower && !is_fl_head_pr && !is_fallen_leaf_pr) {
        // A canopy scatters light at its exposed ends and occludes the
        // sky between stems. Retain the original species and climate.
        let straw = is_straw_tuft || is_thatch_strand || is_seed_stalk_pr;
        let detail = (1.0 - fade_far) * (1.0 - smoothstep(0.004, 0.026, fw_lb));
        let stem = smoothstep(0.04, 0.84, t_v);
        let hollow = (1.0 - stem) * (0.24 + 0.28 * (1.0 - crown_r));
        let thin = select(1.0, 0.33, straw);
        s.ao = mix(s.ao, min(1.0, ao) * (1.0 - hollow), detail);
        s.rough = mix(s.rough, clamp(rough + 0.05 * (1.0 - stem), 0.48, 0.95), detail);
        s.n = normalize(mix(s.n, n_blade, detail * (0.16 + 0.18 * stem)));
        let pigment = select(vec3<f32>(0.90, 0.99, 1.04), vec3<f32>(1.0), straw);
        s.albedo *= mix(vec3<f32>(1.0), pigment * (1.0 - 0.36 * hollow), detail);
        m.emissive = vec4<f32>(m.emissive.rgb * mix(1.0, (0.22 + 0.78 * stem) * thin, detail), 0.0);
        m.params.x = s.rough;
    }
    let lit_out = look_light(s, m, v, in.world, n_terr, 0u);
    return vec4<f32>(lit_out.rgb, select(lit_out.a, fl_alpha, LB_LAWN_PHOTOREAL));
}

@fragment
fn lawn_fs(in: LbOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let col = lb_shade(in, front);
    if (LB_LAWN_PHOTOREAL && col.a < 0.5) {
        discard;
    }
    return vec4<f32>(col.rgb, select(col.a, 1.0, LB_LAWN_PHOTOREAL));
}

struct LbIdsOut {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
};

@fragment
fn lawn_fs_ids(in: LbOut, @builtin(front_facing) front: bool) -> LbIdsOut {
    let col = lb_shade(in, front);
    if (LB_LAWN_PHOTOREAL && col.a < 0.5) {
        discard;
    }
    var out: LbIdsOut;
    out.color = vec4<f32>(col.rgb, select(col.a, 1.0, LB_LAWN_PHOTOREAL));
    out.ids = vec2<u32>(0xfffffffbu, 0u);
    return out;
}
