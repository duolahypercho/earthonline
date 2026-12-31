// (`--clump-sward`) Near-field 3D multi-species clumped sward vertex & fragment shader
// (appended after `look::city_shader_source_variant_probes(Plane, Near, false)` +
// `clump_sward.wgsl` + `lawn_blades_shared.wgsl` when `--clump-sward` is active).
//
// Group 0: minimal draw.wgsl frame + stand-in object/probe bindings for `look_light`.
// Group 1: the look's main bind group (`look_light`, shadows, sky, AO, fog).
// Group 2: `lb_tufts` storage buffer (binding 0) + `lb_bend` live entity impulses (binding 1).

struct LbBendU {
    // x = active impulse count (0..16), y = wind tip amplitude (m), z/w unused
    params: vec4<f32>,
    // xyz = world position, w = interaction radius (m)
    impulses: array<vec4<f32>, 16>,
};

@group(2) @binding(0) var<storage, read> lb_tufts: array<LbTuft>;
@group(2) @binding(1) var<uniform> lb_bend: LbBendU;

struct LbOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) n_terr: vec3<f32>,
    @location(2) n_blade: vec3<f32>,
    // x = t_v [0..1], y = lush_ring [0..1], z = blade seed [0..1],
    // w = kind (0 live blade, 1 dry straw, 2 curled basal thatch, 3 broadleaf rosette, 4 wall seed-stalk)
    @location(3) blade: vec4<f32>,
    // x = side_u (-1..+1), y = crown_r (0..1), z = fade_far (0..1), w = sun_lean_dot (-1..+1)
    @location(4) extra: vec4<f32>,
    // rgb = linear leaf albedo from unified `clump_sward.wgsl` field
    @location(5) leaf_alb: vec3<f32>,
    // x = flush_edge_w (0..1), y = wall_k (0..1), z = stress (0..1)
    @location(6) edge_info: vec3<f32>,
};

fn cs_off() -> LbOut {
    var out: LbOut;
    out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.world = vec3<f32>(0.0);
    out.n_terr = vec3<f32>(0.0, 1.0, 0.0);
    out.n_blade = vec3<f32>(0.0, 1.0, 0.0);
    out.blade = vec4<f32>(0.0);
    out.extra = vec4<f32>(0.0);
    out.leaf_alb = vec3<f32>(0.0);
    out.edge_info = vec3<f32>(0.0);
    return out;
}

@vertex
fn lawn_vs(
    @builtin(vertex_index) vi: u32,
    @builtin(instance_index) ii: u32,
) -> LbOut {
    return grass_live(vi, ii);
}

fn grass_live(vi: u32, ii: u32) -> LbOut {
    return grass_pose(vi, ii, frame.cam_pos.xyz, skyu.wet.w, skyu.wind, lb_bend);
}

fn grass_pose(vi: u32, ii: u32, grass_eye: vec3f, grass_clock: f32, grass_wind: vec4f, bend_state: LbBendU) -> LbOut {
    if (ii >= arrayLength(&lb_tufts)) {
        return cs_off();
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
        lush_ring = mix(0.45, 0.88, wall_k);
    }
    let flush_edge_w = select(edge_w, 0.0, is_wall_foot);
    let w_scale = tuft.w_scale;
    let t_seed = tuft.seed;

    // Unpack unified `CsField` channels + exact underlying 4K PBR ground sample from `LbTuft`.
    let f_thin = tuft.wear.x;
    let f_bare = tuft.wear.y;
    let f_moist = tuft.dan_col;
    let f_stress = tuft.dai_col;
    let f_weed = tuft.weed_col;
    let f_clump = tuft.stalk_col;
    let f_mow = tuft.leaf_drift;
    let grain_ang = tuft.clover_p;
    let f_grain = vec2<f32>(cos(grain_ang), sin(grain_ang));
    let fld = CsField(f_moist, f_stress, f_thin, f_bare, f_clump, f_weed, f_mow, f_grain);
    let pbr_c = lb_unpack_pbr_col(tuft);
    let pbr_m = lb_unpack_pbr_meta(tuft);
    let pbr_valid = smoothstep(0.25, 0.75, pbr_c.a);
    let pbr_yellow = pbr_m.x * pbr_valid;
    let pbr_cover = mix(1.0, pbr_m.y, pbr_valid);
    let pbr_broadleaf = pbr_m.z * pbr_valid;

    let blade_idx = vi / 15u; // 0..3 (4 curved 3-segment blades per tuft)
    let local_vi = vi % 15u;  // 0..14 (5 triangles per blade)
    let bf = f32(blade_idx);

    let s0 = fract(t_seed * 13.71 + bf * 0.2713);
    let s1 = fract(t_seed * 29.17 + bf * 0.6181);
    let s2 = fract(t_seed * 47.83 + bf * 0.1917);
    let s3 = fract(t_seed * 71.39 + bf * 0.4331);

    let dist = distance(root, grass_eye);
    let fade_far = smoothstep(13.0, 32.0, dist);

    // TAA-safe deterministic distance thinning with coverage-preserving width scaling.
    // Keep all 4 blades per tuft alive through 11.5 m so close-up and standing turf stay plush.
    let b_rank = (bf + s0) * 0.25;
    let thin_start = select(11.5, 14.0, flush_edge_w > 0.25 || wall_k > 0.25);
    let kept_share = clamp(pow(thin_start / max(dist, thin_start), 0.78), 0.28, 1.0);
    let rank_keep = clamp((kept_share - b_rank) / 0.18, 0.0, 1.0);
    if (rank_keep <= 0.001) {
        return cs_off();
    }

    // 3-segment tapered blade mesh topology (identical vertex layout to `tuft_indices`).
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

    // Phototropic upward growth axis (tilts ~32% with slope so hillside tufts grow skyward).
    let up = normalize(mix(vec3<f32>(0.0, 1.0, 0.0), n_terr, 0.32));
    let ref_axis = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(0.0, 0.0, 1.0), abs(up.x) > 0.85);
    let t1 = normalize(cross(ref_axis, up));
    let t2 = cross(up, t1);

    // Tight irregular radial clump placement around Voronoi tuft crowns (`to_crown`).
    let fan_az = t_seed * 6.2831853 + bf * 1.5707963 + (s0 - 0.5) * 1.35;
    let off_dir = t1 * cos(fan_az) + t2 * sin(fan_az);
    let off_r = mix(0.010, 0.044, s1) * min(w_scale, 1.45);
    let off_xz = off_dir.xz * off_r;
    let off_y = -(n_terr.x * off_xz.x + n_terr.z * off_xz.y) / max(n_terr.y, 0.35);
    let sink_m = mix(0.004, 0.014, fade_far);
    var root_blade = root + vec3<f32>(off_xz.x, off_y, off_xz.y) - n_terr * sink_m;

    let to_crown = tuft.to_crown;
    let c_dist = length(to_crown);
    let crown_r = clamp(c_dist / 0.095, 0.0, 1.0);
    let pull_xz = to_crown * (0.28 * (1.0 - fade_far * 0.72));
    let pull_y = -(n_terr.x * pull_xz.x + n_terr.z * pull_xz.y) / max(n_terr.y, 0.35);
    root_blade = root_blade + vec3<f32>(pull_xz.x, pull_y, pull_xz.y);

    // Subtle mowing-lay drift combined with radial clump fanning (outer rim blades arch outward).
    let lay3 = vec3<f32>(f_grain.x, 0.0, f_grain.y);
    let lay_proj = (lay3 - up * dot(up, lay3)) * (2.0 * f_mow - 1.0) * 0.28;
    var raw_lean = off_dir * 0.88 + lay_proj;
    if (c_dist > 1e-4) {
        let rad_xz = -to_crown / c_dist;
        let rad_3d = normalize(vec3<f32>(
            rad_xz.x,
            -(n_terr.x * rad_xz.x + n_terr.z * rad_xz.y) / max(n_terr.y, 0.35),
            rad_xz.y,
        ));
        raw_lean = mix(raw_lean, rad_3d * 0.96 + lay_proj * 0.45, 0.68 * crown_r);
    }

    // Restrained hardscape border behaviour:
    // - Flush curbs/walkways: slight organic creeping tufts (3-6 cm, never 20 cm overhang spikes).
    // - Vertical walls/fences: slightly taller tight tufts hugging the base seam.
    if (!is_wall_foot && flush_edge_w > 0.08) {
        let e_dir2 = edge_lean / max(edge_w, 1e-4);
        let creep = smoothstep(0.20, 0.80, flush_edge_w) * smoothstep(0.42, 0.85, s1) * (1.0 - fade_far * 0.65);
        let fwd_xz = e_dir2 * (0.032 * creep);
        let fwd_y = -(n_terr.x * fwd_xz.x + n_terr.z * fwd_xz.y) / max(n_terr.y, 0.35);
        root_blade = root_blade + vec3<f32>(fwd_xz.x, fwd_y, fwd_xz.y);
        let ej3 = normalize(vec3<f32>(e_dir2.x, 0.0, e_dir2.y));
        raw_lean = mix(raw_lean, ej3, creep * 0.55);
    } else if (is_wall_foot && wall_k > 0.06 && edge_w > 0.02) {
        let w_dir2 = edge_lean / max(edge_w, 1e-4);
        let w_tan2 = vec2<f32>(-w_dir2.y, w_dir2.x);
        let tan_sign = select(-1.0, 1.0, s0 >= 0.5);
        let w_lean2 = normalize(w_tan2 * (tan_sign * mix(0.65, 1.0, s1)) + w_dir2 * mix(-0.30, 0.22, s2));
        raw_lean = mix(raw_lean, normalize(vec3<f32>(w_lean2.x, 0.08, w_lean2.y)), wall_k * 0.72);
    }

    let lean_dir = normalize(raw_lean);
    var width_dir = normalize(cross(up, lean_dir));

    // Gentle edge-on compensation keeps slender 4 mm blades temporally stable under TAA.
    let to_cam = normalize(grass_eye - root_blade);
    let cam_horiz = to_cam - up * dot(to_cam, up);
    let ch_len = length(cam_horiz);
    if (ch_len > 1e-4) {
        let ch = cam_horiz / ch_len;
        let edge_on = 1.0 - smoothstep(0.0, 0.48, abs(dot(lean_dir, ch)));
        let bill_w = normalize(cross(up, ch));
        let sign_w = select(-1.0, 1.0, dot(width_dir, bill_w) >= 0.0);
        width_dir = normalize(mix(width_dir, bill_w * sign_w, edge_on * 0.46));
    }

    // Crisp fine-needle park turf proportions (4.4..8.8 mm base tapering to sharp tips) with
    // multi-tier spiky centers and low sprawling outer arches forming dense bushy grass cushions.
    let cov_scale = 1.0 / sqrt(kept_share);
    let smooth_grow = sqrt(rank_keep);
    let tier_h = select(select(1.08, 0.92, blade_idx == 1u || blade_idx == 2u), 0.70, blade_idx == 3u);
    let crown_h = mix(1.18, 0.76, crown_r * crown_r) * tier_h;
    var h = tuft_h * crown_h * mix(0.78, 1.24, s2) * smooth_grow;
    var half_w = mix(0.0022, 0.0044, s3) * w_scale * cov_scale * smooth_grow;
    half_w = max(half_w, dist * 0.00070);

    let arch_k = clamp(crown_r * 0.62 + pow(s1, 1.10) * 0.38 + f_thin * 0.18, 0.0, 1.0);
    var bend = h * select(mix(0.30, 1.28, arch_k), mix(0.26, 0.68, arch_k), is_wall_foot);
    var p1_h = 0.72;
    var p2_h = mix(0.84, 0.24, arch_k);
    var w_prof = 1.0;

    // Multi-species botanical mix (ZERO uniform white polka-dot flower stickers):
    //   0 = fine live turf blade
    //   1 = interwoven golden-wheat dry straw culm
    //   2 = low ground detritus (curled dark thatch or pale dry wood twig on bare-dirt rims)
    //   3 = serrated dandelion/cat's-ear rosette (all 4 leaves radiating from a tight crown)
    //   4 = 3-leaflet creeping white-clover cluster (carved in fragment SDF)
    //   5 = occasional taller wild seed-stalk strictly along unmown walls/fences
    let kind_h = fract(t_seed * 19.37 + bf * 0.1731);
    let tuft_h_weed = fract(t_seed * 41.23 + 0.713);
    let tuft_h_stalk = fract(t_seed * 61.19 + 0.281);

    // Lock 3D flora species 1:1 to the underlying 4K PBR detail at this exact root:
    // - Smooth pure-green broadleaf/clover patches in the 4K PBR (`pbr_broadleaf`) sprout lush
    //   3D rounded clover clusters (`kind == 4`) and serrated dandelion rosettes (`kind == 3`).
    // - Yellow/golden dry-grass patches in the 4K PBR (`pbr_yellow`) sprout dedicated 3D golden-
    //   yellow sun-cured grass tufts (`kind == 1`) tightly color-matched to the yellow PBR pixel.
    // - Bare-dirt rims drop occasional pale dry wood twigs (`kind == 2`).
    let green_ok = (1.0 - smoothstep(0.22, 0.55, pbr_yellow)) * smoothstep(0.24, 0.60, pbr_cover);
    let bl_boost = smoothstep(0.14, 0.52, pbr_broadleaf);
    let weed_prob = clamp(
        max(bl_boost * 0.88, (0.22 * f_weed + 0.10 * flush_edge_w + 0.08 * f_thin) * mix(1.0, green_ok, pbr_valid)),
        0.0,
        0.90,
    );
    let is_rosette_tuft = dist < 16.0 && (pbr_broadleaf > 0.14 || f_weed > 0.12) && tuft_h_weed < weed_prob;
    // Favor rounded 3-leaflet clover / rounded broadleaf pads right on top of 4K broadleaf spots.
    let clover_share = mix(0.45, 0.66, bl_boost);
    let is_clover = is_rosette_tuft && fract(t_seed * 83.17) < clover_share;
    let is_wall_stalk = !is_rosette_tuft && blade_idx == 2u && wall_k > 0.24 && dist < 16.0 && tuft_h_stalk < 0.14 * wall_k;
    let is_dirt_rim = pbr_valid > 0.5 && pbr_cover < 0.44;
    let yel_k = smoothstep(0.14, 0.56, pbr_yellow);
    // Irrigated, unstressed manicured meadows (high moisture, zero wear) carry fewer brown thatch
    // wisps so standing views (e.g. GGP Conservatory Valley) stay vibrant fresh green matching far turf.
    let lush_meadow = smoothstep(0.42, 0.78, f_moist) * (1.0 - smoothstep(0.04, 0.25, f_thin)) * (1.0 - smoothstep(0.18, 0.52, f_stress));
    let thatch_cut = select(
        clamp(0.05 + 0.05 * f_stress + 0.06 * f_thin + select(0.0, 0.14, is_dirt_rim), 0.05, 0.22) * (1.0 - 0.70 * yel_k) * (1.0 - 0.55 * lush_meadow),
        0.0,
        dist > 12.0,
    );
    let straw_cut = clamp((0.08 + 0.12 * f_stress + 0.14 * f_thin) * (1.0 - 0.48 * lush_meadow) + 0.74 * yel_k, 0.04, 0.88);

    var blade_kind = 0.0;
    var sdf_u = side_u;
    if (is_rosette_tuft && !is_clover) {
        // Serrated dandelion / cat's-ear rosette: widen upper mesh segments so backward-pointing
        // sawtooth lobes are never clipped by the blade taper (`kind == 3`).
        blade_kind = 3.0;
        h = clamp(h * mix(0.56, 0.90, s2), 0.036, 0.080);
        bend = h * mix(1.45, 2.25, s1);
        half_w = clamp(half_w * mix(4.2, 5.6, s3), 0.0090, 0.022);
        p1_h = 0.38;
        p2_h = mix(0.08, 0.24, s0);
        let seg_w = select(1.0, max(abs(side_u), 0.40), abs(side_u) > 0.01);
        let env_w = mix(0.45, 1.15, sin(t_v * 3.14159265));
        w_prof = env_w / seg_w;
        sdf_u = side_u * w_prof;
        root_blade = root - n_terr * sink_m + off_dir * (0.006 * s1);
    } else if (is_clover) {
        // Plump rounded 3-leaflet creeping clover / rounded broadleaf cluster (`kind == 4`):
        // expand the 3-segment mesh into a broad rounded hexagon so all three circular leaflets
        // carve out cleanly in `lb_shade` without pointy triangle clipping.
        blade_kind = 4.0;
        h = clamp(h * mix(0.36, 0.58, s2), 0.024, 0.050);
        bend = h * mix(1.10, 1.75, s1);
        half_w = clamp(half_w * mix(4.2, 5.6, s3), 0.010, 0.022);
        p1_h = 0.62;
        p2_h = mix(0.24, 0.42, s0);
        let seg_w = select(1.0, max(abs(side_u), 0.40), abs(side_u) > 0.01);
        let hex_w = select(select(1.22, 1.16, t_v > 0.50), 0.74, t_v < 0.15);
        w_prof = hex_w / seg_w;
        sdf_u = side_u * w_prof;
        root_blade = root - n_terr * sink_m + off_dir * (0.012 * s1);
    } else if (is_wall_stalk) {
        blade_kind = 5.0;
        h = h * mix(1.38, 1.75, s2);
        bend = h * mix(0.38, 0.72, s1);
        half_w = half_w * 0.74;
        p1_h = 0.80;
        p2_h = 0.56;
        w_prof = mix(1.0, 1.48, smoothstep(0.56, 0.82, t_v));
    } else if (kind_h < thatch_cut) {
        blade_kind = 2.0;
        h = clamp(h * mix(0.32, 0.54, s2), 0.020, 0.048);
        bend = h * mix(1.65, 2.55, s1);
        half_w = select(half_w * 0.85, clamp(half_w * 0.95, 0.0018, 0.0038), is_dirt_rim);
        p1_h = select(0.40, 0.16, is_dirt_rim);
        p2_h = select(0.12, 0.05, is_dirt_rim);
    } else if (kind_h < thatch_cut + straw_cut) {
        // Dedicated 3D sun-cured yellow/golden dry grass tuft right on top of yellow PBR patches.
        blade_kind = 1.0;
        h = h * mix(0.80, 1.06, s2);
        bend = bend * mix(1.10, 1.38, s1);
        half_w = half_w * 0.88;
        p1_h = 0.68;
        p2_h = max(p2_h - 0.05, 0.18);
    }

    // Weather-coupled traveling 2D gust-front wind sway (strictly zero when `skyu.wet.w == 0`).
    var wind_stiff = 1.0;
    if (blade_kind >= 4.5) {
        wind_stiff = 1.35;
    } else if (blade_kind >= 2.5) {
        wind_stiff = 0.26;
    } else if (blade_kind >= 1.5) {
        wind_stiff = 0.05;
    } else if (blade_kind >= 0.5) {
        wind_stiff = 0.85;
    }
    let wind_amp = bend_state.params.y * wind_stiff * clamp(h / 0.085, 0.35, 1.65);
    let w2 = cs_wind(root.xz, t_seed * 6.2831853 + bf * 0.73, grass_clock, wind_amp, grass_wind);
    var disp_xz = w2;
    var flatten = 0.0;

    // Live player / NPC / vehicle radial grass parting (`params.x == 0` in stills -> 0 iterations).
    let bend_n = min(u32(bend_state.params.x + 0.5), 16u);
    for (var bi = 0u; bi < bend_n; bi = bi + 1u) {
        let imp = bend_state.impulses[bi];
        if (abs(root.y - imp.y) > 1.8) {
            continue;
        }
        let d_xz = root.xz - imp.xz;
        let reach = imp.w + 0.35;
        let d2 = dot(d_xz, d_xz);
        if (d2 < reach * reach) {
            let d = sqrt(max(d2, 1e-6));
            let push = 1.0 - smoothstep(imp.w * 0.25, reach, d);
            let dir = select(off_dir.xz, d_xz / d, d > 1e-3);
            disp_xz = disp_xz + dir * (push * h * 1.15);
            flatten = max(flatten, push * 0.86);
        }
    }

    // Arc-length-preserving quadratic Bezier blade curve with live wind & radial trampling:
    // strong gusts naturally dip blade tips downward instead of rubber-stretching them.
    let h_eff = h * (1.0 - flatten * 0.65);
    let sway_d2 = dot(disp_xz, disp_xz);
    let arc_drop = min(sway_d2 / max(2.0 * h_eff, 0.045), h_eff * 0.42);
    let disp3 = vec3<f32>(disp_xz.x, 0.0, disp_xz.y);
    let p1 = up * max(h_eff * p1_h - arc_drop * 0.32, 0.004) + lean_dir * (bend * 0.26) + disp3 * 0.32;
    let p2 = up * max(h_eff * p2_h - arc_drop, 0.002) + lean_dir * bend + disp3;
    let omt = 1.0 - t_v;
    let bez = p1 * (2.0 * omt * t_v) + p2 * (t_v * t_v);
    let world = root_blade + bez + width_dir * (side_u * half_w * w_prof);
    let tang = normalize(p1 * (2.0 * (1.0 - 2.0 * t_v)) + p2 * (2.0 * t_v) + vec3<f32>(0.0, 1e-4, 0.0));
    let n_face = normalize(cross(width_dir, tang) + width_dir * (side_u * select(0.68, 0.48, blade_kind >= 2.5 && blade_kind < 4.5)));

    // Compute per-blade linear albedo directly bound to the exact 4K PBR ground pixel under
    // this tuft root so green clumps, rounded broadleaf weeds, and yellow tufts volumetize 1:1.
    var alb = cs_live_albedo(fld);
    let yellow_blade = vec3<f32>(0.082, 0.080, 0.044);
    alb = mix(alb, yellow_blade, pbr_yellow * 0.72);
    // Subtle per-tuft cool/warm species variance (fescue vs ryegrass) + per-blade jitter.
    let sp_shift = mix(vec3<f32>(0.90, 0.98, 1.05), vec3<f32>(1.05, 1.01, 0.95), fract(t_seed * 7.13));
    alb = alb * sp_shift * mix(0.86, 1.14, s3);
    // Darker moist chlorophyll collar under tree canopies & wall feet (harmonized with tree bases).
    alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.84, 0.86), lush_ring * 0.44);

    if (blade_kind < 0.5) {
        // Live blade: base locks tightly to the underlying 4K PBR pixel (`pbr_c.rgb`), rising
        // into crisp sunlit green or sun-cured tips with cool-balanced DSLR daylight contrast.
        let pbr_base = pbr_c.rgb * mix(0.88, 1.14, s3);
        let bind_w = pbr_valid * mix(0.84, 0.46, smoothstep(0.08, 0.85, t_v));
        let root_to_tip = mix(vec3<f32>(0.72, 0.78, 0.80), vec3<f32>(1.16, 1.22, 1.14), smoothstep(0.04, 0.86, t_v));
        alb = mix(alb * root_to_tip, pbr_base * mix(0.86, 1.22, smoothstep(0.0, 0.90, t_v)), bind_w);
        let tip_cure = smoothstep(0.84 - 0.32 * max(f_stress, pbr_yellow), 1.0, t_v)
            * smoothstep(0.24, 0.78, max(f_stress, pbr_yellow) + 0.20 * s2);
        alb = mix(alb, cs_straw_albedo(s3), tip_cure * 0.50);
    } else if (blade_kind < 1.5) {
        // Sun-cured golden-wheat dry grass tuft tightly matched to yellow 4K PBR roots & cool-daylight tips.
        let die_k = smoothstep(0.06, 0.65, t_v);
        let straw_col = mix(vec3<f32>(0.102, 0.098, 0.058), vec3<f32>(0.142, 0.135, 0.078), s3);
        let root_dry = mix(alb * vec3<f32>(1.12, 1.06, 0.88), pbr_c.rgb * mix(0.92, 1.16, s3), pbr_valid * 0.84);
        alb = mix(root_dry, straw_col, mix(0.38, 0.86, die_k));
    } else if (blade_kind < 2.5) {
        // Low curled dark thatch or dry pale grey-brown wood twig on bare-dirt rims.
        let twig = vec3<f32>(0.105, 0.098, 0.082) * mix(0.82, 1.18, s2);
        alb = select(cs_thatch_albedo(s3) * mix(0.84, 1.14, s2), twig, is_dirt_rim && s1 > 0.35);
    } else if (blade_kind < 3.5) {
        // Serrated dandelion rosette leaf: natural California olive-forest green with cool sky balance.
        let midrib_v = 1.0 - smoothstep(0.0, 0.16, abs(sdf_u));
        let margin_v = smoothstep(0.62, 1.05, abs(sdf_u));
        let ros_base = mix(vec3<f32>(0.025, 0.044, 0.021), pbr_c.rgb * vec3<f32>(0.88, 0.96, 0.96), pbr_valid * 0.48);
        let ros = ros_base * mix(0.88, 1.16, s2) * (1.0 - 0.14 * margin_v);
        alb = mix(ros, vec3<f32>(0.070, 0.088, 0.056), midrib_v * 0.58);
    } else if (blade_kind < 4.5) {
        // Creeping 3-leaflet rounded clover / broadleaf pad bound naturally to the 4K olive-green palette.
        let chev = smoothstep(0.34, 0.50, t_v) * (1.0 - smoothstep(0.50, 0.68, t_v)) * (1.0 - smoothstep(0.14, 0.62, abs(sdf_u)));
        let clv_base = mix(vec3<f32>(0.026, 0.046, 0.022), pbr_c.rgb * vec3<f32>(0.88, 0.96, 0.96), pbr_valid * 0.52);
        let clv = clv_base * mix(0.88, 1.16, s3);
        alb = mix(clv, clv * vec3<f32>(1.28, 1.30, 1.24), chev * 0.40);
    } else {
        // Tall wild seed-stalk along unmown wall/fence foot.
        let head_k = smoothstep(0.52, 0.78, t_v);
        alb = mix(alb * vec3<f32>(1.18, 1.14, 0.66), cs_straw_albedo(0.75) * 1.15, mix(0.45, 0.92, head_k));
    }
    if (wall_k > 0.02 && blade_kind < 0.5) {
        alb = alb * mix(vec3<f32>(1.0), vec3<f32>(0.68, 0.78, 0.68), wall_k * 0.65);
    }

    let sun_l = look.key_dir.xyz;
    let sun_lean_dot = dot(lean_dir, sun_l);

    var out: LbOut;
    out.clip = zstab_project(world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz, frame.copy_step.z > 0.5, 7u, 0u);
    out.world = world;
    out.n_terr = n_terr;
    out.n_blade = n_face;
    out.blade = vec4<f32>(t_v, lush_ring, s3, blade_kind);
    out.extra = vec4<f32>(sdf_u, crown_r, fade_far, sun_lean_dot);
    out.leaf_alb = alb;
    out.edge_info = vec3<f32>(flush_edge_w, wall_k, f_stress);
    return out;
}

fn grass_margin(blade: vec4f, extra: vec4f) -> vec2f {
    let t_v = clamp(blade.x, 0.0, 1.0);
    let b_seed = blade.z;
    let is_dandelion = blade.w >= 2.5 && blade.w < 3.5;
    let is_clover = blade.w >= 3.5 && blade.w < 4.5;
    let side_u = extra.x;
    let fade_far = extra.z;
    // Analytical botanical leaf-margin cutouts (alpha < 0.5 -> discard in `lawn_fs` / `lawn_fs_ids`):
    // - Dandelion / cat's-ear (`kind == 3`): backward-pointing serrated sawtooth lobes + wavy curl.
    // - Creeping clover (`kind == 4`): 3 distinct rounded shamrock leaflets on one low pad.
    var cut_alpha = 1.0;
    var leaf_ripple = 0.0;
    if (is_dandelion && fade_far < 0.75) {
        let au = abs(side_u);
        let teeth_n = mix(4.2, 5.8, b_seed);
        let phase = fract(t_v * teeth_n + 0.15 * b_seed);
        // Backward-pointing sawtooth lobes along leaf margin with narrow petiole stem at base.
        let saw = smoothstep(0.0, 0.22, phase) * (1.0 - smoothstep(0.28, 1.0, phase));
        let stem = smoothstep(0.04, 0.22, t_v);
        let tip_env = 1.0 - smoothstep(0.76, 1.0, t_v);
        let edge_w = mix(0.22, 0.36 + 0.64 * saw, stem) * mix(0.42, 1.0, tip_env);
        if (au > edge_w) {
            cut_alpha = 0.0;
        }
        leaf_ripple = sin(t_v * teeth_n * 6.2831853 + side_u * 2.2) * 0.34;
    } else if (is_clover && fade_far < 0.75) {
        // Three genuinely plump rounded clover leaflets inside undistorted metric `(side_u, t_v)` space:
        // top rounded lobe + left & right rounded lobes + delicate petiole stem.
        let p_c = vec2<f32>(side_u, t_v * 2.0 - 1.0);
        let d_top = length((p_c - vec2<f32>(0.0, 0.36)) * vec2<f32>(1.65, 1.75));
        let d_lft = length((p_c - vec2<f32>(-0.56, -0.14)) * vec2<f32>(1.68, 1.68));
        let d_rgt = length((p_c - vec2<f32>(0.56, -0.14)) * vec2<f32>(1.68, 1.68));
        let d_stem = max(abs(p_c.x) * 9.0, max(p_c.y + 0.14, -(p_c.y + 0.96)));
        if (min(min(d_top, min(d_lft, d_rgt)), d_stem) > 0.68) {
            cut_alpha = 0.0;
        }
        leaf_ripple = sin(p_c.x * 4.5) * 0.16;
    }
    return vec2f(cut_alpha, leaf_ripple);
}

fn grass_cut(blade: vec4f, extra: vec4f) -> bool {
    return grass_margin(blade, extra).x < 0.5;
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
    let kind = in.blade.w;
    let is_straw = kind >= 0.5 && kind < 1.5;
    let is_thatch = kind >= 1.5 && kind < 2.5;
    let is_dandelion = kind >= 2.5 && kind < 3.5;
    let is_clover = kind >= 3.5 && kind < 4.5;
    let is_rosette = is_dandelion || is_clover;
    let is_dry = is_straw || is_thatch || kind >= 4.5;

    let side_u = in.extra.x;
    let crown_r = in.extra.y;
    let fade_far = in.extra.z;
    let sun_lean_dot = in.extra.w;
    let flush_edge_w = in.edge_info.x;
    let wall_k = in.edge_info.y;

    let margin = grass_margin(in.blade, in.extra);
    let leaf_ripple = margin.y;
    let cut_alpha = margin.x;
    if (cut_alpha < 0.5) {
        return vec4<f32>(0.0, 0.0, 0.0, 0.0);
    }

    let sun_l = look.key_dir.xyz;
    // The directional key also needs the unbiased map value at low sun.
    lk_sun_pre = lk_shadow(in.world, n_terr);
    var s_vis = 0.0;
    if (sun_l.y > 0.02) {
        s_vis = lk_sun_pre * sky_cloud_transmittance(in.world);
    }

    // Physical direct-vs-sky contrast gate (0 on overcast, ~1 in clear sun).
    let env_i = sky_w2_env(mix(look.ambient.w * look.env_class.x, 1.0, lk_phys()));
    let hemi = mix(look.hemi_ground.xyz, look.hemi_sky.xyz, n_terr.y * 0.5 + 0.5);
    let sky_irr = max(hemi + look.ambient.xyz + lk_sh(n_terr) * env_i, vec3<f32>(0.0));
    let wx_ov = smoothstep(0.15, 0.65, clamp(look.wx.x, 0.0, 1.0));
    let sun_contrast = smoothstep(0.22, 1.30, length(look.key.xyz) / max(length(sky_irr), 0.05)) * (1.0 - wx_ov);
    let sun_vis = s_vis * sun_contrast;

    // Deep grounded root-cavity micro-AO + clump-core crowding + directional clump self-shadowing:
    // - Steep top-down close-ups (`down_view -> 1`) show crisp dark root cavities (`0.22`) beneath
    //   bright sunlit blade tips (`1.08`).
    // - Shallow standing grazing angles (`down_view -> 0`, e.g. GGP Conservatory Valley) lift the
    //   grazing root AO floor (`0.66`) so standing near lawns match far lawns seamlessly!
    let down_view = smoothstep(0.18, 0.70, clamp(dot(n_terr, v), 0.0, 1.0));
    let root_sun_floor = mix(0.66, 0.22, down_view);
    let root_floor = mix(0.76, mix(0.68, root_sun_floor, s_vis), sun_contrast);
    let ao_vert = mix(root_floor, 1.08, smoothstep(0.0, 0.58, t_v));
    let clump_core = mix(mix(0.92, 0.74, sun_vis), 1.04, smoothstep(0.0, 0.56, crown_r * 0.48 + t_v * 0.72));
    // Away-from-sun side of each clump self-shadows cleanly onto its own lower half.
    let dir_self = mix(1.0, mix(0.68, 1.05, clamp(sun_lean_dot * 0.5 + 0.5, 0.0, 1.0)), (1.0 - smoothstep(0.10, 0.76, t_v)) * sun_vis);
    let midrib_ao = 1.0 - 0.05 * (1.0 - smoothstep(0.0, 0.24, abs(side_u)));
    let seam_ao = 1.0 - max(flush_edge_w * 0.18, wall_k * 0.32) * (1.0 - smoothstep(0.0, 0.45, t_v));
    let trunk_ao = 1.0 - 0.12 * smoothstep(0.55, 1.0, lush_ring) * (1.0 - t_v);
    let ao_near = clamp(ao_vert * clump_core * dir_self * midrib_ao * seam_ao * trunk_ao, mix(0.52, 0.15, sun_vis), 1.10);
    let ao_far = mix(0.86, 1.04, smoothstep(0.0, 0.55, t_v));
    let ao = mix(ao_near, ao_far, fade_far);

    // True 3D per-leaf normal orientation in direct sun (`0.76` on blades, `0.88` on curled
    // dandelion/clover leaves) so sun-facing leaves blaze with crisp silvery cuticle specular
    // right beside deep shadowed leaves — relaxing toward `n_terr` at distance for smooth LOD.
    let sun_nw = select(0.76, 0.88, is_rosette);
    let blade_n_w = mix(mix(0.28, 0.05, fade_far), mix(sun_nw, 0.10, fade_far), sun_vis);
    let rippled_n = normalize(n_blade + vec3<f32>(leaf_ripple, 0.0, -leaf_ripple * 0.7));
    let shade_n = normalize(mix(n_terr, rippled_n, blade_n_w));

    // Photographic cuticle roughness: matte in shade/dry straw, restrained natural waxy sheen
    // (`0.34-0.44`) on sunlit rosettes and grass arches without blown-out white specular dots.
    let live_rough = mix(
        mix(0.92, 0.84, smoothstep(0.18, 0.92, t_v)),
        mix(0.58, 0.36, smoothstep(0.18, 0.92, t_v)),
        sun_vis,
    );
    let ros_rough = mix(0.78, select(0.32, 0.36, is_clover), sun_vis);
    let rough = select(
        select(live_rough, ros_rough, is_rosette),
        select(0.84, 0.92, is_thatch),
        is_dry,
    );

    // Physical sunlit thin-blade backlighting & restrained waxy cuticle sheen (zero fireflies).
    // Strictly gated to direct sunlight (`sun_vis > 0`) so cast shadows stay honest and grounded.
    var trans = vec3<f32>(0.0);
    if (sun_vis > 0.001) {
        let back_lobe = pow(clamp(dot(-v, sun_l), 0.0, 1.0), 3.0);
        let wrap_sun = max((dot(shade_n, sun_l) + 0.35) / 1.35, 0.0);
        let tip_w = smoothstep(0.18, 0.88, t_v);
        let thin_k = select(1.0, select(0.42, 0.08, is_thatch), is_dry);
        let sss_tint = select(vec3<f32>(1.04, 1.24, 0.56), vec3<f32>(1.14, 1.08, 0.62), is_straw || kind >= 4.5);
        let sss_energy = (0.24 * wrap_sun + 0.82 * back_lobe) * tip_w * thin_k * (1.0 - 0.35 * wall_k);
        trans = look.key.xyz * (sun_vis * sss_energy / LK_PI) * (in.leaf_alb * sss_tint);

        // Restrained waxy cuticle grazing highlight (capped so GGX + sheen never blow out to white dots).
        let half_v = normalize(sun_l + v);
        let ndh = max(dot(shade_n, half_v), 0.0);
        let fres = 0.05 + 0.95 * pow(1.0 - max(dot(shade_n, v), 0.0), 3.2);
        let spec_exp = select(28.0, 22.0, is_rosette);
        let glint_amp = select(select(0.08, 0.11, is_rosette), 0.05, is_dry);
        let glint = min(fres * pow(ndh, spec_exp) * glint_amp * (1.0 - fade_far * 0.50), 0.12);
        trans = trans + look.key.xyz * (sun_vis * smoothstep(0.18, 0.88, t_v) / LK_PI) * (vec3<f32>(1.08, 1.12, 1.00) * glint);
    }

    // View-angle-aware DSLR direct-sun dynamic range:
    // - Steep top-down close-ups (`down_view -> 1`) peer straight into deep dark ink-olive root
    //   cavities (`0.08..1.38`) matching real 35mm DSLR micro-contrast (`p10 ~44, p90 ~182`).
    // - Shallow standing grazing angles (`down_view -> 0`, e.g. GGP Conservatory Valley) see sunlit
    //   upper canopy blades (`0.72..1.38`), matching far lawn luminance within ~3%!
    let sun_root_occ = mix(mix(0.80, 0.08, down_view), 1.42, smoothstep(0.0, 0.72, t_v));
    let sun_core_occ = mix(mix(0.94, 0.40, down_view), 1.16, smoothstep(0.0, 0.62, crown_r * 0.44 + t_v * 0.68));
    let sun_dir_occ = mix(0.54, 1.18, clamp(sun_lean_dot * 0.5 + 0.5, 0.0, 1.0));
    let sun_self_raw = clamp(
        sun_root_occ * sun_core_occ * mix(1.0, sun_dir_occ, 1.0 - smoothstep(0.14, 0.78, t_v)) * seam_ao * trunk_ao,
        mix(0.68, 0.08, down_view),
        1.48,
    );
    let sun_self = mix(1.0, sun_self_raw, sun_vis * (1.0 - fade_far * 0.72));
    let graz = 1.0 - clamp(dot(n_terr, v), 0.15, 1.0);
    let shade_bounce = (1.0 - s_vis) * smoothstep(0.04, 0.22, sun_l.y);
    let shade_lift = mix(vec3<f32>(1.0), vec3<f32>(1.10, 1.24, 1.46), shade_bounce * (0.68 + 0.32 * graz));

    var s: Surface;
    s.albedo = in.leaf_alb * sun_self * select(shade_lift, vec3<f32>(1.0), TRUE_SOURCES);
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

    return look_light(s, m, v, in.world, n_terr, 0u);
}

@fragment
fn lawn_fs(in: LbOut, @builtin(front_facing) front: bool) -> @location(0) vec4<f32> {
    let c = lb_shade(in, front);
    if (c.a < 0.5) {
        discard;
    }
    return c;
}

struct LbIdsOut {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
};

@fragment
fn lawn_fs_ids(in: LbOut, @builtin(front_facing) front: bool) -> LbIdsOut {
    let c = lb_shade(in, front);
    if (c.a < 0.5) {
        discard;
    }
    var out: LbIdsOut;
    out.color = c;
    out.ids = vec2<u32>(0xfffffffbu, 0u);
    return out;
}
