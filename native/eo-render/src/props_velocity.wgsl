// Standalone dynamic motion-vector pass for wind-animated street/park props,
// foliage cards, crown cores, and birds (appended after look_common_source() +
// pr_types_src_with(...), with optional leaf-shapes cutout table when `lsh:on+`).
//
// Drawn inside the `sky-velocity` pass (Rg16Float, read-only depth, GreaterEqual,
// depth bias { constant: 4, slope_scale: 1.0, clamp: 0.0 }) against the city
// depth buffer. Static prop models collapse in the vertex stage and zero-motion
// pixels on partially weighted meshes discard in the fragment stage so VEL_NONE
// stays untouched for exact static camera reprojection in sky_resolve.wgsl.

struct PrVelFrame {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    ambient_sky: vec4<f32>,
    ambient_ground: vec4<f32>,
    copy_step: vec4<f32>,
};

struct PrVelMaterial {
    base: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    layer: i32,
    flags: u32,
    rough_flatten: f32,
    thin_absorption: f32,
};

struct PrVelPrev {
    // x: prev_t (prev pr.lens.z), y: prev_wind_amp, z: prev_ws (prev pr.wire.w), w: valid (1.0 / 0.0)
    clock: vec4<f32>,
    // xy: prev_wind_dir, z: prev_rain_milli as f32, w: prev_feat_bits ((feat & F_WEATHER_WIND) as f32)
    wind: vec4<f32>,
};

const PR_CUT: u32 = 512u;
const PR_BIG: u32 = 32768u;
const PR_LEAF: u32 = 65536u;
const PR_MEADOW: u32 = 262144u;
const PR_CROWN: u32 = 67108864u;
const PR_PARK_BOT: u32 = 134217728u;
const LP_EDGE_FACE: vec2<f32> = vec2<f32>(0.08, 0.42);
const LP_ALPHA_K: f32 = 0.5;
// cr:on+
const PR_CROWN_LEAF_M: f32 = 0.2;
// cr:end

@group(0) @binding(0) var<uniform> frame: PrVelFrame;
@group(1) @binding(0) var<uniform> look: Look;
@group(1) @binding(6) var<uniform> skyu: Sky;
@group(2) @binding(0) var<uniform> pr: PrParams;
@group(2) @binding(1) var<storage, read> pr_instances: array<PrInstance>;
@group(2) @binding(2) var<storage, read> pr_visible: array<u32>;
@group(2) @binding(6) var pr_albedo: texture_2d_array<f32>;
@group(2) @binding(7) var pr_sampler: sampler;
@group(2) @binding(8) var<storage, read> pr_materials: array<PrVelMaterial>;
@group(2) @binding(9) var pr_big: texture_2d_array<f32>;
@group(3) @binding(0) var<uniform> pr_prev: PrVelPrev;

struct PrVelOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) cur: vec4<f32>,
    @location(1) prev: vec4<f32>,
    // World-space displacement magnitude (m) at this vertex; zero-motion fragments discard
    // so static roots/bases leave VEL_NONE untouched without collapsing mixed triangles.
    @location(2) motion_m: f32,
    @location(3) uv: vec2<f32>,
    @location(4) world: vec3<f32>,
    @location(5) @interpolate(flat) material: u32,
    @location(6) @interpolate(flat) inst: u32,
    @location(7) @interpolate(flat) fade: vec2<f32>,
// sf:FOLIAGE_VEL+
    @location(10) @interpolate(flat) wind: f32,
// sf:end
// cr:on+
    @location(8) local: vec3<f32>,
    @location(9) normal: vec3<f32>,
// cr:end
};

fn pr_vel_dead() -> PrVelOut {
    var out: PrVelOut;
    out.clip = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    out.cur = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.prev = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    out.motion_m = 0.0;
    out.uv = vec2<f32>(0.0);
    out.world = vec3<f32>(0.0);
    out.material = 0u;
    out.inst = 0u;
    out.fade = vec2<f32>(0.0);
// sf:FOLIAGE_VEL+
    out.wind = 0.0;
// sf:end
// cr:on+
    out.local = vec3<f32>(0.0);
    out.normal = vec3<f32>(0.0, 1.0, 0.0);
// cr:end
    return out;
}

// Known 100%-static prop models (zero wind weight on every vertex, not birds, not palms):
// safe to collapse whole instances in the vertex stage with zero risk of stretching
// partially weighted triangles. Animated or unknown models keep intact geometry and
// discard zero-motion pixels in the fragment stage.
fn pr_vel_static_model(m: u32) -> bool {
    if (m < PR_TREE_BASE) {
        return m != PR_TREE && m != PR_PALM && m != 21u;
    }
    if (m >= PR_OH_BASE && m < PR_VEG_BASE) {
        return true;
    }
    if (m >= PR_BOAT_START && m < PR_YARD_ITEM_END) {
        return true;
    }
    if (m >= PR_CHAIN_FABRIC && m < PR_SB_PLANT_BASE) {
        return true;
    }
    return m == PR_SB_PLANT_END;
}

// Time- and wind-parameterized mirror of props_types.wgsl `pr_wind`.
fn pr_wind_at(
    i: PrInstance,
    p: vec3<f32>,
    w_in: f32,
    t: f32,
    wd: vec2<f32>,
    wind_amp: f32,
    ws: f32,
    weather_wind: bool,
) -> vec3<f32> {
    if ((pr.mode.z & PR_F_WIND) == 0u || (i.variant & PR_SHELTERED_BIT) != 0u) {
        return vec3<f32>(0.0);
    }
    var w = w_in;
    var is_palm = false;
    if (weather_wind && w <= 0.0 && i.model == PR_PALM) {
        let h = clamp(p.y / 10.0, 0.0, 1.0);
        let frond = smoothstep(0.62, 0.98, h) * clamp(length(p.xz) / 2.2, 0.0, 1.0);
        w = h * h * 0.85 + frond * 0.45;
        is_palm = true;
    }
    if (w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let phase = dot(i.pos.xz, vec2<f32>(0.071, 0.113)) + f32(i.variant & 255u) * 0.37;
    if (!weather_wind) {
        let gust = sin(t * 0.9 + phase) * 0.6 + sin(t * 2.1 + phase * 1.3) * 0.3;
        let flutter = sin(t * 5.3 + phase * 2.9 + (p.x + p.z) * 3.0) * 0.1 * w;
        let a = (gust + flutter) * w * wind_amp * i.scale.y;
        return vec3<f32>(wd.x * a, -abs(a) * 0.05, wd.y * a);
    }
    let perp = vec2<f32>(-wd.y, wd.x);
    let adv = dot(i.pos.xz, wd) * 0.042;
    let cross_p = dot(i.pos.xz, perp) * 0.029;
    let wave_spd = 1.15 + 2.35 * ws;
    let squall = 0.5 + 0.5 * sin(adv * 0.45 - t * (0.42 + 0.65 * ws) + cross_p * 0.7);
    let g1 = sin(adv - t * wave_spd + phase * 0.35);
    let g2 = sin(adv * 1.75 - t * (wave_spd * 1.95) + phase * 1.15);
    let gust_along = (0.30 + 0.58 * squall) * (0.55 * ws) + (g1 * 0.62 + g2 * 0.34) * (0.55 + 0.55 * squall);
    let sway_cross = (sin(t * (1.05 + 1.45 * ws) + phase * 1.7) * 0.36 + sin(t * (2.6 + 2.1 * ws) + phase * 2.3 + p.y * 0.4) * 0.16) * (0.35 + 0.65 * ws);
    let leaf_freq = 4.6 + 6.5 * ws;
    let f_arg = t * leaf_freq + phase * 2.9 + (p.x * 2.7 + p.z * 3.1 + p.y * 1.9);
    let flutter_a = sin(f_arg) * (0.12 + 0.24 * ws) * w;
    let flutter_c = cos(f_arg * 1.27 + 1.1) * (0.09 + 0.19 * ws) * w;
    let flutter_y = sin(f_arg * 1.63 + 2.4) * (0.04 + 0.10 * ws) * w * w;
    let palm_gain = select(1.0, 1.32, is_palm);
    let scale = w * wind_amp * i.scale.y * palm_gain;
    let disp_xz = wd * ((gust_along + flutter_a) * scale) + perp * ((sway_cross + flutter_c) * scale);
    let approx_h = max(p.y * i.scale.y, 2.5);
    let droop = -dot(disp_xz, disp_xz) / (2.0 * approx_h) + flutter_y * wind_amp * i.scale.y;
    return vec3<f32>(disp_xz.x, droop, disp_xz.y);
}

// Time- and wind-parameterized mirror of props_types.wgsl `pr_leaf_wiggle`.
fn pr_leaf_wiggle_at(
    i: PrInstance,
    p: vec3<f32>,
    uv: vec2<f32>,
    w: f32,
    t: f32,
    wd: vec2<f32>,
    ws: f32,
    rain: f32,
    weather_wind: bool,
) -> vec3<f32> {
    if ((pr.mode.z & PR_F_WIND) == 0u || !weather_wind || w <= 0.0 || (i.variant & PR_SHELTERED_BIT) != 0u) {
        return vec3<f32>(0.0);
    }
    let perp = vec2<f32>(-wd.y, wd.x);
    let cluster = floor(p * 4.5);
    let seed = dot(cluster, vec3<f32>(12.9898, 78.233, 37.719)) + dot(i.pos.xz, vec2<f32>(0.19, 0.31));
    let h = fract(sin(seed) * 43758.5453);
    let h2 = fract(h * 17.31);
    let tip = clamp(1.0 - uv.y, 0.0, 1.0);
    let side = uv.x - 0.5;
    let edge = 0.25 + 0.75 * clamp(tip * 0.8 + abs(side) * 0.9, 0.0, 1.0);
    let freq = 6.2 + 9.5 * ws + 2.0 * h;
    let a1 = t * freq + h * 6.2831853 + dot(p, vec3<f32>(4.1, 3.3, 5.2));
    let a2 = t * (freq * 1.67) + h2 * 6.2831853 + side * 3.8;
    let amp = (0.018 + 0.068 * ws + 0.018 * rain) * edge * clamp(w, 0.2, 1.0) * max(i.scale.y, 0.7);
    let w_along = (sin(a1) * 0.65 + sin(a2) * 0.35) * amp;
    let w_cross = (cos(a1 * 1.19 + 0.8) * 0.60 + sin(a2 * 0.91 - side * 2.5) * 0.40) * amp;
    let w_twist_y = (sin(a2 + tip * 2.1) * 0.55 + cos(a1 * 0.85) * 0.25) * amp * 0.75;
    var drop_dip = 0.0;
    if (rain > 0.02) {
        let hit_rate = 4.2 + 5.8 * rain + 1.5 * h2;
        let pulse = pow(max(0.0, sin(t * hit_rate + h * 31.4159)), 14.0);
        drop_dip = -pulse * (0.014 + 0.036 * rain) * edge * clamp(w, 0.2, 1.0);
    }
    let d_xz = wd * w_along + perp * w_cross;
    return vec3<f32>(d_xz.x, w_twist_y + drop_dip, d_xz.y);
}

// Time-parameterized mirrors of props_types.wgsl / props_instance.wgsl bird animation.
fn pr_bird_stroke_at(i: PrInstance, side: f32, v: vec3<f32>, t: f32) -> vec3<f32> {
    let angle = side * (0.28 + 0.97 * sin(t * 269.55 + i.yaw));
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(v.x * c - v.y * s, v.x * s + v.y * c, v.z);
}

fn pr_bird_world_at(i: PrInstance, p: vec3<f32>, wing: f32, t: f32) -> vec3<f32> {
    let phase = t - floor(t / 11.7) * 11.7;
    let shift = smoothstep(2.3, 2.64, phase) - smoothstep(6.6, 7.02, phase);
    let away = smoothstep(7.8, 8.33, phase) - smoothstep(10.4, 10.95, phase);
    let approach = 0.014 * sin(t * 3.6) + 0.006 * sin(t * 7.3);
    let travel = vec3<f32>(
        0.19 * shift - 0.26 * away,
        0.031 * shift + 0.16 * away + 0.008 * sin(t * 4.8),
        -0.06 * shift - 0.34 * away + approach,
    );
    var v = p;
    if (wing > 0.5) {
        let side = sign(p.x);
        let root = vec3<f32>(side * 0.007, 0.006, 0.009);
        v = root + pr_bird_stroke_at(i, side, p - root, t);
    }
    return i.pos + pr_rot(i.yaw, v + travel);
}

fn pr_swim_phase_at(i: PrInstance, t_in: f32) -> f32 {
    let seed = f32(i.variant & 255u) * 0.027 + i.yaw;
    let t = t_in * (0.27 + 0.025 * sin(seed)) + seed;
    return t + 0.18 * sin(t * 2.0) + 0.025 * sin(t * 8.0);
}

fn pr_mallard_world_at(i: PrInstance, p: vec3<f32>, w: f32, t_in: f32) -> vec3<f32> {
    let t = pr_swim_phase_at(i, t_in);
    let center = vec3<f32>(0.84 * cos(t), 0.006 * sin(t * 7.0), 1.16 * sin(t));
    let neck = vec3<f32>(0.0, 0.14, 0.115) * w;
    let local = pr_waterbird_turn(i, t, p - neck, w) + pr_waterbird_turn(i, t, neck, 0.0);
    return i.pos + pr_rot(i.yaw, center + local);
}

fn pr_blackbird_turn_at(i: PrInstance, v: vec3<f32>, t_in: f32) -> vec3<f32> {
    let seed = f32(i.variant & 255u) * 0.043 + i.yaw;
    let phase = fract(t_in * (0.19 + 0.025 * sin(seed)) + seed);
    let first = 1.0 - smoothstep(0.0, 0.095, abs(phase - 0.22));
    let second = 1.0 - smoothstep(0.0, 0.074, abs(phase - 0.41));
    let pitch = 0.88 * max(first, 0.92 * second);
    let c = cos(pitch);
    let s = sin(pitch);
    let turned = vec3<f32>(v.x, c * v.y - s * v.z, s * v.y + c * v.z);
    return pr_rot(0.12 * sin(phase * 6.283185 + seed) * (1.0 - first), turned);
}

fn pr_blackbird_world_at(i: PrInstance, p: vec3<f32>, t_in: f32) -> vec3<f32> {
    let hip = vec3<f32>(0.0, 0.039, 0.0);
    let turned = pr_rot(i.yaw, (hip + pr_blackbird_turn_at(i, p - hip, t_in)) * i.scale);
    return i.pos + turned + vec3<f32>(0.0, dot(pr_veg_grad(i), turned.xz), 0.0);
}

// Wind + leaf-wiggle displacement alone for any non-bird prop vertex, matching
// props_instance.wgsl `pr_world_leaf` 1:1 (sharing static `pr_local`/`pr_rot`/
// `pr_veg_grad`/`pr_tree_lean` between current and previous frames).
fn pr_leaf_disp_at(
    i: PrInstance,
    p: vec3<f32>,
    uv: vec2<f32>,
    w: f32,
    is_leaf: bool,
    t: f32,
    wd: vec2<f32>,
    wind_amp: f32,
    ws: f32,
    rain: f32,
    weather_wind: bool,
) -> vec3<f32> {
    if (PR_BOX_MODEL != PR_NONE && i.model == PR_BOX_MODEL && is_leaf && w <= -2.0) {
        let word = bitcast<u32>(w);
        let unit = vec4<f32>(0.002, 0.003, 0.005, 0.001)[(word >> 27u) & 3u];
        let q = vec3<u32>(word, word >> 9u, word >> 18u) & vec3<u32>(511u);
        let delta = (vec3<f32>(q) - 256.0) * unit;
        let bud = p - delta;
        let bend = 0.6 * pow(clamp(bud.y * 0.1, 0.0, 1.0), 2.0);
        let free = smoothstep(0.03, 0.98, fract(uv.x * 4.0));
        return pr_wind_at(i, bud, bend, t, wd, wind_amp, ws, weather_wind)
            + pr_leaf_wiggle_at(i, bud, uv, bend, t, wd, ws, rain, weather_wind) * free;
    }
    if (is_leaf && w <= -1.0) {
        let bend = -1.0 - w;
        let local = fract(uv * 4.0);
        let blade = all(uv > vec2<f32>(0.75));
// lsh:off+
        let free = select(max(0.0, 1.0 - 2.0 * local.y), max(0.0, local.x - 0.012), blade);
// lsh:end
// lsh:on+
        let free = select(max(0.0, 1.0 - 2.0 * local.y), max(0.0, (fract(local.x * 16.0) - 0.04) / 0.92), blade);
// lsh:end
        return pr_wind_at(i, p, bend, t, wd, wind_amp, ws, weather_wind)
            + pr_leaf_wiggle_at(i, p, uv, bend, t, wd, ws, rain, weather_wind) * free;
    }
    var disp = pr_wind_at(i, p, w, t, wd, wind_amp, ws, weather_wind);
    if (is_leaf) {
        disp = disp + pr_leaf_wiggle_at(i, p, uv, w, t, wd, ws, rain, weather_wind);
    }
    return disp;
}

// Tagged grove triangles follow the opaque prop projection. Both bark and
// blades use a shared attachment weight, without independent card sway.
fn pr_vel_grove(model: u32, flags: u32) -> bool {
    return model == PR_TREE && pr_surface_tag(flags) == PR_TAG_FOLIAGE;
}

@vertex
fn prop_vel_vs(
    @location(0) src_pos: vec3<f32>,
    @location(1) src_normal: vec4<f32>,
    @location(2) src_uv: vec2<f32>,
    @location(4) src_material: u32,
    @location(5) src_sway: f32,
    @builtin(instance_index) ii: u32,
    @builtin(vertex_index) vi: u32,
) -> PrVelOut {
    if (skyu.taa.y < 0.5 || pr_prev.clock.w < 0.5) {
        return pr_vel_dead();
    }
    // Resolved hits carry the two poses of the same surface point.
    // Their motion is independent of the generic wind clock and weights.
    let grove = pr_grove_marker(ii, vi, pr_fig_tag(src_sway) || pr_brick_point_tag(src_sway));
    let resolved = !grove && pr_brick_point_tag(src_sway);
    let cur_t = pr.lens.z;
    let prev_t = pr_prev.clock.x;
    let cur_wd = pr.wind.xy;
    let prev_wd = pr_prev.wind.xy;
    let cur_amp = pr.wind.z;
    let prev_amp = pr_prev.clock.y;
    let cur_ws = pr.wire.w;
    let prev_ws = pr_prev.clock.z;
    let cur_rain_m = f32(pr.extra.y);
    let prev_rain_m = pr_prev.wind.z;
    let cur_wx = (pr.mode.z & PR_F_WEATHER_WIND) != 0u;
    let prev_wx = pr_prev.wind.w >= 0.5;
    if (!resolved && abs(cur_t - prev_t) < 1e-6
        && length(cur_wd - prev_wd) < 1e-6
        && abs(cur_amp - prev_amp) < 1e-6
        && abs(cur_ws - prev_ws) < 1e-6
        && abs(cur_rain_m - prev_rain_m) < 1e-3
        && cur_wx == prev_wx) {
        return pr_vel_dead();
    }

    var visible = ii;
    if (grove) {
        let rec = pr_grove_record(ii);
        visible = pr_visible[pr_grove_header(ii, pr_visible[rec + 1u])];
    } else if (resolved) {
        visible = arrayLength(&pr_visible) - 2u;
    } else {
        visible = pr_fig_visible(ii, src_sway);
    }
    let word = pr_visible[visible];
    let idx = word & PR_INDEX_MASK;
    let inst = pr_instances[idx];
    if (!resolved && pr_vel_static_model(inst.model)) {
        return pr_vel_dead();
    }
    let source = PrPageVertex(src_pos, src_normal, src_uv, vec4f(0.), src_material, src_sway);
    var blade = source;
    var at = 0u;
    if (grove) {
        let rec = pr_grove_record(ii);
        let shade = vec4u(pr_visible[rec], pr_visible[rec + 1u], pr_visible[rec + 2u], pr_visible[rec + 3u]);
        let header = pr_grove_header(ii, shade.y);
        let start = pr_grove_block(header, pr_visible[header + 2u], shade.y);
        let brick = vec4u(pr_visible[start], pr_visible[start + 1u], pr_visible[start + 2u], pr_visible[start + 3u]);
        let bit = pr_grove_bit(ii, brick.xy, pr_visible[start + 4u]);
        blade = pr_grove_vertex(vi, pr_visible[header + 1u], bit, shade, brick);
    } else if (resolved) {
        at = pr_brick_point_at(ii, false);
        blade = pr_brick_point_vertex(at).surface;
    } else if (pr_fig_tag(src_sway)) {
        blade = pr_fig_vertex(source, ii, false).surface;
    }
    let pos = blade.pos;
    let normal = blade.normal;
    let uv = blade.uv;
    let material = blade.material;
    let sway = blade.sway;
    let is_hummingbird = PR_BIRDS && inst.model == PR_HUMMINGBIRD;
    let is_mallard = pr_mallard(inst);
    let is_blackbird = pr_blackbird(inst);
    let is_bird = is_hummingbird || is_mallard || is_blackbird;
    if (!resolved && !is_bird && (pr.mode.z & PR_F_WIND) == 0u) {
        return pr_vel_dead();
    }

    let mflags = pr_materials[material].flags;
    let is_leaf = (mflags & PR_LEAF) != 0u || ((mflags & (PR_PARK_BOT | PR_CUT)) == (PR_PARK_BOT | PR_CUT));
    let vpos = pr_verge_vertex(inst, pos);

    // Current world position uses `pr_world_leaf` directly for bit-identical depth parity with `prop_vs`.
    let cur_world = pr_world_leaf(inst, vpos, uv, sway, is_leaf);
    var prev_world = cur_world;
    if (resolved) {
        prev_world = pr_world_leaf(inst, pr_fig_vec(at + 9u), uv, 0., is_leaf);
    } else if (!grove && pr_fig_tag(src_sway)) {
        let old = pr_fig_vertex(source, ii, true).surface;
        prev_world = pr_world_leaf(inst, old.pos, old.uv, 0., is_leaf);
    } else if (is_hummingbird) {
        prev_world = pr_bird_world_at(inst, vpos, sway, prev_t);
    } else if (is_mallard) {
        prev_world = pr_mallard_world_at(inst, vpos, sway, prev_t);
    } else if (is_blackbird) {
        if (sway > 0.5) {
            prev_world = pr_blackbird_world_at(inst, vpos, prev_t);
        }
    } else {
        let cur_disp = pr_leaf_disp_at(inst, vpos, uv, sway, is_leaf, cur_t, cur_wd, cur_amp, cur_ws, cur_rain_m * 0.001, cur_wx);
        let prev_disp = pr_leaf_disp_at(inst, vpos, uv, sway, is_leaf, prev_t, prev_wd, prev_amp, prev_ws, prev_rain_m * 0.001, prev_wx);
        prev_world = cur_world + (prev_disp - cur_disp);
    }

    var out: PrVelOut;
    out.clip = frame.view_proj * vec4<f32>(cur_world, 1.0);
    if (PR_NANITE_FOLIAGE && SF_Z_STABILIZE && (is_leaf || pr_vel_grove(inst.model, mflags))) {
        let slot = zstab_hash(bitcast<u32>(i32(round(inst.pos.x * 100.0))),
                              bitcast<u32>(i32(round(inst.pos.y * 100.0))),
                              bitcast<u32>(i32(round(inst.pos.z * 100.0))),
                              (inst.model << 12u) ^ material) & 31u;
        out.clip = zstab_project(cur_world, frame.view_proj, look.view_proj_rel, frame.cam_pos.xyz,
                                frame.copy_step.z > 0.5, 7u, slot);
    }
    if (resolved) {
        out.clip = pr_brick_point_clip(at, pr_brick_point_delta(src_sway, true));
    }
    out.cur = skyu.vp * vec4<f32>(cur_world, 1.0);
    out.prev = skyu.prev_vp * vec4<f32>(prev_world, 1.0);
    out.motion_m = length(cur_world - prev_world);
    out.uv = uv;
    out.world = cur_world;
    out.material = material;
    out.inst = idx;
// sf:FOLIAGE_VEL+
    out.wind = select(1.0, 0.0, is_bird);
// sf:end
    let view = visible / max(pr.counts.z, 1u);
    out.fade = vec2<f32>(f32((word >> 17u) & 255u) / 255.0, select(0.0, 1.0, view == 5u));
// cr:on+
    out.local = pos;
    var nw = pr_rot(inst.yaw, pr_local_dir(inst, normal.xyz / max(inst.scale, vec3<f32>(1e-3))));
    let g = pr_veg_grad(inst);
    nw = vec3<f32>(nw.x - g.x * nw.y, nw.y, nw.z - g.y * nw.y);
    let lean = pr_tree_lean(inst);
    nw = vec3<f32>(nw.x, nw.y - lean.x * nw.x - lean.y * nw.z, nw.z);
    out.normal = nw;
// cr:end
    return out;
}

// Interleaved gradient noise matching props_draw.wgsl `pr_dither`.
fn pr_dither(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn pr_vel_fade_test(in: PrVelOut) {
// sf:LOD_FADE-
    let n = pr_dither(floor(in.clip.xy));
    let t = in.fade.x;
// sf:end
// sf:LOD_FADE+
    let n = pr_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w));
    let t = smoothstep(0.3, 0.7, in.fade.x);
// sf:end
    if (in.fade.y > 0.5) {
        if (n >= t) {
            discard;
        }
    } else if (n < t) {
        discard;
    }
}

// cr:on+
fn pr_vel_crown_edge(in: PrVelOut, inst: PrInstance, dlx: vec3<f32>, dly: vec3<f32>) -> bool {
    let v = normalize(frame.cam_pos.xyz - in.world);
    let rim = 1.0 - abs(dot(normalize(in.normal), v));
    let edge = smoothstep(0.45, 0.9, rim);
    if (edge <= 0.0) {
        return true;
    }
    let p = in.local * inst.scale;
    let fw = max(length(dlx * inst.scale), length(dly * inst.scale));
    let k = max(PR_CROWN_LEAF_M * 1.75, fw * 1.5);
    let q = pr_crown_noise(p / k) * 0.65 + pr_crown_noise(p / (k * 2.3) + vec3<f32>(7.1)) * 0.35;
    return q > edge * 0.62;
}
// cr:end

fn pr_vel_cut(in: PrVelOut, duvx: vec2<f32>, duvy: vec2<f32>, dlx: vec3<f32>, dly: vec3<f32>) {
    let m = pr_materials[in.material];
    let inst = pr_instances[in.inst];
// cr:on+
    if ((m.flags & PR_CROWN) != 0u) {
        if (!pr_vel_crown_edge(in, inst, dlx, dly)) {
            discard;
        }
        return;
    }
// cr:end
    if ((m.flags & PR_MEADOW) != 0u) {
        return;
    }
    let vm = inst.model;
// lsh:on+
    if (pr_lsh_cut(in.uv, duvx, duvy, in.clip.xy, m.flags, m.layer, vm)) {
        return;
    }
// lsh:end
// sf:MIP_BIAS-
    let bias = 1.0;
// sf:MIP_BIAS+
    let bias = select(1.0, taau_grad_scale(), PR_NANITE_FOLIAGE);
// sf:end
    let a = pr_mask_alpha(pr_big, pr_albedo, pr_sampler, m.layer, in.uv, duvx, duvy, vm, in.world,
        (m.flags & PR_BIG) != 0u, (m.flags & PR_PARK_BOT) != 0u, (m.flags & PR_LEAF) != 0u, bias);
    if (a < pr.lens.y) {
        discard;
    }
}

fn pr_vel_encode(in: PrVelOut) -> vec4<f32> {
    let cur = in.cur;
    let prev = in.prev;
    let cw = select(cur.w, 1.0, abs(cur.w) < 1e-6);
    let pw = select(prev.w, 1.0, abs(prev.w) < 1e-6);
    let c = cur.xy / cw;
    let p = prev.xy / pw;
// sf:FOLIAGE_VEL+
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), in.wind, 1.0);
// sf:FOLIAGE_VEL-
    return vec4<f32>((c - p) * vec2<f32>(0.5, -0.5), 0.0, 1.0);
// sf:end
}

@fragment
fn prop_vel_fs(in: PrVelOut) -> @location(0) vec4<f32> {
    if (in.motion_m < 1e-6) {
        discard;
    }
    return pr_vel_encode(in);
}

@fragment
fn prop_vel_fade_fs(in: PrVelOut) -> @location(0) vec4<f32> {
    if (in.motion_m < 1e-6) {
        discard;
    }
    pr_vel_fade_test(in);
    return pr_vel_encode(in);
}

@fragment
fn prop_vel_cut_fs(in: PrVelOut) -> @location(0) vec4<f32> {
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
// cr:on+
    let dlx = dpdx(in.local);
    let dly = dpdy(in.local);
// cr:end
// cr:off+
    let dlx = vec3<f32>(0.0);
    let dly = vec3<f32>(0.0);
// cr:end
    if (in.motion_m < 1e-6) {
        discard;
    }
    pr_vel_cut(in, duvx, duvy, dlx, dly);
    return pr_vel_encode(in);
}

@fragment
fn prop_vel_cut_fade_fs(in: PrVelOut) -> @location(0) vec4<f32> {
    let duvx = dpdx(in.uv);
    let duvy = dpdy(in.uv);
// cr:on+
    let dlx = dpdx(in.local);
    let dly = dpdy(in.local);
// cr:end
// cr:off+
    let dlx = vec3<f32>(0.0);
    let dly = vec3<f32>(0.0);
// cr:end
    if (in.motion_m < 1e-6) {
        discard;
    }
    pr_vel_fade_test(in);
    pr_vel_cut(in, duvx, duvy, dlx, dly);
    return pr_vel_encode(in);
}

fn pr_vel_arbor(in: PrVelOut, fade: bool) -> vec4<f32> {
    var duvx = dpdx(in.uv);
    var duvy = dpdy(in.uv);
    let dpx = dpdx(in.world);
    let dpy = dpdy(in.world);
    let m = pr_materials[in.material];
    if (PR_NANITE_FOLIAGE) {
        let k = pr_card_filter(duvx, duvy, false);
        duvx *= k;
        duvy *= k;
// sf:MIP_BIAS+
        duvx *= taau_grad_scale();
        duvy *= taau_grad_scale();
// sf:end
    }
    let a = textureSampleGrad(pr_albedo, pr_sampler, in.uv, m.layer, duvx * LP_ALPHA_K, duvy * LP_ALPHA_K).a;
    let cov = pr_arbor_coverage(a, dpx, dpy, frame.cam_pos.xyz - in.world, LP_EDGE_FACE);
    if (in.motion_m < 1e-6) { discard; }
    if (fade) { pr_vel_fade_test(in); }
    if (cov <= pr_dither(floor(in.clip.xy) + vec2<f32>(5.588238 * look.post2.w))) {
        discard;
    }
    return pr_vel_encode(in);
}

@fragment
fn prop_vel_leaf_pbr_fs(in: PrVelOut) -> @location(0) vec4<f32> {
    return pr_vel_arbor(in, false);
}

@fragment
fn prop_vel_leaf_pbr_fade_fs(in: PrVelOut) -> @location(0) vec4<f32> {
    return pr_vel_arbor(in, true);
}
