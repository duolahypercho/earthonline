// Cascaded world-space multi-bounce DDGI radiance cache sampling library
// (radiance_cache.rs, Phase 3 `--radiance-cache`).
//
// Designed to be prepended ONLY into compute passes (`radiance_cache.wgsl`,
// `rt_gi.wgsl`, `rt_reflect.wgsl`) and deferred `rt_composite.wgsl` — NEVER
// into city, prop, or agent fragment pipelines (zero Metal fragment buffer
// pressure).
//
// Default bindings live at `@group(3)` (free in `rt_gi.wgsl` and
// `rt_reflect.wgsl`); `radiance_cache::sample_wgsl_at(group)` remaps
// `@group(3)` to any target group (e.g. `@group(1)` in `radiance_cache.wgsl`
// and `rt_composite.wgsl`).

const RC_CASCADES: u32 = 3u;
const RC_IRR_OCT: u32 = 8u;
const RC_IRR_TILE: u32 = 10u;
const RC_IRR_ATLAS_W: u32 = 2400u;
const RC_IRR_ATLAS_H: u32 = 240u;
const RC_VIS_OCT: u32 = 12u;
const RC_VIS_TILE: u32 = 14u;
const RC_VIS_ATLAS_W: u32 = 3360u;
const RC_VIS_ATLAS_H: u32 = 336u;

// The sampler sees the position that produced the committed atlas texels.
// Only the update passes need the position proposed for the next trace.
struct RcProbe {
    published: vec4f,
// sf:DYNAMIC_LIGHTING+
    queued: vec4f,
// sf:end
};

struct RcUniform {
    // Per cascade: xyz = world origin of logical cell (0, 0, 0) in metres, w = probe spacing (m).
    origin_spacing: array<vec4<f32>, 3>,
    // Per cascade: xyz = grid dims (nx, ny, nz), w = base flat probe offset in `rc_probe_state`.
    dims_pad: array<vec4<u32>, 3>,
    // Per cascade: xyz = integer world-grid origin (toroidal scroll offset), w = spare flags.
    scroll_offset: array<vec4<i32>, 3>,
    // Unit quaternion (x, y, z, w) for per-frame random spherical Fibonacci ray rotation.
    frame_rot: vec4<f32>,
    // x = steady hysteresis (0.93), y = normal_bias (spacing mult), z = view_bias (spacing mult),
    // w = recursive multi-bounce gain (0.85).
    params: vec4<f32>,
    // x = active_probes this frame, y = rays_per_probe (32), z = frame_idx, w = debug_mode.
    update_counts: vec4<u32>,
};

@group(3) @binding(0) var<uniform> rc: RcUniform;
@group(3) @binding(1) var rc_irr_tex: texture_2d_array<f32>;
@group(3) @binding(2) var rc_vis_tex: texture_2d_array<f32>;
@group(3) @binding(3) var rc_samp: sampler;
@group(3) @binding(4) var<storage, read> rc_probe_state: array<RcProbe>;

fn rc_sign_not_zero(v: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(select(-1.0, 1.0, v.x >= 0.0), select(-1.0, 1.0, v.y >= 0.0));
}

// Equal-area octahedral projection: maps a unit 3D direction into [0, 1]^2.
fn rc_oct_encode(dir: vec3<f32>) -> vec2<f32> {
    let l1 = abs(dir.x) + abs(dir.y) + abs(dir.z);
    var p = dir.xy * (1.0 / max(l1, 1e-8));
    if (dir.z < 0.0) {
        p = (vec2<f32>(1.0) - abs(p.yx)) * rc_sign_not_zero(p);
    }
    return clamp(p * 0.5 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
}

// Inverse octahedral projection: maps UV in [0, 1]^2 back to a unit 3D direction.
fn rc_oct_decode(uv: vec2<f32>) -> vec3<f32> {
    let f = uv * 2.0 - 1.0;
    var n = vec3<f32>(f.x, f.y, 1.0 - abs(f.x) - abs(f.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return n * inverseSqrt(max(dot(n, n), 1e-12));
}

// Positive Euclidean modulo for toroidal clipmap storage indexing (handles negative coordinates).
fn rc_toroidal_coord(world_grid: vec3<i32>, dims: vec3<u32>) -> vec3<u32> {
    let d = vec3<i32>(dims);
    return vec3<u32>(((world_grid % d) + d) % d);
}

// Flat index of a toroidal probe in `rc_probe_state` (16,128 entries across 3 cascades).
fn rc_probe_flat_idx(cascade: u32, tcoord: vec3<u32>) -> u32 {
    let d = rc.dims_pad[cascade];
    return d.w + (tcoord.z * d.y + tcoord.y) * d.x + tcoord.x;
}

// Normalized 2D atlas UV for sampling direction `dir` inside toroidal probe `tcoord`.
// Layout per cascade layer: `col = ty * nx + tx` (0..240), `row = tz` (0..24);
// each tile has `oct_res x oct_res` octahedral interior bordered by a 1 px mirrored gutter.
fn rc_probe_atlas_uv(
    tcoord: vec3<u32>,
    dims: vec3<u32>,
    dir: vec3<f32>,
    oct_res: f32,
    tile_res: f32,
    atlas_size: vec2<f32>,
) -> vec2<f32> {
    let col = f32(tcoord.y * dims.x + tcoord.x);
    let row = f32(tcoord.z);
    let tile_origin = vec2<f32>(col, row) * tile_res;
    let oct_uv = rc_oct_encode(dir);
    let px = tile_origin + vec2<f32>(1.0) + oct_uv * oct_res;
    return px / atlas_size;
}

fn rc_min_variance(spacing: f32) -> f32 {
    return 1e-4 * spacing * spacing;
}

// Return the irradiance weight and the support for the same tap. Crush
// occlusion before interpolation so eight equal neighbours retain their
// support, and a grazing, rejected tap cannot override a trusted cascade.
fn rc_tap_weights(trilin: f32, facing: f32, cheb: f32, bf: f32, vis: f32, irr: f32) -> vec2f {
    var w: f32;
// sf:DYNAMIC_LIGHTING+
    w = facing * cheb * bf * vis;
// sf:DYNAMIC_LIGHTING-
    w = trilin * facing * max(cheb, 0.0005) * bf * vis;
// sf:end
    const RC_CRUSH: f32 = 0.2;
    if (w < RC_CRUSH) {
        w = w * (w * w) * (1.0 / (RC_CRUSH * RC_CRUSH));
    }
    var weights: vec2f;
// sf:DYNAMIC_LIGHTING+
    weights = vec2f(w * trilin * irr);
// sf:DYNAMIC_LIGHTING-
    weights = vec2f(w * irr, trilin * vis * irr);
// sf:end
    return weights;
}

// Evaluate one DDGI cascade (`0 = Near`, `1 = Block`, `2 = District`) at world point `world`,
// surface normal `n`, and unit view vector `v` (surface -> eye).
// Returns `vec4(irradiance.rgb, confidence [0..1])`.
fn rc_eval_cascade(cascade: u32, world: vec3<f32>, n: vec3<f32>, v: vec3<f32>) -> vec4<f32> {
    let os = rc.origin_spacing[cascade];
    let spacing = os.w;
    let dims = rc.dims_pad[cascade].xyz;
    if (spacing <= 0.0 || dims.x < 2u || dims.y < 2u || dims.z < 2u) {
        return vec4<f32>(0.0);
    }
    let nn = n * inverseSqrt(max(dot(n, n), 1e-12));
    let vn = v * inverseSqrt(max(dot(v, v), 1e-12));
    let bias = (nn * rc.params.y + vn * rc.params.z) * spacing;
    let biased_p = world + bias;

    let grid_f = (biased_p - os.xyz) / spacing;
    let max_c = vec3<f32>(dims - vec3<u32>(1u));
    if (any(grid_f < vec3<f32>(0.0)) || any(grid_f > max_c)) {
        return vec4<f32>(0.0);
    }

    let base_f = clamp(floor(grid_f), vec3<f32>(0.0), max_c - vec3<f32>(1.0));
    let base = vec3<i32>(base_f);
    let alpha = clamp(grid_f - base_f, vec3<f32>(0.0), vec3<f32>(1.0));
    let scroll = rc.scroll_offset[cascade].xyz;

    let irr_atlas = vec2<f32>(f32(RC_IRR_ATLAS_W), f32(RC_IRR_ATLAS_H));
    let vis_atlas = vec2<f32>(f32(RC_VIS_ATLAS_W), f32(RC_VIS_ATLAS_H));
    let min_var = rc_min_variance(spacing);
    let layer = i32(cascade);

    var sum_irr = vec3<f32>(0.0);
    var sum_w = 0.0;
    var valid_trilin = 0.0;

    for (var i = 0u; i < 8u; i = i + 1u) {
        let off = vec3<i32>(i32(i & 1u), i32((i >> 1u) & 1u), i32((i >> 2u) & 1u));
        let lcoord = base + off;
        let tcoord = rc_toroidal_coord(lcoord + scroll, dims);
        let pidx = rc_probe_flat_idx(cascade, tcoord);
        let pstate = rc_probe_state[pidx].published;
        // Skip probes invalidated by a toroidal scroll that have not yet been traced.
        if (pstate.w < 0.5) {
            continue;
        }

        let probe_pos = os.xyz + vec3<f32>(lcoord) * spacing + pstate.xyz;
        let trilin3 = mix(vec3<f32>(1.0) - alpha, alpha, vec3<f32>(off));
        let trilin = trilin3.x * trilin3.y * trilin3.z;

        // Smooth wrap backface weight from un-biased surface point toward probe.
        let to_probe = probe_pos - world;
        let dir_to_probe = to_probe * inverseSqrt(max(dot(to_probe, to_probe), 1e-8));
        let back_u = (dot(dir_to_probe, nn) + 1.0) * 0.5;
        let smooth_back = back_u * back_u + 0.02;

        // Chebyshev upper-bound visibility weight evaluated from probe toward biased surface point.
        let probe_to_biased = biased_p - probe_pos;
        let dist = length(probe_to_biased);
        let vis_dir = probe_to_biased / max(dist, 1e-6);
        let vis_uv = rc_probe_atlas_uv(tcoord, dims, vis_dir, f32(RC_VIS_OCT), f32(RC_VIS_TILE), vis_atlas);
        let vis = textureSampleLevel(rc_vis_tex, rc_samp, vis_uv, layer, 0.0);
        if (vis.a < 0.05 || vis.b > 0.55) {
            continue;
        }

        let mean_d = vis.x;
        let mean_d2 = vis.y;
        var cheb = 1.0;
        if (dist > mean_d) {
            let variance = max(mean_d2 - mean_d * mean_d, min_var);
            let diff = dist - mean_d;
            cheb = variance / (variance + diff * diff);
            cheb = max(cheb * cheb * cheb, 0.0);
        }
        let bf_atten = 1.0 - smoothstep(0.15, 0.50, vis.b);

        let irr_uv = rc_probe_atlas_uv(tcoord, dims, nn, f32(RC_IRR_OCT), f32(RC_IRR_TILE), irr_atlas);
        let irr_s = textureSampleLevel(rc_irr_tex, rc_samp, irr_uv, layer, 0.0);
        if (irr_s.a < 0.05) {
            continue;
        }

        let weights = rc_tap_weights(trilin, smooth_back, cheb, bf_atten, vis.a, irr_s.a);
        sum_irr = sum_irr + max(irr_s.rgb, vec3<f32>(0.0)) * weights.x;
        sum_w += weights.x;
        valid_trilin += weights.y;
    }

    if (sum_w <= 1e-6) {
        return vec4<f32>(0.0);
    }

    // Smooth 1-cell border fade at the outer boundary of this cascade's volume.
    let edge_lo = min(grid_f.x, min(grid_f.y, grid_f.z));
    let edge_hi = min(max_c.x - grid_f.x, min(max_c.y - grid_f.y, max_c.z - grid_f.z));
    let border = smoothstep(0.0, 1.0, min(edge_lo, edge_hi));
    let coverage = smoothstep(0.02, 0.35, valid_trilin);
    return vec4<f32>(sum_irr / sum_w, border * coverage);
}

// Overlapping cascades observe the same light. Consume the residual coverage
// in near-to-far order and never turn a low-confidence tap into full energy.
// sf:DYNAMIC_LIGHTING+
fn rc_over(near: vec4f, far: vec4f) -> vec4f {
    let weight = (1. - near.a) * far.a;
    let sum = near.a + weight;
    let irradiance = (near.rgb * near.a + far.rgb * weight) / max(sum, 1e-8);
    return vec4f(irradiance, sum);
}
// sf:end

// Sample the tightest covering DDGI cascade (C0 -> C1 -> C2) with smooth 1-cell border transitions.
// Returns `rgb = world-space multi-bounce irradiance`, `a = confidence [0..1]`.
fn rc_sample_irradiance(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>) -> vec4<f32> {
    if (rc.origin_spacing[0].w <= 0.0) {
        return vec4<f32>(0.0);
    }
    let c0 = rc_eval_cascade(0u, world, n, v);
// sf:DYNAMIC_LIGHTING+
    if (c0.a < 1.) {
        let mid = rc_eval_cascade(1u, world, n, v);
        if (mid.a >= 1.) { return rc_over(c0, mid); }
        let distant = rc_eval_cascade(2u, world, n, v);
        return rc_over(c0, rc_over(mid, distant));
    }
// sf:end
    if (c0.a >= 0.995) {
        return c0;
    }
    let c1 = rc_eval_cascade(1u, world, n, v);
    if (c0.a > 0.001) {
        if (c1.a > 0.001) {
            return vec4<f32>(mix(c1.rgb, c0.rgb, c0.a), max(c0.a, c1.a));
        }
        return c0;
    }
    if (c1.a >= 0.995) {
        return c1;
    }
    let c2 = rc_eval_cascade(2u, world, n, v);
    if (c1.a > 0.001) {
        if (c2.a > 0.001) {
            return vec4<f32>(mix(c2.rgb, c1.rgb, c1.a), max(c1.a, c2.a));
        }
        return c1;
    }
    return c2;
}
