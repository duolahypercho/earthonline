// Cascaded world-space multi-bounce DDGI radiance cache update passes
// (radiance_cache.rs, Phase 3 `--radiance-cache`).
//
// Composed via `rt_scene::module_source(...)` with `radiance_cache_sample.wgsl`
// remapped to `@group(1)`:
//  * `@group(0)` = `RtScene` (TLAS, vertices, indices, materials, local lights, interiors)
//  * `@group(1)` = `RadianceCache` read-only sample bind group (`rc`, `rc_irr_tex`,
//                  `rc_vis_tex`, `rc_samp`, `rc_probe_state`) for `rc_trace` & `rc_blend_irr`
//  * `@group(2)` = per-stage scratch / read-write bindings (zero read/write aliasing)
//
// Pass 1 (atlases bound read-only as `TEXTURE_BINDING`):
//  * `rc_reset_probes`: zeroes `probe_state` for freshly scrolled toroidal probe slices
//  * `rc_trace`:        traces 32 rotated spherical Fibonacci rays per updated probe
//                       (direct light + local lights + emissives + recursive multi-bounce)
//  * `rc_blend_irr`:    cosine-lobe blends 8x8 octahedral irradiance into `rc_irr_scratch`
//  * `rc_blend_vis`:    power-cosine blends 12x12 visibility moments into `rc_vis_scratch`
//                       and updates probe relocation offset + age in `rc_state_rw`
//
// Pass 2 (atlases bound `STORAGE_BINDING` WriteOnly):
//  * `rc_commit_irr`:   writes 10x10 irradiance tiles (8x8 interior + 1px octahedral gutter)
//  * `rc_commit_vis`:   writes 14x14 visibility tiles (12x12 interior + 1px octahedral gutter)

// Keep `RT_PASS_GI = false` so `rt_eval_local_lights` traces fast wall-occlusion shadow rays
// for the top two dominant local lights, neon signs emit full energy, and legacy single-bounce
// interior multipliers do not double-count our true recursive multi-bounce loop.
const RT_PASS_GI: bool = false;

const RC_MAX_RAYS: u32 = 64u;
const RC_IRR_PIXELS: u32 = 64u;   // 8 * 8
const RC_VIS_PIXELS: u32 = 144u;  // 12 * 12
// sf:UNDERWATER_GI_ATTEN+
// Beer-Lambert RGB depth extinction (1/m) for underwater DDGI probe rays:
// red absorbs fastest, green second, blue deepest (coastal/SF-Bay optical profile).
const RC_UW_SIGMA: vec3<f32> = vec3<f32>(0.45, 0.15, 0.09);
const RC_UW_SCATTER_TINT: vec3<f32> = vec3<f32>(0.04, 0.16, 0.24);
const RC_UW_SCATTER_SIGMA: vec3<f32> = vec3<f32>(0.32, 0.13, 0.08);
// sf:end

// Stage-specific bindings at `@group(2)` (each pipeline's BindGroupLayout includes only the
// bindings its entry point actually references).
@group(2) @binding(0) var<uniform> rc_stage_u: RcUniform;
@group(2) @binding(1) var<storage, read> rc_reset_list: array<u32>;
@group(2) @binding(2) var<storage, read_write> rc_state_rw: array<RcProbe>;
@group(2) @binding(3) var<storage, read> rc_update_list: array<vec4<u32>>;
@group(2) @binding(4) var<storage, read_write> rc_ray_scratch: array<vec4<f32>>;
@group(2) @binding(5) var<storage, read> rc_ray_in: array<vec4<f32>>;
@group(2) @binding(6) var<storage, read_write> rc_irr_scratch: array<vec4<f32>>;
@group(2) @binding(7) var<storage, read_write> rc_vis_scratch: array<vec4<f32>>;
@group(2) @binding(8) var rc_vis_prev: texture_2d_array<f32>;
@group(2) @binding(9) var<storage, read> rc_irr_scratch_in: array<vec4<f32>>;
@group(2) @binding(10) var<storage, read> rc_vis_scratch_in: array<vec4<f32>>;
@group(2) @binding(11) var rc_irr_out: texture_storage_2d_array<rgba16float, write>;
@group(2) @binding(12) var rc_vis_out: texture_storage_2d_array<rgba16float, write>;
@group(2) @binding(13) var<uniform> rc_reset_u: vec4<u32>;

// Uniformly distributed spherical Fibonacci direction on the unit sphere.
fn rc_spherical_fibonacci(idx: u32, count: u32) -> vec3<f32> {
    let n = max(f32(count), 1.0);
    let f = f32(idx);
    let cos_theta = 1.0 - (2.0 * f + 1.0) / n;
    let sin_theta = sqrt(max(1.0 - cos_theta * cos_theta, 0.0));
    let azimuth = 6.28318530718 * fract(f * 0.61803398875);
    return vec3<f32>(cos(azimuth) * sin_theta, cos_theta, sin(azimuth) * sin_theta);
}

// Rotate unit vector `v` by unit quaternion `q = (x, y, z, w)`.
fn rc_quat_rotate(q: vec4<f32>, v: vec3<f32>) -> vec3<f32> {
    let t = 2.0 * cross(q.xyz, v);
    return v + q.w * t + cross(q.xyz, t);
}

// Rotated ray direction for ray index `r` out of `count` using per-frame quaternion `q`.
fn rc_ray_dir(r: u32, count: u32, q: vec4<f32>) -> vec3<f32> {
    let d = rc_quat_rotate(q, rc_spherical_fibonacci(r, count));
    return d * inverseSqrt(max(dot(d, d), 1e-12));
}

// Base world position (before relocation offset) of toroidal probe `(cascade, tcoord)`.
fn rc_probe_base_world_u(u: RcUniform, cascade: u32, tcoord: vec3<u32>) -> vec3<f32> {
    let dims = u.dims_pad[cascade].xyz;
    let scroll = u.scroll_offset[cascade].xyz;
    let lcoord = rc_toroidal_coord(vec3<i32>(tcoord) - scroll, dims);
    let os = u.origin_spacing[cascade];
    return os.xyz + vec3<f32>(lcoord) * os.w;
}

// Flat index in `rc_probe_state` using an explicit `RcUniform` binding.
fn rc_probe_flat_idx_u(u: RcUniform, cascade: u32, tcoord: vec3<u32>) -> u32 {
    let d = u.dims_pad[cascade];
    return d.w + (tcoord.z * d.y + tcoord.y) * d.x + tcoord.x;
}

// sf:DYNAMIC_LIGHTING+
// A diffuse hit can return at most the energy it received. Convert the
// previous irradiance integral to radiance exactly once per cached bounce.
fn rc_diffuse_return(irr: vec4f, albedo: vec3f, gain: f32) -> vec3f {
    return irr.rgb * (clamp(albedo, vec3f(0.0), vec3f(1.0)) / LK_PI)
        * (clamp(gain, 0.0, 1.0) * clamp(irr.a, 0.0, 1.0));
}

fn rc_history_weight(old: vec3f, fresh: vec3f, prior: f32) -> f32 {
    let change = abs(fresh - old);
    let peak = max(fresh, old);
    let scale = max(max(peak.r, peak.g), max(peak.b, 1e-5));
    let relative = max(max(change.r, change.g), change.b) / scale;
    return prior * (1.0 - smoothstep(0.35, 1.0, relative));
}
// sf:end
// A persistent field is shared by all views. Bound outliers relative to
// incident lighting, so merely entering a bore cannot dim a stationary probe.
fn rc_limit_hit(input_rgb: vec3f, key: vec4f) -> vec3f {
    var rad = input_rgb;
// sf:DYNAMIC_LIGHTING+
    let rad_cap = max(6., lk_luma(key.rgb));
// sf:DYNAMIC_LIGHTING-
    let rad_cap = 6.0 / max(key.w, 0.1);
// sf:end
    let rad_lum = lk_luma(rad);
    if (rad_lum > rad_cap) {
        let compressed = rad_cap + rad_cap * 0.5 * (rad_lum - rad_cap) / (rad_lum + rad_cap * 0.5);
        rad = rad * (compressed / max(rad_lum, 1e-5));
    }
    return rad;
}

// Sanitize a 3-channel radiance/irradiance value for safe Rgba16Float storage.
fn rc_sanitize_rgb(c: vec3<f32>) -> vec3<f32> {
    let rx = select(0.0, c.x, c.x >= 0.0 && c.x <= 60000.0);
    let ry = select(0.0, c.y, c.y >= 0.0 && c.y <= 60000.0);
    let rz = select(0.0, c.z, c.z >= 0.0 && c.z <= 60000.0);
    return vec3<f32>(rx, ry, rz);
}

// sf:SOURCE_LIGHTING-
// Sample interior practical tubes (`li.kind == 4u && li.cos_outer < 0.0`, e.g. station ceiling
// fluorescent bays, booth lights, and motivated BART train-doorway spill) that
// `rt_eval_local_lights` skips when `SF_SOURCE_LIGHTING` is off, so DDGI probes inside
// underground stations and covered interiors get genuine multi-bounce indirect light from
// practicals with BVH wall-occlusion testing and strict Lambert energy conservation.
fn rc_eval_interior_practicals(p: vec3<f32>, n: vec3<f32>, albedo: vec3<f32>) -> vec3<f32> {
    if (rt_water.lights.x <= 0.5) {
        return vec3<f32>(0.0);
    }
// sf:INTERIOR_PBR&!SOURCE_LIGHTING+
    // Bay Market's dedicated `rt_int_lights` loop already evaluated inside `rt_hit_light_ex`.
    if (rt_in_interior_lights(p) > 0.001) {
        return vec3<f32>(0.0);
    }
// sf:SOURCE_LIGHTING-
    let max_l = min(u32(rt_water.lights.z + 0.5), 1024u);
    // (`lights_out`, true_sources.rs) no listed lamp
    let frame_count = select(min(rt_local_count[0], max_l), 0u, look.sources.x > 0.5);
    if (frame_count == 0u) {
        return vec3<f32>(0.0);
    }
    var sum = vec3<f32>(0.0);
    var dom_rgb = vec3<f32>(0.0);
    var dom_score = 0.0;
    var dom_dir = vec3<f32>(0.0, 1.0, 0.0);
    var dom_t = 0.0;
    var cursor = rt_candidates(p, frame_count);
    for (var i = rt_next_light(&cursor, 0u); i < frame_count; i = rt_next_light(&cursor, i + 1u)) {
        let li = rt_fetch_local_light(i);
        if (li.kind != 4u || li.cos_outer >= 0.0) {
            continue;
        }
        let rng = li.range;
        let dv = li.pos - p;
        let d2 = dot(dv, dv);
        if (d2 >= rng * rng || rng <= 0.1 || li.intensity <= 0.0) {
            continue;
        }
        let d2c = max(d2, 0.12);
        let dist = sqrt(d2c);
        let l = dv / dist;
        let nl = max(dot(n, l), 0.0);
        if (nl <= 0.0) {
            continue;
        }
        let ca = dot(-l, li.dir);
        let shape = smoothstep(li.cos_outer, li.cos_inner, ca);
        if (shape <= 0.001) {
            continue;
        }
        let u = dist / rng;
        let u2 = u * u;
        let win = clamp(1.0 - u2 * u2, 0.0, 1.0);
        let atten = li.intensity * shape * win * win / d2c * nl;
        let contrib = li.color * atten;
        sum = sum + contrib;
        let score = lk_luma(contrib);
        if (score > dom_score) {
            dom_score = score;
            dom_rgb = contrib;
            dom_dir = l;
            dom_t = dist - 0.25;
        }
    }
    if (dom_score > 0.001 && dom_t > 0.20) {
        let vis = rt_sun_visible(p, dom_dir, dom_t);
        if (vis < 0.5) {
            // Drop occluded dominant fixture and damp residual sum so probes behind solid
            // walls/slabs never leak practical light across rooms or station levels.
            // (`--true-sources`) the rest were not traced: none of them through that wall
            sum = select(max(sum - dom_rgb, vec3<f32>(0.0)) * 0.35, vec3<f32>(0.0), TRUE_SOURCES);
        }
    }
    return (clamp(albedo, vec3<f32>(0.0), vec3<f32>(1.0)) / LK_PI) * sum;
}
// sf:end

// Exact octahedral 1px gutter border-copy map: maps tile-local `(lx, ly) in 0..(oct_res + 2)`
// to interior source coordinate `(sx, sy) in 0..oct_res`.
fn rc_gutter_src(l: vec2<u32>, oct_res: u32) -> vec2<u32> {
    let last = oct_res + 1u;
    let x_lo = l.x == 0u;
    let x_hi = l.x == last;
    let y_lo = l.y == 0u;
    let y_hi = l.y == last;
    let x_edge = x_lo || x_hi;
    let y_edge = y_lo || y_hi;
    if (!x_edge && !y_edge) {
        return l - vec2<u32>(1u);
    }
    if (x_edge && y_edge) {
        return vec2<u32>(select(0u, oct_res - 1u, x_lo), select(0u, oct_res - 1u, y_lo));
    }
    if (x_edge) {
        return vec2<u32>(select(oct_res - 1u, 0u, x_lo), (oct_res - 1u) - (l.y - 1u));
    }
    return vec2<u32>((oct_res - 1u) - (l.x - 1u), select(oct_res - 1u, 0u, y_lo));
}

// ---------------------------------------------------------------------------
// Stage 0: Reset freshly scrolled probe states (offset = 0, age = 0).
// ---------------------------------------------------------------------------

// Relocation is a proposal for the next trace, which may be several
// frames away. Publish the offset used by this trace until then.
fn rc_trace_state(state: RcProbe) -> vec4f {
// sf:DYNAMIC_LIGHTING+
    return state.queued;
// sf:DYNAMIC_LIGHTING-
    return state.published;
// sf:end
}

fn rc_publish_probe(current: vec4f, next_off: vec3f, spacing: f32) -> RcProbe {
    let age = min(current.w + 1.0, 255.0);
// sf:DYNAMIC_LIGHTING+
    // Do not blend irradiance or moments from another origin once the
    // displacement exceeds the visibility filter's distance uncertainty.
    let shift = next_off - current.xyz;
    let next_age = select(age, 0.0, dot(shift, shift) > rc_min_variance(spacing));
    return RcProbe(vec4f(current.xyz, age), vec4f(next_off, next_age));
// sf:DYNAMIC_LIGHTING-
    return RcProbe(vec4f(next_off, age));
// sf:end
}

@compute @workgroup_size(64, 1, 1)
fn rc_reset_probes(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rc_reset_u.x) {
        return;
    }
    let pidx = rc_reset_list[gid.x];
    rc_state_rw[pidx] = RcProbe();
}

// ---------------------------------------------------------------------------
// Stage 1: Ray trace updated probes (1 SIMDgroup of 32 rays per probe).
// Writes `vec4(radiance.rgb, signed_hit_t)` into `rc_ray_scratch`, where
// `signed_hit_t < 0.0` marks a backface hit for zero-leak probe relocation.
// ---------------------------------------------------------------------------

@compute @workgroup_size(32, 1, 1)
fn rc_trace(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let slot = wid.x;
    let ray_idx = wid.y * 32u + lid.x;
    let active_probes = rc.update_counts.x;
    let rays_per_probe = rc.update_counts.y;
    if (slot >= active_probes || ray_idx >= rays_per_probe) {
        return;
    }

    let entry = rc_update_list[slot];
    let cascade = entry.x;
    let tcoord = entry.yzw;
    let spacing = rc.origin_spacing[cascade].w;
    let pidx = rc_probe_flat_idx(cascade, tcoord);
    let pstate = rc_trace_state(rc_probe_state[pidx]);
    let o = rc_probe_base_world_u(rc, cascade, tcoord) + pstate.xyz;
    let d = rc_ray_dir(ray_idx, rays_per_probe, rc.frame_rot);
    let max_reach = clamp(spacing * 24.0, 60.0, 360.0);
    let out_idx = slot * rays_per_probe + ray_idx;

    // Single BVH traversal with early backface exit for zero-leak probe relocation.
    let h = rt_hit_ex(o, d, 0.0, max_reach, true, 0.0);
    if (h.hit && (h.flags & RT_HF_BACKFACE) != 0u) {
        // Backface hit: write zero radiance and negative distance for probe relocation.
        rc_ray_scratch[out_idx] = vec4<f32>(0.0, 0.0, 0.0, -max(h.t, 1e-4));
        return;
    }

// sf:UNDERWATER_GI_ATTEN+
    // Shore-masked underwater probe check: `rt_water_shore(o.xz).x > -0.5` is strictly over
    // SF Bay / Pacific Ocean water, leaving dry inland underground stations untouched.
    let uw_shore = select(-400.0, rt_water_shore(o.xz).x, rt_water.sea.y > 0.5);
    let uw_probe_depth = max(rt_water.sea.x - o.y, 0.0);
    let uw_probe_w = select(
        0.0,
        smoothstep(-0.5, 0.5, uw_shore) * smoothstep(0.0, 0.25, uw_probe_depth),
        rt_water.sea.y > 0.5,
    );
// sf:end
    if (!h.hit) {
        // Miss: physical sky / night dome matching `rt_rig_irradiance` units.
// sf:LIGHT_FIELD-
        var sky_rad = rt_open_radiance(d);
// sf:LIGHT_FIELD+
        // (`--light-field`) the sky's radiance along the ray, not its irradiance (rt_scene.wgsl)
        var sky_rad = rt_sky_radiance(d);
// sf:end
// sf:ENCLOSED_LIGHT+
        let escape = rt_escape(o);
        sky_rad = escape.rgb + sky_rad * escape.a;
// sf:end
// sf:UNDERWATER_GI_ATTEN+
        if (uw_probe_w > 0.001) {
            let t_surf = select(40.0, min(uw_probe_depth / max(d.y, 0.05), 40.0), d.y > 0.05);
            let trans = exp(-RC_UW_SIGMA * t_surf);
            let sky_luma = lk_luma(max(sky_rad, vec3<f32>(0.0)));
            let scatter = RC_UW_SCATTER_TINT * (sky_luma * 0.35)
                * exp(-RC_UW_SCATTER_SIGMA * uw_probe_depth)
                * smoothstep(0.0, 1.5, uw_probe_depth);
            sky_rad = mix(sky_rad, sky_rad * trans + scatter, uw_probe_w);
        }
// sf:end
        rc_ray_scratch[out_idx] = vec4<f32>(rc_sanitize_rgb(sky_rad), max_reach);
        return;
    }

    let hit_p = o + d * h.t;
    // Recursive multi-bounce irradiance sampled from the previous frame's DDGI cache.
    let prev_irr = rc_sample_irradiance(hit_p, h.n, -d);
    // Gentle cold-start sky fill only while the cache at `hit_p` has low confidence;
    // once converged (`prev_irr.a -> 1`), all indirect sky & multi-bounce flows recursively.
// sf:DYNAMIC_LIGHTING+
    // A new cell receives sky through escaping rays only.
    let rc_hit_sky = 0.0;
// sf:DYNAMIC_LIGHTING-
    let rc_hit_sky = 0.25 * (1.0 - prev_irr.a);
// sf:end
    let shadow_reach = min(max_reach * 1.5, 380.0);
// sf:SOURCE_LIGHTING+
    rt_lamp_sequence = rt_pcg(pidx ^ rt_pcg(ray_idx ^ rt_pcg(rc.update_counts.z)));
// sf:end
// sf:RT_REFINE-
    // Includes firefly-clamped HDR emissive mesh bounce via `rt_hit_emissive(h, true)` when `RT_EMISSIVE_BOUNCE` is on.
    var direct = rt_hit_light_ex(h, o, d, rc_hit_sky, shadow_reach, false);
// sf:RT_REFINE+
    var direct = rt_hit_light_ex(h, o, d, rc_hit_sky, shadow_reach, 0.65, false);
// sf:SOURCE_LIGHTING-
    if ((h.flags & RT_HF_WATER) == 0u) {
        direct = direct + rc_eval_interior_practicals(hit_p + h.n * 0.03, h.n, h.albedo);
    }
// sf:end
// sf:DYNAMIC_LIGHTING+
    let bounce = rc_diffuse_return(prev_irr, h.albedo, rc.params.w);
// sf:DYNAMIC_LIGHTING-
    let bounce = prev_irr.rgb * (h.albedo / LK_PI) * rc.params.w;
// sf:end
    var rad = rc_sanitize_rgb(direct + bounce);
// sf:UNDERWATER_GI_ATTEN+
    if (uw_probe_w > 0.001) {
        var t_water = h.t;
        if (hit_p.y > rt_water.sea.x && d.y > 1e-4) {
            t_water = min(h.t, max(rt_water.sea.x - o.y, 0.0) / d.y);
        }
        let hit_depth = max(rt_water.sea.x - hit_p.y, 0.0);
        let total_depth = min(t_water + hit_depth * 0.5, 40.0);
        let trans = exp(-RC_UW_SIGMA * total_depth);
        let rad_luma = lk_luma(max(rad, vec3<f32>(0.0)));
        let scatter = RC_UW_SCATTER_TINT * (rad_luma * 0.25)
            * exp(-RC_UW_SCATTER_SIGMA * uw_probe_depth)
            * smoothstep(0.0, 1.5, total_depth);
        rad = mix(rad, rad * trans + scatter, uw_probe_w);
    }
// sf:end

    rad = rc_limit_hit(rad, look.key);

    rc_ray_scratch[out_idx] = vec4<f32>(rad, h.t);
}

// ---------------------------------------------------------------------------
// Stage 2a: Blend 8x8 octahedral irradiance texels per updated probe into
// `rc_irr_scratch` (reads previous irradiance from `rc_irr_tex`).
// ---------------------------------------------------------------------------

var<workgroup> wg_irr_rays: array<vec4<f32>, 64>;
var<workgroup> wg_irr_dirs: array<vec3<f32>, 64>;

@compute @workgroup_size(8, 8, 1)
fn rc_blend_irr(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let slot = wid.x;
    if (slot >= rc.update_counts.x) {
        return;
    }
    let rays_per_probe = min(rc.update_counts.y, RC_MAX_RAYS);
    if (lidx < rays_per_probe) {
        wg_irr_rays[lidx] = rc_ray_in[slot * rc.update_counts.y + lidx];
        wg_irr_dirs[lidx] = rc_ray_dir(lidx, rc.update_counts.y, rc.frame_rot);
    }
    workgroupBarrier();

    let entry = rc_update_list[slot];
    let cascade = entry.x;
    let tcoord = entry.yzw;
    let dims = rc.dims_pad[cascade].xyz;
    let pidx = rc_probe_flat_idx(cascade, tcoord);
    let age = rc_trace_state(rc_probe_state[pidx]).w;

    let uv = (vec2<f32>(lid.xy) + 0.5) / f32(RC_IRR_OCT);
    let tex_dir = rc_oct_decode(uv);

    var rad_sum = vec3<f32>(0.0);
    var w_sum = 0.0;
    var bf_count = 0u;
    for (var r = 0u; r < rays_per_probe; r = r + 1u) {
        let sample = wg_irr_rays[r];
        if (sample.w < 0.0) {
            bf_count = bf_count + 1u;
            continue;
        }
        let w = max(dot(tex_dir, wg_irr_dirs[r]), 0.0);
        if (w > 1e-4) {
            rad_sum = rad_sum + sample.rgb * w;
            w_sum = w_sum + w;
        }
    }

    let col = tcoord.y * dims.x + tcoord.x;
    let row = tcoord.z;
    let px = vec2<i32>(i32(col * RC_IRR_TILE + 1u + lid.x), i32(row * RC_IRR_TILE + 1u + lid.y));
    let prev = textureLoad(rc_irr_tex, px, i32(cascade), 0);

    var out_val = vec4<f32>(0.0);
    if (w_sum > 1e-4 && bf_count * 4u <= rays_per_probe * 3u) {
        // Cosine-weighted hemisphere integral: irradiance = PI * weighted average radiance.
        let new_irr = rc_sanitize_rgb((rad_sum / w_sum) * LK_PI);
        var hyst = select(0.35, rc.params.x, age >= 4.0);
        if (age < 0.5 || prev.a < 0.01) {
            hyst = 0.0;
        } else {
            let old_l = lk_luma(prev.rgb);
            let new_l = lk_luma(new_irr);
            let rel_diff = abs(new_l - old_l) / max(max(old_l, new_l), 0.15);
            if (rel_diff > 0.65) {
                hyst = min(hyst, 0.72);
            }
        }
// sf:DYNAMIC_LIGHTING+
        // A moving lamp may change colour with no luminance change.
        hyst = rc_history_weight(prev.rgb, new_irr, hyst);
// sf:end
        let blended = mix(new_irr, prev.rgb, hyst);
        let valid = mix(1.0, prev.a, hyst);
        out_val = vec4<f32>(rc_sanitize_rgb(blended), clamp(valid, 0.0, 1.0));
    } else if (age >= 0.5 && prev.a > 0.01 && bf_count * 4u <= rays_per_probe * 3u) {
        out_val = prev;
    }

    rc_irr_scratch[slot * RC_IRR_PIXELS + lid.y * RC_IRR_OCT + lid.x] = out_val;
}

// ---------------------------------------------------------------------------
// Stage 2b: Blend 12x12 octahedral visibility moments `(mean_d, mean_d^2,
// backface_frac, valid)` into `rc_vis_scratch` and smoothly relocate probes
// away from walls/interiors in `rc_state_rw`.
// ---------------------------------------------------------------------------

var<workgroup> wg_vis_rays: array<vec4<f32>, 64>;
var<workgroup> wg_vis_dirs: array<vec3<f32>, 64>;
var<workgroup> wg_vis_state: vec4<f32>;

@compute @workgroup_size(12, 12, 1)
fn rc_blend_vis(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) lidx: u32,
) {
    let slot = wid.x;
    if (slot >= rc_stage_u.update_counts.x) {
        return;
    }
    let entry = rc_update_list[slot];
    let cascade = entry.x;
    let tcoord = entry.yzw;
    let dims = rc_stage_u.dims_pad[cascade].xyz;
    let spacing = rc_stage_u.origin_spacing[cascade].w;
    let pidx = rc_probe_flat_idx_u(rc_stage_u, cascade, tcoord);

    let rays_per_probe = min(rc_stage_u.update_counts.y, RC_MAX_RAYS);
    if (lidx < rays_per_probe) {
        wg_vis_rays[lidx] = rc_ray_in[slot * rc_stage_u.update_counts.y + lidx];
        wg_vis_dirs[lidx] = rc_ray_dir(lidx, rc_stage_u.update_counts.y, rc_stage_u.frame_rot);
    }
    if (lidx == 0u) {
        wg_vis_state = rc_trace_state(rc_state_rw[pidx]);
    }
    workgroupBarrier();

    let pstate = wg_vis_state;
    let age = pstate.w;
    let max_d = spacing * 1.8;

    let uv = (vec2<f32>(lid.xy) + 0.5) / f32(RC_VIS_OCT);
    let tex_dir = rc_oct_decode(uv);

    var d_sum = 0.0;
    var d2_sum = 0.0;
    var bf_sum = 0.0;
    var w_sum = 0.0;
    // Soft wide-lobe fallback guarantees every 12x12 texel has non-zero coverage with 32 rays.
    var d_fb = 0.0;
    var d2_fb = 0.0;
    var bf_fb = 0.0;
    var w_fb = 0.0;

    for (var r = 0u; r < rays_per_probe; r = r + 1u) {
        let signed_t = wg_vis_rays[r].w;
        let is_bf = signed_t < 0.0;
        let dist = select(min(signed_t, max_d), 0.0, is_bf);
        let bf_v = select(0.0, 1.0, is_bf);
        let nd = max(dot(tex_dir, wg_vis_dirs[r]), 0.0);
        if (nd > 1e-4) {
            let w_sharp = pow(nd, 12.0);
            d_sum = d_sum + dist * w_sharp;
            d2_sum = d2_sum + dist * dist * w_sharp;
            bf_sum = bf_sum + bf_v * w_sharp;
            w_sum = w_sum + w_sharp;

            let w_wide = nd * nd * nd;
            d_fb = d_fb + dist * w_wide;
            d2_fb = d2_fb + dist * dist * w_wide;
            bf_fb = bf_fb + bf_v * w_wide;
            w_fb = w_fb + w_wide;
        }
    }

    var new_d = max_d;
    var new_d2 = max_d * max_d;
    var new_bf = 0.0;
    if (w_sum > 1e-4) {
        new_d = d_sum / w_sum;
        new_d2 = d2_sum / w_sum;
        new_bf = bf_sum / w_sum;
    } else if (w_fb > 1e-4) {
        new_d = d_fb / w_fb;
        new_d2 = d2_fb / w_fb;
        new_bf = bf_fb / w_fb;
    }

    let col = tcoord.y * dims.x + tcoord.x;
    let row = tcoord.z;
    let px = vec2<i32>(i32(col * RC_VIS_TILE + 1u + lid.x), i32(row * RC_VIS_TILE + 1u + lid.y));
    let prev = textureLoad(rc_vis_prev, px, i32(cascade), 0);

    var hyst = select(0.35, rc_stage_u.params.x, age >= 4.0);
    if (age < 0.5 || prev.a < 0.01) {
        hyst = 0.0;
    }
// sf:DYNAMIC_LIGHTING+
    // Discard stale visibility immediately when a wall moves across a
    // probe's support. Blend sub-cell jitter at the ordinary rate.
    if (abs(new_d - prev.x) > spacing || abs(new_bf - prev.z) > 0.5) {
        hyst = 0.0;
    }
// sf:end
    let mean_d = clamp(mix(new_d, prev.x, hyst), 0.0, max_d);
    let mean_d2 = clamp(mix(new_d2, prev.y, hyst), 0.0, min(max_d * max_d, 60000.0));
    let bf_frac = clamp(mix(new_bf, prev.z, hyst), 0.0, 1.0);
    let valid = clamp(mix(1.0, prev.a, hyst), 0.0, 1.0);

    rc_vis_scratch[slot * RC_VIS_PIXELS + lid.y * RC_VIS_OCT + lid.x] = vec4<f32>(mean_d, mean_d2, bf_frac, valid);

    // Smooth geometric wall-avoidance probe relocation (single lane per probe after barrier).
    if (lidx == 0u) {
        var bf_count = 0u;
        var closest_bf_t = 1e9;
        var closest_bf_dir = vec3<f32>(0.0);
        var closest_front_t = 1e9;
        var closest_front_dir = vec3<f32>(0.0);
        var farthest_front_t = 0.0;
        var farthest_front_dir = vec3<f32>(0.0);

        for (var r = 0u; r < rays_per_probe; r = r + 1u) {
            let signed_t = wg_vis_rays[r].w;
            let rd = wg_vis_dirs[r];
            if (signed_t < 0.0) {
                bf_count = bf_count + 1u;
                let bt = -signed_t;
                if (bt < closest_bf_t) {
                    closest_bf_t = bt;
                    closest_bf_dir = rd;
                }
            } else {
                if (signed_t < closest_front_t) {
                    closest_front_t = signed_t;
                    closest_front_dir = rd;
                }
                if (signed_t > farthest_front_t) {
                    farthest_front_t = signed_t;
                    farthest_front_dir = rd;
                }
            }
        }

        let bf_ratio = f32(bf_count) / max(f32(rays_per_probe), 1.0);
        let max_off = 0.35 * spacing;
        let min_front = 0.15 * spacing;
        let cur_off = pstate.xyz;
        var delta = vec3<f32>(0.0);

        if (bf_ratio > 0.25 && closest_bf_t < 1e8) {
            // Probe is likely inside geometry: push out through the nearest backface exit.
            delta = closest_bf_dir * min(closest_bf_t + 0.10 * spacing, max_off);
        } else if (bf_ratio <= 0.25 && closest_front_t < min_front) {
            // Probe grazes a surface: nudge away from the closest frontface toward open space.
            var push_dir = -closest_front_dir;
            if (farthest_front_t > closest_front_t * 2.0 && dot(closest_front_dir, farthest_front_dir) < 0.2) {
                push_dir = farthest_front_dir - closest_front_dir * 0.5;
            }
            let pl2 = dot(push_dir, push_dir);
            if (pl2 > 1e-8) {
                delta = (push_dir * inverseSqrt(pl2)) * min(min_front - closest_front_t, 0.12 * spacing);
            }
        } else if (bf_count == 0u && closest_front_t > 0.45 * spacing) {
            // Comfortably in open space: gently relax residual offset back toward grid center.
            delta = -cur_off * 0.15;
        }

        let step_k = select(0.35, 0.65, age < 4.0);
        var next_off = cur_off + delta * step_k;
        let off_len = length(next_off);
        if (off_len > max_off) {
            next_off = next_off * (max_off / max(off_len, 1e-6));
        }
        rc_state_rw[pidx] = rc_publish_probe(pstate, next_off, spacing);
    }
}

// ---------------------------------------------------------------------------
// Stage 3a: Commit 10x10 irradiance tiles (8x8 interior + 1px octahedral gutter).
// ---------------------------------------------------------------------------

@compute @workgroup_size(10, 10, 1)
fn rc_commit_irr(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let slot = wid.x;
    if (slot >= rc_stage_u.update_counts.x) {
        return;
    }
    let entry = rc_update_list[slot];
    let cascade = entry.x;
    let tcoord = entry.yzw;
    let dims = rc_stage_u.dims_pad[cascade].xyz;
    let src = rc_gutter_src(lid.xy, RC_IRR_OCT);
    let val = rc_irr_scratch_in[slot * RC_IRR_PIXELS + src.y * RC_IRR_OCT + src.x];

    let col = tcoord.y * dims.x + tcoord.x;
    let row = tcoord.z;
    let px = vec2<i32>(i32(col * RC_IRR_TILE + lid.x), i32(row * RC_IRR_TILE + lid.y));
    textureStore(rc_irr_out, px, i32(cascade), val);
}

// ---------------------------------------------------------------------------
// Stage 3b: Commit 14x14 visibility tiles (12x12 interior + 1px octahedral gutter).
// ---------------------------------------------------------------------------

@compute @workgroup_size(14, 14, 1)
fn rc_commit_vis(
    @builtin(workgroup_id) wid: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
) {
    let slot = wid.x;
    if (slot >= rc_stage_u.update_counts.x) {
        return;
    }
    let entry = rc_update_list[slot];
    let cascade = entry.x;
    let tcoord = entry.yzw;
    let dims = rc_stage_u.dims_pad[cascade].xyz;
    let src = rc_gutter_src(lid.xy, RC_VIS_OCT);
    let val = rc_vis_scratch_in[slot * RC_VIS_PIXELS + src.y * RC_VIS_OCT + src.x];

    let col = tcoord.y * dims.x + tcoord.x;
    let row = tcoord.z;
    let px = vec2<i32>(i32(col * RC_VIS_TILE + lid.x), i32(row * RC_VIS_TILE + lid.y));
    textureStore(rc_vis_out, px, i32(cascade), val);
}
