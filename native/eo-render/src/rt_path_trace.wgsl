// Opt-in multi-bounce SVGF path tracer (`--path-trace`, rt_path_trace.rs):
// three compute stages at half the output's resolution on the city's opaque
// depth and its G-buffer (rt_composite.rs), composited in the same frame
// (rt_composite.wgsl). rt_scene.rs `module_source` prepends the ray-query
// extension, the look's common code, the street constants and the traced scene
// (rt_scene.wgsl, group 0).
//
//  * `pt_trace`: IGN+R2 blue-noise multi-bounce diffuse path tracer (2 bounces,
//    direct-sun NEE shadow ray on bounce 0, calibrated `rt_hemi_radiance` on
//    sky miss, canyon closure on terminal bounce), outputting demodulated
//    irradiance and `sky_vis`.
//  * `pt_temporal`: exact `- 0.25` reprojection with plane-distance rejection
//    (zero grazing-angle blow-up on distant buildings), 3x3 variance clamp
//    with floor, and `pt_guide` moments (24 frames moving, 256 stationary).
//  * `pt_atrous`: 3-pass SVGF edge-aware 5x5 B3-spline filter using exact
//    plane distance, 3x3 filtered variance, and `pt_guide` luminance stop.

struct RtPathTrace {
    // xyz the eye, w the frame index (exact in a float to 2^24)
    cam: vec4<f32>,
    // xyz forward, w ray reach (m)
    fwd: vec4<f32>,
    // previous frame camera (world -> clip), eye (w 1: history usable), forward (w 1: stationary)
    prev_vp: mat4x4<f32>,
    prev_cam: vec4<f32>,
    prev_fwd: vec4<f32>,
    // x origin offset (m), y origin offset per m of view depth, z max bounces, w max frames (moving)
    params: vec4<f32>,
    // x fade start (m), y fade end (m), z firefly luminance clamp, w max frames (stationary)
    limits: vec4<f32>,
    // half-resolution size (xy), full-resolution size (zw)
    size: vec4<u32>,
};

// Frame inputs (group 1): uniform, opaque depth, G-buffer N, B, C, D.
@group(1) @binding(0) var<uniform> pt: RtPathTrace;
@group(1) @binding(1) var pt_depth: texture_depth_2d;
@group(1) @binding(2) var pt_gb_n: texture_2d<f32>;
@group(1) @binding(3) var pt_gb_b: texture_2d<f32>;
@group(1) @binding(4) var pt_gb_c: texture_2d<f32>;
@group(1) @binding(5) var pt_gb_d: texture_2d<f32>;

// Stage targets (group 2): trace 4 5; temporal 0 1 2 3 8, 4 5; a-trous 0 1 2, 4 6 7.
@group(2) @binding(0) var pt_in_a: texture_2d<f32>;
@group(2) @binding(1) var pt_in_b: texture_2d<f32>;
@group(2) @binding(2) var pt_in_c: texture_2d<f32>;
@group(2) @binding(3) var pt_in_d: texture_2d<f32>;
@group(2) @binding(4) var pt_out_a: texture_storage_2d<rgba16float, write>;
@group(2) @binding(5) var pt_out_b: texture_storage_2d<rgba32float, write>;
@group(2) @binding(6) var pt_out_c: texture_storage_2d<r32float, write>;
@group(2) @binding(7) var<uniform> pt_step: vec4<u32>;
@group(2) @binding(8) var pt_in_e: texture_2d<f32>;

const PT_NONE: f32 = -1.0;
const PT_LUMA_SIGMA: f32 = 4.0;
const PT_LUMA_FLOOR: f32 = 0.1;

// sf:INTERIOR_PBR+
const RT_PASS_GI: bool = true;
// sf:end

fn pt_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(pt.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(pt_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return vec4<f32>(w.xyz / w.w, d);
}

// Camera-relative point at view depth `vd` along half-res texel `hp`'s ray (`hp * 2`).
fn pt_ray_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    let dims = vec2<f32>(pt.size.zw);
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let w = look.inv_view_proj * ndc;
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, pt.fwd.xyz), 1e-6));
}

// Composite guide luminance (including sky_vis * SH fill, matching `rt_gi.wgsl`).
fn pt_guide(v: vec4<f32>, n: vec3<f32>) -> f32 {
    return lk_luma(v.rgb) + v.a * lk_luma(rt_sh(n) * (look.ambient.w * look.env_class.x * 0.65));
}

// Spatially blue-noise-like Interleaved Gradient Noise + R2 temporal shift.
fn pt_blue_rand2(p: vec2<u32>, frame: u32) -> vec2<f32> {
    let p_f = vec2<f32>(p);
    let ign0 = fract(52.9829189 * fract(dot(p_f, vec2<f32>(0.06711056, 0.00583715))));
    let ign1 = fract(52.9829189 * fract(dot(p_f + vec2<f32>(17.0, 31.0), vec2<f32>(0.06711056, 0.00583715))));
    let r2 = f32(frame % 4096u) * vec2<f32>(0.7548776662, 0.5698402910);
    return fract(vec2<f32>(ign0, ign1) + r2);
}

// ---------------------------------------------------------------------------
// Stage 1: IGN+R2 blue-noise multi-bounce path trace.
// ---------------------------------------------------------------------------

// Match the reflected-hit key. Shadow strength enables visibility testing,
// it is not the intensity of an unobstructed light. Roof and weather
// transmission are physical attenuation even with the shadow query disabled.
fn pt_key_light(p: vec3f, l: vec3f, reach: f32, nl: f32) -> f32 {
// sf:SOURCE_LIGHTING+
    var vis = rt_solar_transmission();
    if (look.key_dir.w > 0.) {
        vis *= rt_sun_visible(p, l, reach);
    }
    let cosine = nl;
// sf:SOURCE_LIGHTING-
    if (look.key_dir.w <= 0.) { return 0.; }
    var vis = rt_solar_transmission() * rt_sun_visible(p, l, reach);
    let cosine = nl * look.key_dir.w;
// sf:end
// sf:ENCLOSED_LIGHT&INTERIOR_VOLUMES_ALL|SOURCE_LIGHTING&INTERIOR_VOLUMES_ALL+
    vis *= 1. - rt_iv_eval(p).seal_sun;
// sf:end
    return cosine * vis;
}

@compute @workgroup_size(8, 8)
fn pt_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let px = min(hp * 2, vec2<i32>(pt.size.zw) - 1);
    let gn = textureLoad(pt_gb_n, px, 0);
    let c = pt_pos(px);
    let vd = dot(c.xyz, pt.fwd.xyz);
    if (gn.a < 0.5 || c.w <= 0.0 || vd >= pt.limits.y) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        textureStore(pt_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, PT_NONE));
        return;
    }

    let v = normalize(-c.xyz);
    var n = normalize(gn.xyz * 2.0 - 1.0);
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let world = c.xyz + pt.cam.xyz;
    let frame = u32(pt.cam.w);
    let u_dir0 = pt_blue_rand2(gid.xy, frame);

    var ray_o = world + n * (pt.params.x + pt.params.y * vd);
    var ray_d = rt_cosine(n, u_dir0);
    var throughput = vec3<f32>(LK_PI);

    let max_bounces = clamp(u32(pt.params.z + 0.5), 1u, 4u);
    var irr = vec3<f32>(0.0);
    var sky_vis = 0.0;
    let sun_dir = look.key_dir.xyz;
    let shadow_reach = pt.fwd.w * 1.25;

// sf:SURFACE_LIGHTING+
    var prev_was_metal = false;
    var prev_n = n;
// sf:end
    for (var bounce = 0u; bounce < max_bounces; bounce = bounce + 1u) {
        let hit = rt_hit(ray_o, ray_d, 0.015, pt.fwd.w);
        if (!hit.hit) {
            if (bounce == 0u) {
                sky_vis = 1.0;
            }
// sf:SURFACE_LIGHTING+
            // First-miss SH is added by the composite using sky_vis. For a
            // secondary escape evaluate the rig at the scattering surface.
            var sky = rt_hemi_radiance(ray_d);
            if (bounce > 0u) {
                sky = select(rt_rig_irradiance(prev_n) / LK_PI, rt_open_radiance(ray_d), prev_was_metal);
            }
// sf:SURFACE_LIGHTING-
            var sky = rt_hemi_radiance(ray_d);
// sf:ENCLOSED_LIGHT+
            let escape = rt_escape(ray_o);
            sky_vis *= escape.a;
            sky = escape.rgb + sky * escape.a;
// sf:end
            irr = irr + throughput * sky;
// sf:end
            break;
        }

        let hp_w = ray_o + ray_d * hit.t + hit.n * clamp(hit.t * 0.008, 0.004, 0.03);

        let nl = dot(hit.n, sun_dir);
// sf:SURFACE_LIGHTING+
        // Each diffuse hit may see a sunlit patch, even in a shaded street.
        if (nl > 0.0) {
// sf:SURFACE_LIGHTING-
        if (bounce == 0u && nl > 0.0) {
// sf:end
            let key_light = pt_key_light(hp_w, sun_dir, shadow_reach, nl);
            if (key_light > 0.0) {
// sf:SURFACE_LIGHTING+
                irr += throughput * rt_metal_brdf(hit, -ray_d, sun_dir) * look.key.xyz * key_light;
// sf:end
                irr = irr + throughput * (hit.albedo / LK_PI) * look.key.xyz * key_light;
            }
        }
// sf:SOURCE_LIGHTING+
        if (rt_water.lights.x > 0.5) {
            var reflected = vec3f(0.);
            let practical = rt_eval_local_lights(hp_w, hit.n, hit, -ray_d, &reflected);
            irr += throughput * (hit.albedo * practical.rgb / LK_PI + reflected);
        }
        irr += throughput * rt_emitted(hit);
// sf:!SURFACE_LIGHTING&!SOURCE_LIGHTING+
        // Rim fill for consistency with the city rig.
        let n_rim = max(dot(hit.n, look.rim_dir.xyz), 0.0);
        if (n_rim > 0.0) {
            irr = irr + throughput * (hit.albedo / LK_PI) * look.rim.xyz * n_rim;
        }
// sf:RT_REFINE&!SOURCE_LIGHTING+
        irr = irr + throughput * hit.emissive;
// sf:end

// sf:SURFACE_LIGHTING+
        // A closed recess cannot receive unshadowed sky at the depth limit.
        // Take one cosine-weighted visibility sample in the exit hemisphere.
        // No further surface scattering beyond the configured bounce count.
        prev_n = hit.n;
        // The probability of sampling a grain equals its area fraction.
        // Divide the selected component by that probability only once.
        let select_u = rt_rand2(gid.xy, frame, 0x68bc21ebu + bounce).x;
        let bounce_u = rt_rand2(gid.xy, frame, 0x85ebca6bu + bounce * 0xc2b2ae35u);
        prev_was_metal = select_u < hit.metal;
        var step = RtScatter(rt_cosine(hit.n, bounce_u), hit.albedo / max(1.0 - hit.metal, 1e-6));
        if (prev_was_metal) {
            step = rt_metal_scatter(hit, -ray_d, bounce_u);
        }
        if (dot(step.dir, hit.n) <= 0.) { break; }
        if (bounce + 1u >= max_bounces) {
            let sky_dir = step.dir;
            let vis = rt_sun_visible(hp_w, sky_dir, pt.fwd.w);
            var sky = select(rt_rig_irradiance(hit.n) / LK_PI, rt_open_radiance(sky_dir), prev_was_metal);
// sf:SURFACE_LIGHTING&ENCLOSED_LIGHT+
            let escape = rt_escape(hp_w);
            sky = escape.rgb + sky * escape.a;
// sf:SURFACE_LIGHTING+
            irr += throughput * step.weight * sky * vis;
            break;
        }
// sf:SURFACE_LIGHTING-
        // Terminal bounce or low-albedo hit: close remaining indirect sky/ambient energy.
        let next_energy = lk_luma(throughput * hit.albedo) / LK_PI;
        if (bounce + 1u >= max_bounces || next_energy < 0.35) {
// sf:!SURFACE_LIGHTING&SOURCE_LIGHTING|!SURFACE_LIGHTING&ENCLOSED_LIGHT+
            let exit_dir = rt_cosine(hit.n, rt_rand2(gid.xy, frame, 0x85ebca6bu + bounce * 0xc2b2ae35u));
            let visibility = rt_sun_visible(hp_w, exit_dir, pt.fwd.w);
            var sky = rt_rig_irradiance(hit.n) / LK_PI;
// sf:!SURFACE_LIGHTING&ENCLOSED_LIGHT+
            let escape = rt_escape(hp_w);
            sky = escape.rgb + sky * escape.a;
// sf:!SURFACE_LIGHTING&SOURCE_LIGHTING|!SURFACE_LIGHTING&ENCLOSED_LIGHT+
            irr += throughput * hit.albedo * sky * visibility;
// sf:!SURFACE_LIGHTING&!SOURCE_LIGHTING&!ENCLOSED_LIGHT+
            irr = irr + throughput * (hit.albedo / LK_PI) * rt_rig_irradiance(hit.n) * 0.65;
// sf:SURFACE_LIGHTING-
            break;
        }

// sf:end
        if (bounce >= 1u) {
            let u_rr = rt_rand2(gid.xy, frame, 0x9e3779b9u + bounce * 0x27d4eb2du).x;
            let p_survive = clamp(max(throughput.r, max(throughput.g, throughput.b)) / LK_PI, 0.05, 0.80);
            if (u_rr > p_survive) {
// sf:!SURFACE_LIGHTING&!SOURCE_LIGHTING&!ENCLOSED_LIGHT+
                irr = irr + throughput * (hit.albedo / LK_PI) * rt_rig_irradiance(hit.n) * 0.50;
// sf:end
                break;
            }
            throughput = throughput / p_survive;
        }

// sf:SURFACE_LIGHTING+
        ray_d = step.dir;
        throughput *= step.weight;
// sf:SURFACE_LIGHTING-
        let u_next = rt_rand2(gid.xy, frame, 0x85ebca6bu + bounce * 0xc2b2ae35u);
        ray_d = rt_cosine(hit.n, u_next);
        throughput = throughput * hit.albedo;
// sf:end
        if (lk_luma(throughput) < 0.06) {
            break;
        }
        ray_o = hp_w;
    }

    let cap = pt.limits.z / max(look.key.w, 0.15);
    let lum = lk_luma(irr);
    if (lum > cap) {
        irr = irr * (cap / max(lum, 1e-5));
    }

    textureStore(pt_out_a, hp, vec4<f32>(irr, sky_vis));
    textureStore(pt_out_b, hp, vec4<f32>(n, vd));
}

// ---------------------------------------------------------------------------
// Stage 2: SVGF temporal accumulation (plane-distance rejection, `- 0.25` UV).
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn pt_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let cur = textureLoad(pt_in_a, hp, 0);
    let g = textureLoad(pt_in_b, hp, 0);
    if (g.w < 0.0) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        textureStore(pt_out_b, hp, vec4<f32>(0.0));
        return;
    }

    let dims = vec2<i32>(pt.size.xy);
    let stationary = pt.prev_fwd.w > 0.5 && pt.prev_cam.w > 0.5;
    var hist = vec4<f32>(0.0);
    var mom = vec4<f32>(0.0);

    if (stationary) {
        let pg = textureLoad(pt_in_c, hp, 0);
        if (pg.w >= 0.0 && abs(pg.w - g.w) < 0.02 * g.w + 0.05 && dot(pg.xyz, g.xyz) > 0.95) {
            hist = textureLoad(pt_in_d, hp, 0);
            mom = textureLoad(pt_in_e, hp, 0);
        }
    } else if (pt.prev_cam.w > 0.5) {
        let c = pt_pos(hp * 2);
        let world = c.xyz + pt.cam.xyz;
        let clip = pt.prev_vp * vec4<f32>(world, 1.0);
        if (clip.w > 1e-4) {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            let f = uv * vec2<f32>(dims) - 0.25;
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(world - pt.prev_cam.xyz, pt.prev_fwd.xyz);
            let z_tol = 0.03 * expect + 0.10;
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
                if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                    continue;
                }
                let pg = textureLoad(pt_in_c, q, 0);
                if (pg.w < 0.0 || abs(pg.w - expect) > z_tol || dot(pg.xyz, g.xyz) < 0.85) {
                    continue;
                }
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                hist = hist + textureLoad(pt_in_d, q, 0) * bw;
                mom = mom + textureLoad(pt_in_e, q, 0) * bw;
                wsum = wsum + bw;
            }
            if (wsum > 0.05) {
                hist = hist / wsum;
                mom = mom / wsum;
                let p0 = pt_ray_rel(hp, g.w);
                let plane_tol = 0.12 + 0.015 * g.w;
                var m1 = vec4<f32>(0.0);
                var m2 = vec4<f32>(0.0);
                var cnt = 0.0;
                for (var dy = -1; dy <= 1; dy++) {
                    for (var dx = -1; dx <= 1; dx++) {
                        let nq = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
                        let ng = textureLoad(pt_in_b, nq, 0);
                        if (ng.w >= 0.0 && dot(ng.xyz, g.xyz) > 0.75) {
                            let pq = pt_ray_rel(nq, ng.w);
                            if (abs(dot(pq - p0, g.xyz)) <= plane_tol) {
                                let s = textureLoad(pt_in_a, nq, 0);
                                m1 = m1 + s;
                                m2 = m2 + s * s;
                                cnt = cnt + 1.0;
                            }
                        }
                    }
                }
                if (cnt >= 3.0) {
                    let mean = m1 / cnt;
                    let sigma = max(sqrt(max(m2 / cnt - mean * mean, vec4<f32>(0.0))), mean * 0.08);
                    hist = clamp(hist, max(mean - sigma * 3.2, vec4<f32>(0.0)), mean + sigma * 3.2);
                }
            } else {
                hist = vec4<f32>(0.0);
                mom = vec4<f32>(0.0);
            }
        }
    }

    let max_n = select(pt.params.w, pt.limits.w, stationary);
    let n = min(mom.x + 1.0, max_n);
    let alpha = 1.0 / n;
    let gs = pt_guide(cur, g.xyz);
    textureStore(pt_out_a, hp, mix(hist, cur, alpha));
    textureStore(pt_out_b, hp, vec4<f32>(n, mix(mom.yz, vec2<f32>(gs, gs * gs), alpha), select(0.0, 1.0, stationary)));
}

// ---------------------------------------------------------------------------
// Stage 3: SVGF edge-aware a-trous filter (exact plane distance + 3x3 variance).
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn pt_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= pt.size.x || gid.y >= pt.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let last = pt_step.y == 1u;
    let g0 = textureLoad(pt_in_b, hp, 0);
    let c0 = textureLoad(pt_in_a, hp, 0);
    if (g0.w < 0.0) {
        textureStore(pt_out_a, hp, vec4<f32>(0.0));
        if (last) {
            textureStore(pt_out_c, hp, vec4<f32>(PT_NONE));
        }
        return;
    }
    let step = i32(pt_step.x);
    let mom0 = textureLoad(pt_in_c, hp, 0);
    if (step == 0 || (mom0.w > 0.5 && mom0.x >= 32.0)) {
        textureStore(pt_out_a, hp, c0);
        if (last) {
            textureStore(pt_out_c, hp, vec4<f32>(g0.w));
        }
        return;
    }

    let dims = vec2<i32>(pt.size.xy);
    let p0 = pt_ray_rel(hp, g0.w);
    let kern = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
    let tol = 0.08 * (1.0 + 0.02 * g0.w) * f32(step);

    // 3x3 filtered variance + young-history boost (matching `rt_gi.wgsl`).
    var var3 = 0.0;
    var n0 = 0.0;
    for (var k = 0; k < 9; k++) {
        let q = clamp(hp + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), dims - 1);
        let m = textureLoad(pt_in_c, q, 0);
        var3 = var3 + max(m.z - m.y * m.y, 0.0);
        if (k == 4) {
            n0 = m.x;
        }
    }
    let i0 = pt_guide(c0, g0.xyz);
    let sd = sqrt(var3 / 9.0) / (1.0 + f32(pt_step.z));
    let young = 1.0 - lk_smooth(1.0, 6.0, n0);
    let lstop = PT_LUMA_SIGMA * sd + (PT_LUMA_FLOOR + young) * max(i0, 1e-3);

    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                continue;
            }
            let gq = textureLoad(pt_in_b, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            let nd = dot(g0.xyz, gq.xyz);
            if (nd < 0.7) {
                continue;
            }
            let wn = pow(nd, 32.0);
            let pq = pt_ray_rel(q, gq.w);
            let dist = abs(dot(pq - p0, g0.xyz));
            let wp = exp(-dist / tol);
            let cq = textureLoad(pt_in_a, q, 0);
            let wl = exp(-abs(pt_guide(cq, gq.xyz) - i0) / lstop);
            let w = kern[dx + 2] * kern[dy + 2] * wn * wp * wl;
            sum = sum + cq * w;
            wsum = wsum + w;
        }
    }

    let r = select(c0, sum / wsum, wsum > 1e-6);
    textureStore(pt_out_a, hp, r);
    if (last) {
        textureStore(pt_out_c, hp, vec4<f32>(g0.w));
    }
}
