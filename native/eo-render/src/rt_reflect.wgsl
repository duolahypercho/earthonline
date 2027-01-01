// Ray-traced reflections (`--rt-reflect`, rt_reflect.rs): three compute stages
// at half the output's resolution on the city's opaque depth and its G-buffer
// (rt_composite.rs), composited in the same frame (rt_composite.wgsl).
// rt_scene.rs `module_source` prepends the ray-query extension, the look's
// common code, the street constants and the traced scene (rt_scene.wgsl,
// group 0).
//
//  * `rr_trace`: the surface's reflection lobe from the G-buffer (the vertex
//    normal, the roughness, what multiplies a reflected radiance), one ray a
//    texel drawn from the GGX distribution of visible normals (a mirror's is
//    the mirror direction), into the traced scene. A ray that hits takes the
//    hit's Lambert light (rt_scene.wgsl `rt_hit_light`); one that leaves the
//    scene takes the sky along it (look_common.wgsl `lk_sky_sample`, the
//    analytic sky the rig reflects) x the surface's environment class, as the
//    rig's reflection scales its sky. Surfaces rougher than `limits.z`, or
//    whose reflection the G-buffer weighs at nothing, are left to the rig.
//  * `rr_temporal`: the previous frame's history at the surface point,
//    reprojected with the previous camera and refused where its depth or
//    normal is another surface's, over at most a number of frames that grows
//    with the roughness (a mirror keeps none: its one ray is exact).
//  * `rr_atrous`: an edge-aware a-trous filter whose reach grows with the
//    roughness (a mirror is not filtered), stopped by the point's plane and
//    normal, the roughness and the luminance against the history's spread.

struct RtRefl {
    // xyz the eye, w the frame index
    cam: vec4<f32>,
    // xyz forward, w the ray's reach (m)
    fwd: vec4<f32>,
    prev_vp: mat4x4<f32>,
    // w 1: a history is usable
    prev_cam: vec4<f32>,
    prev_fwd: vec4<f32>,
    // dot(xyz, vec3(uv, 1)) gives the previous height per metre of view depth.
    // w the frame of the light cells (`--reflect-hit-cache`)
    prev_height: vec4f,
    // x origin offset (m), y per metre of view depth, z the sky's share at a
    // hit, w the most frames a rough surface's history averages
    params: vec4<f32>,
    // x the fade's start (m), y its end, z the roughest surface traced, w a
    // rough sample's luminance clamp
    limits: vec4<f32>,
    // x volumetric clouds on (1/0), y physical sky LUT on (1/0), z sun beam (0..1),
    // w full-resolution architectural glass RT pass on (1/0)
    sky_flags: vec4<f32>,
    // Physical sky-view LUT gain: rgb = Daylight::sun_toa (skyu.atmo4.rgb), w = daylight weight (0..1)
    atmo_gain: vec4<f32>,
    // Veil, cloud fraction, atmosphere enabled, and atmospheric sky weight.
    sky_weather: vec4f,
    // half-resolution size (xy), full-resolution size (zw)
    size: vec4<u32>,
    // (`--reflected-city`) on, where the far city starts and ends round the eye (m)
    far_city: vec4<f32>,
    // x (`--reflect-read-only`) 2: skip the rays the composite never reads
    gates: vec4<u32>,
};

@group(1) @binding(0) var<uniform> rr: RtRefl;
@group(1) @binding(1) var rr_depth: texture_depth_2d;
@group(1) @binding(2) var rr_gb_n: texture_2d<f32>;
@group(1) @binding(3) var rr_gb_c: texture_2d<f32>;
@group(1) @binding(4) var rr_gb_d: texture_2d<f32>;
@group(1) @binding(5) var rr_cloud_refl: texture_2d<f32>;
@group(1) @binding(6) var rr_atmo_view: texture_2d<f32>;
@group(1) @binding(7) var rr_sky_samp: sampler;
@group(1) @binding(8) var rr_skyline_field: texture_2d<f32>;
// Previous resolved HDR scene pyramid (level 0: full-res HDR scene; levels 1..7: mip colour + Hi-Z view depth in .a).
// Also the colour the (`--hybrid-reflect`) SSR-first pre-pass samples.
@group(1) @binding(9) var rr_prev_hdr: texture_2d<f32>;
// sf:HYBRID_REFLECT+
@group(1) @binding(10) var rr_ao_z: texture_2d<f32>;
@group(1) @binding(11) var rr_ssr_samp: sampler;
// sf:end

// The stage's own targets (group 2): trace 4 5; trace_glass 4; temporal 0 1 2 3 8, 4 5;
// a-trous 0 1 2, 4 6 7.
@group(2) @binding(0) var rr_in_a: texture_2d<f32>;
@group(2) @binding(1) var rr_in_b: texture_2d<f32>;
@group(2) @binding(2) var rr_in_c: texture_2d<f32>;
@group(2) @binding(3) var rr_in_d: texture_2d<f32>;
@group(2) @binding(4) var rr_out_a: texture_storage_2d<rgba16float, write>;
@group(2) @binding(5) var rr_out_b: texture_storage_2d<rgba32float, write>;
@group(2) @binding(6) var rr_out_c: texture_storage_2d<r32float, write>;
@group(2) @binding(7) var<uniform> rr_step: vec4<u32>;
@group(2) @binding(8) var rr_in_e: texture_2d<f32>;

const RR_NONE: f32 = -1.0;
// below this roughness a surface is a mirror: no history, no filter.
const RR_MIRROR: f32 = 0.06;
// rr_gb_n.a is an RGB10A2 class loaded without filtering. Zero marks
// sky/unshaded, 1/3 an opaque person, 2/3 other opaque, 1 glass.
// Both opaque classes take the normal reflection path.
const RR_GLASS_ALPHA: f32 = 0.85;
// the filter's luminance stop: standard deviations of the history.
const RR_LUMA_SIGMA: f32 = 3.0;

fn rr_pos(px: vec2<i32>) -> vec4<f32> {
    let dims = vec2<i32>(rr.size.zw);
    let p = clamp(px, vec2<i32>(0), dims - 1);
    let d = textureLoad(rr_depth, p, 0);
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, d, 1.0);
    let w = look.inv_view_proj * ndc;
    return lk_rt_receiver(w.xyz / w.w, d, rr.limits.y);
}

// sf:SURFACE_LIGHTING&STABLE_REFLECTIONS+
// The narrow end of the satin range still needs distinct glossy detail.
// By 0.25 the half-resolution ray is broad enough to use all valid taps.
fn rr_pool_weight(rough: f32) -> f32 {
    return smoothstep(0.16, 0.25, rough);
}
// sf:end

// Sample a microfacet normal from the GGX distribution of visible normals (Heitz 2018)
// round n seen from v, for u in [0, 1)^2.
fn rr_vndf(v: vec3<f32>, n: vec3<f32>, a: f32, u: vec2<f32>) -> vec3<f32> {
    let tb = rt_basis(n);
    let ve = vec3<f32>(dot(v, tb[0]), dot(v, tb[1]), dot(v, n));
    let vh = normalize(vec3<f32>(a * ve.x, a * ve.y, ve.z));
    let lensq = vh.x * vh.x + vh.y * vh.y;
    let t1v = select(vec3<f32>(1.0, 0.0, 0.0), vec3<f32>(-vh.y, vh.x, 0.0) * inverseSqrt(max(lensq, 1e-12)), lensq > 1e-12);
    let t2v = cross(vh, t1v);
    let r = sqrt(u.x);
    let phi = 6.2831853 * u.y;
    let t1 = r * cos(phi);
    let s = 0.5 * (1.0 + vh.z);
    let t2 = (1.0 - s) * sqrt(max(1.0 - t1 * t1, 0.0)) + s * r * sin(phi);
    let nh = t1 * t1v + t2 * t2v + sqrt(max(0.0, 1.0 - t1 * t1 - t2 * t2)) * vh;
    let ne = normalize(vec3<f32>(a * nh.x, a * nh.y, max(nh.z, 1e-6)));
    return normalize(tb[0] * ne.x + tb[1] * ne.y + n * ne.z);
}

// Both the regional raster and the reflection pass use these functions.
// All ordinary G-buffer writers encode unit directions. At RGB10 precision
// the length error is at most sqrt(3)/1023. Radii .99 and 1 stay disjoint
// around squared length .99, without spending alpha or a Fresnel channel.
const RR_SEA_RADIUS = 0.99;
fn rr_ground_normal(n: vec3f, sea: bool) -> vec3f {
    return n * (0.5 * select(1., RR_SEA_RADIUS, sea)) + 0.5;
}

fn rr_is_sea(raw: vec3f) -> bool {
    return dot(raw, raw) < RR_SEA_RADIUS;
}

// The cut is tangent at zero height. Across its 384 m receiver disk
// a spherical tangent differs from the ellipsoid by < 5e-7 radians,
// well inside the origin bias even at the end of a 380 m ray.
fn rr_sea_up(xz: vec2f) -> vec3f {
    return normalize(vec3f(xz.x, 6371000., xz.y));
}

fn rr_above_sea(up: vec3f, direction: vec3f) -> bool {
    return dot(up, direction) > 0.;
}

// Seamless hemi-octahedral UV matching sky_clouds.wgsl::vc_hemi_oct_decode.
fn rr_hemi_oct(d: vec3<f32>) -> vec2<f32> {
    let du = normalize(vec3<f32>(d.x, max(d.y, 0.004), d.z));
    let p = du.xz / max(abs(du.x) + abs(du.y) + abs(du.z), 1e-5);
    return vec2<f32>(p.x + p.y, p.x - p.y) * 0.5 + 0.5;
}

// The same incident radiance on either side of the regional trace fade.
// The wave slope sets the direction. Keep the solar highlight in the
// direct BRDF, and use the measured sky at its own scale in daylight.
fn rr_sea_sky(l: vec3f, rough: f32, env: f32, gain: vec4f, weather: vec4f,
              clouds: bool, atmosphere: texture_2d<f32>, dome: texture_2d<f32>, samp: sampler) -> vec3f {
    let up = normalize(vec3f(l.x + 1e-5, max(l.y, 0.004), l.z));
    // The sun may still light the scene with --no-atmosphere. In that
    // case the sky view is unpopulated or belongs to a previous frame.
    let phys = clamp(gain.w, 0., 1.) * weather.z;
    var sky = lk_sky_sample(up) * env;
    if (phys > 0.001) {
        let sun = look.sun.xyz;
        let raw = textureSampleLevel(atmosphere, samp, at_view_uv(up, sun), 0.).rgb;
        var calibrated = at_spectral(raw * gain.rgb, 1.);
// sf:CINEMATIC_REFLECTIONS|OPTICS_PBR_ALL+
        // Only these reflection variants bind the weather calibration.
        if (weather.z > 0.5) {
            calibrated = at_view_color(atmosphere, samp, calibrated, up, sun,
                                       gain.rgb, weather.x, weather.y, SF_PHOTOREAL);
        }
// sf:end
        sky = mix(sky, calibrated, phys);
    }
    if (clouds && look.sun.y > -0.06) {
        let mip = clamp((rough - 0.03) * 5., 0., 3.);
        let cr = textureSampleLevel(dome, samp, rr_hemi_oct(up), mip);
        let comp = sky * (1. - clamp(cr.a, 0., 1.)) + max(cr.rgb, vec3f(0.)) * mix(env, 1., phys);
        sky = comp * min(1., (lk_luma(sky) * 6.5 + 1e-4) / max(lk_luma(comp), 1e-6));
    }
    return sky;
}

// Physical sky LUT (exact sun_toa radiance scale matching `look_light.wgsl::aaa_sky_with_clouds`)
// + live volumetric cloud reflection dome + horizon/night fallback for rays escaping the BVH.
fn rr_miss_sky(l: vec3<f32>, rough: f32, env_i: f32) -> vec3<f32> {
    let up = normalize(vec3<f32>(l.x, max(l.y, 0.004), l.z) + vec3<f32>(1e-5, 0.0, 0.0));
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS+
    // The lake normal already contains the wave slope. A second elevation
    // bias moves the sky relative to the reflected tree line at the horizon.
    let sky_up = up;
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS-
    let lift = 0.045 * (1.0 - smoothstep(0.0, 0.35, up.y));
    let sky_up = normalize(vec3<f32>(up.x, clamp(up.y + lift * 0.72, 0.035, 0.995), up.z));
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS+
    // Use this frame's measured sky with its weather-dependent dome weight.
    let phys = clamp(rr.atmo_gain.w, 0.0, 1.0) * rr.sky_flags.y * rr.sky_weather.z * rr.sky_weather.w;
// sf:CINEMATIC_REFLECTIONS&!WAVE_OPTICS+
    let phys = clamp(rr.atmo_gain.w, 0.0, 1.0) * rr.sky_flags.y;
// sf:CINEMATIC_REFLECTIONS-
    let phys = clamp(look.hemi_sky.w, 0.0, 1.0) * rr.sky_flags.y;
// sf:end
    var sky = lk_sky_sample(sky_up) * env_i;
    if (phys > 0.001) {
        let sun_d = look.sun.xyz;
        let raw_dir = textureSampleLevel(rr_atmo_view, rr_sky_samp, at_view_uv(sky_up, sun_d), 0.0).rgb;
        var phys_sky: vec3<f32>;
        if (rr.atmo_gain.w > 0.001 && (rr.atmo_gain.r + rr.atmo_gain.g + rr.atmo_gain.b) > 1e-4) {
            // Exact physical sky scale matching `look_light.wgsl::lk_phys_sky` and `sky_volume.wgsl`.
            phys_sky = at_spectral(raw_dir * rr.atmo_gain.rgb, 1.0);
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS+
            phys_sky = at_view_color(rr_atmo_view, rr_sky_samp, phys_sky, sky_up, sun_d,
                                     rr.atmo_gain.rgb, rr.sky_weather.x, rr.sky_weather.y, SF_PHOTOREAL);
// sf:OPTICS_PBR_ALL&!CINEMATIC_REFLECTIONS+
            if (rr.sky_weather.z > 0.5) {
                phys_sky = at_view_color(rr_atmo_view, rr_sky_samp, phys_sky, sky_up, sun_d,
                                         rr.atmo_gain.rgb, rr.sky_weather.x, rr.sky_weather.y, SF_PHOTOREAL);
            }
// sf:OPTICS_PBR_ALL&CINEMATIC_REFLECTIONS&!WAVE_OPTICS+
            if (rr.sky_weather.z > 0.5) {
                phys_sky = at_view_color(rr_atmo_view, rr_sky_samp, phys_sky, sky_up, sun_d,
                                         rr.atmo_gain.rgb, rr.sky_weather.x, rr.sky_weather.y, SF_PHOTOREAL);
            }
// sf:end
        } else {
            let raw_zen = textureSampleLevel(rr_atmo_view, rr_sky_samp, at_view_uv(vec3<f32>(0.0, 1.0, 0.0), sun_d), 0.0).rgb;
            let sh_hz = normalize(vec2<f32>(sun_d.x, sun_d.z) + vec2<f32>(1e-5, 0.0));
            let raw_s = textureSampleLevel(rr_atmo_view, rr_sky_samp, at_view_uv(vec3<f32>(sh_hz.x * 0.707, 0.707, sh_hz.y * 0.707), sun_d), 0.0).rgb;
            let raw_o = textureSampleLevel(rr_atmo_view, rr_sky_samp, at_view_uv(vec3<f32>(-sh_hz.x * 0.707, 0.707, -sh_hz.y * 0.707), sun_d), 0.0).rgb;
            let raw_mean = max(lk_luma(raw_zen * 0.36 + (raw_s + raw_o) * 0.32), 1e-6);
            let sh_up = lk_luma(rt_sh(vec3<f32>(0.0, 1.0, 0.0)) / LK_PI);
            phys_sky = at_spectral(raw_dir * (sh_up / raw_mean), 1.0) * env_i;
        }
        sky = mix(sky, phys_sky, phys);
    }
// sf:CINEMATIC_REFLECTIONS-
    let day_c = smoothstep(0.05, 0.24, look.sun.y);
    if (day_c > 0.001) {
        // Preserve bright clear-day San Francisco azure brilliance in low-F0 storefront & window glass
        // reflections without altering golden-hour (`sun.y <= 0.05`) or night photometry.
        var az_w = day_c * 0.72;
// sf:OPTICS_PBR_ALL&!CINEMATIC_REFLECTIONS+
        let ov_rr = clamp(max(look.wx.x, smoothstep(0.45, 0.92, rr.sky_weather.y)), 0.0, 1.0);
        az_w = az_w * (1.0 - ov_rr);
// sf:CINEMATIC_REFLECTIONS-
        sky = sky * mix(vec3<f32>(1.0), vec3<f32>(1.02, 1.14, 1.32), az_w);
// sf:OPTICS_PBR_ALL&!CINEMATIC_REFLECTIONS+
        if (ov_rr > 0.05) {
            // Under overcast/rain, match RT sky misses to neutral rainy cloud deck instead of cyan sky blobs.
            let ov_lum = lk_luma(sky);
            sky = mix(sky, vec3<f32>(0.94, 0.97, 1.02) * ov_lum, ov_rr * 0.82 * day_c);
        }
// sf:CINEMATIC_REFLECTIONS-
    }
// sf:end
    if (rr.sky_flags.x > 0.5 && look.sun.y > -0.06) {
        let mip = clamp((rough - 0.03) * 5.0, 0.0, 3.0);
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS+
        let cl_up = up;
// sf:CINEMATIC_REFLECTIONS&WAVE_OPTICS-
        let cl_up = normalize(vec3<f32>(up.x, clamp(up.y + lift * 0.90, 0.055, 0.995), up.z));
// sf:end
        let cr = textureSampleLevel(rr_cloud_refl, rr_sky_samp, rr_hemi_oct(cl_up), mip);
        let cloud_env = mix(env_i, 1.0, phys);
// sf:CINEMATIC_REFLECTIONS+
        let comp = sky * (1.0 - clamp(cr.a, 0.0, 1.0)) + max(cr.rgb, vec3f(0.0)) * cloud_env;
// sf:CINEMATIC_REFLECTIONS-
        let comp = sky * (1.0 - clamp(cr.a, 0.0, 1.0)) + max(cr.rgb, vec3<f32>(0.0)) * (1.14 * cloud_env);
// sf:end
        let base_l = lk_luma(sky);
        let comp_l = lk_luma(comp);
        sky = comp * min(1.0, (base_l * 6.5 + 1e-4) / max(comp_l, 1e-6));
    }
    if (look.sun.y > -0.02) {
        let cs = max(dot(sky_up, look.sun.xyz), 0.0);
// sf:CINEMATIC_REFLECTIONS+
        // The LUT already includes the solar aureole. Direct highlights
        // belong to the surface BRDF. Retain the analytic fallback at dusk.
        let beam = rr.sky_flags.z * smoothstep(-0.02, 0.08, look.sun.y) * (1.0 - phys);
// sf:CINEMATIC_REFLECTIONS-
        let beam = rr.sky_flags.z * smoothstep(-0.02, 0.08, look.sun.y);
// sf:end
        let corona = (pow(cs, 16.0) * 0.24 + pow(cs, 84.0) * 0.72) * beam * (1.0 - clamp(rough * 2.2, 0.0, 0.85));
        sky = sky + look.key.xyz * (corona * 0.08);
        // Gentle golden-hour Mie shoulder so low-sun forward sky reflections never blow out.
        let low_sun = (1.0 - smoothstep(0.10, 0.26, look.sun.y)) * smoothstep(0.0, 0.05, look.sun.y);
        if (low_sun > 0.001 && cs > 0.25) {
            let sky_cap = 0.65 / max(look.key.w, 0.05);
            let sl = lk_luma(sky);
            if (sl > sky_cap) {
                let comp_s = sky_cap * (1.0 + 0.18 * log(sl / sky_cap)) / max(sl, 1e-5);
                sky = mix(sky, sky * comp_s, low_sun * smoothstep(0.25, 0.72, cs));
            }
        }
    }
    let night_w = 1.0 - smoothstep(-0.08, 0.02, look.sun.y);
// sf:SOURCE_LIGHTING-
    if (night_w > 0.01) {
        // Preserve deep midnight-indigo night sky reflections in RT glass/wet streets
        // (avoiding flat grey/brown sky fallback when night sky LUT attenuates).
        let inv_ex = 1.0 / max(look.key.w, 0.22);
        let indigo_n = vec3<f32>(0.010, 0.023, 0.068) * (0.42 + 0.58 * smoothstep(0.0, 0.65, up.y)) * env_i * inv_ex;
        sky = mix(sky, max(sky * vec3<f32>(0.85, 0.94, 1.18), indigo_n), night_w * 0.85);
    }
// sf:end
    if (l.y >= 0.03) {
        return sky;
    }
    var below = rt_sh(l) / LK_PI;
    if (lk_regional_view()) {
        // Match aaa_building_env during regional warm-up and fade. The
        // G-buffer environment gain already includes physical daylight.
        below = below * env_i;
    } else {
        let below_env = mix(env_i, 1.0, phys);
        below = below * below_env * mix(vec3<f32>(0.62, 0.68, 0.76), vec3<f32>(0.42, 0.56, 0.88), night_w);
    }
    return mix(below, sky, smoothstep(-0.04, 0.03, l.y));
}

// 5-step max-pooled citywide 2.5D skyline heightfield march BEYOND the BVH reach (`start_m`)
// so iconic SF towers & hills >380-420 m away hand off seamlessly from 3D BVH geometry.
// Returns vec3(hit_coverage, sunlit_hint, hit_dist_m).
fn rr_skyline_far_hit(world: vec3<f32>, r: vec3<f32>, start_m: f32) -> vec3<f32> {
    let inv_ext = look.lx[15].z;
    if (inv_ext <= 0.0) {
        return vec3<f32>(0.0, 0.0, 1e6);
    }
    let max_y = look.lx[15].w;
    if (r.y > 0.72 || (world.y >= max_y - 2.0 && r.y >= 0.0)) {
        return vec3<f32>(0.0, 0.0, 1e6);
    }
    let rh = length(r.xz);
    if (rh < 0.05) {
        return vec3<f32>(0.0, 0.0, 1e6);
    }
    let dir = r.xz / rh;
    let slope = r.y / rh;
    let origin_xz = look.lx[15].xy;
    var d = max(start_m, 260.0);
    var mip = 1.2;
    var hit = 0.0;
    var hint = 0.0;
    var hit_d = 1e6;
    for (var i = 0; i < 5; i = i + 1) {
        let ray_y = world.y + d * slope;
        if (ray_y > max_y + 4.0) {
            break;
        }
        let uv = (world.xz + dir * d - origin_xz) * inv_ext;
        if (any(uv <= vec2<f32>(0.001)) || any(uv >= vec2<f32>(0.999))) {
            break;
        }
        let s = textureSampleLevel(rr_skyline_field, rr_sky_samp, uv, mip);
        let h = s.r;
        // Skip open Bay/Ocean surface so downward waterfront rays fall through to analytic water.
        let is_water = h <= 4.0 && s.g > 0.85;
        if (!is_water) {
            let pen = max(d * 0.035, 4.0);
            let step_hit = smoothstep(0.0, pen, h - ray_y);
            if (step_hit > 0.01) {
                let dist_w = 1.0 - 0.28 * smoothstep(1400.0, 4200.0, d);
                let eff = step_hit * dist_w;
                if (eff > hit) {
                    hit = eff;
                    let rel_h = clamp(1.0 - max(h - ray_y, 0.0) / max(h, 28.0), 0.0, 1.0);
                    hint = clamp(0.55 * rel_h + 0.45 * s.g, 0.0, 1.0);
                    hit_d = d;
                }
            }
            if (hit >= 0.96) {
                break;
            }
        }
        d = d * 1.92;
        mip = min(mip + 0.65, 3.6);
    }
    return vec3<f32>(clamp(hit, 0.0, 1.0), hint, hit_d);
}

// Unified miss resolver shared by half-res `rr_trace` and full-res `rr_trace_glass`:
// evaluates physical sky + live volumetric clouds + >380m SF skyline heightfield handoff +
// shore-masked analytic SF Bay / Pacific water plane beyond BVH reach. Returns vec4(radiance, effective_t).
fn rr_eval_miss(world: vec3<f32>, n: vec3<f32>, o: vec3<f32>, l: vec3<f32>, rough: f32, env_i: f32) -> vec4<f32> {
// sf:INTERIOR_PBR&!ENCLOSED_LIGHT+
    if (l.y < 0.0 && rt_in_interior_enclosure(world) > 0.5) {
        return vec4<f32>(rt_interior_miss_radiance(), rr.fwd.w);
    }
// sf:end
// sf:INTERIOR_VOLUMES_ALL&!ENCLOSED_LIGHT+
    let iv_m = rt_iv_eval(world);
    if (iv_m.seal_sky > 0.5) {
        return vec4<f32>(iv_m.ambient * 0.45, rr.fwd.w);
    }
// sf:INTERIOR_VOLUMES_ALL&!ENCLOSED_LIGHT&HOUSE_CYCLES_PBR_ALL+
    if (iv_m.seal_sky > 0.05) {
        let hc_miss_sky = rr_miss_sky(l, rough, env_i);
        return vec4<f32>(mix(hc_miss_sky, iv_m.ambient * 0.45, smoothstep(0.05, 0.45, iv_m.seal_sky)), rr.fwd.w);
    }
// sf:end
// sf:ENCLOSED_LIGHT+
    let escape = rt_escape(world);
    if (escape.a <= 0.) { return vec4f(escape.rgb, rr.fwd.w); }
// sf:end
    var rad = rr_miss_sky(l, rough, env_i);
    var t = rr.fwd.w;
    // Neither the skyline nor the analytic sea describes a regional cut.
    var far = vec3f(0.);
    var fw = vec4f(0.);
    if (!lk_regional_view()) {
        far = rr_skyline_far_hit(world, l, rr.fwd.w * 0.78);
        fw = rt_eval_far_water(o, l, rr.fwd.w * 0.95, rr.fwd.w * 5.0, env_i);
    }
    var sea_d = 1e6;
    if (fw.a > 0.0) {
        sea_d = fw.a;
        let sea_w = 1.0 - smoothstep(rr.fwd.w * 2.5, rr.fwd.w * 5.0, fw.a);
        rad = mix(rad, fw.rgb, sea_w);
        t = min(fw.a, rr.fwd.w);
    }
    if (far.x > 0.01 && far.z < sea_d) {
        var sky_up = rad;
        if (l.y < 0.03) {
            sky_up = rr_miss_sky(normalize(vec3<f32>(l.x, max(l.y, 0.015), l.z) + vec3<f32>(1e-5, 0.0, 0.0)), rough, env_i);
        }
        let day_w = smoothstep(-0.02, 0.10, look.sun.y);
        let night_w = 1.0 - day_w;
        let r_hz = normalize(l.xz + vec2<f32>(1e-5, 0.0));
        let sun_hz = normalize(look.sun.xz + vec2<f32>(1e-5, 0.0));
        let face_sun = smoothstep(-0.22, 0.72, dot(-r_hz, sun_hz)) * day_w * rr.sky_flags.z;
        let sky_l = lk_luma(sky_up);
        let dark_bldg = vec3<f32>(0.045, 0.068, 0.105) * sky_l + sky_up * (0.085 + 0.145 * far.y);
        let warm_bldg = look.key.xyz * vec3<f32>(0.22, 0.19, 0.155) * (0.30 + 0.70 * far.y) * face_sun;
        var bldg_refl = dark_bldg + warm_bldg;
// sf:SOURCE_LIGHTING-
        if (night_w > 0.02) {
            let win_h = fract(sin(dot(floor(l.xz * 34.0 + l.y * 24.0), vec2<f32>(12.9898, 78.233))) * 43758.5453);
            let win_col = mix(vec3<f32>(1.12, 0.70, 0.30), vec3<f32>(0.70, 0.90, 1.24), step(0.48, fract(win_h * 7.3)));
            let inv_ex = 1.0 / max(look.key.w, 0.22);
            bldg_refl = bldg_refl + win_col * (0.14 * inv_ex * (0.25 + 0.75 * win_h) * night_w);
        }
// sf:end
        // Soft aerial haze into horizon sky so far towers >1.5 km sit naturally in SF atmosphere.
        let haze = clamp(1.0 - exp(-far.z / 3600.0), 0.0, 0.68);
        bldg_refl = mix(bldg_refl, sky_up, haze);
        let refl_w = far.x * mix(0.95, 0.72, smoothstep(0.02, 0.25, rough));
        rad = mix(rad, bldg_refl, refl_w);
        t = min(t, min(far.z, rr.fwd.w));
    }
// sf:ENCLOSED_LIGHT+
    rad = escape.rgb + rad * escape.a;
// sf:end
    return vec4<f32>(rad, t);
}

// sf:TRACED_WINDOWS+
// (`--traced-windows`) A window the glass's mirror ray meets on another facade (`RT_F_GLASS` on a
// `RT_HF_FACADE` hit), in place of rt_scene.wgsl's secondary glass (dark glass under the open
// sky's gradient, which made a shop front across the street a flat sunset band, and by night a
// 3 m hash of flat lit tiles): what a pane is, its own reflection of the street it faces over
// the room behind it (a sealed unit's two faces, F0 0.04 each, Schlick; the room takes what the
// faces do not reflect). By day the reflection is traced once more near (WG_HIT_NEAR; past it,
// the sky it would mostly reach), by night it is the sky's. The room, by the room (a 3.1 m bay
// of a 3.4 m storey on its wall plane), not by the pane:
//  * by day a daylight factor of 3-11 % on 0.30 albedo (INFERRED from daylight-factor practice
//    for side-lit rooms), a third with a blind or curtain drawn to its own height (a light
//    fabric at the glass, lit by the window's own light), some ceiling lights on, shops at the
//    street lit;
//  * by night (the rooms' own dusk, `look.rooms_env.x`) floors lit in runs of rooms (a tenant,
//    a household's rooms), not a hash of panes, by the rooms' occupancy (`rooms_env.y`, the
//    offices' share `rooms_work.x`); each lit room over ~2.3 stops and 2700-4000 K by roll,
//    brighter toward its ceiling, a drawn curtain a warm glow; shops at the street mostly lit.
const WG_HIT_NEAR: f32 = 110.0;
const WG_HIT_FAR: f32 = 150.0;
const WG_STOREY_M: f32 = 3.4;
const WG_ROOM_M: f32 = 3.1;
// a lit room's radiance at the screen's white (x 1 / exposure), its spread in stops round it
const WG_NIGHT_ROOM: f32 = 0.34;
const WG_NIGHT_SHOP: f32 = 0.55;
// (`rr_trace_glass`) how far in front of a pane its own building's outer plane may stand and be
// passed (an arcade's depth, a set-back shop front's: 1-3.5 m, INFERRED), and the hits never passed
// (people, trees, cars, lamps, signs, water: what stands in front of a shop front is seen)
const WG_SHELL_M: f32 = 3.5;
const WG_KEEP_HITS: u32 = RT_HF_PERSON | RT_HF_FOLIAGE | RT_HF_CAR_PAINT | RT_HF_HEADLIGHT | RT_HF_TAILLIGHT | RT_HF_LAMP_GLOW | RT_HF_WATER | RT_HF_NEON_SIGN;

fn wg_hash3(c: vec3<f32>) -> f32 {
    return fract(sin(dot(c, vec3<f32>(12.9898, 78.233, 37.719))) * 43758.5453);
}

// a lamp's colour as the street sees it (3000 K white): 2700 K, 3000 K, 3500 K, 4000 K fluorescent
fn wg_lamp(roll: f32) -> vec3<f32> {
    if (roll < 0.36) {
        return vec3<f32>(1.08, 0.84, 0.60);
    } else if (roll < 0.66) {
        return vec3<f32>(1.04, 0.90, 0.72);
    } else if (roll < 0.86) {
        return vec3<f32>(1.0, 0.95, 0.84);
    }
    return vec3<f32>(0.93, 0.99, 0.96);
}

fn wg_window_hit(h: RtHit, o: vec3<f32>, d: vec3<f32>, rad_rig: vec3<f32>, env_i: f32) -> vec3<f32> {
    if ((h.flags & RT_F_GLASS) == 0u || (h.flags & RT_HF_FACADE) == 0u) {
        return rad_rig;
    }
    let day = smoothstep(-0.02, 0.10, look.sun.y);
    let n = h.n;
    let p = o + d * h.t;
    let nv = clamp(dot(n, -d), 0.0, 1.0);
    let ground = look.cam_pos.y - 1.7;
    let y_g = p.y - ground;
    // a shop's or a home's clear glass low down (F0 0.04 a face), an office tower's coated glass high
    // up (F0 ~0.14, as look_light.wgsl weighs the tower's own panes: reflective low-E, INFERRED)
    let f0 = mix(0.04, 0.14, smoothstep(9.0, 24.0, y_g));
    let r1 = glass_schlick(f0, nv, 5.0);
    let fr = glass_igu(r1);
    // the pane's reflection: the street it faces, traced once more near by day, its sky (partly
    // hidden by the street's far side) past the reach and by night
    let gr = reflect(d, n);
    let far_w = max(smoothstep(WG_HIT_NEAR, WG_HIT_FAR, h.t), 1.0 - day);
    var refl = rr_miss_sky(gr, 0.06, env_i) * mix(0.55, 1.0, smoothstep(0.0, 0.35, gr.y));
// sf:TRACED_WINDOWS&ENCLOSED_LIGHT+
    let window_escape = rt_escape(p);
    refl = window_escape.rgb + refl * window_escape.a;
// sf:TRACED_WINDOWS+
    if (far_w < 1.0) {
        let o2 = p + n * 0.06;
        let h2 = rt_hit(o2, gr, 0.04, WG_HIT_FAR);
        var near_r: vec3<f32>;
        if (h2.hit) {
// sf:TRACED_WINDOWS&!RT_REFINE+
            near_r = rt_hit_light_ex(h2, o2, gr, rr.params.z, 2.0 * rr.fwd.w, false);
// sf:TRACED_WINDOWS&RT_REFINE+
            near_r = rt_hit_light_ex(h2, o2, gr, rr.params.z, 2.0 * rr.fwd.w, 1.0, false);
// sf:TRACED_WINDOWS+
        } else {
            near_r = rr_miss_sky(gr, 0.06, env_i);
            // the sun in the pane, where the street lets the pane see it: a glint
            let cs = max(dot(gr, look.key_dir.xyz), 0.0);
            near_r = near_r + look.key.xyz * (pow(cs, 320.0) * 2.5 * day * rr.sky_flags.z);
// sf:TRACED_WINDOWS&ENCLOSED_LIGHT+
            near_r = window_escape.rgb + near_r * window_escape.a;
// sf:TRACED_WINDOWS+
        }
        refl = mix(near_r, refl, far_w);
    }
// sf:TRACED_WINDOWS&SOURCE_LIGHTING+
    // The previous hit already evaluated the source list, visibility and
    // emitted radiance. Replace only the pane's reflected lobe here.
    return refl * fr + rad_rig * (1.0 - fr);
// sf:TRACED_WINDOWS&!SOURCE_LIGHTING+
    // the room behind, by the room
    let t_h = normalize(vec3<f32>(-n.z, 0.0, n.x) + vec3<f32>(1e-5, 0.0, 0.0));
    let plane = floor(dot(p.xz, n.xz) * 0.25);
    let bay = floor(dot(p, t_h) / WG_ROOM_M);
    let storey = floor(y_g / WG_STOREY_M);
    let rh = wg_hash3(vec3<f32>(bay, storey, plane));
    let fy = fract(y_g / WG_STOREY_M);
    let street = abs(y_g) < 4.6;
    let inv_ex = 1.0 / max(look.key.w, 0.15);
    let drawn = fract(rh * 7.13) < 0.33;
    let drop = mix(0.20, 0.95, fract(rh * 53.1));
    let covered = !street && drawn && fy > 1.0 - drop;
    var room = vec3<f32>(0.0);
    if (day > 0.0) {
        let e_face = rt_rig_irradiance(n) * rr.params.z + look.key.xyz * (max(dot(n, look.key_dir.xyz), 0.0) * 0.5);
        let df = mix(0.03, 0.11, fract(rh * 13.7));
        var r_day = e_face * (0.30 / LK_PI) * df * mix(0.70, 1.15, fy);
        if (street) {
            // a shop or lobby at the street: lit, warm, its displays and counters
            let lit = select(0.25, 1.0, fract(rh * 7.13) < 0.85);
            r_day = r_day + vec3<f32>(1.0, 0.86, 0.68) * ((0.06 + 0.10 * fract(rh * 29.3)) * lit * inv_ex);
        } else if (covered) {
            // a blind or curtain down from the head, a light fabric at the glass
            let fabric = mix(vec3<f32>(0.62, 0.60, 0.56), vec3<f32>(0.55, 0.48, 0.40), step(0.6, fract(rh * 61.7)));
            r_day = e_face * fabric * (0.42 / LK_PI);
        } else if (fract(rh * 29.3) < 0.38) {
            // a room's ceiling lights on: a little brighter and cooler toward the ceiling
            r_day = r_day + vec3<f32>(0.96, 0.98, 1.0) * ((0.025 + 0.035 * fract(rh * 41.9)) * inv_ex * mix(0.6, 1.0, fy));
        }
        room = r_day * day;
    }
    let dusk = clamp(look.rooms_env.x, 0.0, 1.0) * (1.0 - day * 0.85);
    if (dusk > 0.0) {
        // lit in runs: a run of 2-5 rooms along the storey is a tenant or a household, on or off together
        let run_m = WG_ROOM_M * mix(2.0, 5.0, wg_hash3(vec3<f32>(storey, plane, 3.7)));
        let run = floor((dot(p, t_h) + 17.0 * wg_hash3(vec3<f32>(plane, storey, 9.1))) / run_m);
        let run_h = wg_hash3(vec3<f32>(run, storey, plane + 0.5));
        let share = mix(0.28, 0.62, max(clamp(look.rooms_env.y, 0.0, 1.0) * 0.6, clamp(look.rooms_work.x, 0.0, 1.0)));
        let run_on = run_h < share;
        let lit = select(select(fract(rh * 17.9) < 0.07, fract(rh * 17.9) < 0.88, run_on), fract(rh * 17.9) < max(clamp(look.rooms_env.z, 0.0, 1.0), 0.70), street);
        if (lit) {
            let ev = mix(-1.4, 0.9, fract(rh * 23.3)) + mix(-0.3, 0.3, fract(run_h * 11.1));
            var lum = select(WG_NIGHT_ROOM, WG_NIGHT_SHOP, street) * exp2(ev) * mix(0.65, 1.25, fy * fy);
            var col = wg_lamp(select(fract(run_h * 5.3), fract(rh * 5.3), street));
            if (covered) {
                // a drawn curtain or blind glows warm and even
                lum = select(WG_NIGHT_ROOM, WG_NIGHT_SHOP, street) * exp2(ev) * 0.55;
                col = col * vec3<f32>(1.04, 0.92, 0.78);
            }
            room = room + col * (lum * inv_ex * dusk);
        } else {
            room = room + vec3<f32>(0.006, 0.007, 0.009) * (inv_ex * dusk);
        }
    }
    return refl * fr + room * (1.0 - fr);
// sf:TRACED_WINDOWS+
}
// sf:end

// Hybrid Hi-Z screen-space reflection for calm water & wet puddles (`n.y > 0.55 && rough <= 0.22`):
// marches the previous resolved frame's Hi-Z depth pyramid (`rr_prev_hdr` levels 1..7 `.a`) so
// on-screen branching trees, lacy leaves, shoreline bushes, ducks, bridges, Conservatory palms, and
// *Victoria* lily pads reflect with exact 1:1 raster fidelity, while fading seamlessly into hardware
// RT at screen borders, sky gaps, and off-screen treetops.
struct RrSsrHit {
    col: vec3<f32>,
    w: f32,
    t: f32,
};

fn rr_ssr_water(world: vec3<f32>, r: vec3<f32>, rough: f32, reach_m: f32) -> RrSsrHit {
    let miss = RrSsrHit(vec3<f32>(0.0), 0.0, rr.fwd.w);
    if (rr.prev_cam.w < 0.5 || textureNumLevels(rr_prev_hdr) <= 2u || r.y < -0.02 || r.y > 0.88) {
        return miss;
    }
    let d0 = dot(world - rr.prev_cam.xyz, rr.prev_fwd.xyz);
    let dr = dot(r, rr.prev_fwd.xyz);
    var reach = reach_m;
    if (dr < -1e-4) {
        reach = min(reach, (0.45 - d0) / dr);
    }
    if (reach < 0.25 || d0 < 0.35) {
        return miss;
    }
    let c0 = rr.prev_vp * vec4<f32>(world, 1.0);
    let c1 = rr.prev_vp * vec4<f32>(world + r * reach, 1.0);
    if (c0.w <= 1e-3 || c1.w <= 1e-3) {
        return miss;
    }
    let dims = vec2<f32>(textureDimensions(rr_prev_hdr, 1));
    let k0 = 1.0 / c0.w;
    let k1 = 1.0 / c1.w;
    let q0 = d0 * k0;
    let q1 = (d0 + dr * reach) * k1;
    let s0 = vec2<f32>(c0.x * k0 * 0.5 + 0.5, 0.5 - c0.y * k0 * 0.5) * dims;
    let s1 = vec2<f32>(c1.x * k1 * 0.5 + 0.5, 0.5 - c1.y * k1 * 0.5) * dims;
    let ds = s1 - s0;
    var f_end = 1.0;
    if (s1.x < 0.0) { f_end = min(f_end, -s0.x / ds.x); }
    if (s1.x > dims.x) { f_end = min(f_end, (dims.x - s0.x) / ds.x); }
    if (s1.y < 0.0) { f_end = min(f_end, -s0.y / ds.y); }
    if (s1.y > dims.y) { f_end = min(f_end, (dims.y - s0.y) / ds.y); }
    let len = length(ds);
    var start_px = 1.75;
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
    // Only lake rays travelling away from the eye have a monotonically
    // increasing depth and a known horizontal surface. A distant bank can
    // occupy the very next depth cell. Test the plane instead of skipping it.
    let bank_ray = reach_m > min(rr.fwd.w, 165.0) && dr > 1e-4;
    if (bank_ray) { start_px = 0.25; }
// sf:end
    if (len * max(f_end, 0.0) < start_px + 0.25) {
        return miss;
    }
    let l_top = min(5, i32(textureNumLevels(rr_prev_hdr)) - 2);
    let inv = vec2<f32>(select(1e30, 1.0 / ds.x, abs(ds.x) > 1e-6), select(1e30, 1.0 / ds.y, abs(ds.y) > 1e-6));
    let toward = select(vec2<f32>(0.0), vec2<f32>(1.0), ds > vec2<f32>(0.0));
    let nudge = 1e-3 / len;
    var f = start_px / len;
    var lvl = 0;
    var f_prev = f;
    var f_hit = -1.0;
    var hit_gap = 0.0;
    var hit_thick = 1.0;
    for (var i = 0; i < 44; i = i + 1) {
        if (f >= f_end) {
            break;
        }
        let cs = exp2(f32(lvl));
        let cell = floor((s0 + ds * f) / cs);
        let tb = ((cell + toward) * cs - s0) * inv;
        let f_out = min(max(min(tb.x, tb.y), f), f_end);
        let za = mix(q0, q1, f) / mix(k0, k1, f);
        let zb = mix(q0, q1, f_out) / mix(k0, k1, f_out);
        let hiz_max = max(vec2<i32>(textureDimensions(rr_prev_hdr, lvl + 1)) - 1, vec2<i32>(0));
        let z = textureLoad(rr_prev_hdr, clamp(vec2<i32>(cell), vec2<i32>(0), hiz_max), lvl + 1).a;
        let bias = 0.035 + 0.008 * z;
        if (max(za, zb) <= z + bias) {
            f = f_out + nudge;
            lvl = min(lvl + 1, l_top);
            continue;
        }
        if (lvl > 0) {
            lvl = lvl - 1;
            continue;
        }
        // `sky_reflect.wgsl` stores sky/empty Hi-Z depth as `RP_FAR_M = 65000.0` (f16 max 65504).
        let solid = z > 0.25 && z < 60000.0;
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
        if (bank_ray) {
            // AO samples the top-left full-resolution pixel of each 2x2
            // cell. A cell midpoint can put the lake itself above the
            // surface by tens of centimetres at grazing angles. Undo the
            // RP_NEAR_ROUND bias and allow for half-float depth.
            let sample_uv = (2.0 * cell + 0.5) / vec2f(rr.size.zw);
            let depth = z / 0.998;
            let plane = world.y - rr.prev_cam.y;
            let rise = depth * dot(rr.prev_height.xyz, vec3f(sample_uv, 1.0)) - plane;
            let tolerance = 0.003 + abs(plane) * 0.0006;
            let gap = za - depth;
            let thick = 0.85 + 0.095 * depth + (zb - za);
            if (solid && rise > tolerance && depth > d0 && gap < thick) {
                // Within this cell depth is constant. Solve z(t)=depth
                // exactly in view space, then project back to the traversed
                // interval. This replaces the three search taps and reload.
                let t = min((depth - d0) / dr, reach);
                let hit = t * k0 / (t * k0 + (reach - t) * k1);
                let sp = s0 + ds * clamp(hit, f, f_out);
                let edge = min(sp, dims - sp);
                let exy = smoothstep(vec2f(0.0), vec2f(2.0), edge);
                let w = exy.x * exy.y * (1.0 - smoothstep(0.68 * thick, thick, gap));
                let col = max(textureSampleLevel(rr_prev_hdr, rr_sky_samp, sp / dims, 0.0).rgb, vec3f(0.0));
                if (any(col != col)) { return miss; }
                return RrSsrHit(col, w, clamp(t, 0.1, rr.fwd.w));
            }
            f = f_out + nudge;
            lvl = min(1, l_top);
            continue;
        }
// sf:end
        let f_mid = 0.5 * (f + f_out);
        let k_mid = mix(k0, k1, f_mid);
        let ray_t = reach * k1 * f_mid / max(k_mid, 1e-6);
        let ray_z = mix(q0, q1, f_mid) / max(k_mid, 1e-6);
        let p_ray = world + r * ray_t;
        // Reject self-reflection of the water plane itself while preserving floating lily pads & ducks.
        // Reject low foreground cattails/reeds closer to the camera than the water pixel, while
        // permitting elevated overhanging structures (bridge arches, piers, canopy) directly above
        // water pixels beneath the span so no ruler-straight SSR drop-out strip appears under arches.
        let surf_y = rr.prev_cam.y + (p_ray.y - rr.prev_cam.y) * (z / max(ray_z, 1e-3));
        let above = surf_y > world.y + 0.035;
        let elev_w = smoothstep(0.45, 1.05, surf_y - world.y);
        let high_arch = smoothstep(1.15, 2.20, surf_y - world.y);
        let fg_margin = 0.15 + 3.2 * elev_w + 10.5 * high_arch;
        let not_fg = z > d0 - fg_margin || dr < 0.0;
        let thick = 0.85 + 0.095 * z + abs(zb - za) + max(d0 - z, 0.0) * (0.85 * elev_w + 0.35 * high_arch);
        let gap = min(za, zb) - z;
        if (solid && above && not_fg && gap < thick) {
            f_prev = f;
            f_hit = f_out;
            hit_gap = max(gap, 0.0);
            hit_thick = thick;
            break;
        }
        f = f_out + nudge;
        lvl = min(1, l_top);
    }
    if (f_hit < 0.0) {
        return miss;
    }
    let hiz0_max = max(vec2<i32>(dims) - 1, vec2<i32>(0));
    var lo = f_prev;
    var hi = f_hit;
    for (var j = 0; j < 3; j = j + 1) {
        let mid = 0.5 * (lo + hi);
        let zm = mix(q0, q1, mid) / mix(k0, k1, mid);
        let zp = textureLoad(rr_prev_hdr, clamp(vec2<i32>(s0 + ds * mid), vec2<i32>(0), hiz0_max), 1).a;
        if (zp > 0.25 && zp < 60000.0 && zm > zp + 0.03) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let f_best = hi;
    let sp = s0 + ds * f_best;
    let uv = sp / dims;
    if (any(uv <= vec2<f32>(0.0)) || any(uv >= vec2<f32>(1.0))) {
        return miss;
    }
    let z_best = textureLoad(rr_prev_hdr, clamp(vec2<i32>(sp), vec2<i32>(0), hiz0_max), 1).a;
    if (z_best <= 0.25 || z_best >= 60000.0) {
        return miss;
    }
    let k_best = mix(k0, k1, f_best);
    let t_best = reach * k1 * f_best / max(k_best, 1e-6);
    let ray_z_best = mix(q0, q1, f_best) / max(k_best, 1e-6);
    let p_best = world + r * t_best;
    let surf_y_best = rr.prev_cam.y + (p_best.y - rr.prev_cam.y) * (z_best / max(ray_z_best, 1e-3));
    if (surf_y_best <= world.y + 0.030) {
        return miss;
    }
    var mip = clamp((rough - 0.02) * 10.0, 0.0, 1.8);
    var fade = vec3f(0.035, 0.065, 0.035);
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
    // The long lake ray already has a spatial lobe in rr_lake_lobe.
    // At the viewport boundary retain the two depth texels required
    // for the hit refinement on both axes, including a high tree line.
    if (reach_m > min(rr.fwd.w, 165.0)) {
        mip = 0.0;
        fade = 2.0 / dims.xyy;
    }
// sf:end
    let col = max(textureSampleLevel(rr_prev_hdr, rr_sky_samp, uv, mip).rgb, vec3<f32>(0.0));
    if (any(col != col)) {
        return miss;
    }
    let ex = smoothstep(0.0, fade.x, min(uv.x, 1.0 - uv.x));
    let ey = smoothstep(0.0, fade.y, uv.y) * smoothstep(0.0, fade.z, 1.0 - uv.y);
    let tw = 1.0 - smoothstep(hit_thick * 0.68, hit_thick, hit_gap);
    let elev_best = smoothstep(0.45, 1.05, surf_y_best - world.y);
    let high_best = smoothstep(1.15, 2.20, surf_y_best - world.y);
    let fg_margin_best = 0.15 + 3.2 * elev_best + 10.5 * high_best;
    let fg_w = select(1.0, 1.0 - smoothstep(fg_margin_best * 0.58, fg_margin_best, max(d0 - z_best, 0.0)), dr >= 0.0 && z_best < d0);
    let w = ex * ey * tw * fg_w;
    return RrSsrHit(col, w, clamp(t_best, 0.1, rr.fwd.w));
}

// sf:HYBRID_REFLECT+
struct RrHybSsrHit {
    rad: vec3<f32>,
    w: f32,
    t: f32,
};

// Interleaved gradient noise (Jimenez 2014), 0..1.
fn rr_ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// (`--hybrid-reflect`) Unified textured SSR-first pre-pass in compute:
// 16 IGN-jittered stratified steps + 4 binary refinements against half-res `rr_ao_z`,
// roughness-driven vertical anisotropic glossy lobe filter on `rr_prev_hdr`, global
// dry-satin close-contact blur floor (`>= 0.24` on `rough >= 0.16`), and gentle glare
// soft-knee (`1.85 / exposure`). Returns `w >= 0.99` on confident on-screen hits so
// `rr_trace` skips BVH traversal entirely, fading smoothly into hardware RT on misses.
fn rr_hybrid_ssr(world: vec3<f32>, n: vec3<f32>, v: vec3<f32>, vd: f32, rough: f32, hp: vec2<i32>) -> RrHybSsrHit {
    let miss = RrHybSsrHit(vec3<f32>(0.0), 0.0, rr.fwd.w);
    if (look.ao_params.x < 0.5 || rr.prev_cam.w < 0.5) {
        return miss;
    }
// sf:HYBRID_REFLECT&!DRS+
    let z_dims = vec2<i32>(textureDimensions(rr_ao_z));
// sf:HYBRID_REFLECT&DRS+
    let z_dims = drs_ao_dims(textureDimensions(rr_ao_z));
// sf:HYBRID_REFLECT+
    let h_dims = vec2<i32>(textureDimensions(rr_prev_hdr));
    if (z_dims.x <= 1 || h_dims.x <= 1) {
        return miss;
    }
    let r = reflect(-v, n);
    // Rays pointing almost straight back behind the camera cannot be resolved from
    // front-facing screen depth; hand them off smoothly to hardware BVH RT.
    let back_w = 1.0 - smoothstep(0.70, 0.92, dot(r, v));
    if (back_w <= 1e-3) {
        return miss;
    }
    let fi = rr.cam.w % 64.0;
    let p_f = vec2<f32>(hp);
    let ign = fract(rr_ign(p_f) + fi * 0.61803399);
    let ign2 = fract(rr_ign(p_f + vec2<f32>(19.0, 7.0)) + fi * 0.75487767);
    let p_start = world + n * max(0.025, vd * 0.004);
    let t_min = max(0.08, vd * 0.012);
    let max_reach = clamp(vd * 3.5 + 18.0, 28.0, min(rr.fwd.w, 140.0));
    let z_dim_f = vec2<f32>(z_dims);
    var t_prev = 0.0;
    var hit_t = -1.0;
    for (var i = 0; i < 16; i = i + 1) {
        let u = (f32(i) + 0.08 + 0.84 * ign) / 16.0;
        let t = t_min + max_reach * (0.08 * u + 0.32 * u * u + 0.60 * u * u * u);
        let p = p_start + r * t;
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-3) {
            break;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            break;
        }
        let z = textureLoad(rr_ao_z, clamp(vec2<i32>(uv * z_dim_f), vec2<i32>(0), z_dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        let bias = 0.03 + 0.004 * z;
        let dt_step = max(t - t_prev, 0.15);
        let coarse_thick = max(1.2 + 0.08 * z, dt_step * 1.15);
        if (z > 0.0 && zr > z + bias && zr - z < coarse_thick) {
            hit_t = t;
            break;
        }
        t_prev = t;
    }
    if (hit_t < 0.0) {
        return miss;
    }
    var lo = t_prev;
    var hi = hit_t;
    for (var i = 0; i < 4; i = i + 1) {
        let mid = 0.5 * (lo + hi);
        let p = p_start + r * mid;
        let clip = look.ao_vp * vec4<f32>(p, 1.0);
        if (clip.w <= 1e-3) {
            lo = mid;
            continue;
        }
        let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
        if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0))) {
            lo = mid;
            continue;
        }
        let z = textureLoad(rr_ao_z, clamp(vec2<i32>(uv * z_dim_f), vec2<i32>(0), z_dims - 1), 0).r;
        let zr = dot(p - look.ao_cam.xyz, look.ao_fwd.xyz);
        if (z > 0.0 && zr > z) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let p_hit = p_start + r * hi;
    let clip_h = look.ao_vp * vec4<f32>(p_hit, 1.0);
    if (clip_h.w <= 1e-3) {
        return miss;
    }
    let uv_h = vec2<f32>(clip_h.x / clip_h.w * 0.5 + 0.5, 0.5 - clip_h.y / clip_h.w * 0.5);
    if (any(uv_h < vec2<f32>(0.0)) || any(uv_h > vec2<f32>(1.0))) {
        return miss;
    }
    let z_hit = textureLoad(rr_ao_z, clamp(vec2<i32>(uv_h * z_dim_f), vec2<i32>(0), z_dims - 1), 0).r;
    let zr_hit = dot(p_hit - look.ao_cam.xyz, look.ao_fwd.xyz);
    let dz_hit = zr_hit - z_hit;
    let thick = 0.55 + 0.05 * z_hit;
    let solid = select(0.0, 1.0 - smoothstep(thick, 2.0 * thick, dz_hit), z_hit > 0.0 && dz_hit > -0.18);
    if (solid <= 1e-3) {
        return miss;
    }
    let edge = smoothstep(0.0, 0.06, min(min(uv_h.x, 1.0 - uv_h.x), min(uv_h.y, 1.0 - uv_h.y)));
    let r_lo = smoothstep(0.095, 0.125, rough);
    let r_hi = 1.0 - smoothstep(0.48, 0.52, rough);
    let ssr_w = edge * solid * back_w * r_lo * r_hi;
    if (ssr_w <= 1e-3) {
        return miss;
    }
    // Global close-contact blur clamp: prevents dry satin stone/wood (`rough >= 0.16`) next to
    // glass balustrades, walls, or escalators from collapsing into razor-sharp water mirrors.
    let satin_w = smoothstep(0.12, 0.16, rough);
    var contact = hi / max(vd + hi, 1e-3);
    contact = max(contact, mix(0.04, 0.24, satin_w));
    // Roughness-driven vertical anisotropic glossy lobe on horizontal floors; balanced
    // isotropic blur on glossy vertical piers and walls.
    let is_horiz = n.y > 0.65;
    let nv = max(dot(n, v), 0.06);
    let a_along = select(
        clamp(rough * rough, 0.010, 0.14),
        max(rough * rough * mix(1.15, 1.55, satin_w), mix(0.012, 0.052, satin_w)),
        is_horiz,
    );
    let a_across = select(
        a_along,
        clamp(rough * rough * 0.95, 0.012, 0.115) * nv,
        is_horiz,
    );
    let res_f = max(vec2<f32>(rr.size.zw), vec2<f32>(1.0));
    let px_per_rad = select(res_f.y * 0.866, 1.0 / look.ao_params.y, look.ao_params.y > 1e-5);
    let sig_y_px = 1.1 * a_along * contact * px_per_rad;
    let sig_x_px = 1.1 * a_across * contact * px_per_rad;
    let lobe_y = clamp(sig_y_px / res_f.y, 0.0025, 0.055);
    let lobe_x = clamp(sig_x_px / res_f.x, 0.0008, 0.018);
    let top_mip = min(f32(max(textureNumLevels(rr_prev_hdr), 1u) - 1u), 4.0);
    let lod = select(0.0, clamp(log2(max(min(sig_x_px, 0.5 * sig_y_px), 0.5) / 0.8), 0.0, top_mip), top_mip > 0.5);
    let pad = (0.5 * exp2(ceil(lod))) / res_f;
    let uv_lo = min(pad, vec2<f32>(0.49));
    let uv_hi = max(vec2<f32>(1.0) - uv_lo, uv_lo);
    let sub_y = (ign2 - 0.5) * 0.22 * lobe_y;
    // 5-tap vertical + 2-tap gentle horizontal anisotropic glossy lobe filter.
    let c0 = max(textureSampleLevel(rr_prev_hdr, rr_ssr_samp, clamp(uv_h + vec2<f32>(0.0, sub_y), uv_lo, uv_hi), lod).rgb, vec3<f32>(0.0));
    let cv1 = max(textureSampleLevel(rr_prev_hdr, rr_ssr_samp, clamp(uv_h + vec2<f32>(0.0, sub_y - 0.5 * lobe_y), uv_lo, uv_hi), lod).rgb, vec3<f32>(0.0))
        + max(textureSampleLevel(rr_prev_hdr, rr_ssr_samp, clamp(uv_h + vec2<f32>(0.0, sub_y + 0.5 * lobe_y), uv_lo, uv_hi), lod).rgb, vec3<f32>(0.0));
    let cv2 = max(textureSampleLevel(rr_prev_hdr, rr_ssr_samp, clamp(uv_h + vec2<f32>(0.0, sub_y - lobe_y), uv_lo, uv_hi), lod).rgb, vec3<f32>(0.0))
        + max(textureSampleLevel(rr_prev_hdr, rr_ssr_samp, clamp(uv_h + vec2<f32>(0.0, sub_y + lobe_y), uv_lo, uv_hi), lod).rgb, vec3<f32>(0.0));
    let ch1 = max(textureSampleLevel(rr_prev_hdr, rr_ssr_samp, clamp(uv_h + vec2<f32>(-lobe_x, sub_y), uv_lo, uv_hi), lod).rgb, vec3<f32>(0.0))
        + max(textureSampleLevel(rr_prev_hdr, rr_ssr_samp, clamp(uv_h + vec2<f32>(lobe_x, sub_y), uv_lo, uv_hi), lod).rgb, vec3<f32>(0.0));
    var ssr_c = c0 * 0.28 + cv1 * 0.16 + cv2 * 0.09 + ch1 * 0.11;
    // Safety ceiling + gentle glare soft-knee (`1.85 / exposure`): vivid posters, neon,
    // and storefronts stay 1:1 linear while bright overhead louvers stay silky satin.
    let ssr_cap = 24.0 / max(look.key.w, 0.1);
    ssr_c = ssr_c * min(1.0, ssr_cap / max(lk_luma(ssr_c), 1e-4));
    let knee = 1.85 / max(look.key.w, 0.1);
    let cl = lk_luma(ssr_c);
    if (cl > knee) {
        ssr_c = ssr_c * ((knee + 0.48 * (cl - knee) / (1.0 + (cl - knee) / knee)) / max(cl, 1e-4));
    }
    return RrHybSsrHit(ssr_c, ssr_w, hi);
}
// sf:end

// ---------------------------------------------------------------------------
// Stage 1: trace. Writes rr_out_a (the reflected radiance, a the hit
// distance) and rr_out_b (normal, view depth; RR_NONE where nothing traced).
// ---------------------------------------------------------------------------

// sf:INTERIOR_PBR+
// (`--interior-pbr`) rt_scene.wgsl `rt_hit_light`: this pass is the reflections, not the diffuse light.
const RT_PASS_GI: bool = false;
// sf:end
// ro:on // (`--reflect-read-only`) Whether no pixel of this ray's own 2x2 block reads it: all
// ro:on // four are walls the composite gives the raster environment (rt_composite.wgsl
// ro:on // `rc_skip_refl`), and the ray's receiver is well inside the sealed volume (the
// ro:on // composite's test of it, `iv_eval`, is this one's twin).
// ro:on fn rr_read_only(px: vec2<i32>, lim: f32, seal: f32) -> bool {
// ro:on     if (rr.gates.x != 2u || seal <= 0.75) {
// ro:on         return false;
// ro:on     }
// ro:on     for (var k = 0; k < 4; k++) {
// ro:on         let p = min(px + vec2<i32>(k & 1, k >> 1), vec2<i32>(rr.size.zw) - 1);
// ro:on         let g = textureLoad(rr_gb_n, p, 0);
// ro:on         if (g.a < 0.5 || g.a >= RR_GLASS_ALPHA || normalize(g.xyz * 2.0 - 1.0).y >= 0.69
// ro:on             || textureLoad(rr_gb_c, p, 0).a < lim) {
// ro:on             return false;
// ro:on         }
// ro:on     }
// ro:on     return true;
// ro:on }

@compute @workgroup_size(8, 8)
fn rr_trace(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rr.size.x || gid.y >= rr.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    // lr:opaque textureStore(lr_write, hp, vec4f(0.));
    let px = min(hp * 2, vec2<i32>(rr.size.zw) - 1);
    let gn = textureLoad(rr_gb_n, px, 0);
    // (`--glass-rt`) Architectural glass (`gn.a >= RR_GLASS_ALPHA`) is traced at native full
    // resolution in `rr_trace_glass`; skip it here so glass never bleeds into rough mullions.
    if (gn.a < 0.25 || (rr.sky_flags.w > 0.5 && gn.a >= RR_GLASS_ALPHA)) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        textureStore(rr_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RR_NONE));
        return;
    }
    let gc = textureLoad(rr_gb_c, px, 0);
    var gd = textureLoad(rr_gb_d, px, 0);
    let c = rr_pos(px);
    let vd = dot(c.xyz, rr.fwd.xyz);
// sf:LAKE_REFLECTIONS-
    let rough = gc.a;
// sf:LAKE_REFLECTIONS+
    // The roughness sign identifies lake water for the deferred resolve.
    let rough = abs(gc.a);
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
    let lake_residual = gd.gb - 0.5;
    if (gc.a < 0.0) { gd = gd.rrra; }
// sf:end
    if (c.w <= 0.0 || vd >= rr.limits.y || rough > rr.limits.z || max(gd.r, max(gd.g, gd.b)) < 1e-3) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        textureStore(rr_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RR_NONE));
        return;
    }
    let v = normalize(-c.xyz);
    // N is a direct texel load. Read the regional sea radius before the
    // shared normalization discards it (planet/ground_receiver.wgsl).
    let raw_n = gn.xyz * 2.0 - 1.0;
    let sea = lk_regional_view() && rr_is_sea(raw_n);
    let world = c.xyz + rr.cam.xyz;
    var sea_up = vec3f(0., 1., 0.);
    if (sea) { sea_up = rr_sea_up(world.xz); }
    var n = normalize(raw_n);
    // lr:opaque let lumen_opaque = gc.a >= 0. && gn.a < RR_GLASS_ALPHA;
    // lr:opaque if (lumen_opaque && lr_trace_share(rough, rr.limits.z) <= 0.) {
    // lr:opaque     textureStore(rr_out_a, hp, vec4f(0.));
    // lr:opaque     textureStore(rr_out_b, hp, vec4f(0., 1., 0., RR_NONE));
    // lr:opaque     return;
    // lr:opaque }
    // Outdoor damp porous vertical concrete/masonry walls (`abs(n.y) < 0.82`, low dielectric
    // reflectance, wide GGX lobe `rough >= 0.34`): keep clean full-res physical sky + SSR + analytic
    // local-light specular instead of noisy 1-spp half-res wide-lobe BVH reflection rays.
    if (/* lr:legacy */ gc.a >= 0.34 && abs(n.y) < 0.82 && max(gd.r, max(gd.g, gd.b)) < 0.14) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        textureStore(rr_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RR_NONE));
        return;
    }
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
    if (gc.a < 0.0) {
        // Recover the XZ slope before reflecting. The Y component of a
        // shallow ripple often rounds all the way to one in RGB10A2.
        let lake_xz = (gn.xz * 2.0 - 1.0) + lake_residual * (2.0 / 1023.0);
        let lake_y = sign(n.y) * sqrt(max(0.0, 1.0 - dot(lake_xz, lake_xz)));
        n = vec3f(lake_xz.x, lake_y, lake_xz.y);
    }
// sf:end
    if (dot(n, v) < 0.0) {
        // A quantized grazing wave can face away. Flipping it would put
        // the origin bias under the opaque still-sea triangles.
        n = select(-n, sea_up, sea);
    }
    let bias_n = select(n, sea_up, sea);
    let r_mirror = reflect(-v, n);
    let mirror_visible = !sea || rr_above_sea(sea_up, r_mirror);
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
    // Interior honed marble/terrazzo floors narrow the VNDF lobe toward the mirror ray so 1 ray/texel
    // crisply resolves overhead fluorescent tubes, signs, and columns.
    var in_int_floor = false;
// sf:end
// sf:INTERIOR_PBR+
    in_int_floor = in_int_floor || (rt_in_interior_enclosure(c.xyz + rr.cam.xyz) > 0.5 && n.y > 0.85);
// sf:end
// sf:INTERIOR_VOLUMES_ALL+
    let iv_tr = rt_iv_eval(c.xyz + rr.cam.xyz);
// sf:INTERIOR_VOLUMES_ALL&!PHYSICAL_MATERIALS+
    // Vertical/sloped brushed or rough surfaces inside sky-sealed interiors (e.g. underground
    // brushed stainless elevator doors, portals & walls) keep smooth interior parallax cubemap
    // IBL instead of noisy 1-spp half-res BVH traces; horizontal honed floors (`n.y >= 0.70`)
    // and mirror-smooth surfaces (`rough < 0.10`) remain traced.
// sf:INTERIOR_VOLUMES_ALL&!HOUSE_CYCLES_PBR_ALL&!PHYSICAL_MATERIALS+
    if (/* lr:legacy */ iv_tr.seal_sky > 0.5 && n.y < 0.70 && rough >= 0.10) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        textureStore(rr_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RR_NONE));
        return;
    }
// sf:INTERIOR_VOLUMES_ALL&HOUSE_CYCLES_PBR_ALL+
    let hc_r_lim = select(0.10, 0.18, (c.y + rr.cam.y) >= 0.0);
    if (/* ro:wall */ gn.a >= 0.5 && iv_tr.seal_sky > 0.5 && n.y < 0.70 && rough >= hc_r_lim) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        textureStore(rr_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RR_NONE));
        return;
    }
// sf:INTERIOR_VOLUMES_ALL+
// sf:INTERIOR_VOLUMES_ALL&!HYBRID_REFLECT&!PHYSICAL_MATERIALS+
    // Underground honed station floors (`SF_STATION_PATINA`, `world.y < 0.0`) use full-res
    // textured SSR + local parallax corridor cubemap probes instead of untextured half-res BVH
    // traces so vivid UV0 gallery posters, procedural 3.55 m louvers, and bright halls reflect cleanly.
    if (/* lr:legacy */ SF_STATION_PATINA && iv_tr.seal_sky > 0.5 && rough >= 0.10 && (c.y + rr.cam.y) < 0.0) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        textureStore(rr_out_b, hp, vec4<f32>(0.0, 1.0, 0.0, RR_NONE));
        return;
    }
// sf:INTERIOR_VOLUMES_ALL+
    in_int_floor = in_int_floor || (iv_tr.seal_sky > 0.5 && n.y > 0.85);
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
    // Keep the eye or clothing lobe even on upward-facing surfaces.
    // Only the floor interpretation changes, never the enclosure itself.
    let is_person = gn.a < 0.5;
    in_int_floor = in_int_floor && !is_person;
    let trace_rough = mix(rough, rough * 0.45, select(0.0, 1.0 - smoothstep(0.10, 0.22, rough), in_int_floor));
// sf:end
// sf:HYBRID_REFLECT+
    // (`--hybrid-reflect`) Textured SSR first on every glossy/satin opaque surface globally;
    // skip hardware BVH traversal completely when SSR returns a confident on-screen hit.
    var hyb_ssr = RrHybSsrHit(vec3<f32>(0.0), 0.0, rr.fwd.w);
    if (/* lr:legacy */ mirror_visible && rough >= 0.10 && rough <= 0.52) {
        hyb_ssr = rr_hybrid_ssr(c.xyz + rr.cam.xyz, n, v, vd, rough, hp);
    }
    if (hyb_ssr.w >= 0.99) {
        var ssr_out = max(hyb_ssr.rad, vec3<f32>(0.0));
        if (any(ssr_out != ssr_out)) {
            ssr_out = vec3<f32>(0.0);
        }
        textureStore(rr_out_a, hp, vec4<f32>(ssr_out, hyb_ssr.t));
        textureStore(rr_out_b, hp, vec4<f32>(n, vd));
        return;
    }
// sf:end
    var l = r_mirror;
// sf:!INTERIOR_PBR&!INTERIOR_VOLUMES_ALL+
    let lobe = rough;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
    let lobe = trace_rough;
// sf:end
    rt_mirror_rough = rough;
    if (/* lr:legacy */ lobe >= RR_MIRROR) {
        var sample_uv = rt_rand2(gid.xy, u32(rr.cam.w), 0x5bd1e995u);
// sf:SURFACE_LIGHTING+
        // Temporal filtering can pool up to nine compatible rays. Give
        // each 3x3 tile a randomly shifted rank-one lattice so its rays
        // cover different parts of the visible normal distribution.
        if (lobe >= 0.10) {
            let lane = gid.x % 3u + 3u * (gid.y % 3u);
            let shift = rt_rand2(gid.xy / vec2u(3), u32(rr.cam.w), 0x5bd1e995u);
            sample_uv = fract(shift + vec2f(f32(lane), f32(5u * lane % 9u)) / 9.);
        }
// sf:end
        let h = rr_vndf(v, n, lobe * lobe, sample_uv);
        let lh = reflect(-v, h);
        // Keep the mirror fallback when a legacy GGX sample crosses the sea.
        if (dot(lh, n) > 1e-3 && (!sea || rr_above_sea(sea_up, lh))) {
            l = lh;
        }
    }
    // lr:opaque var ray: vec4f;
    // lr:opaque if (lumen_opaque) {
    // lr:opaque     ray = lr_ray(v, n, rough, gid.xy);
    // lr:opaque     l = ray.xyz;
    // lr:opaque }
    // GGX is bounded about the shading normal, not the sea. Reject a
    // submerged sample before publishing its PDF or tracing on screen
    // or in the BVH. The composite keeps the raster sky on a missing tap.
    if (sea && !rr_above_sea(sea_up, l)) {
        textureStore(rr_out_a, hp, vec4f(0.));
        textureStore(rr_out_b, hp, vec4f(0., 1., 0., RR_NONE));
        return;
    }
    // lr:opaque if (lumen_opaque) {
    // lr:opaque     textureStore(lr_write, hp, ray);
    // lr:opaque     // lp:observe inspection_route(16u, gid.xy, 1u);
    // lr:opaque     // lp:observe inspection_route(select(23u, 22u, rough < LR_MIRROR), gid.xy, 1u);
    // lr:opaque     // INSPECTOR_REFLECT inspection_path |= 262144u;
    // lr:opaque     // INSPECTOR_REFLECT if (rough >= LR_MIRROR) { inspection_path |= 8192u; }
    // lr:screen     if (rr.prev_cam.w > 0.5 && all(textureDimensions(rr_prev_hdr) > vec2u(1u))) {
    // lr:screen         let origin = lr_screen_origin(px, c, bias_n);
    // lr:screen         let jitter = lr_noise(gid.xy, u32(rr.cam.w));
    // lr:screen         // lp:observe inspection_route(17u, gid.xy, 1u);
    // lr:screen         let screen = lumen_trace_screen(origin, l, rr.fwd.w, jitter);
    // lr:screen         if (screen.reason == 1u && !rt_lamp_glint(screen.radiance)) {
    // lr:screen             let rgb = lr_limit_ray(max(vec3f(0.), screen.radiance), max(look.key.w, 0.));
    // lr:screen             // lp:observe inspection_route(18u, gid.xy, 1u);
    // lr:screen             // INSPECTOR_REFLECT inspection_path |= 524288u; inspection_result(rgb);
    // lr:screen             textureStore(rr_out_a, hp, vec4f(rgb, screen.distance));
    // lr:screen             textureStore(rr_out_b, hp, vec4f(n, vd));
    // lr:screen             return;
    // lr:screen         }
    // lr:screen     }
    // lr:opaque }
    // Hybrid SSR-first on smooth upward water & wet puddle surfaces: exact 1:1 rasterized trees,
    // branches, bushes, ducks, Conservatory palms & lily pads; falls through seamlessly to RT on
    // misses, sky gaps, and off-screen treetops (skipping BVH trace completely on solid SSR hits).
    var ssr = RrSsrHit(vec3<f32>(0.0), 0.0, rr.fwd.w);
    var trace_reach = rr.fwd.w;
    if (/* lr:legacy */ mirror_visible && n.y > 0.55 && rough <= 0.22) {
        var reach_m = min(rr.fwd.w, 165.0);
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
        // The far bank can lie outside the nearby acceleration structure.
        // Use the visible depth pyramid out to the same horizon as the
        // skyline fallback. On a miss, the existing ray may also hit an
        // off-screen bank if it is resident. No extra rays or streamed tiles.
        if (gc.a < 0.0 && r_mirror.y >= 0.0) {
            reach_m = mix(reach_m, rr.fwd.w * 5.0, 1.0 - smoothstep(0.05, 0.23, r_mirror.y));
            // A regional screen hit may be distant, but its hardware
            // fallback must stay within the resident caster disk.
            if (!lk_regional_view()) { trace_reach = max(rr.fwd.w, reach_m); }
        }
// sf:end
        ssr = rr_ssr_water(world, r_mirror, rough, reach_m);
    }
    var rad = vec3<f32>(0.0);
    var t = rr.fwd.w;
    var em_hit = false;
    if (ssr.w >= 0.98) {
        rad = ssr.col;
        t = ssr.t;
    } else {
// sf:RT_REFINE-
        let o = world + bias_n * (rr.params.x + rr.params.y * vd);
// sf:RT_REFINE+
        // (`--rt-refine`) up close the ray starts nearer the surface
        let o = world + bias_n * (min(rr.params.x, max(0.003, vd * 0.004)) + rr.params.y * vd);
// sf:end
        let hit = rt_hit(o, l, 0.0, trace_reach);
        if (hit.hit) {
// sf:DYNAMIC_LIGHTING+
            rad = rr_bounced_hit(hit, o, l, true);
// sf:!DYNAMIC_LIGHTING&!RT_REFINE+
            rad = rt_hit_light(hit, o, l, rr.params.z, 2.0 * rr.fwd.w);
// sf:!DYNAMIC_LIGHTING&RT_REFINE+
            rad = rt_hit_light(hit, o, l, rr.params.z, 2.0 * rr.fwd.w, 1.0);
// sf:end
            t = min(hit.t, rr.fwd.w);
            em_hit = (hit.flags & (RT_HF_NEON_SIGN | RT_HF_HEADLIGHT | RT_HF_TAILLIGHT | RT_HF_LAMP_GLOW)) != 0u || lk_luma(hit.emissive) > 0.5;
        } else if (sea) {
            let gain = vec4f(rr.atmo_gain.rgb, rr.atmo_gain.a * rr.sky_flags.y);
            rad = rr_sea_sky(l, rough, gd.a * 4., gain, rr.sky_weather, rr.sky_flags.x > 0.5,
                             rr_atmo_view, rr_cloud_refl, rr_sky_samp);
        } else {
// sf:PHYSICAL_MATERIALS&INTERIOR_VOLUMES_ALL+
            // A ray escaping the simplified interior BVH cannot establish outdoor visibility.
            // (`--true-sources`) in a room it brings the cache's light from that way, or nothing:
            // never the raster environment or the sky.
            if (TRUE_SOURCES && iv_tr.seal_sky > 0.5) {
                var inside = vec3<f32>(0.0);
// sf:PHYSICAL_MATERIALS&INTERIOR_VOLUMES_ALL&DYNAMIC_LIGHTING+
                let known = rc_sample_irradiance(o, l, -l);
                if (known.a > 0.0) { inside = known.rgb / LK_PI; }
// sf:PHYSICAL_MATERIALS&INTERIOR_VOLUMES_ALL+
                textureStore(rr_out_a, hp, vec4<f32>(inside, rr.fwd.w));
                textureStore(rr_out_b, hp, vec4<f32>(n, vd));
                return;
            }
            if (iv_tr.seal_sky > 0.5 && n.y < 0.70) {
// sf:INTERIOR_VOLUMES_ALL&STABLE_REFLECTIONS+
                // A missed glossy sample is still on the same receiver. Recover
                // the local environment in radiance units so D * L - C cancels
                // on a pure miss. Keep depth and normal for history rejection.
                let fallback = max(gc.rgb, vec3f(0.)) / max(gd.rgb, vec3f(1e-3));
                textureStore(rr_out_a, hp, vec4f(min(fallback, vec3f(rr.limits.w)), rr.fwd.w));
                textureStore(rr_out_b, hp, vec4f(n, vd));
// sf:PHYSICAL_MATERIALS&INTERIOR_VOLUMES_ALL&!STABLE_REFLECTIONS+
                textureStore(rr_out_a, hp, vec4f(0.));
                textureStore(rr_out_b, hp, vec4f(0., 1., 0., RR_NONE));
// sf:PHYSICAL_MATERIALS&INTERIOR_VOLUMES_ALL+
                return;
            }
// sf:end
            let miss = rr_eval_miss(world, n, o, l, rough, gd.a * 4.0);
            rad = miss.rgb;
            t = miss.a;
            // Water pixels directly beneath a solid overhead bridge span must not blaze with
            // unoccluded open-sky blue if grazing SSR/RT rays shoot through the arch opening.
            if (/* lr:legacy */ n.y > 0.65 && rough <= 0.22 && l.y > -0.02) {
                let up_hit = rt_hit(o, vec3<f32>(0.0, 1.0, 0.0), 0.20, 14.0);
// sf:PALACE_LAGOON+
                // Garden overhangs are not bridge decks. Only the actual
                // reflected ray can put a willow or bank stone in the lagoon.
                if (up_hit.hit && !up_hit.palace_garden) {
// sf:PALACE_LAGOON-
                if (up_hit.hit) {
// sf:end
// sf:RT_REFINE-
                    let arch_rad = rt_hit_light(up_hit, o, vec3<f32>(0.0, 1.0, 0.0), rr.params.z, 2.0 * rr.fwd.w);
// sf:RT_REFINE+
                    let arch_rad = rt_hit_light(up_hit, o, vec3<f32>(0.0, 1.0, 0.0), rr.params.z, 2.0 * rr.fwd.w, 1.0);
// sf:end
                    let arch_w = 1.0 - smoothstep(2.5, 13.5, up_hit.t);
                    rad = mix(rad, arch_rad * 0.62 + rad * 0.22, arch_w * 0.82);
                    t = min(t, up_hit.t);
                }
            }
        }
        if (ssr.w > 0.001) {
            rad = mix(rad, ssr.col, ssr.w);
            t = mix(t, ssr.t, ssr.w);
        }
    }
    rad = max(rad, vec3<f32>(0.0));
    if (any(rad != rad)) {
        rad = vec3<f32>(0.0);
    }
    // lr:opaque if (lumen_opaque) {
    // lr:opaque     rad = lr_limit_ray(rad, max(look.key.w, 0.));
    // lr:opaque } else {
    // Exposure-aware firefly suppression (tighter on rough stochastic lobes, generous safety ceiling on mirrors).
    // Preserve full saturated contrast on smooth wet film/puddles hitting glowing neon signs, lamps, or vehicles.
    let exp_cap = min(rr.limits.w, 8.0 / max(look.key.w, 0.15));
    let inv_exp = 1.0 / max(look.key.w, 0.15);
    let smooth_em = select(0.0, 1.0 - smoothstep(0.16, 0.32, rough), em_hit);
// sf:!RT_REFINE&!INTERIOR_PBR+
    let cap = max(select(exp_cap * 3.0, exp_cap, rough >= RR_MIRROR), smooth_em * (22.0 * inv_exp));
// sf:!RT_REFINE&INTERIOR_PBR+
    let cap = max(select(exp_cap * 3.0, exp_cap, trace_rough >= RR_MIRROR), smooth_em * (22.0 * inv_exp));
// sf:RT_REFINE+
    // (`--rt-refine`) a rough lobe's cap by its roughness; a smooth surface keeps an emissive hit's
    // contrast (a lit sign, an LED diffuser: 25-40 x the diffuse around it).
    let rough_cap = mix(exp_cap * 1.6, exp_cap * 0.80, smoothstep(0.14, 0.50, rough));
// sf:RT_REFINE&!INTERIOR_PBR+
    let cap = max(select(exp_cap * 3.0, rough_cap, rough >= RR_MIRROR), smooth_em * (24.0 * inv_exp));
// sf:RT_REFINE&INTERIOR_PBR+
    // (`--interior-pbr`) the honed floor's coherent mirror lobe on a lit fixture: its full contrast
    let floor_em = select(0.0, 1.0 - smoothstep(RR_MIRROR, 0.12, trace_rough), in_int_floor && em_hit && !TRUE_SOURCES && fract(rt_water.lamps.y) < 0.1);
    if (floor_em > 0.001) {
        rad = rad * mix(1.0, 5.5, floor_em);
    }
    let cap = max(max(select(exp_cap * 3.0, rough_cap, trace_rough >= RR_MIRROR), smooth_em * (24.0 * inv_exp)), floor_em * (60.0 * inv_exp));
// sf:end
    let y = lk_luma(rad);
    if (y > cap) {
        rad = rad * (cap / max(y, 1e-6));
    }
// sf:HYBRID_REFLECT+
    if (hyb_ssr.w > 0.0) {
        rad = mix(rad, hyb_ssr.rad, hyb_ssr.w);
        t = mix(t, hyb_ssr.t, hyb_ssr.w);
    }
// sf:end
    // lr:opaque }
    // INSPECTOR_REFLECT inspection_result(rad);
    textureStore(rr_out_a, hp, vec4<f32>(rad, t));
    textureStore(rr_out_b, hp, vec4<f32>(n, vd));
}

// ---------------------------------------------------------------------------
// Stage 1b (`--glass-rt`): full-resolution mirror glass trace.
// Fast tile-coherent early-out: non-glass pixels read only 4-byte `rr_gb_n`
// and exit immediately without loading depth, writing memory, or tracing rays.
// Architectural glass pixels (`gn.a >= RR_GLASS_ALPHA`) trace 1 deterministic
// sharp mirror ray per full-res pixel using the bowed per-pane normal stored
// in `rr_gb_n.rgb`, eliminating 2x2 bilinear blockiness, salt-and-pepper VNDF
// noise, temporal ghosting, and recessed-frame self-intersection.
// ---------------------------------------------------------------------------

fn rr_glass_hit(world: vec3f, n: vec3f, o: vec3f, l: vec3f, vd: f32, reach: f32) -> RtHit {
    let side_lim = mix(0.32, 0.90, smoothstep(4.5, 14.0, vd));
    let head_lim = mix(0.24, 0.68, smoothstep(4.5, 14.0, vd));
    let self_lim = mix(0.28, 1.05, smoothstep(5.0, 28.0, vd)) + vd * 0.004;
    // Below all three limits either the self or the reveal test rejects
    // the hit for every normal. Only the last attempt must shade that hit.
    let near_limit = min(self_lim, min(side_lim, head_lim));
    var t_start = 0.05;
    var hit: RtHit;
    for (var attempt = 0; attempt <= 3; attempt++) {
        let last = attempt == 3;
        hit = rt_hit_ex(o, l, t_start, reach, false, select(near_limit, 0.0, last));
        if (!hit.hit || last) {
            break;
        }
        if (hit.t >= near_limit) {
            let nd = abs(dot(hit.n, n));
            let is_self = nd >= 0.48 && hit.t < self_lim;
            let rev_lim = select(side_lim, head_lim, abs(hit.n.y) >= 0.55);
            let is_reveal = nd < 0.48 && hit.t < rev_lim;
// sf:TRACED_WINDOWS-
            if (!is_self && !is_reveal) {
                break;
            }
// sf:TRACED_WINDOWS+
            // (`--traced-windows`) Look past a building shell just in front of a recessed pane.
            let is_shell = nd >= 0.9 && dot(o + l * hit.t - world, n) < WG_SHELL_M && (hit.flags & WG_KEEP_HITS) == 0u;
            if (!is_self && !is_reveal && !is_shell) {
                break;
            }
// sf:end
        }
        t_start = hit.t + 0.06;
        if (t_start >= reach) {
            hit.hit = false;
            break;
        }
    }
    return hit;
}
// sf:ADAPTIVE_GLASS+
// Only share a trace once a pixel spans at least 5 cm (about 56 m at
// 1080p and 52 degrees vertical FOV). Keep zoomed-in and nearby panes sharp.
// The packed normal must match exactly. Test the plane, not just similar
// depths: a frame or another pane at a setback must never borrow this ray.
fn rr_share_glass(base: vec2i, gn: vec4f, c: vec4f, gc: vec4f, gd: vec4f, vd: f32) -> bool {
    let pixel_m = 2.0 * vd * length(look.inv_view_proj[1].xyz) / f32(rr.size.w);
    if (vd < 56.0 || pixel_m < 0.05 || any(base + 1 >= vec2i(rr.size.zw))) {
        return false;
    }
    let n = gn.xyz * 2.0 - 1.0;
    for (var i = 1; i < 4; i++) {
        let p = base + vec2i(i & 1, i >> 1u);
        if (any(textureLoad(rr_gb_n, p, 0) != gn)) {
            return false;
        }
        let other = rr_pos(p);
        let z = dot(other.xyz, rr.fwd.xyz);
        if (other.w <= 0.0 || z < 56.0 || z >= rr.limits.y || abs(dot(other.xyz - c.xyz, n)) > 0.02) {
            return false;
        }
        let d = textureLoad(rr_gb_d, p, 0);
        if (max(d.r, max(d.g, d.b)) < 1e-3 || d.a != gd.a || textureLoad(rr_gb_c, p, 0).a != gc.a) {
            return false;
        }
    }
    return true;
}
// sf:end

// The lower corner of a 2 x 2 block that may share one ray.
// sf:WHOLE_PANES-
fn rr_share_base(g: vec2u) -> vec2i {
    return vec2i(g * 2u);
}
// sf:WHOLE_PANES+
fn rr_share_base(g: vec2u) -> vec2i {
    // (`--whole-panes`) The blocks move with the frame, so over four frames a pixel shares with each of
    // its neighbours: blocks that stand still leave steps two pixels wide on every mirrored edge.
    let f = u32(rr.cam.w);
    return vec2i(g * 2u) - vec2i(vec2u(f ^ (f >> 1u), f) & vec2u(1u));
}
// sf:end

@compute @workgroup_size(8, 8)
fn rr_trace_glass(@builtin(global_invocation_id) gid: vec3<u32>) {
// sf:ADAPTIVE_GLASS+
    // One owner per 2 x 2 block, including odd-sized active rectangles.
    // Mixed blocks take the original per-pixel path. Neither case needs a
    // second buffer, another dispatch or cross-workgroup synchronization.
    let base = rr_share_base(gid.xy);
    if (any(base >= vec2i(rr.size.zw))) { return; }
    for (var i = 0; i < 4; i++) {
        let px = base + vec2i(i & 1, i >> 1u);
        if (any(px < vec2i(0)) || any(px >= vec2i(rr.size.zw))) { continue; }
        let gn = textureLoad(rr_gb_n, px, 0);
        if (gn.a < RR_GLASS_ALPHA) { continue; }
        let c = rr_pos(px);
        let vd = dot(c.xyz, rr.fwd.xyz);
        let gd = textureLoad(rr_gb_d, px, 0);
        if (c.w <= 0.0 || vd >= rr.limits.y || max(gd.r, max(gd.g, gd.b)) < 1e-3) {
            textureStore(rr_out_a, px, vec4f(0.0, 0.0, 0.0, RR_NONE));
            continue;
        }
        let gc = textureLoad(rr_gb_c, px, 0);
        let share = i == 0 && rr_share_glass(px, gn, c, gc, gd, vd);
        var origin = c;
        if (share) {
            origin = (c + rr_pos(px + 1)) * 0.5;
        }
        let result = rr_glass_mirror(gn, origin, gc, gd, dot(origin.xyz, rr.fwd.xyz));
        textureStore(rr_out_a, px, result);
        if (share) {
            textureStore(rr_out_a, px + vec2i(1, 0), result);
            textureStore(rr_out_a, px + vec2i(0, 1), result);
            textureStore(rr_out_a, px + 1, result);
            break;
        }
    }
// sf:ADAPTIVE_GLASS-
    if (gid.x >= rr.size.z || gid.y >= rr.size.w) {
        return;
    }
    let px = vec2<i32>(gid.xy);
    let gn = textureLoad(rr_gb_n, px, 0);
    if (gn.a < RR_GLASS_ALPHA) {
        return;
    }
    let gd = textureLoad(rr_gb_d, px, 0);
    let c = rr_pos(px);
    let vd = dot(c.xyz, rr.fwd.xyz);
    if (c.w <= 0.0 || vd >= rr.limits.y || max(gd.r, max(gd.g, gd.b)) < 1e-3) {
        textureStore(rr_out_a, px, vec4<f32>(0.0, 0.0, 0.0, RR_NONE));
        return;
    }
    let gc = textureLoad(rr_gb_c, px, 0);
    textureStore(rr_out_a, px, rr_glass_mirror(gn, c, gc, gd, vd));
// sf:end
}

// sf:GLASS_DETAIL+
// (`--glass-detail`) The nearest leaf card on the pane's ray (rt_leaf.rs, the traced sun shadow's
// own leaves, alpha tested): its distance and normal, or w = -1.
const RR_LEAF_REACH: f32 = 160.0;
// a mature leaf's measured reflectance in linear sRGB (props_draw.wgsl's; its luminance 0.09 is
// within LOPEX93's 0.07 to 0.11, draw.wgsl PL_LEAF_LUM)
const RR_LEAF_ALBEDO: vec3f = vec3f(0.060, 0.100, 0.050);
fn rr_leaf_hit(o: vec3f, d: vec3f, tmax: f32) -> vec4f {
    var rq: ray_query;
    rayQueryInitialize(&rq, rt_acc, RayDesc(RAY_FLAG_NONE, RT_MASK_LEAF_CARDS, 0.05, tmax, o, d));
    while (rayQueryProceed(&rq)) {
        let c = rayQueryGetCandidateIntersection(&rq);
        // (solid instances carry every mask bit: only the card twins count here)
        if (c.kind == RAY_QUERY_INTERSECTION_TRIANGLE
            && (c.instance_custom_data & (RT_DYN_BIT | RT_LEAF_BIT)) == (RT_DYN_BIT | RT_LEAF_BIT)
            && rt_leaf_card_blocks(c.instance_custom_data, c.geometry_index, c.primitive_index, c.barycentrics)) {
            rayQueryConfirmIntersection(&rq);
        }
    }
    let h = rayQueryGetCommittedIntersection(&rq);
    if (h.kind != RAY_QUERY_INTERSECTION_TRIANGLE
        || (h.instance_custom_data & (RT_DYN_BIT | RT_LEAF_BIT)) != (RT_DYN_BIT | RT_LEAF_BIT)) {
        return vec4f(0.0, 1.0, 0.0, -1.0);
    }
    let gb = RT_LEAF_GEO_BASE_W + ((h.instance_custom_data & (RT_LEAF_BIT - 1u)) + h.geometry_index) * RT_DYN_GEO_WORDS;
    let ia = RT_LEAF_IDX_BASE_W + rt_dyn[gb + 1u] + 3u * h.primitive_index;
    var p: array<vec3f, 3>;
    for (var k = 0u; k < 3u; k++) {
        let b = RT_LEAF_VERT_BASE_W + (rt_dyn[gb] + rt_dyn[ia + k]) * 4u;
        p[k] = vec3f(bitcast<f32>(rt_dyn[b]), bitcast<f32>(rt_dyn[b + 1u]), bitcast<f32>(rt_dyn[b + 2u]));
    }
    let ng = rt_proxy_normal(cross(p[1] - p[0], p[2] - p[0]), h.object_to_world, h.world_to_object);
    let n = ng * inverseSqrt(max(dot(ng, ng), 1e-30));
    return vec4f(select(n, -n, dot(n, d) > 0.0), h.t);
}
// sf:end

fn rr_glass_mirror(gn: vec4f, c: vec4f, gc: vec4f, gd: vec4f, vd: f32) -> vec4f {
    let v = normalize(-c.xyz);
    var n = normalize(gn.xyz * 2.0 - 1.0);
// sf:PANE_BITS+
    n = lk_pane_unpack(gn.xyz);
// sf:end
    if (dot(n, v) < 0.0) {
        n = -n;
    }
    let l = reflect(-v, n);
    let world = c.xyz + rr.cam.xyz;
    // Grazing-aware normal offset + reveal/self-hit skip prevents recessed window jambs/lintels
    // (15-35 cm punched openings), double-skin overlaps, and curved-cylinder chord triangles
    // from self-occluding while preserving close storefront awnings, parked cars, trees, and facades.
    let ndotv = max(dot(n, v), 0.04);
    let graze_push = mix(0.065, 0.026, smoothstep(0.08, 0.45, ndotv));
    let o = world + n * (max(rr.params.x, graze_push) + max(rr.params.y, 0.0028) * vd);
    rt_fine = RT_GLASS_DETAIL;
    var hit = rr_glass_hit(world, n, o, l, vd, rr.fwd.w);
    rt_fine = false;
    var on_leaf = false;
// sf:GLASS_DETAIL+
    let leaf = rr_leaf_hit(o, l, min(select(rr.fwd.w, hit.t, hit.hit), RR_LEAF_REACH));
    on_leaf = leaf.w > 0.0;
    if (on_leaf) {
        var lh: RtHit;
        lh.hit = true;
        lh.t = leaf.w;
        lh.n = leaf.xyz;
        lh.albedo = RR_LEAF_ALBEDO;
        lh.flags = RT_HF_FOLIAGE;
        hit = lh;
    }
// sf:end
    var rad: vec3<f32>;
    var t = rr.fwd.w;
    if (hit.hit) {
// sf:TRACED_WINDOWS&SOURCE_LIGHTING+
        // wg_window_hit traces the pane reflection itself. Keep the
        // diffuse hit and cache return behind that pane, once.
        let spec_hit = (hit.flags & (RT_F_GLASS | RT_HF_FACADE)) != (RT_F_GLASS | RT_HF_FACADE);
// sf:!TRACED_WINDOWS|!SOURCE_LIGHTING+
        let spec_hit = true;
// sf:DYNAMIC_LIGHTING+
        rad = rr_bounced_hit(hit, o, l, spec_hit);
// sf:!DYNAMIC_LIGHTING&!RT_REFINE+
        rad = rt_hit_light_ex(hit, o, l, rr.params.z, 2.0 * rr.fwd.w, spec_hit);
// sf:!DYNAMIC_LIGHTING&RT_REFINE+
        rad = rt_hit_light_ex(hit, o, l, rr.params.z, 2.0 * rr.fwd.w, 1.0, spec_hit);
// sf:end
        t = hit.t;
// sf:TRACED_WINDOWS+
        rad = wg_window_hit(hit, o, l, rad, gd.a); // (`--traced-windows`) a window across the street: its reflection over its room
// sf:end
// sf:OPTICS_PBR_ALL+
        // (`--optics-pbr`) Porous leafy-canopy sky transmission & cool-olive scatter floor for
        // glass-reflected tree crowns (`RT_HF_FOLIAGE`): closed low-poly BVH tree hulls otherwise
        // shade downward/back faces to near-black against bright sky, creating harsh binary
        // cow-spot cutouts on bay windows (`r2_08`). Real leafy canopies filter overhead sky and
        // canopy bounce softly through leaf gaps while staying dark at night (`day_fol == 0`).
        if (!TRUE_SOURCES && !on_leaf && (hit.flags & RT_HF_FOLIAGE) != 0u) {
            let day_fol = smoothstep(-0.02, 0.14, look.sun.y);
            if (day_fol > 0.001) {
                let sky_up_f = normalize(vec3<f32>(l.x, max(l.y, 0.12), l.z) + vec3<f32>(1e-5, 0.0, 0.0));
                let sky_ref = rr_miss_sky(sky_up_f, 0.18, gd.a * 4.0);
                let hit_pos = o + l * hit.t;
                let leaf_gap = rt_vnoise3(hit_pos * 4.2) * 0.65 + rt_vnoise3(hit_pos * 11.5 + vec3<f32>(7.3, 19.1, 3.7)) * 0.35;
                let fol_alb = max(hit.albedo, vec3<f32>(0.036, 0.058, 0.026));
                let canopy_amb = rt_rig_irradiance(vec3<f32>(0.0, 1.0, 0.0)) * vec3<f32>(0.84, 0.98, 1.06) * (fol_alb * (0.62 / LK_PI));
                let fol_base = max(rad, canopy_amb * (0.85 + 0.35 * leaf_gap) * day_fol) + canopy_amb * (0.28 * day_fol);
                let edge_open = clamp(0.14 + 0.24 * (1.0 - abs(dot(hit.n, l))) + 0.16 * smoothstep(0.38, 0.80, leaf_gap), 0.0, 0.48);
                let sky_filter = sky_ref * mix(vec3<f32>(0.36, 0.46, 0.38), vec3<f32>(0.54, 0.62, 0.56), leaf_gap);
                rad = mix(fol_base, max(fol_base, sky_filter), edge_open * day_fol);
            }
        }
// sf:end
    } else {
        let miss = rr_eval_miss(world, n, o, l, min(gc.a, 0.06), gd.a * 4.0);
        rad = miss.rgb;
        t = miss.a;
    }
    rad = max(rad, vec3<f32>(0.0));
    if (any(rad != rad)) {
        rad = vec3<f32>(0.0);
    }
    // Deterministic mirror ray has zero Monte Carlo fireflies; keep a generous exposure ceiling
    // so bright sunlit SF facades, white clouds, and night windows reflect with full dynamic range.
    let glass_cap = 32.0 / max(look.key.w, 0.15);
    let y = lk_luma(rad);
    if (y > glass_cap) {
        rad = rad * (glass_cap / max(y, 1e-6));
    }
    return vec4f(rad, t);
}

// ---------------------------------------------------------------------------
// Stage 2: temporal. In: a this frame's sample, b this frame's normal and
// depth, c the previous frame's, d the previous history, e its moments
// (frames, luminance mean, mean square). Out: a the history, b the moments.
// ---------------------------------------------------------------------------

@compute @workgroup_size(8, 8)
fn rr_temporal(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rr.size.x || gid.y >= rr.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let g = textureLoad(rr_in_b, hp, 0);
    if (g.w < 0.0) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        textureStore(rr_out_b, hp, vec4<f32>(0.0));
        return;
    }
    var cur = textureLoad(rr_in_a, hp, 0);
    var empty_frames = 0.;
    // rr:reveal var foreground = 0u;
    let px = min(hp * 2, vec2<i32>(rr.size.zw) - 1);
    let signed_finish = textureLoad(rr_gb_c, px, 0).a;
// sf:LAKE_REFLECTIONS-
    let rough = signed_finish;
// sf:LAKE_REFLECTIONS+
    let rough = abs(signed_finish);
// sf:end
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
    // Only a floor with a nonzero polish weight needs the interior search.
    let polish = 1.0 - smoothstep(0.10, 0.22, rough);
    var in_int_floor = false;
    // Match the current full-resolution trace pixel. The half-resolution
    // geometry texture stores only normal and depth.
    if (g.y > 0.85 && polish > 0.0 && textureLoad(rr_gb_n, px, 0).a >= 0.5) {
        let floor_world = rr_pos(px).xyz + rr.cam.xyz;
// sf:INTERIOR_PBR+
        in_int_floor = rt_in_interior_enclosure(floor_world) > 0.5;
// sf:INTERIOR_VOLUMES_ALL+
        in_int_floor = in_int_floor || rt_iv_eval(floor_world).seal_sky > 0.5;
// sf:INTERIOR_PBR|INTERIOR_VOLUMES_ALL+
    }
    let eff_rough = mix(rough, rough * 0.45, select(0.0, polish, in_int_floor));
// sf:end
// sf:!INTERIOR_PBR&!INTERIOR_VOLUMES_ALL+
    let eff_rough = rough;
// sf:end
// sf:RT_REFINE-
    let most = mix(1.0, rr.params.w, smoothstep(RR_MIRROR, 0.35, eff_rough));
// sf:RT_REFINE+
    let most = mix(1.0, rr.params.w, pow(clamp((eff_rough - RR_MIRROR) / 0.24, 0.0, 1.0), 0.85)); // (`--rt-refine`)
// sf:end
// sf:SURFACE_LIGHTING+
    var history_cap = most;
// sf:end
    // Preserve the lake sign and the polish used to choose the history cap.
    // lr:opaque let finish = select(eff_rough, -eff_rough, signed_finish < 0.);
    // A crossing person and the newly exposed surface can agree on depth,
    // normal and finish. Keep RGB10A2 receiver classes in separate ranges of
    // the existing moments channel. Other opaque retains its original range.
    // lr:opaque let receiver = textureLoad(rr_gb_n, px, 0).a;
    // lr:opaque let class_base = select(select(0., 128., receiver < 0.5), 256., receiver >= RR_GLASS_ALPHA);
    var hist = vec4<f32>(0.0);
    var mom = vec4<f32>(0.0);
    if (rr.prev_cam.w > 0.5 && most > 1.5) {
        let c = rr_pos(px);
        let world = c.xyz + rr.cam.xyz;
// sf:STABLE_REFLECTIONS+
        // Keep subpixel receiver offsets when a near surface is kilometres
        // from the world origin. Perspective XY/W needs only the linear part.
        let prev_relative = c.xyz + (rr.cam.xyz - rr.prev_cam.xyz);
        let clip = rr.prev_vp * vec4f(prev_relative, 0.);
// sf:STABLE_REFLECTIONS-
        let prev_relative = world - rr.prev_cam.xyz;
        let clip = rr.prev_vp * vec4<f32>(world, 1.0);
// sf:end
        if (clip.w > 1e-4) {
            let uv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            let dims = vec2<i32>(rr.size.xy);
// sf:DRS-
            let pdims = dims;
// sf:DRS+
            let packed_p = u32(max(rr.prev_fwd.w, 0.0) + 0.5);
            let pdims = select(dims, max(vec2<i32>(i32(packed_p & 4095u), i32(packed_p >> 12u)), vec2<i32>(1)), packed_p != 0u);
// sf:STABLE_REFLECTIONS+
            // rr_trace samples full pixel 2 * hp, whose centre is 2 * hp + 0.5.
            // The centre of the half-size texel would drift by a quarter cell.
            let prev_size = select(pdims * 2, vec2i(rr.size.zw), all(pdims == dims));
            let f = (uv * vec2f(prev_size) - 0.5) * 0.5;
// sf:STABLE_REFLECTIONS-
            let f = uv * vec2<f32>(pdims) - 0.5;
// sf:end
            let base = vec2<i32>(floor(f));
            let fr = f - floor(f);
            let expect = dot(prev_relative, rr.prev_fwd.xyz);
// sf:RT_REFINE-
            let z_tol = 0.03 * expect + 0.1;
// sf:RT_REFINE+
            let z_tol = 0.03 * expect + min(0.10, 0.02 * expect + 0.008); // (`--rt-refine`) tighter up close
// sf:end
            var wsum = 0.0;
            for (var k = 0; k < 4; k++) {
                let o = vec2<i32>(k & 1, k >> 1);
                let q = base + o;
// sf:DRS-
                if (any(q < vec2<i32>(0)) || any(q >= dims)) {
// sf:DRS+
                if (any(q < vec2<i32>(0)) || any(q >= pdims)) {
// sf:end
                    continue;
                }
                let pg = textureLoad(rr_in_c, q, 0);
                let delta_z = pg.w - expect;
                if (pg.w < 0.0 || abs(delta_z) > z_tol || dot(pg.xyz, g.xyz) < 0.9) {
                    // Only count valid depths occluding this reprojection.
                    // Out-of-bounds, untraced and normal-only rejects do not qualify.
                    // rr:reveal if (pg.w > 0. && delta_z < -z_tol) { foreground += 1u; }
                    continue;
                }
                let bw = select(1.0 - fr.x, fr.x, o.x == 1) * select(1.0 - fr.y, fr.y, o.y == 1);
                var old_moments = textureLoad(rr_in_e, q, 0);
                // Restore the capture tag before either denoiser consumes history.
                // rr:reveal if (old_moments.w <= -2.) { old_moments.w = select(-old_moments.w, 0., old_moments.w == -2.); }
                // A coplanar replacement can leave normal and depth intact.
                // Check each tap against the same roughness tolerance as the
                // spatial clamp, before blending the decoded empty streaks.
                // lr:opaque old_moments.w -= class_base;
                // lr:opaque if (old_moments.w < 4. || old_moments.w >= 72.) { continue; }
                // lr:opaque let streak_id = floor(old_moments.w * 0.25);
                // lr:opaque let old_finish = old_moments.w - streak_id * 4. - 1.;
                // lr:opaque if (abs(old_finish - finish) > 0.08 || (old_finish < 0.) != (finish < 0.)) { continue; }
                // lr:opaque old_moments.w = streak_id - 1.;
                hist = hist + textureLoad(rr_in_d, q, 0) * bw;
                mom = mom + old_moments * bw;
                wsum = wsum + bw;
            }
            if (wsum > 0.05) {
                hist = hist / wsum;
                mom = mom / wsum;
                // 3x3 variance-guided neighborhood clamp on rough reflections to kill disocclusion trails & fireflies.
                var m1 = vec3<f32>(0.0);
                var m2 = vec3<f32>(0.0);
                var cnt = 0.0;
// sf:RT_REFINE+
                let n_ztol = 0.06 * g.w + min(0.25, 0.04 * g.w + 0.015);
// sf:end
                for (var dy = -1; dy <= 1; dy++) {
                    for (var dx = -1; dx <= 1; dx++) {
                        let nq = clamp(hp + vec2<i32>(dx, dy), vec2<i32>(0), dims - 1);
                        let ng = textureLoad(rr_in_b, nq, 0);
// sf:RT_REFINE-
                        if (ng.w >= 0.0 && abs(ng.w - g.w) < 0.06 * g.w + 0.25 && dot(ng.xyz, g.xyz) > 0.85) {
// sf:RT_REFINE+
                        if (ng.w >= 0.0 && abs(ng.w - g.w) < n_ztol && dot(ng.xyz, g.xyz) > 0.85) {
// sf:end
// sf:SURFACE_LIGHTING+
                            if (abs(abs(textureLoad(rr_gb_c, nq * 2, 0).a) - rough) > 0.08) {
                                continue;
                            }
// sf:end
                            // lr:opaque if (textureLoad(rr_gb_n, nq * 2, 0).a != receiver) { continue; }
                            let s = textureLoad(rr_in_a, nq, 0).rgb;
                            m1 = m1 + s;
                            m2 = m2 + s * s;
                            cnt = cnt + 1.0;
                        }
                    }
                }
                if (cnt >= 3.0) {
                    let mean = m1 / cnt;
// sf:SURFACE_LIGHTING+
                    let previous = hist;
                    // The moments describe spatial means, each from up to
                    // nine rays. Scale variance to single-ray support before
                    // deciding that a dark footprint really observed darkness.
                    let spread = max(0., mom.z - mom.y * mom.y);
                    let sparse = spread * cnt > mom.y * mom.y;
                    let edited = rt_changed_near(world, g.xyz, rr.fwd.w);
                    // Estimate how many bright rays support the new lobe:
                    // (sum of radiance)^2 / sum of squared radiance. A single
                    // hit can be a long-tail sample. Give it the full history
                    // budget, but let corroborating rays move the edge now.
// sf:SURFACE_LIGHTING&STABLE_REFLECTIONS+
                    // Adjacent satin texels can cross 0.25 within a single
                    // pixel. Ease into the same pooled estimate used above
                    // that threshold. Reuse the clamp taps, never pool a
                    // mirror, and preserve the faster response to edits.
                    if (!edited && rough <= 0.25 && cnt >= 6.) {
                        cur = vec4f(mix(cur.rgb, mean, rr_pool_weight(eff_rough)), cur.a);
                    }
// sf:SURFACE_LIGHTING+
                    if (edited && rough <= 0.25 && cnt >= 6.) {
                        let support = lk_luma(m1 * m1) / max(lk_luma(m2), 1e-8);
                        let confidence = smoothstep(1., 3., support);
                        let available = mix(rr.params.w, 1., confidence);
                        history_cap = max(history_cap, available);
                        mom.x = min(mom.x, available - 1.);
                        cur = vec4f(mean.rgb, cur.a);
                    }
                    if (rough > 0.25 && cnt >= 6.) {
                        if (lk_luma(mean.rgb) <= 1e-6 && sparse) {
                            // Keep adding the zero samples to the running mean.
                            // After 16 misses the eight-frame EMA retains <12%.
                            // A nearby edit requires current spatial support.
                            empty_frames = min(16., floor(mom.w + 0.5) + 1.);
                            if (edited && !rt_has_lit_neighbor(hp, g, rr_in_a, rr_in_b, rr_gb_c, rough)) {
                                empty_frames = 16.;
                            }
                        }
                        // An eight-frame history of spatial estimates already
                        // covers 48–72 samples. A 24-frame EMA retained 36%
                        // of the previous illumination even after 24 frames.
                        // The light can move during an edit. Shorten the history
                        // there and start a new estimate when the source appears.
// sf:SURFACE_LIGHTING&STABLE_REFLECTIONS+
                        // Up to one pixel of movement includes the jitter cycle.
                        // Only average longer when past and current light agree
                        // within the measured noise. Moving lights still respond.
                        let still = all(abs(f - vec2f(hp)) <= vec2f(0.5));
                        let delta = lk_luma(mean) - mom.y;
                        let consistent = delta * delta <= 4. * spread + 0.01 * mom.y * mom.y;
                        // (`--still-settle`, four times the frames) on a still pixel one bright
                        // ray does not cut the history it is to be averaged into.
                        let held = consistent || (rr.params.w > 20. && delta > 0.);
                        let keep = select(7., rr.params.w - 1., still && held);
                        let limit = select(keep, select(3., 0., mom.y <= 1e-6), edited);
// sf:SURFACE_LIGHTING&!STABLE_REFLECTIONS+
                        let limit = select(7., select(3., 0., mom.y <= 1e-6), edited);
// sf:SURFACE_LIGHTING+
                        mom.x = min(mom.x, limit);
                        cur = vec4f(mean.rgb, cur.a);
                    }
// sf:end
                    let sigma = sqrt(max(m2 / cnt - mean * mean, vec3<f32>(0.0)));
// sf:RT_REFINE-
                    hist = vec4<f32>(clamp(hist.rgb, max(mean - sigma * 2.25, vec3<f32>(0.0)), mean + sigma * 2.25), hist.a);
// sf:RT_REFINE+
                    // (`--rt-refine`) a looser clamp on polished surfaces (roughness < 0.18): narrow bright streaks stay
                    let clamp_k = mix(3.6, 2.25, smoothstep(0.08, 0.28, rough));
                    hist = vec4<f32>(clamp(hist.rgb, max(mean - sigma * clamp_k, vec3<f32>(0.0)), mean + sigma * clamp_k), hist.a);
// sf:end
// sf:SURFACE_LIGHTING+
                    if (empty_frames > 0. && empty_frames < 16.) {
                        hist = vec4f(previous.rgb, hist.a);
                    } else if (empty_frames >= 16.) {
                        mom = vec4f(0.);
                    }
// sf:end
                }
            } else {
                hist = vec4<f32>(0.0);
                mom = vec4<f32>(0.0);
            }
        }
    }
// sf:SURFACE_LIGHTING+
    let n = min(mom.x + 1.0, history_cap);
// sf:SURFACE_LIGHTING-
    let n = min(mom.x + 1.0, most);
// sf:end
    let y = lk_luma(cur.rgb);
    textureStore(rr_out_a, hp, mix(hist, cur, 1.0 / n));
    // Each class uses [4, 70] for 0..16 empty frames in blocks of four
    // plus signed finish [-1, 1]. Reserve zero for cleared texels and
    // a negative value for single-ray mirrors.
    // lr:opaque empty_frames = select(class_base + (empty_frames + 1.) * 4. + 1. + finish, -1., most <= 1.5);
    // At a four-donor reveal the native streak is zero and Lumen's
    // packed finish is >= 4. Tag those values reversibly, preserving -1 mirrors.
    // rr:reveal if (foreground == 4u) { empty_frames = select(-empty_frames, -2., empty_frames == 0.); }
    textureStore(rr_out_b, hp, vec4<f32>(n, mix(mom.yz, vec2<f32>(y, y * y), 1.0 / n), empty_frames));
}

// ---------------------------------------------------------------------------
// sf:DYNAMIC_LIGHTING+
// At a secondary surface the previous screen is insufficient. Gather the
// radiance field at the world-space hit, replacing the rig's sky term once.
// Direct sun, real lamps and self-emission are still evaluated at the hit.
fn rr_bounced_hit(h: RtHit, o: vec3f, d: vec3f, spec_hit: bool) -> vec3f {
    let bounce = rc_sample_irradiance(o + h.t * d, h.n, -d);
    let coverage = select(clamp(bounce.a, 0.0, 1.0), 0.0, (h.flags & RT_HF_WATER) != 0u);
    var fallback = 0.0;
    // Outside the probe volume a visibility query must still reach the sky.
    // A closed ceiling and a downward-facing hit admit no environment fill.
    if (coverage < 0.999 && h.n.y > -0.99 && (h.flags & RT_HF_WATER) == 0u) {
        let p = o + d * h.t + h.n * 0.01;
        let sky_dir = normalize(h.n + vec3f(0., 1., 0.));
        fallback = (1.0 - coverage) * rr.params.z * rt_sun_visible(p, sky_dir, rr.fwd.w);
    }
// sf:DYNAMIC_LIGHTING&!RT_REFINE+
    let direct = rt_hit_light_ex(h, o, d, fallback, 2.0 * rr.fwd.w, spec_hit);
// sf:DYNAMIC_LIGHTING&RT_REFINE+
    let direct = rt_hit_light_ex(h, o, d, fallback, 2.0 * rr.fwd.w, 1.0, spec_hit);
// sf:DYNAMIC_LIGHTING+
    return direct + clamp(h.albedo, vec3f(0.0), vec3f(1.0)) * bounce.rgb * (coverage / LK_PI);
}
// sf:end
// Stage 3: a-trous. In: a the history (or the previous pass), b this frame's
// normal and depth, c this frame's moments. rr_step: x the step, y 1 on the
// last pass, z the pass. Out: a the filtered result; the last pass also
// writes c, the view depth (RR_NONE where there is no result).
// ---------------------------------------------------------------------------

fn rr_ray_rel(hp: vec2<i32>, vd: f32) -> vec3<f32> {
    let dims = vec2<f32>(rr.size.zw);
    let uv = (vec2<f32>(hp * 2) + 0.5) / dims;
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 1.0, 1.0);
    let w = look.inv_view_proj * ndc;
    let dir = w.xyz / w.w;
    return dir * (vd / max(dot(dir, rr.fwd.xyz), 1e-6));
}

// sf:LAKE_REFLECTIONS+
// The calm ray has no stochastic microfacet offset. Integrate its narrow
// angular lobe in the existing half-resolution filter passes. Across the
// view the lobe foreshortens at grazing angles. Along the view it broadens
// as the projected pixel outgrows the shortest resolved wave packets.
fn rr_lake_lobe(hp: vec2i, vd: f32, c: vec4f, rough: f32, vertical: bool) -> vec4f {
    let height = rr_ray_rel(hp, vd).y;
    let cosine = clamp(abs(height) / vd, 0.001, 1.0);
    let rows = f32(rr.size.y);
// sf:WAVE_OPTICS&LAKE_REFLECTIONS+
    // The lake material has already folded the projected wave footprint
    // into roughness. Applying it twice blurs calm reflected banks.
    let alpha = rough * rough;
    let projected = 2.0 * rows * alpha * c.w / max(vd + c.w, 0.001);
    let sigma = clamp(projected * select(cosine, 1.0, vertical), 0.46, 1.45);
// sf:LAKE_REFLECTIONS&!WAVE_OPTICS+
    let footprint = vd / (rows * cosine);
    let lost = smoothstep(0.085, 0.96, footprint);
    let alpha = mix(rough * rough, 0.008, lost);
    let projected = 2.0 * rows * alpha * c.w / max(vd + c.w, 0.001);
    let sigma = clamp(projected * select(cosine, 1.0, vertical), 0.5, 2.5);
// sf:LAKE_REFLECTIONS+
    let axis = select(vec2i(1, 0), vec2i(0, 1), vertical);
    let radius = min(5, i32(ceil(2.0 * sigma)));
    var sum = c.rgb;
    var total = 1.0;
    for (var i = -radius; i <= radius; i++) {
        let q = hp + axis * i;
        if (i == 0 || any(q < vec2i(0)) || any(q >= vec2i(rr.size.xy))) { continue; }
        let z = textureLoad(rr_in_b, q, 0).w;
        if (z <= 0.0 || textureLoad(rr_gb_c, q * 2, 0).a >= 0.0) { continue; }
        if (abs(rr_ray_rel(q, z).y - height) > 0.01) { continue; }
        let w = exp(-0.5 * f32(i * i) / (sigma * sigma));
        sum += w * textureLoad(rr_in_a, q, 0).rgb;
        total += w;
    }
    return vec4f(sum / total, c.w);
}
// sf:end

@compute @workgroup_size(8, 8)
fn rr_atrous(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= rr.size.x || gid.y >= rr.size.y) {
        return;
    }
    let hp = vec2<i32>(gid.xy);
    let last = rr_step.y == 1u;
    let g0 = textureLoad(rr_in_b, hp, 0);
    if (last) {
        textureStore(rr_out_c, hp, vec4<f32>(g0.w));
    }
    if (g0.w < 0.0) {
        textureStore(rr_out_a, hp, vec4<f32>(0.0));
        return;
    }
    let c0 = textureLoad(rr_in_a, hp, 0);
    let px = min(hp * 2, vec2<i32>(rr.size.zw) - 1);
// sf:LAKE_REFLECTIONS-
    let r0 = textureLoad(rr_gb_c, px, 0).a;
// sf:LAKE_REFLECTIONS+
    let signed_rough = textureLoad(rr_gb_c, px, 0).a;
    let r0 = abs(signed_rough);
    if (signed_rough < 0.0 && r0 < RR_MIRROR && rr_step.x > 0u && (last || rr_step.z == 0u)) {
        textureStore(rr_out_a, hp, rr_lake_lobe(hp, g0.w, c0, r0, last));
        return;
    }
// sf:end
// sf:RT_REFINE-
    // the filter's reach: none on a mirror, the whole kernel from roughness 0.4.
    let reach = smoothstep(RR_MIRROR, 0.4, r0);
// sf:RT_REFINE+
    // (`--rt-refine`) the filter's reach: none to roughness 0.11 (a polished floor's long streaks stay
    // sharp), the whole kernel from 0.36.
    let reach = smoothstep(0.11, 0.36, r0);
// sf:end
// sf:SURFACE_LIGHTING&!STABLE_REFLECTIONS+
    let step = select(i32(rr_step.x), 3, rr_step.x == 2u && r0 > 0.25);
// sf:!SURFACE_LIGHTING|STABLE_REFLECTIONS+
    // Vary reach rather than jumping to a different set of neighbours
    // as projected roughness changes with viewing angle and distance.
    let step = i32(rr_step.x);
// sf:end
    if (step == 0 || reach <= 0.0) {
        textureStore(rr_out_a, hp, c0);
        return;
    }
    let dims = vec2<i32>(rr.size.xy);
    // lr:opaque let receiver = textureLoad(rr_gb_n, px, 0).a;
    let p0 = rr_ray_rel(hp, g0.w);
    let kern = array<f32, 5>(0.0625, 0.25, 0.375, 0.25, 0.0625);
// sf:RT_REFINE-
    let tol = 0.25 * (1.0 + 0.02 * g0.w) * f32(step);
// sf:RT_REFINE+
    let tol = min(0.25, max(0.010, g0.w * 0.035)) * (1.0 + 0.02 * g0.w) * f32(step); // (`--rt-refine`) tighter up close
// sf:end
    let m0 = textureLoad(rr_in_c, hp, 0);
    let sd = sqrt(max(m0.z - m0.y * m0.y, 0.0)) / (1.0 + f32(rr_step.z));
    let y0 = lk_luma(c0.rgb);
    let lstop = RR_LUMA_SIGMA * sd + 0.2 * max(y0, 1e-3);
// sf:SURFACE_LIGHTING&STABLE_REFLECTIONS+
    // A footprint with no lit rays has no estimate of relative variance.
    // Let matching rough surfaces share evidence across the edge of the
    // highlight. Depth, normal and finish still reject other surfaces.
    let short = 1. - smoothstep(1., 6., m0.x);
    let noisy = smoothstep(0.25, 0.75, (sd + 1e-6) / (m0.y + 1e-6));
    let pool = max(short, noisy) * rr_pool_weight(r0);
// sf:end
    var sum = vec4<f32>(0.0);
    var wsum = 0.0;
    for (var dy = -2; dy <= 2; dy++) {
        for (var dx = -2; dx <= 2; dx++) {
            let q = hp + vec2<i32>(dx, dy) * step;
            if (any(q < vec2<i32>(0)) || any(q >= dims)) {
                continue;
            }
            let gq = textureLoad(rr_in_b, q, 0);
            if (gq.w < 0.0) {
                continue;
            }
            // lr:opaque if (textureLoad(rr_gb_n, q * 2, 0).a != receiver) { continue; }
// sf:LAKE_REFLECTIONS-
            let rq = textureLoad(rr_gb_c, min(q * 2, vec2<i32>(rr.size.zw) - 1), 0).a;
// sf:LAKE_REFLECTIONS+
            let rq = abs(textureLoad(rr_gb_c, min(q * 2, vec2<i32>(rr.size.zw) - 1), 0).a);
// sf:end
            let wn = pow(max(dot(g0.xyz, gq.xyz), 0.0), 64.0);
            let pq = rr_ray_rel(q, gq.w);
            let wp = exp(-abs(dot(pq - p0, g0.xyz)) / tol);
            let wr = exp(-abs(rq - r0) * 12.0);
            let cq = textureLoad(rr_in_a, q, 0);
// sf:SURFACE_LIGHTING-
            let wl = exp(-abs(lk_luma(cq.rgb) - y0) / lstop);
// sf:SURFACE_LIGHTING+
            let yq = lk_luma(cq.rgb);
// sf:SURFACE_LIGHTING&!STABLE_REFLECTIONS+
            let short = 1. - smoothstep(1., 6., m0.x);
            let noisy = smoothstep(0.25, 0.75, sd/max(m0.y, 1e-6));
            let uncertain = select(0., max(short, noisy), r0 > 0.25 && abs(rq - r0) < 0.08);
// sf:SURFACE_LIGHTING&STABLE_REFLECTIONS+
            let uncertain = select(0., pool, abs(rq - r0) < 0.08);
// sf:SURFACE_LIGHTING+
            let wl = exp(-abs(yq - y0) / max(lstop, uncertain * 4. * max(y0, yq)));
// sf:end
            let centre = dx == 0 && dy == 0;
            let k = select(kern[dx + 2] * kern[dy + 2] * reach, kern[2] * kern[2], centre);
            let w = k * wn * wp * wr * wl;
            sum = sum + cq * w;
            wsum = wsum + w;
        }
    }
    textureStore(rr_out_a, hp, select(c0, sum / wsum, wsum > 1e-6));
}
