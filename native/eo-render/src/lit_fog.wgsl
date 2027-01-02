// the fog lit by the local lights (lighting, `--lit-fog`; lit_fog.rs), appended
// to look_common.wgsl (which carries sky_common.wgsl), eo-sky lit_fog::wgsl's
// constants and lit_fog.rs's. A froxel volume aligned with the light clusters'
// view frustum (the clusters' screen tiles and their log-depth range,
// `skyu.cluster` near .. far, unjittered camera), two passes:
//
// 1. `lf_inject`, one invocation a froxel: the fog's extinction at a point
//    jittered through the froxel's depth (the volume's own fog: the marine
//    layer, the weather's veil, a continuous low deck, the haze, rain), the
//    light the clustered lamps and headlamps send toward the eye from it (each
//    light read the way `sky_local_lights` reads it: its cluster's list, its
//    shape, its range window; `lf_light_visibility` is where a light's shadow
//    multiplies it), blended with the last frame's froxel at the same world
//    point (a low history weight, lower still as the eye moves and the view of
//    the point turns; a history far from the new value is held to within
//    LF_CLAMP of it, so a moving headlamp's beam does not smear).
//    Out: rgb the radiance a unit-albedo droplet there sends to the eye, a the
//    extinction (1/m).
// 2. `lf_integrate`, one invocation a froxel column: front to back, the
//    in-scatter and transmittance from the eye to each slice's far face.
//
// The resolve (sky_resolve.wgsl `rs_lit_fog`) reads (2) at each pixel's depth
// and adds it to the scene: the volume (`vol_main`) already carries this fog's
// extinction, the sun and the sky's light in it.

struct LfLight {
    pos: vec3<f32>,
    intensity: f32,
    color: vec3<f32>,
    range: f32,
    dir: vec3<f32>,
    cos_outer: f32,
    cos_inner: f32,
    kind: u32,
    size: f32,
    pad: f32,
};

// car-beam-fns

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(27) var<storage, read> lx_interiors: array<InteriorVolume>;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var<storage, read> lf_lights: array<LfLight>;
@group(0) @binding(3) var<storage, read> lf_clusters: array<u32>;
// the cloud sheet (the marine layer's top and body), the cloud noise (its banks), the deck's base noise
@group(0) @binding(4) var lf_sheet: texture_2d<f32>;
@group(0) @binding(5) var lf_noise: texture_3d<f32>;
@group(0) @binding(6) var lf_deck: texture_3d<f32>;
@group(0) @binding(7) var lf_rep: sampler;
// the last frame's froxels (the other parity), a clamped linear sampler
@group(0) @binding(8) var lf_hist: texture_3d<f32>;
@group(0) @binding(9) var lf_lin: sampler;
@group(0) @binding(10) var lf_out: texture_storage_3d<rgba16float, write>;
// [0] the frame (`skyu.flags.y`) the volume was last integrated in
@group(0) @binding(11) var<storage, read_write> lf_state: array<u32>;
// the integration's input (this frame's froxels) and output
@group(0) @binding(12) var lf_src: texture_3d<f32>;
@group(0) @binding(13) var lf_integ: texture_storage_3d<rgba16float, write>;
// (`--god-rays`) cascaded sun shadows, far sun shadow rings, and cloud shadow map
@group(0) @binding(17) var lf_sun_shadow: texture_depth_2d_array;
@group(0) @binding(18) var lf_far_shadow: texture_depth_2d_array;
@group(0) @binding(19) var lf_cshadow: texture_2d<f32>;

/// The view depth (m) of slice coordinate `s` (0 .. slices): log-spaced from
/// the clusters' near to their far, as the clusters' slices are.
fn lf_depth(s: f32, slices: f32) -> f32 {
    return skyu.cluster.x * pow(skyu.cluster.y / skyu.cluster.x, s / slices);
}

/// The view ray through a froxel column's centre (camera basis, z = 1).
fn lf_view(ij: vec2<u32>, dims: vec3<u32>) -> vec3<f32> {
    let uv = (vec2<f32>(ij) + 0.5) / vec2<f32>(dims.xy);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    return vec3<f32>(ndc.x * skyu.cluster.z * skyu.cluster.w, ndc.y * skyu.cluster.z, 1.0);
}

fn lf_world(v: vec3<f32>, z: f32) -> vec3<f32> {
    return skyu.eye.xyz + (skyu.cam_right.xyz * v.x + skyu.cam_up.xyz * v.y + skyu.cam_fwd.xyz) * z;
}

/// The fog's extinction (1/m) at a world point, plus the marine bank's local
/// extinction and rolling ceiling: `(total_sigma, marine_sigma, marine_top)`.
/// Synced 1:1 with `sky_volume.wgsl` (`vol_main` + `vol_aerial`).
fn lf_density_info(p: vec3<f32>) -> vec3<f32> {
    let bits = skyu.flags.x;
    let mf_mode = skyu.cam_right.w;
    let cs_on = skyu.cirrus.z > 2.5;
    var s = 0.0;
    var marine_sig = 0.0;
    var marine_top = skyu.cloud3.y;
    // (B) the marine layer: its rolling top, its banks and thinner gaps.
    if (sky_on(bits, SKY_FOG) && (skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {
        let sh = textureSampleLevel(lf_sheet, lf_rep, (p.xz + skyu.cloud4.xy) / SKY_MARINE_TILE, 0.0);
        let fq = textureSampleLevel(lf_noise, lf_rep, (p + vec3<f32>(skyu.cloud4.x, 0.0, skyu.cloud4.y)) / 600.0, 1.0);
        if (mf_mode < 0.5) {
            var top = skyu.cloud3.y + skyu.cloud3.z * (sh.b * 2.0 - 1.0);
            let off = select(smoothstep(-13000.0, -16000.0, p.x), 1.0 - smoothstep(-16000.0, -13000.0, p.x), cs_on);
            if (skyu.cloud3.x <= 0.0) {
                top = top * 0.55;
            }
            let sig0 = max(skyu.cloud3.x, 0.35 * skyu.cloud3.w * off);
            let roll0 = mix(70.0, 180.0, off);
            let top_f = select(smoothstep(top, top - roll0, p.y), 1.0 - smoothstep(top - roll0, top, p.y), cs_on);
            marine_sig = sig0 * top_f * (0.55 + 0.9 * sh.a) * (0.35 + 1.3 * fq.r);
            marine_top = top;
        } else {
            // (`--marine-fog`) 2D SF geographic advection: Pacific -> Ocean Beach -> Golden Gate
            // Strait funnel tongue toward Alcatraz/Bay, damming at Twin Peaks & Marin Headlands,
            // lee rain-shadow over sunny downtown/SoMa/Mission. Matches `sky_volume.wgsl` 1:1.
            let gdir = vec2<f32>(0.970725, -0.240192);
            let gp = p.xz - vec2<f32>(-7500.0, -5700.0);
            let along = dot(gp, gdir);
            let across = abs(dot(gp, vec2<f32>(-gdir.y, gdir.x)));
            let half_w = mix(1750.0, 3400.0, clamp(along / 9000.0, 0.0, 1.0));
            let gate = (1.0 - smoothstep(half_w * 0.45, half_w * 1.25, across))
                * smoothstep(-4500.0, -500.0, along)
                * (1.0 - smoothstep(4800.0, 10800.0, along));
            let ocean = select(smoothstep(-5800.0, -11200.0, p.x), 1.0 - smoothstep(-11200.0, -5800.0, p.x), cs_on);
            let d_tp = length((p.xz - vec2<f32>(-3500.0, 3100.0)) / vec2<f32>(2600.0, 2800.0));
            let d_mh = length((p.xz - vec2<f32>(-8000.0, -7600.0)) / vec2<f32>(2800.0, 2200.0));
            let dam = max(exp(-d_tp * d_tp), exp(-d_mh * d_mh));
            let lee = smoothstep(-2800.0, 1200.0, p.x) * smoothstep(-4200.0, -1600.0, p.z);
            var sig0 = 0.0;
            var top = skyu.cloud3.y + skyu.cloud3.z * (sh.b * 2.0 - 1.0);
            var roll = 70.0;
            if (mf_mode > 1.5) {
                let adv = clamp(max(ocean, max(gate * 0.95, 0.45 * exp(-d_tp * d_tp))), 0.0, 1.0);
                let spatial = mix(max(adv, 0.14), max(adv * 0.65, 0.14), lee * 0.75);
                sig0 = skyu.cloud3.x * spatial;
                top = top + 45.0 * dam - 35.0 * (1.0 - adv);
                roll = mix(55.0, 95.0, 1.0 - adv);
            } else if (skyu.cloud3.x > 0.0) {
                let adv = clamp(max(ocean, gate), 0.0, 1.0);
                sig0 = skyu.cloud3.x * mix(0.62, 1.15, adv);
                top = top + 35.0 * dam;
                roll = mix(75.0, 60.0, adv);
            } else {
                let off_clear = select(smoothstep(-11500.0, -15000.0, p.x), 1.0 - smoothstep(-15000.0, -11500.0, p.x), cs_on);
                let gate_mouth = (1.0 - smoothstep(1400.0, 3200.0, across))
                    * smoothstep(-5000.0, -1200.0, along)
                    * (1.0 - smoothstep(-200.0, 1600.0, along));
                let off = clamp(max(off_clear, gate_mouth * 0.55), 0.0, 1.0);
                sig0 = 0.40 * skyu.cloud3.w * off;
                top = top * 0.58;
                roll = 140.0;
            }
            let wisp = (0.30 + 1.15 * fq.r) * (0.72 + 0.56 * fq.g);
            let top_f = select(smoothstep(top, top - roll, p.y), 1.0 - smoothstep(top - roll, top, p.y), cs_on);
            marine_sig = sig0 * top_f * (0.55 + 0.9 * sh.a) * wisp;
            marine_top = top;
        }
        s = s + marine_sig;
    }
    if (cs_on) {
        // (`--cloud-sculpt`) Couple closed-form analytical Exponential Height Fog basin density
        // directly into near-field `0.5..300 m` froxels (`09-bay-exp-fog`, matches `sky_volume.wgsl` 1:1).
        let cs_storm_lf = smoothstep(6.0, 16.0, skyu.wet.z) * smoothstep(0.78, 0.94, skyu.cloud0.z);
        let exp_mar = clamp(skyu.cloud3.x / 0.0040, 0.0, 1.0) * (1.0 - cs_storm_lf) * (1.0 - clamp(skyu.atmo3.x * 0.82, 0.0, 0.82));
        if (exp_mar > 0.001) {
            s = s + 0.00024 * exp_mar * exp(-max(p.y - SKY_SEA_Y, 0.0) / 115.0);
        }
    }
    // the weather's veil (`vol_aerial`: the range-fog law, 95 % at `atmo3.w`) under the low deck's top,
    // gated by SKY_FOG, scaled linearly by `atmo3.x`, and coordinated with the marine layer to avoid
    // triple-stacking fog extinction when `--marine-fog` is on.
    if (sky_on(bits, SKY_FOG) && skyu.atmo2.x > 0.5 && skyu.atmo3.x > 0.0 && p.y <= skyu.cloud0.y) {
        let marine_w = clamp(skyu.cloud3.x / 0.00435, 0.0, 1.0);
        let veil_k = select(1.0, mix(1.0, 0.35, marine_w), mf_mode >= 0.5);
        s = s + (3.0 / max(skyu.atmo3.w, 1.0)) * skyu.atmo3.x * veil_k;
    }
    // (C) a continuous low deck the street stands in (fog's stratus from 60 m): sky_clouds.wgsl
    // `cl_shape`'s deck part, its base lowered and raised by the base noise, its rolls at their mean.
    let st = clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0);
    if (sky_on(bits, SKY_CLOUDS) && st > 0.0) {
        let h = (p.y - skyu.cloud0.x) / max(skyu.cloud0.y - skyu.cloud0.x, 1.0);
        if (h > 0.0 && h < 1.0) {
            let wxz = p.xz + skyu.cloud2.xy;
            let n = textureSampleLevel(lf_deck, lf_rep, vec3<f32>(wxz.x, p.y * mix(1.0, 0.6, st), wxz.y) / (LF_CL_BASE_TILE * (1.0 + st)), 0.0);
            let rainy = smoothstep(2.0, 8.0, skyu.wet.z);
            let base_lo = mix(0.06, 0.12, rainy) * smoothstep(0.35, 0.85, n.b);
            let crown = 0.75 + 0.25 * smoothstep(0.3, 0.8, 0.6 * n.g + 0.4 * n.b);
            let prof = smoothstep(base_lo, base_lo + 0.1, h) * (1.0 - smoothstep(0.7, 1.0, h / crown));
            let shape = mix(n.r, 0.625 * n.g + 0.25 * n.b + 0.125 * n.a, 0.3);
            let d = prof * (mix(0.62, 0.4, rainy) + mix(0.38, 0.6, rainy) * smoothstep(0.2, 0.8, shape));
            s = s + skyu.cloud1.x * skyu.cloud0.w * LF_CL_DENSITY * d * st;
        }
    }
    // ambient aerosol / haze: under cinematic look or `--haze-medium`, mirror `vol_cine_aerosol()`
    // so night haze remains intact even when `--no-shafts` is set and matches `vol_aerial`.
    let cine_haze_on = ((SF_CINEMATIC && sky_on(bits, SKY_CINEMATIC)) || skyu.atmo_o.w > 0.0) && skyu.atmo2.x > 0.5 && skyu.atmo3.y > 0.0;
    if (cine_haze_on) {
        let alt_deg = asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578;
        let low_sun = smoothstep(25.0, 8.0, alt_deg) * smoothstep(-4.0, 0.0, alt_deg);
        let sig_a = skyu.atmo3.y * (1.0 + LF_CINE_GOLDEN_GAIN * low_sun);
        let haze_h = select(LF_CINE_HAZE_H_M, skyu.atmo_o.w, skyu.atmo_o.w > 0.0);
        s = s + sig_a * exp(-max(p.y - LF_CINE_HAZE_DEAD_M, 0.0) / haze_h);
    } else if (sky_on(bits, SKY_SHAFTS)) {
        s = s + skyu.cloud4.z * exp(-max(p.y, 0.0) / max(skyu.cloud4.w, 1.0));
    }
    // (E) rain under a raining deck (Marshall-Palmer, its cells at their mean).
    let rate = skyu.wet.z;
    if (sky_on(bits, SKY_RAIN) && rate > 0.5 && skyu.cloud0.z > 0.75 && p.y < skyu.cloud0.x) {
        s = s + 3.912 / mix(6000.0, 1800.0, clamp(rate / 20.0, 0.0, 1.0)) * LF_RAIN_MEAN;
    }
    return vec3<f32>(s, marine_sig, marine_top);
}

/// Henyey-Greenstein (eo-sky lit_fog::hg).
fn lf_hg(c: f32, g: f32) -> f32 {
    let x = max(1.0 + g * g - 2.0 * g * c, 1e-5);
    return (1.0 - g * g) / (12.566371 * x * sqrt(x));
}

/// The lobe after `tau` of fog on the light's whole path (eo-sky
/// lit_fog::glow_phase): the droplets' HG(g) unscattered, HG(g^2) once, HG(g^3) more.
fn lf_phase(c: f32, tau: f32) -> f32 {
    let e = exp(-tau);
    let g2 = LF_G * LF_G;
    return e * (lf_hg(c, LF_G) + tau * lf_hg(c, g2)) + max(1.0 - e * (1.0 + tau), 0.0) * lf_hg(c, g2 * LF_G);
}

/// Raw cascaded sun shadow visibility (0..1) at `p` and view depth `vd`.
fn lf_cascade_vis(p: vec3<f32>, vd: f32) -> f32 {
    let split = look.cascade_split.xyz;
    var c = 0;
    if (vd > split.x) {
        c = 1;
    }
    if (vd > split.y) {
        c = 2;
    }
    let clip = look.cascade_vp[c] * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    if (any(uv < vec2<f32>(0.0)) || any(uv > vec2<f32>(1.0)) || clip.z < 0.0 || clip.z > 1.0) {
        return 1.0;
    }
    return textureSampleCompareLevel(lf_sun_shadow, lk_shadow_cmp, uv, c, clip.z + look.cascade_bias[c].y);
}

/// Raw far sun shadow visibility (0..1) from the far rings (`far_shadow.wgsl`).
fn lf_far_vis_raw(p: vec3<f32>) -> f32 {
    var vis = 0.0;
    var rest = 1.0;
    let rings = u32(look.lx[9].x + 0.5);
    for (var k = 0u; k < rings; k = k + 1u) {
        let r = 1u + 4u * k;
        let prm = look.lx[r + 3u];
        if (prm.w <= 0.0) {
            continue;
        }
        let q = vec4<f32>(p, 1.0);
        let c = vec3<f32>(dot(look.lx[r], q), dot(look.lx[r + 1u], q), dot(look.lx[r + 2u], q));
        let uv = vec2<f32>(c.x * 0.5 + 0.5, 0.5 - c.y * 0.5);
        let e = min(min(uv.x, 1.0 - uv.x), min(uv.y, 1.0 - uv.y));
        let radial = 1.0 - smoothstep(prm.w * look.lx[9].z, prm.w, length(p.xz - look.cam_pos.xz));
        let w = smoothstep(0.0, look.lx[9].y, e) * radial * select(0.0, 1.0, c.z >= 0.0 && c.z <= 1.0);
        if (w > 0.0) {
            let v = textureSampleCompareLevel(lf_far_shadow, lk_shadow_cmp, uv, i32(prm.x + 0.5), c.z);
            vis = vis + rest * w * v;
            rest = rest * (1.0 - w);
            if (rest <= 0.0) {
                break;
            }
        }
    }
    return vis + rest;
}

/// Combined cascaded + far sun visibility (0..1) with smooth crossfade across `cascade_split.z`.
fn lf_sun_visibility(p: vec3<f32>, vd: f32) -> f32 {
    if (look.key_dir.w <= 0.0) {
        return 1.0;
    }
    let split = look.cascade_split.xyz;
    let far_on = lk_lx_on(LX_BIT_FAR_SHADOWS) && look.lx[9].x > 0.0;
    if (vd < split.z) {
        let vc = lf_cascade_vis(p, vd);
        let blend = smoothstep(split.z * 0.85, split.z, vd);
        if (blend > 0.0 && far_on) {
            return mix(1.0, mix(vc, lf_far_vis_raw(p), blend), look.key_dir.w);
        }
        return mix(1.0, vc, look.key_dir.w);
    }
    if (far_on) {
        return mix(1.0, lf_far_vis_raw(p), look.key_dir.w);
    }
    return 1.0;
}

/// Cloud deck transmittance toward the key at `p` (matches `sky_volume.wgsl::vol_cloud_t`).
fn lf_cloud_t(p: vec3<f32>) -> f32 {
    if (!sky_on(skyu.flags.x, SKY_CLOUD_SHADOWS) || look.key_dir.y <= 0.06) {
        return 1.0;
    }
    let tc = sky_cshadow_at(lf_cshadow, lf_rep, p, look.key_dir.xyz, look.cam_pos.xyz, SKY_SEA_Y);
    return mix(tc, skyu.cloud1.w, clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0));
}

/// (`--god-rays`) Directional shadow-occluded sun in-scatter per metre (`sigma_eff * L`) at froxel `p`.
/// Combines:
/// 1. Base outdoor crepuscular god-rays (`sigma * base_sun_rgb`), handing off cleanly to
///    `sky_volume.wgsl` far shafts at the froxel frustum far plane (`300 m`);
/// 2. Strictly forward-scattered crepuscular sun shafts (`cos_sun > 0.45`, carved cleanly by
///    `vis_sun` without neighbor-probe smoke blobs on exterior foliage or eaves) + soft coastal
///    Mie solar/horizon aureole (`C1`-smooth envelopes so 4K stays banding-free).
fn lf_sun_scatter(p: vec3<f32>, vd: f32, dir: vec3<f32>, sigma: f32, marine_sig: f32, marine_top: f32) -> vec3<f32> {
    if (skyu.cam_fwd.w <= 0.5 || !sky_on(skyu.flags.x, SKY_SHAFTS) || look.key_dir.w <= 0.0 || skyu.sun_rad.w >= 0.5 || skyu.atmo.y <= -0.05) {
        return vec3<f32>(0.0);
    }
    let cs_on = skyu.cirrus.z > 2.5;
    let cs_storm_kill = select(1.0, smoothstep(0.04, 0.25, skyu.cloud1.w), cs_on && skyu.wet.z > 6.0);
    let alt_deg = asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578;
    let day_sun = smoothstep(-3.0, 1.5, alt_deg) * cs_storm_kill;
    if (day_sun <= 0.0) {
        return vec3<f32>(0.0);
    }
    let vis_sun = lf_sun_visibility(p, vd);
    if (vis_sun <= 1e-4) {
        return vec3<f32>(0.0);
    }
    let sun_dir = select(look.key_dir.xyz, skyu.beam.yzw, lk_lx_on(LX_BIT_SMOOTH_TIME));
    let cos_sun = dot(dir, sun_dir);
    let ph_sun = min(LF_SUN_FWD_SHARE * lf_hg(cos_sun, LF_SUN_G1) + (1.0 - LF_SUN_FWD_SHARE) * lf_hg(cos_sun, LF_SUN_G2), 2.8);
    let low_sun = smoothstep(28.0, 6.0, alt_deg) * smoothstep(-3.0, 0.5, alt_deg);
    let gain = mix(0.28, 0.62, low_sun) * day_sun;
    var sun_atten = 1.0;
    if (marine_sig > 0.0 && p.y < marine_top) {
        let tau_up = min(marine_sig * (marine_top - p.y) / max(sun_dir.y, 0.06), 8.0);
        // Similarity-reduced overhead attenuation `(1 - g) ~ 0.12` so forward-scattered
        // golden-hour sunlight penetrates down into foggy street canyons.
        sun_atten = exp(-tau_up * 0.12);
    }
    let cloud_t = lf_cloud_t(p);
    let sun_luma_ref = max(dot(skyu.sun_rad.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.1);
    var sun_rgb = skyu.sun_rad.xyz * (vis_sun * cloud_t * sun_atten * ph_sun * gain * LF_ALBEDO);
    let sun_cap = sun_luma_ref * 1.45;
    let sl = dot(sun_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (sl > sun_cap) {
        sun_rgb = sun_rgb * (sun_cap / sl);
    }
    // (`--photoreal`) Keep clear-air near-camera foreground (0..24 m) free of golden-hour
    // fog smear over glass storefronts while preserving marine/fog shafts and canyon beams.
    let cs_clear = cs_on && skyu.cloud3.x <= 0.0002 && skyu.atmo3.x <= 0.15;
    let near_clean = select(
        select(1.0, smoothstep(12.0, 36.0, vd), SF_PHOTOREAL && skyu.cloud3.x <= 0.0002 && skyu.atmo3.x <= 0.15),
        smoothstep(32.0, 120.0, vd) * 0.22,
        cs_clear,
    );
    var in_scat = sun_rgb * (sigma * near_clean);

    // Cinematic strictly forward-scattered crepuscular sun shafts + soft coastal Mie solar/horizon
    // aureole (zero isotropic side/back-scatter, zero neighbor-probe smoke blobs on outdoor trees,
    // hillsides, or building eaves; C1-smooth angular/depth envelopes so 4K stays banding-free).
    if (SF_CINEMATIC_SHADERS && SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC) && cos_sun > 0.0) {
        let clear_air = 1.0 - clamp(skyu.atmo3.x, 0.0, 1.0) * 0.85;
        if (clear_air > 0.05) {
            let cs = max(cos_sun, 0.0);
            let mie_col = mix(vec3<f32>(1.05, 0.99, 0.90), vec3<f32>(1.24, 0.94, 0.60), low_sun);
            let alt_damp = exp(-max(p.y - 25.0, 0.0) / 360.0);

            // (1) Delicate forward-scattered crepuscular sun shafts (`vd = 2 .. 68 m`),
            // strictly gated to `cos_sun > 0.45` so outdoor air away from the sun stays crystal clear.
            let fwd_ray = select(smoothstep(0.45, 0.88, cs), smoothstep(0.62, 0.94, cs), cs_clear);
            let ray_in = select(smoothstep(2.0, 7.0, vd), smoothstep(24.0, 58.0, vd), SF_PHOTOREAL);
            let ray_dist = ray_in * (1.0 - smoothstep(38.0, 68.0, vd)) * alt_damp;
            let ph_ray = min(lf_hg(cs, 0.82), 2.6) * fwd_ray;
            let sig_ray = select(mix(0.00018, 0.00072, low_sun), mix(0.00009, 0.00028, low_sun), SF_PHOTOREAL) * ray_dist * clear_air * select(1.0, 0.40, cs_clear);

            // (2) Soft coastal Mie forward-scattered sunlight glow around the sun & horizon (`vd > 14 m`).
            // Under `--cloud-sculpt` clear air, tightly focus the aureole (`~12-18 deg`) so zero wide
            // khaki-beige glare pancake leaks over golden-hour skies & foreground silhouettes (`02`, `03`, `07`, `08`).
            let ang_gate = smoothstep(0.0, 0.24, cs);
            let cs_ang_gate = smoothstep(0.82, 0.97, cs);
            let mie_fwd = select(
                (pow(cs, 4.5) * 0.28 + min(lf_hg(cs, 0.84), 2.2) * 0.13) * ang_gate,
                (pow(cs, 14.0) * 0.14 + min(lf_hg(cs, 0.90), 1.8) * 0.06) * cs_ang_gate,
                cs_clear,
            );
            let hz_glow = select(
                exp(-max(dir.y, 0.0) * 6.5) * (0.28 + 0.72 * low_sun) * pow(cs, 2.2) * 0.18 * ang_gate,
                exp(-max(dir.y, 0.0) * 10.0) * (0.20 + 0.80 * low_sun) * pow(cs, 12.0) * 0.06 * cs_ang_gate,
                cs_clear,
            );
            let mie_dist = select(smoothstep(14.0, 75.0, vd), smoothstep(45.0, 140.0, vd), SF_PHOTOREAL) * alt_damp;
            let sig_mie = select(mix(0.00013, 0.00038, low_sun), mix(0.00008, 0.00022, low_sun), SF_PHOTOREAL) * mie_dist * clear_air * select(1.0, 0.12, cs_clear);

            let total_phase_sig = ph_ray * sig_ray + (mie_fwd + hz_glow) * sig_mie;
            if (total_phase_sig > 0.0) {
                var mie_rgb = skyu.sun_rad.xyz * mie_col * (vis_sun * cloud_t * sun_atten * day_sun);
                let mie_cap = sun_luma_ref * 1.15;
                let ml = dot(mie_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                if (ml > mie_cap) {
                    mie_rgb = mie_rgb * (mie_cap / ml);
                }
                in_scat = in_scat + mie_rgb * total_phase_sig;
            }
        }
    }
    // (`--cloud-sculpt`) Physically lit golden-hour street-canyon dust / coastal sea-spray
    // micro-aerosol luminance (`10-golden-dust-haze`, strictly low-altitude `p.y < 95 m`,
    // `sun.y` `0.03..0.28`, shadow-carved by `vis_sun`, zero fairy-dust noise, zero `02`/`08` glare).
    if (cs_on && p.y < 95.0 && cos_sun > 0.12) {
        let dust_sun = smoothstep(0.03, 0.09, skyu.atmo.y) * (1.0 - smoothstep(0.24, 0.34, skyu.atmo.y));
        let dust_el = 1.0 - smoothstep(0.06, 0.22, dir.y);
        let dust_w = dust_sun * dust_el * (1.0 - clamp(skyu.atmo3.x * 0.85, 0.0, 0.85));
        if (dust_w > 0.002) {
            let dust_h = exp(-max(p.y - SKY_SEA_Y, 0.0) / 42.0) * (1.0 - smoothstep(55.0, 95.0, p.y));
            let dust_dist = smoothstep(8.0, 28.0, vd) * (1.0 - smoothstep(140.0, 260.0, vd));
            let vis_sharp = smoothstep(0.15, 0.85, vis_sun);
            let cs_d = max(cos_sun, 0.0);
            let ph_dust = min(0.68 * lf_hg(cs_d, 0.78) + 0.32 * lf_hg(cs_d, 0.32), 2.2) * smoothstep(0.12, 0.65, cs_d);
            let sig_dust = 0.00026 * dust_w * dust_h * dust_dist * vis_sharp;
            if (sig_dust > 1e-7) {
                var dust_rgb = skyu.sun_rad.xyz * vec3<f32>(1.18, 0.96, 0.68) * (cloud_t * sun_atten * day_sun);
                let d_cap = sun_luma_ref * 0.95;
                let dl = dot(dust_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
                if (dl > d_cap) {
                    dust_rgb = dust_rgb * (d_cap / dl);
                }
                in_scat = in_scat + dust_rgb * (ph_dust * sig_dust);
            }
        }
    }
    return in_scat;
}

/// (lighting, `--light-shadows`, `--headlight-shadows`; light_shadow.rs) A
/// light's visibility from a point of the fog, 0 (shadowed) .. 1: its record's
/// spare word carries its shadow map's tile + 1 (0 with the options off, -1
/// for a light without a map: visible). `index` is the light's frame-list slot.
fn lf_light_visibility(index: u32, li: LfLight, p: vec3<f32>) -> f32 {
    // (`--lamps-stay-on-their-storey`)
    if (li.pad < -500.0 && p.y < li.pad + 1000.0) {
        return 0.0;
    }
    if (li.pad >= 1.0) {
        return ls_light_visibility(u32(li.pad) - 1u, p, vec3<f32>(0.0));
    }
    return 1.0;
}

// Clustered lamps and signal halos share one room lookup for each fog sample.
fn lf_room(p: vec3f) -> IvLightReceiver {
    return iv_light_receiver(p, TRUE_SOURCES);
}
// A mapped practical keeps the same diffuser and room as the unmapped lamp.
fn lf_shop_or_practical(kind: u32) -> bool {
    return kind == LF_SHOP_KIND || kind == 11u;
}
fn lf_shares_air(space: IvLightReceiver, li: LfLight) -> bool {
    let practical = lf_shop_or_practical(li.kind) && li.cos_outer < 0.0;
    return iv_receives_lamp(space, li.pos, practical);
}

/// One light's radiance toward the eye from a fog point `p` (a unit-albedo
/// droplet), `to_eye` the unit direction to the eye, `t_eye` the distance to
/// it, `sigma` the fog's extinction there, `rmin` the nearest a light is held
/// to (the froxel's own size: it stands for its whole cell).
fn lf_light(index: u32, li: LfLight, space: IvLightReceiver, p: vec3<f32>, to_eye: vec3<f32>, t_eye: f32, sigma: f32, rmin: f32) -> vec3<f32> {
    if (SF_LAMP_BOUNCE && li.kind == LF_BOUNCE_KIND) {
        return vec3<f32>(0.0); // (`--lamp-bounce`) a pool's bounce stands under the street: it lights no fog
    }
    // where the light leaves its luminaire: a props street light's (kind 3) source stands `size` m
    // over its head (the JS practical's lift, which widens the pool), its intensity carrying the
    // pool gain (1 + lift)^2 (sky_fx `fx_luminaire`): the fog glows round the head, not over it.
    var src = li.pos;
    var inten = li.intensity;
    if (li.kind == 3u && li.size > 0.0) {
        src = li.pos - vec3<f32>(0.0, li.size, 0.0);
        let g = 1.0 + LF_JS_SOURCE_LIFT_MH;
        inten = li.intensity / (g * g);
    }
    let d = p - src;
    let dist = length(d);
    if (dist >= li.range || inten <= 0.0) {
        return vec3<f32>(0.0);
    }
    let lt = d / max(dist, 1e-4); // the light's direction of travel
    let w = clamp(1.0 - pow(dist / li.range, 4.0), 0.0, 1.0);
    var shape = 1.0;
    var area_r2 = 0.0;
    var is_rear = false;
    if (li.kind == 2u || (li.kind == 3u && li.size == 0.0)) {
        // Indicators, reversing lamps and unlifted spots carry their own
        // axis. The point and roof strobe ramps end at or below -1. Legacy
        // unshaped points have two zero cutoffs and light the whole sphere.
        let ca = dot(lt, li.dir);
        if (li.cos_inner > li.cos_outer) {
            shape = smoothstep(li.cos_outer, li.cos_inner, ca);
        } else if (li.kind == 3u || li.cos_outer != 0.0) {
            shape = select(0.0, 1.0, ca >= li.cos_outer);
        }
    } else if (li.kind == 0u || li.kind == 3u) {
        // a street luminaire (the fallback's, a props street light's head): the cobra head's
        // batwing out along the street and its tail to the horizontal (eo-sky
        // lit_fog::luminaire_shape), the light a lamp seen down the street sends toward the eye.
        // (the surfaces keep their pools' shapes: the fallback's 75 deg cut-off, the props
        // practical's spot cone)
        let ca = dot(lt, select(li.dir, vec3<f32>(0.0, -1.0, 0.0), li.kind == 3u));
        let tail = pow(clamp(ca / LF_LUMINAIRE_COS_FULL, 0.0, 1.0), LF_LUMINAIRE_TAIL_POWER);
        shape = (1.0 + 1.5 * (1.0 - ca * ca)) * tail;
    } else if (li.kind == 1u) {
        // a low beam (sky_light.wgsl): the hot spot just under the cut-off, the foreground
        // falling as (2.5 deg / depression)^2, the glare zone over the cut-off; sideways the cone.
        // (the surfaces' near-field limit is not taken: the beam lights the fog from the lens out.)
        let dep = asin(clamp(-lt.y, -1.0, 1.0)) * 57.29578;
        var vert = 1.0;
        if (dep < 0.6) {
            vert = 0.031;
        } else if (dep < 1.3) {
            vert = mix(0.031, 1.0, (dep - 0.6) / 0.7);
        } else if (dep > 2.5) {
            vert = (2.5 / dep) * (2.5 / dep);
        }
        let hl = normalize(vec2<f32>(lt.x, lt.z) + vec2<f32>(1e-6, 0.0));
        let ha = normalize(vec2<f32>(li.dir.x, li.dir.z) + vec2<f32>(1e-6, 0.0));
        shape = vert * smoothstep(li.cos_outer, li.cos_inner, dot(hl, ha));
        // car-beam-site: shape = car_beam_toward(-lt, li.dir, li.cos_outer, li.cos_inner, li.size, 100.0);
        if (TRUE_SOURCES && li.size < 0.5) {
            shape = sf_head_lamp_shape(-lt, li.dir); // (head_lamp.rs) the rule's beam
        }
    } else if (lf_shop_or_practical(li.kind)) {
        // Storefront window (`cos_outer >= 0`): outward hemisphere cone projects warm mist glow
        // onto the sidewalk without bleeding 360 deg behind solid walls; finite-area softening
        // matches `sky_light.wgsl`. Interior ceiling tubes (`cos_outer < 0`) cast gentle downward mist.
        let ca = dot(lt, li.dir);
        if (li.cos_outer >= 0.0) {
            shape = smoothstep(li.cos_outer, li.cos_inner, ca) * 0.55;
            area_r2 = 0.85 * max(li.size, 0.5);
        } else {
            shape = smoothstep(-0.35, 0.45, ca) * 0.35;
            area_r2 = 0.25 * max(li.size, 0.2);
        }
    } else if (li.kind == LF_NEON_KIND) {
        // Neon fascia / blade / window sign: wide colored mist lobe facing out from the sign
        // with finite-area softening, clipped cleanly behind solid masonry.
        shape = smoothstep(li.cos_outer, li.cos_inner, dot(lt, li.dir));
        area_r2 = 0.35 * max(li.size, 0.12);
    } else if (SF_CAR_LAMPS && li.kind == SF_REAR_LAMP_KIND) {
        // (`--car-lamps`) restrained ruby mist aura behind receding rear lamps so dark vehicle
        // tailgates and rear glass stay crisp rather than swallowed in a glowing red froxel cloud.
        shape = sf_rear_lamp_shape(lt, li.dir) * 0.16 * smoothstep(0.25, 1.0, dist);
        area_r2 = 0.65;
        is_rear = true;
    } else if ((SF_SIGNAL_SPILL || SF_REAR_LAMPS) && (li.kind == NT_SIGNAL_KIND || li.kind == NT_REAR_KIND)) {
        // (`--signal-spill`, `--rear-lamps`) a signal lens's or rear lamp's directional lobe:
        // signals hug close to the lens in mist (`0.15..0.55 m`); rear lamps stay tightly
        // restrained behind the bumper (`0.16x`, `0.25..1.0 m` ramp, softened near-field)
        // so braking vehicles keep crisp dark tailgates and rear windows.
        let sig = li.kind == NT_SIGNAL_KIND;
        shape = nt_lobe(lt, li.dir, select(NT_REAR_V, NT_SIGNAL_V, sig), select(NT_REAR_H, NT_SIGNAL_H, sig))
            * select(0.16 * smoothstep(0.25, 1.0, dist), smoothstep(0.15, 0.55, dist), sig);
        if (!sig) {
            area_r2 = 0.65;
            is_rear = true;
        }
    }
    if (shape <= 0.0) {
        return vec3<f32>(0.0);
    }
    var w_eff = w;
    if (is_rear) {
        // Keep rear-lamp mist localized near the bumper (~9 m) instead of veiling the entire
        // camera-to-car path in a long crimson tunnel.
        let rear_range = min(li.range, 9.0);
        if (dist >= rear_range) {
            return vec3<f32>(0.0);
        }
        w_eff = clamp(1.0 - pow(dist / rear_range, 2.5), 0.0, 1.0);
    }
    if (!lf_shares_air(space, li)) { return vec3f(0.); }
    let tau_l = sigma * dist;
    // Soften the near-field singularity while keeping crisp Mie aureoles around streetlamps,
    // headlights, neon, and signals in mist and rain; hold rear-lamp straight-back spike gentle.
    let rmin_eff = max(rmin, 0.42);
    let near_eye = smoothstep(0.45, 2.0, t_eye);
    let d2_eff = max(dist * dist + area_r2, rmin_eff * rmin_eff);
    let e = inten * shape * w_eff * w_eff * near_eye / d2_eff * exp(-tau_l * (1.0 - LF_G)) * lf_light_visibility(index, li, p);
    let phase_cap = select(10.5, 3.2, is_rear);
    let phase = min(lf_phase(dot(lt, to_eye), tau_l + sigma * t_eye), phase_cap);
    return li.color * (e * phase);
}

/// The clustered lights at a fog point (`sky_local_lights`' lookup).
fn lf_lights_at(space: IvLightReceiver, p: vec3<f32>, vz: f32, ndc: vec2<f32>, to_eye: vec3<f32>, t_eye: f32, sigma: f32, rmin: f32) -> vec3<f32> {
    if (!sky_on(skyu.flags.x, SKY_LIGHTS) || skyu.lights.x == 0u || vz <= 0.0 || vz > skyu.cluster.y) {
        return vec3<f32>(0.0);
    }
    let g = skyu.lights.yzw;
    let tx = u32(clamp((ndc.x * 0.5 + 0.5) * f32(g.x), 0.0, f32(g.x) - 1.0));
    let ty = u32(clamp((0.5 - ndc.y * 0.5) * f32(g.y), 0.0, f32(g.y) - 1.0));
    let tz = u32(clamp(log(vz / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x) * f32(g.z), 0.0, f32(g.z) - 1.0));
    let c = (tz * g.y + ty) * g.x + tx;
    let count = min(lf_clusters[c], LF_CLUSTER_CAP);
    let base = g.x * g.y * g.z + c * LF_CLUSTER_CAP;
    var out = vec3<f32>(0.0);
    for (var k = 0u; k < count; k = k + 1u) {
        let i = lf_clusters[base + k];
        out = out + lf_light(i, lf_lights[i], space, p, to_eye, t_eye, sigma, rmin);
    }
    return out;
}

// Workgroup-cached eye-facing traffic signal indices extracted from the streak list:
// keeps `NT_SIGNAL_KIND` out of `lt_clusters` (zero change to opaque surface shading in
// `sky_light.wgsl`) while injecting directional red/amber/green signal mist halos in fog.
var<workgroup> lf_sig_n: atomic<u32>;
var<workgroup> lf_sig_idx: array<u32, 48>;

@compute @workgroup_size(8, 8, 1)
fn lf_inject(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_index) lid: u32) {
    if (lid == 0u) {
        atomicStore(&lf_sig_n, 0u);
    }
    workgroupBarrier();
    let g_cl = skyu.lights.yzw;
    let streak_base = g_cl.x * g_cl.y * g_cl.z * (1u + LF_CLUSTER_CAP);
    let has_signals = SF_CINEMATIC && SF_SIGNAL_SPILL && sky_on(skyu.flags.x, SKY_CINEMATIC)
        && sky_on(skyu.flags.x, NT_SIGNAL_BIT) && sky_on(skyu.flags.x, SKY_LIGHTS)
        && skyu.lights.x > 0u && (streak_base + 1u) < arrayLength(&lf_clusters);
    if (has_signals) {
        let scount = min(lf_clusters[streak_base], LF_STREAK_CAP);
        if (lid < scount) {
            let idx = lf_clusters[streak_base + 1u + lid];
            if (idx < arrayLength(&lf_lights) && lf_lights[idx].kind == NT_SIGNAL_KIND) {
                let slot = atomicAdd(&lf_sig_n, 1u);
                if (slot < 48u) {
                    lf_sig_idx[slot] = idx;
                }
            }
        }
    }
    workgroupBarrier();
    let sig_count = min(atomicLoad(&lf_sig_n), 48u);

    let dims = textureDimensions(lf_out);
    if (any(gid >= dims)) {
        return;
    }
    let slices = f32(dims.z);
    let v = lf_view(gid.xy, dims);
    // the sample's depth: through the slice by a per-froxel offset (interleaved gradient noise)
    // moved along the R1 sequence each frame; the history averages the slice.
    let jit = fract(sky_ign(vec2<f32>(gid.xy) + vec2<f32>(f32(gid.z) * 5.588238, f32(gid.z) * 3.1)) + f32(skyu.flags.y % 1024u) * 0.618034);
    let z0 = lf_depth(f32(gid.z), slices);
    let z1 = lf_depth(f32(gid.z) + 1.0, slices);
    let z = mix(z0, z1, jit);
    let p = lf_world(v, z);
    let vlen = length(v);
    let t_eye = z * vlen;
    let to_eye = -(skyu.cam_right.xyz * v.x + skyu.cam_up.xyz * v.y + skyu.cam_fwd.xyz) / vlen;
    let di = lf_density_info(p);
    let sigma = di.x;
    // a froxel stands for its cell: no light nearer than half the cell's width or an eighth of its
    // depth (a jittered sample beside a lamp would otherwise flicker), nor than the lamp head's size.
    let rmin = max(LF_MIN_DIST_M, max(z * skyu.cluster.z / f32(dims.y), (z1 - z0) * 0.125));
    let ndc = vec2<f32>(v.x / (skyu.cluster.z * skyu.cluster.w), v.y / skyu.cluster.z);
    var cur = vec4<f32>(0.0, 0.0, 0.0, sigma);
    if (sigma > 0.0) {
        let space = lf_room(p);
        var lf_rgb = lf_lights_at(space, p, z, ndc, to_eye, t_eye, sigma, rmin);
        for (var s = 0u; s < sig_count; s = s + 1u) {
            let si = lf_sig_idx[s];
            lf_rgb = lf_rgb + lf_light(si, lf_lights[si], space, p, to_eye, t_eye, sigma, rmin);
        }
        lf_rgb = lf_rgb * LF_ALBEDO;
        // Peak-channel-aware soft highlight shoulder so saturated red/green emitters
        // (e.g. SAE J578 red brake lights at unit luminance, R ~ 4.7) cannot bypass the
        // luma clamp by 4.7x and paint glowing neon froxel blobs over vehicles.
        let lf_l = dot(lf_rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
        let lf_peak = max(lf_rgb.r, max(lf_rgb.g, lf_rgb.b));
        let lf_norm = max(lf_l, lf_peak * 0.65);
        if (lf_norm > 2.2) {
            lf_rgb = lf_rgb * ((2.2 + log(lf_norm / 2.2) * 0.45) / lf_norm);
        }
        let in_scat = lf_rgb * sigma + lf_sun_scatter(p, z, -to_eye, sigma, di.y, di.z);
        cur = vec4<f32>(in_scat, sigma);
    } else if (skyu.cam_fwd.w > 0.5) {
        let in_scat = lf_sun_scatter(p, z, -to_eye, 0.0, di.y, di.z);
        cur = vec4<f32>(in_scat, 0.0);
    }
    if (any(cur != cur) || any(abs(cur) > vec4<f32>(6e4))) {
        cur = vec4<f32>(0.0, 0.0, 0.0, sigma);
    }
    // the last frame's froxel at this one's centre (not after a cut, nor when the last frame had none).
    var res = cur;
    if (skyu.taa.y > 0.5 && lf_state[0] + 1u == skyu.flags.y) {
        let pc = lf_world(v, mix(z0, z1, 0.5));
        let clip = skyu.prev_vp * vec4<f32>(pc, 1.0);
        if (clip.w > 1e-3) {
            let puv = vec2<f32>(clip.x / clip.w * 0.5 + 0.5, 0.5 - clip.y / clip.w * 0.5);
            let ps = log(clip.w / skyu.cluster.x) / log(skyu.cluster.y / skyu.cluster.x);
            if (all(puv >= vec2<f32>(0.0)) && all(puv <= vec2<f32>(1.0)) && ps >= 0.0 && ps <= 1.0) {
                let h = textureSampleLevel(lf_hist, lf_lin, vec3<f32>(puv, ps), 0.0);
                if (all(h == h)) {
                    // rejection: the history held within LF_CLAMP of this frame's light (a beam
                    // that has moved on leaves nothing behind; the jitter's spread still averages).
                    let lo = cur.rgb / LF_CLAMP;
                    let hi = cur.rgb * LF_CLAMP + vec3<f32>(LF_CLAMP_FLOOR);
                    let hc = vec4<f32>(clamp(h.rgb, lo, hi), h.a);
                    // the light a droplet sends to the eye depends on where the eye is (the forward
                    // lobe): as the eye moves, the history stands for a direction the eye has left, so
                    // it gives way with the turn of this point's direction to the eye since last frame.
                    let turn = acos(clamp(dot(normalize(skyu.eye.xyz - pc), normalize(skyu.prev_eye.xyz - pc)), -1.0, 1.0));
                    res = mix(hc, cur, max(LF_NEW_WEIGHT, turn / (turn + LF_TURN_HALF_RAD)));
                }
            }
        }
    }
    textureStore(lf_out, vec3<i32>(gid), res);
}

@compute @workgroup_size(8, 8, 1)
fn lf_integrate(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(lf_integ);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let slices = f32(dims.z);
    let vlen = length(lf_view(gid.xy, dims));
    var l = vec3<f32>(0.0);
    var tr = 1.0;
    var z0 = lf_depth(0.0, slices);
    for (var k = 0u; k < dims.z; k = k + 1u) {
        let z1 = lf_depth(f32(k) + 1.0, slices);
        let ds = (z1 - z0) * vlen;
        let f = textureLoad(lf_src, vec3<i32>(vec2<i32>(gid.xy), i32(k)), 0);
        // the slice's own transmittance; f.rgb carries in-scatter per metre (`sigma * L`),
        // integrated with Hillaire 2015's energy-conserving step `(1 - T) / sigma`.
        let sig = max(f.a, 0.0);
        let od = sig * ds;
        let t = exp(-od);
        let step_len = select(ds, (1.0 - t) / max(sig, 1e-6), od > 1e-4);
        l = l + tr * f.rgb * step_len;
        tr = tr * t;
        textureStore(lf_integ, vec3<i32>(vec2<i32>(gid.xy), i32(k)), vec4<f32>(l, tr));
        z0 = z1;
    }
    if (gid.x == 0u && gid.y == 0u) {
        lf_state[0] = skyu.flags.y;
    }
}
