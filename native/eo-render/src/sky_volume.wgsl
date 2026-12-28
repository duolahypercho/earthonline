// the atmosphere volume at half resolution (appended to look_common.wgsl,
// which carries sky_common.wgsl): per pixel, along the view ray up to the
// scene depth, (A) sun shafts in the haze inside the cascades' reach (the
// cascaded sun shadow per sample), (B) the marine layer (a fog bank whose top
// rolls with a drifting field, lit by the key through the cloud shadow and by
// the fog colour), (C) the low cloud deck marched through its shell (clouds:
// the density and light of sky_clouds.wgsl, appended to this module), (D) the
// high deck as one sheet, lit by the same sun. Output: in-scattered radiance (rgb) and
// transmittance (a), and the view distance it was made at.

@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<uniform> skyu: Sky;
@group(0) @binding(2) var vol_depth: texture_depth_2d;
@group(0) @binding(3) var vol_sheet: texture_2d<f32>;
@group(0) @binding(4) var vol_noise: texture_3d<f32>;
@group(0) @binding(5) var vol_rep: sampler;
@group(0) @binding(6) var vol_shadow: texture_depth_2d_array;
@group(0) @binding(7) var vol_cmp: sampler_comparison;
@group(0) @binding(8) var vol_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var vol_zout: texture_storage_2d<r32float, write>;
@group(0) @binding(10) var vol_prev: texture_2d<f32>;
@group(0) @binding(11) var vol_prevz: texture_2d<f32>;
@group(0) @binding(12) var vol_lin: sampler;
// the atmosphere's transmittance and sky-view tables (sky_atmo.wgsl).
@group(0) @binding(13) var vol_at_trans: texture_2d<f32>;
@group(0) @binding(14) var vol_at_view: texture_2d<f32>;
// the aerial-perspective volume (sky_atmo_luts.wgsl `at_ap_main`): in-scattered light per
// unit solar illuminance and transmittance, by direction about the sun and distance.
@group(0) @binding(20) var vol_ap_in: texture_3d<f32>;
@group(0) @binding(21) var vol_ap_tr: texture_3d<f32>;
// (`--look cinematic`, stage L4) the far sun shadow map (far_shadow.wgsl, `--far-shadows`) or
// a stand-in: the shade in the golden haze past the cascades.
@group(0) @binding(22) var vol_far_map: texture_depth_2d_array;

/// the atmosphere's sky radiance along a direction (look units).
/// Its zenith is held to the look's own zenith luminance (the JS sky model's,
/// `look.dome_zenith`) at every hour: the exposure, the night solve and the
/// rig were all made against that dome, and a physical twilight sky (100-1000 x
/// darker than noon) under the look's day-for-night exposure went black. The
/// tables keep the shape and colour: the reddened sun, the afterglow toward it,
/// the Earth's shadow and the pink band opposite.
fn at_spectral_sky_on(atmo_g_w: f32) -> bool {
    return (u32(max(atmo_g_w, 0.0) + 0.5) & 32u) != 0u;
}

fn at_horizon_dip_eye(eye_y_m: f32, atmo_g_w: f32) -> f32 {
    let r = AT_R + max(eye_y_m, 1.0) * 0.001;
    return select(0.0, -acos(clamp(AT_R / max(r, AT_R), 0.0, 1.0)), at_spectral_sky_on(atmo_g_w));
}

fn at_view_uv_r(d: vec3<f32>, sun: vec3<f32>, el_h: f32) -> vec2<f32> {
    let de = asin(clamp(d.y, -1.0, 1.0)) - el_h;
    let span = select(0.5 * AT_PI + el_h, 0.5 * AT_PI - el_h, de >= 0.0);
    let v = 0.5 + 0.5 * sign(de) * sqrt(min(abs(de) / max(span, 1e-4), 1.0));
    let u = fract((atan2(d.z, d.x) - atan2(sun.z, sun.x)) / (2.0 * AT_PI) + 0.5);
    return vec2<f32>(u, v);
}

fn at_view_color_r(table: texture_2d<f32>, samp: sampler, incident: vec3f, d: vec3f, sun: vec3f,
                   gain: vec3f, veil: f32, cover: f32, photoreal: bool, el_h: f32, spec_sky: bool) -> vec3f {
    var c = incident;
    let el_rel = asin(clamp(d.y, -1.0, 1.0)) - el_h;
    if (el_rel > -0.02 && el_rel < 0.0698) {
        let el4 = el_h + 0.0698;
        let hd4 = max(length(d.xz), 1e-6);
        let d4 = vec3<f32>(d.x / hd4 * cos(el4), sin(el4), d.z / hd4 * cos(el4));
        let l4 = dot(textureSampleLevel(table, samp, at_view_uv_r(d4, sun, el_h), 0.0).rgb * gain, vec3<f32>(0.2126, 0.7152, 0.0722));
        c = at_horizon_limit(c, el_rel, l4);
    }
    if (spec_sky) {
        return c;
    }
    return at_day_color(c, d.y, sun.y, veil, cover, photoreal);
}

/// (`--spectral-sky`) Civil & nautical blue-hour sky exposure lift (`1.0` by day & deep night;
/// lifts `-1.5..-5.5 deg` twilight sky out of `SF_CAM_TONE` shadow desaturation to match real
/// photographic twilight exposure; mirrored 1:1 in `water.wgsl::w_atmo_gain`).
fn at_sp_twi_lift(sun_y: f32) -> f32 {
    let civ = (1.0 - smoothstep(-0.008, 0.025, sun_y)) * smoothstep(-0.175, -0.095, sun_y);
    let deep = (1.0 - smoothstep(-0.080, -0.048, sun_y)) * smoothstep(-0.155, -0.092, sun_y);
    return 1.0 + 0.92 * civ + 0.62 * deep;
}

fn vol_atmo_gain() -> f32 {
    let spec_on = at_spectral_sky_on(skyu.atmo_g.w);
    let el_h = at_horizon_dip_eye(skyu.eye.y, skyu.atmo_g.w);
    let z = textureSampleLevel(vol_at_view, vol_lin, at_view_uv_r(vec3<f32>(0.0, 1.0, 0.0), skyu.atmo.xyz, el_h), 0.0).rgb;
    let lz = dot(z, vec3<f32>(0.2126, 0.7152, 0.0722));
    // the target is the drawn dome's zenith (`lk_sky_dome`, the look's grade
    // and its low-sun veil included), not the bare model zenith: at a low sun the
    // model's zenith is ~1/10 of a measured one and the sky went near black
    // (12-37 sRGB) under a golden-hour exposure; the grade's zenith keeps the
    // evening ladder monotone (golden brighter than blue hour brighter than night).
    // (geometric mean with the model zenith: the graded zenith alone washed a golden sky pale)
    var tgt = sqrt(lk_luma(lk_sky_dome(vec3<f32>(0.0, 1.0, 0.0))) * dot(look.dome_zenith.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)));
    if (spec_on) {
        tgt = tgt * at_sp_twi_lift(skyu.atmo.y);
    }
    return clamp(tgt / max(lz, 1e-9), 0.2 * skyu.atmo.w, select(400.0, 900.0, spec_on) * skyu.atmo.w);
}

/// the physical daylight's weight (`atmo4.w`; compiled out with `--no-phys-sky` at
/// start: look.rs `ShaderFeatures::phys_sky`)
fn vol_phys() -> f32 {
    return select(0.0, skyu.atmo4.w, SF_PHYS_SKY);
}

/// the scale the tables are drawn at (look units per unit solar illuminance): the
/// look's dome anchor (`vol_atmo_gain`), or with the physical daylight the sun's
/// own irradiance above the atmosphere in its colour (`atmo4`), by its weight.
fn vol_atmo_scale() -> vec3<f32> {
    let ph = vol_phys();
    if (ph <= 0.0) {
        return vec3<f32>(vol_atmo_gain());
    }
    if (ph >= 1.0) {
        return skyu.atmo4.rgb;
    }
    return mix(vec3<f32>(vol_atmo_gain()), skyu.atmo4.rgb, ph);
}

fn vol_atmo_sky(d: vec3<f32>) -> vec3<f32> {
    let spec_sky = at_spectral_sky_on(skyu.atmo_g.w);
    let el_h = at_horizon_dip_eye(skyu.eye.y, skyu.atmo_g.w);
    let uv = at_view_uv_r(d, skyu.atmo.xyz, el_h);
    let gs = vol_atmo_scale();
    let ph = clamp(vol_phys(), 0.0, 1.0);
    var c = at_spectral(textureSampleLevel(vol_at_view, vol_lin, uv, 0.0).rgb * gs, select(ph, 0.0, spec_sky));
    // the gain that holds the tables' zenith to the look's (`vol_atmo_gain`) scaled the
    // whole low-sun sky, its aureole too: with the look's zenith brighter than the tables' at a
    // low sun, the aureole clipped over 10-20 deg and veiled what stood before the sun. From
    // 1.5 to 30 deg round a sun under 15 deg the tables keep their own zenith's scale (the model
    // zenith anchor), so the glare falls off steeply round a small clipped core; the zenith
    // and the sky away from the sun keep the look's anchor (its blue).
    // Only the excess over the sky 40 deg round in azimuth at the same elevation is scaled (a
    // straight gain switch drew a dark ring round the sun): the glare never falls below the
    // sky beside it.
    // (the physical daylight's sky is at the sun's own scale: no anchor to undo)
    if (ph < 1.0) {
        let ang = acos(clamp(dot(d, skyu.atmo.xyz), -1.0, 1.0)) * 57.29578;
        let near_sun = smoothstep(0.5, 1.5, ang) * (1.0 - smoothstep(18.0, 30.0, ang)) * (1.0 - smoothstep(10.0, 15.0, asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578));
        if (near_sun > 0.0) {
            let g_look = vol_atmo_gain();
            let z = textureSampleLevel(vol_at_view, vol_lin, at_view_uv_r(vec3<f32>(0.0, 1.0, 0.0), skyu.atmo.xyz, el_h), 0.0).rgb;
            let g_model = clamp(dot(look.dome_zenith.xyz, vec3<f32>(0.2126, 0.7152, 0.0722)) / max(dot(z, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-9), 0.2 * skyu.atmo.w, 400.0 * skyu.atmo.w);
            let sh = normalize(skyu.atmo.xz + vec2<f32>(1e-5, 0.0));
            let ca = 0.766;
            let sa = 0.643;
            let r2 = vec2<f32>(ca * sh.x - sa * sh.y, sa * sh.x + ca * sh.y);
            let hd = sqrt(max(1.0 - d.y * d.y, 0.0));
            let dref = vec3<f32>(r2.x * hd, d.y, r2.y * hd);
            let lref = dot(textureSampleLevel(vol_at_view, vol_lin, at_view_uv_r(dref, skyu.atmo.xyz, el_h), 0.0).rgb * g_look, vec3<f32>(0.2126, 0.7152, 0.0722));
            let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
            if (l > lref) {
                // (stage L4, the cinematic look) VOL_CINE_AUREOLE_KEEP of the cut: the low sun's glow
                // (`skyu.cirrus.z > 2.5` mirrors `cl_cloud_sculpt_on()` without depending on sky_clouds.wgsl,
                // because `probe_grid::atmo_source()` slices `vol_atmo_sky` into `probe_sky.wgsl` standalone).
                let ns = select(near_sun, near_sun * select(VOL_CINE_AUREOLE_KEEP, 1.0, skyu.cirrus.z > 2.5 || spec_sky), vol_cine_on());
                let k = mix(1.0, min(g_model / max(g_look, 1e-9), 1.0), ns * (1.0 - ph));
                c = c * ((lref + (l - lref) * k) / l);
            }
        }
    }
    c = at_view_color_r(vol_at_view, vol_lin, c, d, skyu.atmo.xyz, gs,
                        skyu.atmo3.x, max(skyu.cloud0.z, skyu.prev_eye.w), SF_PHOTOREAL, el_h, spec_sky);
    // (`--spectral-sky`) Skip the hand-painted Earth shadow / Belt of Venus below: the 12-band
    // spectral sky-view LUT resolves Chappuis ozone cobalt, Earth's shadow, and the rose Belt of
    // Venus directly from spherical atmospheric physics.
    if (!spec_sky) {
        let sun = skyu.atmo.xyz;
        let alt = asin(clamp(sun.y, -1.0, 1.0)) * 57.29578;
        let tw = smoothstep(3.0, 0.5, alt) * smoothstep(-7.0, -3.5, alt);
        let sh = length(sun.xz);
        let dh = length(d.xz);
        if (tw > 0.0 && sh > 1e-4 && dh > 1e-4) {
            let anti = max(-dot(d.xz / dh, sun.xz / sh), 0.0);
            let wa = tw * anti * anti;
            let el = asin(clamp(d.y, -1.0, 1.0)) * 57.29578;
            let top = max(-alt, 0.0) + 1.5;
            let shadow = 1.0 - smoothstep(top - 0.8, top + 1.2, el);
            let belt = smoothstep(top, top + 2.0, el) * (1.0 - smoothstep(top + 5.0, top + 12.0, el));
            let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
            c = mix(c, c * vec3<f32>(1.45, 1.0, 0.8) + vec3<f32>(0.14, 0.04, 0.0) * l, belt * wa * smoothstep(-7.0, -2.0, alt));
            c = mix(c, l * vec3<f32>(0.62, 0.72, 0.95), shadow * wa * smoothstep(1.5, -1.0, alt) * 0.75);
        }
    }
    // (`lights_out`) the tables' sky is a real source
    return c * (1.0 - look.sources.x);
}

// (`--look cinematic`, the cinematic look plan's stage L4; SKY_CINEMATIC, compiled out with
// SF_CINEMATIC) the golden haze: the aerosol of the aerial perspective
//  * thins with height from its own floor (a scale height of VOL_CINE_HAZE_H_M over a
//    VOL_CINE_HAZE_DEAD_M dead band: the mean density between the eye's height and the
//    point's, so a view from 1-3 km up looks down through a haze layer over the city that
//    thins upward, where the default's 400 m law takes only the height difference);
//  * is VOL_CINE_GOLDEN_GAIN denser with the sun low (the marine air of a clear evening:
//    IMPROVE Point Reyes 15:00 runs to 156-196 Mm^-1 on its haziest days against a
//    median of 49, reference sheet 4.3);
//  * scatters VOL_CINE_DIRECT_SHARE of its in-scatter from the key through a
//    Henyey-Greenstein phase of VOL_CINE_G (haze ~0.75: Narasimhan & Nayar, CVPR 2003,
//    reference sheet 4.2) and the rest from the sky (its horizon colour x
//    VOL_CINE_SKY_SHARE): distance glows warm toward the sun and turns cooler and darker
//    away from it. The direct part is held under VOL_CINE_SUNWARD_CAP x the sky drawn above
//    it in that azimuth, so the haze toward the sun never stands brighter than its sky.
const VOL_CINE_HAZE_H_M: f32 = 600.0;
const VOL_CINE_HAZE_DEAD_M: f32 = 20.0;
const VOL_CINE_GOLDEN_GAIN: f32 = 0.4;
const VOL_CINE_DIRECT_SHARE: f32 = 0.6;
const VOL_CINE_G: f32 = 0.75;
const VOL_CINE_SKY_SHARE: f32 = 0.55;
const VOL_CINE_SUNWARD_CAP: f32 = 2.5;
// (stage L4) the share of the low sun's aureole cut (`vol_atmo_sky`) the cinematic look keeps:
// half, the glow round the sun brighter and wider (the default holds it to the tables' zenith).
const VOL_CINE_AUREOLE_KEEP: f32 = 0.5;
// how far the shade in the haze is marched (m): the cascades' 160 m, then the far map to here
// (the street-level ring's fade-out begins ~525 m out, B2).
const VOL_CINE_SHADE_FAR_M: f32 = 900.0;

fn vol_cine_on() -> bool {
    return SF_CINEMATIC && sky_on(skyu.flags.x, SKY_CINEMATIC);
}

/// (`--god-rays`, carried in `skyu.cam_fwd.w`) 3D shadow-occluded sun shafts enabled.
fn vol_god_rays_on() -> bool {
    return skyu.cam_fwd.w > 0.5;
}

/// (`--marine-fog`, carried in `skyu.cam_right.w`: 0 off, 1 normal weather, 2 `Kind::Marine`).
fn vol_marine_fog_on() -> bool {
    return skyu.cam_right.w >= 0.5;
}

/// Anti-triple-stacking scale on the uniform weather veil (`vol_aerial` & `lf_density`)
/// when `--marine-fog` is active so `--weather fog` matches Koschmieder `V = 900 m` cleanly.
fn vol_veil_scale() -> f32 {
    if (!vol_marine_fog_on()) {
        return 1.0;
    }
    return mix(1.0, 0.35, clamp(skyu.cloud3.x / 0.00435, 0.0, 1.0));
}

/// (`--cloud-sculpt`) Continuous heavy-rain / storm factor (0 in clear, fog, marine, drizzle,
/// overcast; ramps cleanly over 6..16 mm/h under continuous decks so `weather=fog` stays untouched).
fn vol_cs_storm() -> f32 {
    if (!cl_cloud_sculpt_on() || sky_snow_on(skyu.rain)) {
        return 0.0;
    }
    return smoothstep(6.0, 16.0, skyu.wet.z) * smoothstep(0.78, 0.94, skyu.cloud0.z);
}

/// (`--spectral-sky`) High-altitude non-tiling marine-layer sheet lookup (`eye.y > 2.2 km`, zero
/// extra fetches at street/waterfront/bridge altitudes): domain-warps two rotated Golden-Ratio
/// marine scales (`15.4 km` @ 31 deg & `25.1 km` @ -59 deg) so 12 km stratospheric overlooks show
/// organic Pacific stratus banks with zero 9.6 km checkerboard tiling.
fn vol_marine_sheet(pxz: vec2<f32>, lod: f32) -> vec4<f32> {
    let base_uv = (pxz + skyu.cloud4.xy) / SKY_MARINE_TILE;
    let s0 = textureSampleLevel(vol_sheet, vol_rep, base_uv, lod);
    if (!at_spectral_sky_on(skyu.atmo_g.w) || skyu.eye.y <= 2200.0) {
        return s0;
    }
    let hi_w = smoothstep(2200.0, 6200.0, skyu.eye.y);
    let q = pxz + skyu.cloud4.xy;
    let sw_uv = vec2<f32>(0.8 * q.x + 0.6 * q.y, -0.6 * q.x + 0.8 * q.y) / 38400.0 + vec2<f32>(0.23, 0.61);
    let sw = textureSampleLevel(vol_sheet, vol_rep, sw_uv, max(lod, 2.0));
    let qw = q + (vec2<f32>(sw.g, sw.b) - 0.5) * 6200.0;
    let uv1 = vec2<f32>(0.857 * qw.x + 0.515 * qw.y, -0.515 * qw.x + 0.857 * qw.y) / 15400.0 + vec2<f32>(0.11, 0.37);
    let uv2 = vec2<f32>(0.515 * qw.x - 0.857 * qw.y, 0.857 * qw.x + 0.515 * qw.y) / 25100.0 + vec2<f32>(0.73, 0.19);
    let s1 = textureSampleLevel(vol_sheet, vol_rep, uv1, lod);
    let s2 = textureSampleLevel(vol_sheet, vol_rep, uv2, max(lod, 1.0));
    return mix(s0, mix(s1, s2, 0.52), hi_w);
}

/// Shared 2D San Francisco geographic marine-layer advection field (matches `lit_fog.wgsl`
/// and `sky_resolve.wgsl` 1:1; zero extra texture binds).
/// `sh_b` is the rolling top sheet value in `[0, 1]` (`0.5` when no sheet is bound).
/// Returns `vec3<f32>(sig0, top_m, roll_m)`.
fn vol_sf_marine_params(xz: vec2<f32>, sh_b: f32) -> vec3<f32> {
    let mf_mode = skyu.cam_right.w;
    let cs_on = cl_cloud_sculpt_on();
    let base_top = skyu.cloud3.y + skyu.cloud3.z * (sh_b * 2.0 - 1.0);
    if (mf_mode < 0.5) {
        let off = select(smoothstep(-13000.0, -16000.0, xz.x), 1.0 - smoothstep(-16000.0, -13000.0, xz.x), cs_on);
        let sig0 = max(skyu.cloud3.x, 0.35 * skyu.cloud3.w * off);
        let top = select(base_top, base_top * 0.55, skyu.cloud3.x <= 0.0);
        return vec3<f32>(sig0, top, mix(70.0, 180.0, off));
    }
    let gdir = vec2<f32>(0.970725, -0.240192);
    let gp = xz - vec2<f32>(-7500.0, -5700.0);
    let along = dot(gp, gdir);
    let across = abs(dot(gp, vec2<f32>(-gdir.y, gdir.x)));
    let half_w = mix(1750.0, 3400.0, clamp(along / 9000.0, 0.0, 1.0));
    let gate = (1.0 - smoothstep(half_w * 0.45, half_w * 1.25, across))
        * smoothstep(-4500.0, -500.0, along)
        * (1.0 - smoothstep(4800.0, 10800.0, along));
    // Strictly ascending smoothstep under `--cloud-sculpt` avoids Apple Metal UB on Pacific advection bank.
    let ocean = select(smoothstep(-5800.0, -11200.0, xz.x), 1.0 - smoothstep(-11200.0, -5800.0, xz.x), cs_on);
    let d_tp = length((xz - vec2<f32>(-3500.0, 3100.0)) / vec2<f32>(2600.0, 2800.0));
    let d_mh = length((xz - vec2<f32>(-8000.0, -7600.0)) / vec2<f32>(2800.0, 2200.0));
    let dam = max(exp(-d_tp * d_tp), exp(-d_mh * d_mh));
    let lee = smoothstep(-2800.0, 1200.0, xz.x) * smoothstep(-4200.0, -1600.0, xz.y);
    if (mf_mode > 1.5) {
        let adv = clamp(max(ocean, max(gate * 0.95, 0.45 * exp(-d_tp * d_tp))), 0.0, 1.0);
        let spatial = mix(max(adv, 0.14), max(adv * 0.65, 0.14), lee * 0.75);
        return vec3<f32>(skyu.cloud3.x * spatial, base_top + 45.0 * dam - 35.0 * (1.0 - adv), mix(55.0, 95.0, 1.0 - adv));
    }
    if (skyu.cloud3.x > 0.0) {
        let adv = clamp(max(ocean, gate), 0.0, 1.0);
        return vec3<f32>(skyu.cloud3.x * mix(0.62, 1.15, adv), base_top + 35.0 * dam, mix(75.0, 60.0, adv));
    }
    let off = clamp(max(
        select(smoothstep(-11500.0, -15000.0, xz.x), 1.0 - smoothstep(-15000.0, -11500.0, xz.x), cs_on),
        (1.0 - smoothstep(1400.0, 3200.0, across))
            * smoothstep(-5000.0, -1200.0, along)
            * (1.0 - smoothstep(-200.0, 1600.0, along))
            * 0.55
    ), 0.0, 1.0);
    return vec3<f32>(0.40 * skyu.cloud3.w * off, base_top * 0.58, 140.0);
}

/// (`--fog-billows`) a stable value in 0..1 for a lattice cell (integer arithmetic, so it
/// stays the same far from the origin and late in the day).
fn bn_hash(c: vec2<i32>) -> f32 {
    var h = bitcast<u32>(c.x) * 0x8da6b343u ^ bitcast<u32>(c.y) * 0xd8163841u;
    h = (h ^ (h >> 16u)) * 0x7feb352du;
    h = h ^ (h >> 15u);
    return f32(h >> 8u) * (1.0 / 16777216.0);
}

/// Value noise read with a quintic, so it has no ridges or facets along the lattice.
fn bn_value(p: vec2<f32>) -> f32 {
    let i = vec2<i32>(floor(p));
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = mix(bn_hash(i), bn_hash(i + vec2<i32>(1, 0)), u.x);
    let b = mix(bn_hash(i + vec2<i32>(0, 1)), bn_hash(i + vec2<i32>(1, 1)), u.x);
    return mix(a, b, u.y);
}

/// (`--fog-billows`, natural_sky.rs) The marine layer's top, 0 (trough) to 1 (crest): rolls
/// and tufts of about 1500, 600, 250, 105 and 48 m, drawn out along the west wind (x), their
/// places bent by a slower noise, each size drifting at its own pace so the top rolls. A
/// size under four pixels wide (`foot`, m a pixel) gives way to its mean.
fn vol_billow(xz: vec2<f32>, foot: f32) -> f32 {
    let q0 = xz + skyu.cloud4.xy;
    let t = skyu.eye.w;
    let warp = vec2<f32>(bn_value(q0 / 900.0 + vec2<f32>(t / 900.0, 0.0)), bn_value(q0 / 900.0 + vec2<f32>(19.7, t / 1100.0))) - 0.5;
    let q = (q0 + warp * 420.0) * vec2<f32>(0.6, 1.0);
    var h = 0.0;
    var size = 1500.0;
    var share = 0.32;
    for (var k = 0; k < 5; k = k + 1) {
        let keep = 1.0 - smoothstep(0.25 * size, 0.5 * size, foot);
        var v = 0.5;
        if (keep > 0.0) {
            // (turned and offset by the octave, so the lattices do not line up)
            let turned = vec2<f32>(0.8 * q.x - 0.6 * q.y, 0.6 * q.x + 0.8 * q.y);
            let r = select(q, turned, (k & 1) == 1);
            v = mix(0.5, bn_value((r + vec2<f32>(2.4, -0.9) * t) / size + f32(k) * 13.17), keep);
        }
        h = h + share * (v - 0.5);
        size = size * 0.42;
        share = share * 0.78;
    }
    return smoothstep(-0.17, 0.17, h);
}

/// Unified medium extinction (1/m) and marine overhead attenuation `(sigma, sun_atten)` at `p`
/// for far sun shafts (`300–900 m`), matching `lit_fog.wgsl::lf_density` 1:1.
fn vol_shaft_medium(p: vec3<f32>, sun_dir: vec3<f32>, bits: u32, atmo_on: bool, cine_on: bool) -> vec2<f32> {
    var s = 0.0;
    var sun_atten = 1.0;
    let cs_on_m = cl_cloud_sculpt_on();
    if (sky_on(bits, SKY_FOG) && (skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {
        let sh = textureSampleLevel(vol_sheet, vol_rep, (p.xz + skyu.cloud4.xy) / SKY_MARINE_TILE, 1.0);
        let mp = vol_sf_marine_params(p.xz, sh.b);
        if (mp.x > 0.0 && p.y < mp.y) {
            let fq = textureSampleLevel(vol_noise, vol_rep, (p + vec3<f32>(skyu.cloud4.x, 0.0, skyu.cloud4.y)) / 600.0, 1.0);
            let wisp = select(0.35 + 1.3 * fq.r, (0.30 + 1.15 * fq.r) * (0.72 + 0.56 * fq.g), vol_marine_fog_on());
            let top_fade = select(smoothstep(mp.y, mp.y - mp.z, p.y), 1.0 - smoothstep(mp.y - mp.z, mp.y, p.y), cs_on_m);
            let sig_m = mp.x * top_fade * (0.55 + 0.9 * sh.a) * wisp;
            s = s + sig_m;
            if (sig_m > 0.0) {
                let tau_up = sig_m * max(mp.y - p.y, 0.0) / max(sun_dir.y, 0.06);
                sun_atten = exp(-min(tau_up, 8.0) * 0.12);
            }
        }
    }
    if (cs_on_m) {
        // Sync analytical exponential height-fog basin density into `300..900 m` far shafts (matches `lit_fog.wgsl` 1:1).
        let cs_st_m = vol_cs_storm();
        let exp_mar = clamp(skyu.cloud3.x / 0.0040, 0.0, 1.0) * (1.0 - cs_st_m) * (1.0 - clamp(skyu.atmo3.x * 0.82, 0.0, 0.82));
        if (exp_mar > 0.001) {
            s = s + 0.00024 * exp_mar * exp(-max(p.y - SKY_SEA_Y, 0.0) / 115.0);
        }
    }
    if (sky_on(bits, SKY_FOG) && atmo_on && skyu.atmo3.x > 0.0 && p.y <= skyu.cloud0.y) {
        s = s + skyu.atmo3.x * vol_veil_scale() * (3.0 / max(skyu.atmo3.w, 1.0));
    }
    if (cine_on) {
        s = s + vol_cine_aerosol() * vol_cine_density_at(p.y);
    } else if (sky_on(bits, SKY_SHAFTS)) {
        s = s + skyu.cloud4.z * exp(-max(p.y, 0.0) / max(skyu.cloud4.w, 1.0));
    }
    let rate = skyu.wet.z;
    if (sky_on(bits, SKY_RAIN) && rate > 0.5 && skyu.cloud0.z > 0.75 && p.y < skyu.cloud0.x) {
        s = s + 3.912 / mix(6000.0, 1800.0, clamp(rate / 20.0, 0.0, 1.0)) * 0.6;
    }
    return vec2<f32>(s, sun_atten);
}

/// 0..1: a low sun (under 25 deg, full under 8 deg, gone 4 deg below the horizon).
fn vol_cine_low_sun() -> f32 {
    let alt = asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578;
    return smoothstep(25.0, 8.0, alt) * smoothstep(-4.0, 0.0, alt);
}

/// 0..1: the key is the sun's (the direct share fades out with it).
fn vol_cine_day() -> f32 {
    return smoothstep(-4.0, 1.0, asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578);
}

/// The key's single scatter off the haze along `dir` (radiance per unit optical depth),
/// held under VOL_CINE_SUNWARD_CAP x `sky`'s luminance (the sky over the horizon in that
/// azimuth, `vol_cine_sky`).
fn vol_cine_direct(dir: vec3<f32>, sky: vec3<f32>) -> vec3<f32> {
    let direct = skyu.sun_rad.xyz * sky_hg(dot(dir, skyu.atmo.xyz), VOL_CINE_G);
    let ld = dot(direct, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cap = VOL_CINE_SUNWARD_CAP * dot(sky, vec3<f32>(0.2126, 0.7152, 0.0722));
    return select(direct, direct * (cap / max(ld, 1e-12)), ld > cap);
}

/// The sky over the horizon in `dir`'s azimuth (`vol_aerial`'s in-scatter colour).
fn vol_cine_sky(dir: vec3<f32>) -> vec3<f32> {
    let dh_dir = normalize(vec3<f32>(dir.x, max(abs(dir.y), 0.03), dir.z));
    var col = lk_sky_dome(dh_dir);
    if (skyu.atmo2.x > 0.5) {
        col = mix(col, vol_atmo_sky(dh_dir), skyu.atmo2.y);
    }
    return col;
}

/// The aerosol's extinction at its floor (1/m).
fn vol_cine_aerosol() -> f32 {
    return skyu.atmo3.y * (1.0 + VOL_CINE_GOLDEN_GAIN * vol_cine_low_sun());
}

/// (`--haze-medium`, `atmo_o.w` > 0) the haze's scale height: the atmosphere tables' aerosol's
/// (`at_medium_of`) by the daylight's weight (sky.rs); else its own.
fn vol_cine_haze_h() -> f32 {
    return select(VOL_CINE_HAZE_H_M, skyu.atmo_o.w, skyu.atmo_o.w > 0.0);
}

/// The aerosol's density at a height over its floor's (0..1).
fn vol_cine_density_at(y: f32) -> f32 {
    return exp(-max(y - VOL_CINE_HAZE_DEAD_M, 0.0) / vol_cine_haze_h());
}

/// The aerosol's mean density between two heights over its floor's.
fn vol_cine_density(y0: f32, y1: f32) -> f32 {
    let a = max(min(y0, y1) - VOL_CINE_HAZE_DEAD_M, 0.0) / vol_cine_haze_h();
    let b = max(max(y0, y1) - VOL_CINE_HAZE_DEAD_M, 0.0) / vol_cine_haze_h();
    if (b - a < 1e-3) {
        return exp(-0.5 * (a + b));
    }
    return (exp(-a) - exp(-b)) / (b - a);
}

/// aerial perspective (transmittance, in-scattered radiance) over a
/// view distance: Rayleigh at the ground (5.8, 13.6, 33.1 e-3 / km) and clear
/// coastal aerosol (`atmo3.y`) plus the weather's own (`atmo3.x`, from its
/// visibility), both thinning with height as the JS aerial path density; the
/// light scattered in is the sky toward the horizon in that azimuth (the
/// tables by day, the weather's or the night's dome as they take over), so a
/// far hill fades to the sky behind it, warm toward a low sun, blue-grey away
/// from it. Replaces the range fog (45 % at 4.2 km on a clear noon).
/// the aerial-perspective volume along a direction over a distance (m): (in-scattered
/// light per unit solar illuminance, transmittance), both rgb. Slice k of n ends at
/// reach x ((k + 1) / n)^2; under the first slice the light grows from none.
struct VolAp {
    ins: vec3<f32>,
    tr: vec3<f32>,
};

fn vol_ap(dir: vec3<f32>, dist: f32) -> VolAp {
    let el_h = at_horizon_dip_eye(skyu.eye.y, skyu.atmo_g.w);
    let uv = at_view_uv_r(dir, skyu.atmo.xyz, el_h);
    let n = f32(textureDimensions(vol_ap_in).z);
    let s = sqrt(clamp(dist * 0.001 / skyu.atmo_s.w, 0.0, 1.0)) * n;
    let w = clamp((s - 0.5) / n, 0.5 / n, 1.0 - 0.5 / n);
    var o: VolAp;
    o.ins = textureSampleLevel(vol_ap_in, vol_lin, vec3<f32>(uv, w), 0.0).rgb;
    o.tr = textureSampleLevel(vol_ap_tr, vol_lin, vec3<f32>(uv, w), 0.0).rgb;
    if (s < 1.0) {
        let k = s * s;
        o.ins = o.ins * k;
        o.tr = mix(vec3<f32>(1.0), o.tr, k);
    }
    return o;
}

// ---- (`--air-lens`, `SF_AIR_LENS`; compiled out without it) the air under the cinematic look ----
// The cinematic haze's analytic height law and its single luminance transmittance give way
// to the aerial-perspective table (`vol_ap`: the medium of the sky's own tables, `--haze-medium`'s
// aerosol, with its Mie phase toward the sun, the planet's shadow and the multiple scattering):
// distance lifts the shade toward the sky's blue and veils the sunlit faces, brighter and warmer
// toward the sun. The golden hour's denser marine air and the shade carved out of the haze
// (`cine_shade`) stay deltas on top. The resolve carries the medium's colour through the
// transmittance (sky_resolve.wgsl `rs_air_chroma`).
// Past the table's reach the path relaxes to the sky the frame draws at the horizon in that
// azimuth (`vol_atmo_sky` at elevation 0), so the sea and the far land seen within a degree
// of the horizon meet the sky with no step (the flat sea plane reaches elevation 0 only at
// infinity; the 40 km table alone ended darker than the sky above it, the analytic haze
// lighter, by the horizon sky's own 1.7 deg colour).

/// (`--air-lens`) the twilight sky's zenith (V mag/arcsec^2) by the sun's depression (deg):
/// 11.0 at 6, 13.3 at 8, 15.6 at 10, 17.9 at 12, 19.9 at 14, 21.0 at 16, 21.6 at 18 (the dark
/// sky). INFERRED from measured clear-sky twilight brightness (Patat et al. 2006, A&A 455, 385:
/// about 1.1-1.2 mag a degree between depressions 6 and 12, levelling to the night's 21.6 V).
fn vol_air_twilight_mag(dep: f32) -> f32 {
    let d = clamp(dep, 6.0, 18.0);
    if (d < 12.0) {
        return 11.0 + (d - 6.0) * 1.15;
    }
    if (d < 14.0) {
        return 17.9 + (d - 12.0) * 1.0;
    }
    if (d < 16.0) {
        return 19.9 + (d - 14.0) * 0.55;
    }
    return 21.0 + (d - 16.0) * 0.3;
}

/// (`--air-lens`) the city's clear zenith (eo-sky urban_sky `ZENITH_MAG_ARCSEC2`, mag/arcsec^2):
/// the glow the volume draws (`sky_city_glow`) stands for it.
const VOL_AIR_URBAN_ZENITH_MAG: f32 = 18.0;
/// (`--air-lens`) the twilight zenith is held under this share of the hour's middle grey (a
/// guard on the glow's anchor; INFERRED: a nautical-twilight sky over a lamp-lit street sits
/// 2-5 EV under the street's grey in a night photograph).
const VOL_AIR_TWI_CAP: f32 = 0.18;

/// (`--air-lens`) the analytic twilight sky's horizon over its zenith all round (the long
/// path's in-scatter: 1 + this on the horizon, falling with an e-fold of 15 deg of elevation),
/// and over the set sun's azimuth its glow (1 + this on the horizon at 6 deg down, at 14;
/// falling with an e-fold of 12 deg of elevation at 6 down, 6 deg at 14, and with the cube of
/// the half-cosine of the azimuth from the sun). INFERRED from measured twilight sky
/// distributions (the horizon about 1.5-2 x the zenith opposite the sun; the glow over the
/// sun 5-10 x the zenith at the start of nautical twilight, 1.5-2 x at its end).
const VOL_AIR_TWI_HORIZON: f32 = 0.6;
const VOL_AIR_TWI_GLOW: vec2<f32> = vec2<f32>(7.0, 1.2);
/// (`--air-lens`) the twilight's colours (linear, unit luminance before `lk_luma`): the zenith's
/// deep blue (the ozone's Chappuis band takes the red and green from the light that reached the
/// high air over the shadow), the low sky's paler lavender-blue, and the glow over the set sun,
/// warm at 6 deg down, grey-rose by 14. INFERRED from the tables' own twilight colour where they
/// still resolve it (sun 4-6 deg down).
const VOL_AIR_TWI_ZENITH_RGB: vec3<f32> = vec3<f32>(0.40, 0.85, 3.3);
const VOL_AIR_TWI_LOW_RGB: vec3<f32> = vec3<f32>(0.75, 0.92, 2.0);
const VOL_AIR_TWI_GLOW_RGB: vec3<f32> = vec3<f32>(1.7, 0.98, 0.5);
const VOL_AIR_TWI_LATE_RGB: vec3<f32> = vec3<f32>(1.15, 0.95, 1.05);

/// (`--air-lens`) the cosine of the view's angle from the sun past which the light a veiling
/// deck scattered onto the clouds under it takes no forward lobe (about 70 deg: the diffuse
/// transmission of an altostratus veil of optical depth 1-3 is near cosine-weighted over its
/// underside; INFERRED).
const VOL_AIR_VEIL_COS: f32 = 0.35;

/// (`--air-lens`) the twilight's window (sun 6.5-16 deg down). The sky tables hold radiance per
/// unit solar illuminance in half floats, which past about 7 deg down run into their subnormals:
/// the twilight sky drawn from them, brought up to the natural twilight's brightness, stepped
/// into flat terraces with coloured rims. Inside the window the analytic twilight sky
/// (`vol_air_twi_sky`) stands in for them.
fn vol_air_twi_w() -> f32 {
    let alt = asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578;
    return smoothstep(-6.5, -8.0, alt) * smoothstep(-16.0, -14.0, alt);
}

/// (`--air-lens`) the twilight's zenith luminance (look units): the natural twilight's
/// (`vol_air_twilight_mag`) on the city glow's photometric scale (the glow's clear zenith is
/// `VOL_AIR_URBAN_ZENITH_MAG`; sky.rs fades the glow in from -6 to -12 deg, undone here), held
/// under `VOL_AIR_TWI_CAP` of the hour's middle grey. Without a glow, the cap.
fn vol_air_twi_zenith() -> f32 {
    let alt = asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578;
    let cap = VOL_AIR_TWI_CAP * 0.18 / max(look.key.w, 1e-6);
    let fade = 1.0 - smoothstep(-12.0, -6.0, alt);
    if (skyu.amb_top.w <= 0.0 || fade < 0.05) {
        return cap;
    }
    let glow_z = lk_luma(sky_city_glow(vec3<f32>(0.0, 1.0, 0.0), skyu.eye.xyz, skyu.amb_top.w / fade));
    let natural = glow_z * exp2(0.4 * 3.321928 * (VOL_AIR_URBAN_ZENITH_MAG - vol_air_twilight_mag(-alt)));
    return min(natural, cap);
}

/// (`--air-lens`) the twilight sky along `d` (look units), the sun 6-16 deg down: the zenith's
/// blue (`vol_air_twi_zenith`), brighter and paler toward the horizon all round, and the glow
/// over the set sun's azimuth (`VOL_AIR_TWI_HORIZON`, `VOL_AIR_TWI_GLOW`), smooth everywhere.
/// Under the horizon it continues the horizon's (the far land and sea fade into it).
fn vol_air_twi_sky(d: vec3<f32>) -> vec3<f32> {
    let dep = clamp(-asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578, 6.0, 18.0);
    let el = max(asin(clamp(d.y, -1.0, 1.0)) * 57.29578, 0.0);
    let sl = length(skyu.atmo.xz);
    let dl = length(d.xz);
    var ca = 0.0;
    if (sl > 1e-5 && dl > 1e-5) {
        ca = dot(d.xz / dl, skyu.atmo.xz / sl);
    }
    let toward = 0.5 + 0.5 * ca;
    let late = smoothstep(6.0, 14.0, dep);
    let hor = VOL_AIR_TWI_HORIZON * exp(-el / 15.0);
    let glow = mix(VOL_AIR_TWI_GLOW.x, VOL_AIR_TWI_GLOW.y, late) * toward * toward * toward * exp(-el / mix(12.0, 6.0, late));
    let zc = VOL_AIR_TWI_ZENITH_RGB / lk_luma(VOL_AIR_TWI_ZENITH_RGB);
    let lc = VOL_AIR_TWI_LOW_RGB / lk_luma(VOL_AIR_TWI_LOW_RGB);
    let gc0 = mix(VOL_AIR_TWI_GLOW_RGB, VOL_AIR_TWI_LATE_RGB, late);
    let gc = gc0 / lk_luma(gc0);
    let col = zc + lc * hor + gc * glow;
    return col / max(lk_luma(col), 1e-6) * (vol_air_twi_zenith() * (1.0 + hor + glow));
}

/// (`--air-lens`) the sky the volume draws along `d` from the tables' (`a`, `vol_atmo_sky`):
/// inside the twilight's window, the analytic twilight sky.
fn vol_air_sky_from(a: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let w = vol_air_twi_w();
    if (w <= 0.0) {
        return a;
    }
    return mix(a, vol_air_twi_sky(d), w);
}

fn vol_air_sky(d: vec3<f32>) -> vec3<f32> {
    return vol_air_sky_from(vol_atmo_sky(d), d);
}

/// (`--air-lens`) the tables' clear sky seen under a deck: its sunward excess (the aerosol's
/// aureole, the forward glow round the sun) by the beam through the deck (`cloud1.w`), the rest
/// the sky at the same elevation 90 deg round from the sun. Through the gaps and the thin edges
/// of a drizzle deck's clouds the clear sky's aureole drew a bright disc round a sun the street
/// under it showed no shadow of.
fn vol_air_veiled(a: vec3<f32>, d: vec3<f32>) -> vec3<f32> {
    let beam = clamp(skyu.cloud1.w, 0.0, 1.0);
    if (beam >= 0.999) {
        return a;
    }
    let sl = length(skyu.atmo.xz);
    var rh = vec2<f32>(1.0, 0.0);
    if (sl > 1e-5) {
        rh = vec2<f32>(-skyu.atmo.z, skyu.atmo.x) / sl;
    }
    let hd = sqrt(max(1.0 - d.y * d.y, 0.0));
    return mix(vol_atmo_sky(vec3<f32>(rh.x * hd, d.y, rh.y * hd)), a, beam);
}

/// (`--air-lens`) `vol_cine_sky` with the twilight's sky (`vol_air_sky`).
fn vol_air_cine_sky(dir: vec3<f32>) -> vec3<f32> {
    let dh_dir = normalize(vec3<f32>(dir.x, max(abs(dir.y), 0.03), dir.z));
    var col = lk_sky_dome(dh_dir);
    if (skyu.atmo2.x > 0.5) {
        col = mix(col, vol_air_sky(dh_dir), skyu.atmo2.y);
    }
    return col;
}

/// (`--air-lens`) the city's own aerosol under its mixing height, over the tables' column aerosol
/// (`atmo_m`, a column's optical depth spread over a 1-2 km scale height): extinction at the
/// ground (1/km, 550 nm) and scale height (km). INFERRED: the tables' clear column puts ~0.09 /km
/// at the ground (Koschmieder's 39 km); the city's surface air under the summer marine inversion
/// (300-700 m) carries its own: PM2.5 of ~8 ug/m^3 at a mass extinction of ~4 m^2/g, about doubled
/// by hygroscopic growth at the marine layer's 75-85 % humidity, with NO2's absorption, ~0.08 /km.
/// The sum, ~0.18 /km, is a 22 km visual range, the order of the city's summer afternoon reports
/// (10-15 mi). Mirrored in sky_resolve.wgsl.
const VOL_AIR_URBAN_EXT_KM: f32 = 0.08;
const VOL_AIR_URBAN_H_KM: f32 = 0.5;

/// (`--air-lens`) the clear air's extinction (1/m, green) at a height (m): the tables' Rayleigh
/// and aerosol (`atmo_r`, `atmo_m`, `atmo_s`) and the city's layer.
fn vol_air_ext(h_m: f32) -> f32 {
    let hk = max(h_m, 0.0) * 0.001;
    let ray = skyu.atmo_r.g * exp(-hk / max(skyu.atmo_r.w, 0.5));
    let mie = (skyu.atmo_m.x + skyu.atmo_m.y) * skyu.atmo_s.g * exp(-hk / max(skyu.atmo_m.z, 0.05));
    let urban = VOL_AIR_URBAN_EXT_KM * skyu.atmo_s.g * exp(-hk / VOL_AIR_URBAN_H_KM);
    return (ray + mie + urban) * 0.001;
}

/// (`--air-lens`) the mean of exp(-h / hs) between two heights (km).
fn vol_air_mean_exp(h0: f32, h1: f32, hs: f32) -> f32 {
    let a = max(h0, 0.0) / hs;
    let b = max(h1, 0.0) / hs;
    if (abs(b - a) < 1e-3) {
        return exp(-0.5 * (a + b));
    }
    return (exp(-a) - exp(-b)) / (b - a);
}

// --marine-scattering. The city's aerosol and the atmosphere occupy
// the same path. In a homogeneous segment the two source radiances share
// the optical depth in proportion to their extinction coefficients.
// Change only the in-scatter. The product of the two transmissions is
// still the correct attenuation of the scene behind them.
fn vol_mixed_air(ins: vec3f, tr: vec3f, aerosol: vec3f, tau: vec3f, aerosol_tr: vec3f) -> vec3f {
    let t = clamp(tr, vec3f(0.0), vec3f(1.0));
    let air_depth = -log(max(t, vec3f(1e-8)));
    let total = air_depth + tau;
    let air_emission = ins * (air_depth / max(vec3f(1.0) - t, vec3f(1e-7)));
    let mean = (air_emission + aerosol * tau) / max(total, vec3f(1e-7));
    return mean * (vec3f(1.0) - t * aerosol_tr);
}

/// (`--air-lens`) the aerial perspective under the cinematic look: (in-scattered light, the
/// transmittance's luminance). `has_veil`, `wv`: the weather's veil as `vol_aerial` makes it.
fn vol_air_aerial(dir: vec3<f32>, dist: f32, eye_y: f32, has_veil: bool, wv: f32) -> vec4<f32> {
    let reach = skyu.atmo_s.w * 1000.0;
    let dl = min(dist, reach);
    let ap = vol_ap(dir, dl);
    let spec_sky = at_spectral_sky_on(skyu.atmo_g.w);
    var ins = at_spectral(ap.ins * vol_atmo_scale(), select(clamp(vol_phys(), 0.0, 1.0), 0.0, spec_sky));
    var tr = ap.tr;
    // the aerial-perspective table underflows with the sky's (`vol_air_twi_w`): inside the
    // twilight's window the path fades toward the twilight sky over the horizon in this azimuth.
    let tww = vol_air_twi_w();
    let hd = normalize(vec3<f32>(dir.x, max(dir.y, 0.0), dir.z) + vec3<f32>(1e-6, 0.0, 0.0));
    if (tww > 0.0) {
        ins = mix(ins, vol_air_twi_sky(hd) * (1.0 - dot(tr, vec3<f32>(0.2126, 0.7152, 0.0722))), tww);
    }
    // under a deck the sun reaches the air through it (`cloud1.w`, the beam): the table's sunlit
    // in-scatter by that share, the rest the light under the deck (the sky the frame draws over the
    // horizon, the weather's dome by its overcast), so no glow round a hidden sun.
    let beam = clamp(skyu.cloud1.w, 0.0, 1.0);
    var deck_col = vec3f(0.);
    if (beam < 0.999) {
        deck_col = vol_air_cine_sky(dir);
        ins = mix(deck_col * (1.0 - dot(tr, vec3<f32>(0.2126, 0.7152, 0.0722))), ins, beam);
    }
    // (deltas on the table's path) the city's layer (`VOL_AIR_URBAN_EXT_KM`) and stage L4's golden
    // haze (the low sun's denser marine air), lit as the cinematic haze is: by the key through
    // its phase (VOL_CINE_G, held under VOL_CINE_SUNWARD_CAP x the sky) and by the sky over
    // the horizon in that azimuth.
    let urban = VOL_AIR_URBAN_EXT_KM * 0.001 * vol_air_mean_exp(eye_y * 0.001, (eye_y + dir.y * dl) * 0.001, VOL_AIR_URBAN_H_KM);
    let golden = skyu.atmo3.y * VOL_CINE_GOLDEN_GAIN * vol_cine_low_sun() * vol_cine_density(eye_y, eye_y + dir.y * dl);
    let near_ap = select(1.0, smoothstep(35.0, 260.0, dl), SF_PHOTOREAL);
    var tau_x = select((urban + golden) * dl, (0.45 * urban + 0.55 * golden) * dl * near_ap, SF_PHOTOREAL);
    let cs_clean = (cl_cloud_sculpt_on() || spec_sky) && !has_veil;
    if (cs_clean) {
        // (`--cloud-sculpt`) Keep `--air-lens` golden/urban delta minimal & tightly forward-focused
        // so positive low-sun golden hour (`02`, `03`, `07`) never adds a wide khaki-beige glare dome.
        tau_x = (0.22 * urban + 0.08 * golden) * dl * smoothstep(260.0, 2000.0, dl);
    }
    if (tau_x > 1e-5) {
        let tau = tau_x * skyu.atmo_s.rgb;
        let tg = exp(-tau);
        // Under cloud the beam already sampled this direction in the sky tables.
        var col = deck_col;
        if (!transport_fast() || beam >= 0.999) {
            col = vol_air_cine_sky(dir);
        }
        var lg: vec3f;
        if (!transport_fast() || !cs_clean) {
            lg = mix(col, vol_cine_direct(dir, col) * beam + col * VOL_CINE_SKY_SHARE, VOL_CINE_DIRECT_SHARE * vol_cine_day());
        }
        if (cs_clean) {
            let cs_mu = dot(dir, skyu.atmo.xyz);
            var cs_dir = skyu.sun_rad.xyz * sky_hg(cs_mu, 0.92) * smoothstep(0.78, 0.98, cs_mu) * beam;
            let ld_cs = dot(cs_dir, vec3<f32>(0.2126, 0.7152, 0.0722));
            let cap_cs = 1.05 * dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
            cs_dir = select(cs_dir, cs_dir * (cap_cs / max(ld_cs, 1e-12)), ld_cs > cap_cs);
            lg = mix(col, cs_dir + col * 0.25, 0.14 * vol_cine_day());
        }
        if (transport_enabled(256u)) {
            ins = vol_mixed_air(ins, tr, lg, tau, tg);
        } else {
            ins = ins * tg + lg * (vec3<f32>(1.0) - tg);
        }
        tr = tr * tg;
    }
    // past the table's reach: toward the sky drawn over the horizon in this azimuth.
    if (dist > reach) {
        let sky_h = vol_air_sky(hd);
        let tx = exp(-vol_air_ext(0.5 * max(eye_y, 0.0)) * (dist - reach));
        ins = mix(sky_h, ins, tx);
        tr = tr * tx;
    }
    let ta = dot(tr, vec3<f32>(0.2126, 0.7152, 0.0722));
    if (!has_veil) {
        return vec4<f32>(ins, ta);
    }
    // the weather's veil, as the table's own branch in `vol_aerial` takes it
    let dh_dir = normalize(vec3<f32>(dir.x, max(abs(dir.y), 0.03), dir.z));
    let above_top = smoothstep(skyu.cloud0.y, skyu.cloud0.y + 100.0, eye_y);
    let cw0 = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.9;
    let cl = dot(lk_sky_dome(dh_dir), vec3<f32>(0.2126, 0.7152, 0.0722));
    let ph_ov_d = smoothstep(0.04, 0.18, skyu.atmo.y);
    var colw = mix(cw0, vec3<f32>(cl) * select(vec3<f32>(0.98, 1.0, 1.02), vec3<f32>(0.97, 0.995, 1.03), SF_PHOTOREAL), 0.7) * select(0.6, mix(0.60, 0.78, ph_ov_d), SF_PHOTOREAL);
    let cs_storm = vol_cs_storm();
    if (cs_storm > 0.001) {
        colw = colw * mix(vec3<f32>(1.0), vec3<f32>(0.30, 0.36, 0.47), cs_storm);
    }
    if (above_top > 0.0) {
        colw = mix(colw, mix(vec3<f32>(cl), vol_atmo_sky(dh_dir), skyu.atmo2.y), above_top);
    }
    let insv = mix(ins, colw * (1.0 - ta), skyu.atmo3.x);
    return vec4<f32>(insv * (1.0 - wv) + colw * wv, ta * (1.0 - wv));
}

/// (`--spectral-air`, `atmo_g.w` bit 16, sky.rs) the clear air's aerial perspective per colour
/// channel: Koschmieder's law in each channel, the far air's light (the sky over the horizon in
/// that azimuth) x (1 - exp(-tau(lambda))), tau from the tables' Rayleigh (`AT_RAY`) and the
/// aerosol's Angstrom law (`atmo_s`, the measured column's at 550 nm = 1). The scene's own
/// transmittance colour is the resolve's (sky_resolve.wgsl `rs_spectral_air_chroma`); the
/// volume carries the luminance one. Before it one luminance transmittance gave every distance
/// the horizon's colour.
fn vol_spectral_air_on() -> bool {
    return (u32(skyu.atmo_g.w + 0.5) & 16u) != 0u;
}

/// (`--spectral-air`) the three-channel model's chroma correction, as the tables' (eo-look
/// `atmosphere::RGB_CHROMA`, sky_atmo.wgsl `AT_RGB_CHROMA`; a test in sky.rs holds the copies
/// equal): one wavelength per channel overstates the colour of a broad band (a lambda^-4 law
/// through the CIE 1931 observer), so the per-channel law's colour is taken that share of the way
/// from its luminance.
const VOL_AIR_RGB_CHROMA: f32 = 0.8;

/// (`--spectral-air`) the in-scatter's weight per channel, 1 - T(lambda) with the chroma
/// correction about its luminance, 1 - T_lum (Rec. 709 weights sum to 1, so the luminance law's
/// brightness is kept).
fn vol_spectral_air_ins(t: vec3<f32>, tl: f32) -> vec3<f32> {
    return vec3<f32>(1.0 - tl) + (vec3<f32>(tl) - t) * VOL_AIR_RGB_CHROMA;
}

/// (`--cloud-sculpt`) Closed-form analytical Exponential Height Fog over `[0, dist]`
/// (`sigma(y) = sig0 * exp(-max(y - y_base, 0) / H)`, exact Taylor limit `1 - 0.5*u + u*u/6`
/// as `|u| -> 0`, strictly ascending `smoothstep`, zero extra `vol_atmo_sky`/`lk_sky_dome` calls).
/// Pools luminous coastal basin fog below ~150 m in `--weather marine` (`09-bay-exp-fog`) so
/// Golden Gate towers & Marin headlands emerge crisply above, while remaining ultra-clean on `01..08`.
/// Returns `vec4<f32>(in_scatter_rgb, transmittance)`.
fn vol_exp_height_fog(dir: vec3<f32>, dist: f32, eye_y: f32, sky_col: vec3<f32>, cs_storm: f32) -> vec4<f32> {
    if (!cl_cloud_sculpt_on() || cs_storm > 0.99 || dist <= 1.0) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let marine_w = clamp(skyu.cloud3.x / 0.0040, 0.0, 1.0) * (1.0 - cs_storm);
    let veil_damp = 1.0 - clamp(skyu.atmo3.x * 0.82, 0.0, 0.82);
    let gold_w = smoothstep(0.04, 0.11, skyu.atmo.y) * (1.0 - smoothstep(0.22, 0.34, skyu.atmo.y)) * (1.0 - cs_storm);
    let h_scale = mix(58.0, 115.0, marine_w);
    // Keep immediate foreground (`< 150 m`) sharp and clear (`09_sf_marine_fog.jpg`) while pooling
    // luminous exponential basin fog across the Bay, Golden Gate towers, and Marin hills.
    let sig_mar = 0.00024 * marine_w * veil_damp * smoothstep(80.0, 480.0, dist);
    let sig_gold = 0.000018 * gold_w * (1.0 - marine_w) * smoothstep(450.0, 2400.0, dist);
    let sig0 = sig_mar + sig_gold;
    if (sig0 <= 1e-7) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let y_base = SKY_SEA_Y;
    let h0 = max(eye_y - y_base, 0.0);
    let h1 = max(eye_y + dir.y * dist - y_base, 0.0);
    let u = (h1 - h0) / h_scale;
    var mean_d: f32;
    if (abs(u) < 1e-3) {
        mean_d = exp(-h0 / h_scale) * (1.0 - 0.5 * u + (u * u) * 0.1666667);
    } else {
        mean_d = (exp(-h0 / h_scale) - exp(-h1 / h_scale)) / u;
    }
    let tau_cap = mix(0.10, 2.4, marine_w);
    let tau = min(sig0 * max(mean_d, 0.0) * dist, tau_cap);
    if (tau <= 1e-5) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    let tr = exp(-tau);
    let mu = dot(dir, skyu.atmo.xyz);
    let day_f = smoothstep(-0.04, 0.06, skyu.atmo.y);
    let ph_m = min(0.72 * sky_hg(mu, 0.80) + 0.28 * sky_hg(mu, 0.35), 2.4);
    let sun_share = smoothstep(0.05, 0.88, mu) * day_f * clamp(skyu.cloud1.w, 0.0, 1.0);
    let sky_l = max(dot(sky_col, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.02);
    let fog_amb = mix(sky_col, vec3<f32>(sky_l) * vec3<f32>(0.95, 0.99, 1.06), 0.52 * marine_w);
    let dust_tint = mix(vec3<f32>(1.0), vec3<f32>(1.16, 0.94, 0.72), gold_w * (1.0 - marine_w));
    let fog_sun_raw = skyu.sun_rad.xyz * dust_tint * (ph_m * 0.36 * sun_share);
    let sun_l = dot(fog_sun_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
    let sun_cap = sky_l * mix(0.45, 0.85, marine_w);
    let fog_sun = select(fog_sun_raw, fog_sun_raw * (sun_cap / max(sun_l, 1e-9)), sun_l > sun_cap);
    return vec4<f32>((fog_amb + fog_sun) * (1.0 - tr), tr);
}

// (`--true-sunset`) the light the low air scatters after sunset, along `dir` (its foot of the
// sky): from the sky as it is drawn (`sky_twilight_colour`, not the tables' raw blue), the
// horizon-to-zenith mean in luminance but never over 0.65 of the sky behind the land, linear
// saturation at most 0.5, and after dark a share of the city's warm light.
fn vol_dusk_air(dir: vec3<f32>) -> vec3<f32> {
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let behind = sky_twilight_colour(vol_atmo_sky(dir), dir.y, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w);
    let above = sky_twilight_colour(vol_atmo_sky(vec3<f32>(0.0, 1.0, 0.0)), 1.0, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w);
    let mean = 0.5 * (behind + above);
    let y = max(dot(mean, lw), 1e-12);
    let hi = max(mean.r, max(mean.g, mean.b));
    let lo = min(mean.r, min(mean.g, mean.b));
    let sat = (hi - lo) / max(hi, 1e-12);
    var c = mean;
    if (sat > 0.5) {
        // (the grey share that leaves (max - min) / max at 0.5)
        let k = 0.5 * y / max((hi - lo) - 0.5 * (hi - y), 1e-12);
        c = vec3<f32>(y) + (mean - vec3<f32>(y)) * clamp(k, 0.0, 1.0);
    }
    let night = 1.0 - smoothstep(-0.10, -0.03, skyu.atmo.y);
    let warm = vec3<f32>(1.0, 0.72, 0.48);
    c = mix(c, warm * (y / dot(warm, lw)), 0.2 * night);
    return c * (min(y, 0.65 * dot(behind, lw)) / y);
}

fn vol_aerial(dir: vec3<f32>, dist: f32, eye_y: f32) -> vec4<f32> {
    let dh = dir.y * dist;
    let cine = vol_cine_on();
    let cs_on = cl_cloud_sculpt_on();
    let cs_storm = vol_cs_storm();
    // the weather's own extinction lives under its deck or marine layer: none for an
    // eye 200 m over the low deck's top (the fog sea seen from above went hazy blue)
    // 1 (the eye's height no longer switches it off): the in-layer share of the path
    // (`inside`, r11) already keeps the veil to the layer, and with the veil off for an eye
    // 200 m over the fog top the houses under it ghosted through the fog sea seen from above.
    let wk = 1.0;
    let has_veil = skyu.atmo3.x > 0.0;
    var wv = 0.0;
    if (has_veil) {
        // fog, drizzle, rain, storm: the weather's own veil keeps the look's range-fog
        // law over its visibility (near .. far), on top of the clear air
        // Koschmieder over the path inside the layer (95 % at the weather's
        // `far`), with no height thinning below its top: advection fog and a rain veil are
        // about uniform up to the deck (the 400 m path density let a bridge tower 200 m up
        // take less fog than the trees at its foot, and the range-fog law kept the first
        // `near` metres clear). A point above the top takes the share of its path below it.
        let ptop = skyu.cloud0.y;
        let y1 = eye_y + dh;
        let lo_y = min(eye_y, y1);
        let hi_y = max(eye_y, y1);
        let inside = select(clamp((ptop - lo_y) / max(hi_y - lo_y, 1e-3), 0.0, 1.0), 1.0, hi_y <= ptop);
        let drizzle_near = select(1.0, smoothstep(18.0, 85.0, dist), SF_PHOTOREAL && skyu.atmo3.w > 1200.0);
        let vis_far = max(skyu.atmo3.w, 1.0) * mix(1.0, 3.4, cs_storm);
        wv = skyu.atmo3.x * wk * vol_veil_scale() * drizzle_near * (1.0 - exp(-3.0 * dist * inside / vis_far));
        if (cs_storm > 0.001) {
            wv = wv * mix(1.0, 0.72, cs_storm);
        }
        if (SF_PHOTOREAL && skyu.wet.x > 0.02 && skyu.atmo.y > 0.02) {
            // Subtle cool coastal drizzle mist veil on far Embarcadero skyline (`dist > 105 m`
            // so midground median palm trunks/crowns stay crisp dark wet olive; Card 5 Pin 9).
            let mist_far = smoothstep(105.0, 340.0, dist) * smoothstep(0.08, 0.45, skyu.wet.x) * inside;
            let mist_w = 0.21 * mist_far * smoothstep(0.02, 0.14, skyu.atmo.y);
            wv = clamp(wv + mist_w * (1.0 - wv), 0.0, 0.92);
        }
    }
    // (`--look cinematic` keeps its own golden haze below: stage L4's in-scatter and the
    // volume's would both add the sun's phase)
    if (SF_AP_LUT && skyu.atmo_m.w > 0.5 && skyu.atmo2.x > 0.5 && !cine) {
        // the aerial-perspective volume: the medium's own in-scatter (the sun's phase, the
        // planet's shadow, the multiple scattering) at the sky's scale, its transmittance, in
        // place of the fade toward the horizon's colour; the weather's veil as below.
        let ap = vol_ap(dir, dist);
        let ta = dot(ap.tr, vec3<f32>(0.2126, 0.7152, 0.0722));
        let spec_sky = at_spectral_sky_on(skyu.atmo_g.w);
        let base_ins = at_spectral(ap.ins * vol_atmo_scale(), select(clamp(vol_phys(), 0.0, 1.0), 0.0, spec_sky));
        if (!has_veil) {
            return vec4<f32>(base_ins, ta);
        }
        let dh_dir = normalize(vec3<f32>(dir.x, max(abs(dir.y), 0.03), dir.z));
        let above_top = smoothstep(skyu.cloud0.y, skyu.cloud0.y + 100.0, eye_y);
        let cw0 = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.9;
        let cl = dot(lk_sky_dome(dh_dir), vec3<f32>(0.2126, 0.7152, 0.0722));
        let ph_ov_d = smoothstep(0.04, 0.18, skyu.atmo.y);
        var colw = mix(cw0, vec3<f32>(cl) * select(vec3<f32>(0.98, 1.0, 1.02), vec3<f32>(0.99, 1.00, 1.015), SF_PHOTOREAL), 0.7) * select(0.6, mix(0.60, 0.86, ph_ov_d), SF_PHOTOREAL);
        if (cs_storm > 0.001) {
            colw = colw * mix(vec3<f32>(1.0), vec3<f32>(0.34, 0.41, 0.54), cs_storm);
        }
        if (above_top > 0.0) {
            let cs = vol_atmo_sky(dh_dir);
            colw = mix(colw, mix(vec3<f32>(cl), cs, skyu.atmo2.y), above_top);
        }
        let ins = mix(base_ins, colw * (1.0 - ta), skyu.atmo3.x * wk);
        return vec4<f32>(ins * (1.0 - wv) + colw * wv, ta * (1.0 - wv));
    }
    // (`--air-lens`) the table under the cinematic look, the golden haze a delta on it, as far
    // as the tables draw the sky (`atmo2.y`: day and twilight; the deep night's haze keeps the
    // dome's colour below)
    var air = vec4<f32>(0.0);
    var air_w = 0.0;
    if (SF_AIR_LENS && cine && SF_AP_LUT && skyu.atmo_m.w > 0.5 && skyu.atmo2.x > 0.5 && skyu.atmo2.y > 0.0) {
        air = vol_air_aerial(dir, dist, eye_y, has_veil, wv);
        air_w = clamp(skyu.atmo2.y, 0.0, 1.0);
        if (air_w >= 0.999) {
            return air;
        }
    }
    var dens = sky_path_density(dh);
    // (stage L4) the golden haze: its own height law and the low sun's marine air.
    let spec_sky_a = at_spectral_sky_on(skyu.atmo_g.w);
    let clean_sky = (cs_on || spec_sky_a) && !has_veil;
    var aer = skyu.atmo3.y;
    if (cine) {
        dens = vol_cine_density(eye_y, eye_y + dh);
        aer = select(vol_cine_aerosol(), skyu.atmo3.y, clean_sky);
        if (clean_sky) {
            // Preserve crisp architectural contrast & backlit cloud depth (`02`, `03`, `07`, `08`)
            // without double-counting golden-hour aerosol on top of the purified atmosphere LUTs.
            aer = aer * mix(0.60, 0.92, smoothstep(800.0, 5200.0, dist));
        }
    }
    // (`thin_fog`, a marine bank) the city's aerosol is held under the inversion: above the bank
    // the path keeps only `SKY_ABOVE_BANK_SHARE` of it, and the far hills stand clear
    if (skyu.lamps.w > 0.0 && skyu.cloud3.x > 0.0002) {
        let lid = skyu.cloud3.y - skyu.fog2.x + 25.0;
        let lo = min(eye_y, eye_y + dh);
        let hi = max(eye_y, eye_y + dh);
        let under = select(clamp((lid - lo) / max(hi - lo, 1e-3), 0.0, 1.0), 1.0, hi <= lid);
        dens = dens * mix(1.0, mix(SKY_ABOVE_BANK_SHARE, 1.0, under), min(skyu.lamps.w, 1.0));
    }
    let ray = AT_RAY * 0.001 * exp(-max(eye_y + 0.5 * dh, 0.0) / 8000.0);
    // (`--spectral-air`) the aerosol by its Angstrom law in each channel (`atmo_s`, 1 at 550 nm)
    let spec_air = vol_spectral_air_on();
    let tau = (ray + select(vec3<f32>(aer * dens), aer * dens * skyu.atmo_s.rgb, spec_air)) * dist;
    let t = exp(-tau);
    let dh_dir = normalize(vec3<f32>(dir.x, max(abs(dir.y), 0.03), dir.z));
    let dome = lk_sky_dome(dh_dir);
    var col = dome;
    var atmo_col = dome;
    if (skyu.atmo2.x > 0.5) {
        atmo_col = vol_atmo_sky(dh_dir);
        col = mix(col, atmo_col, skyu.atmo2.y);
    }
    // (`--true-sunset`, `more2.w`) after sunset the low air stands in the earth's shadow: what it
    // scatters toward the eye is the whole sky's light, not the horizon's colour along the view
    // (which stood the hills and towers orange down to the water). The far air keeps the
    // horizon's, so a thin warm haze stays where the land meets the sky.
    let dusk_air = skyu.more2.w * (1.0 - smoothstep(-0.035, 0.02, skyu.atmo.y)) * (1.0 - smoothstep(8000.0, 30000.0, dist));
    if (dusk_air > 0.0 && skyu.atmo2.x > 0.5) {
        col = mix(col, vol_dusk_air(dh_dir), dusk_air * skyu.atmo2.y);
    }
    if (cine) {
        // (stage L4) the aerosol's share of the in-scatter, lit by the key through its phase.
        let ta = aer * dens * dist;
        let tr = dot(ray, vec3<f32>(0.2126, 0.7152, 0.0722)) * dist;
        let share = ta / max(ta + tr, 1e-12);
        let tv = dot(t, vec3<f32>(0.2126, 0.7152, 0.0722));
        if (clean_sky) {
            // (`--cloud-sculpt`) Tight diffraction-angle aerosol glow (`~12-18 deg`): eliminates
            // wide khaki-beige golden-hour glare wash (`02`, `03`, `07`) and foreground pier haze (`08`).
            let cs_mu = dot(dir, skyu.atmo.xyz);
            var cs_dir = skyu.sun_rad.xyz * sky_hg(cs_mu, 0.93) * smoothstep(0.80, 0.985, cs_mu) * (1.0 - dusk_air);
            let ld_cs = dot(cs_dir, vec3<f32>(0.2126, 0.7152, 0.0722));
            let cap_cs = 1.05 * dot(col, vec3<f32>(0.2126, 0.7152, 0.0722));
            cs_dir = select(cs_dir, cs_dir * (cap_cs / max(ld_cs, 1e-12)), ld_cs > cap_cs);
            if (SF_AIR_LENS) {
                cs_dir = cs_dir * clamp(skyu.cloud1.w, 0.0, 1.0);
            }
            let near_gr = select(1.0, smoothstep(550.0, 2000.0, dist), vol_god_rays_on());
            col = mix(col, cs_dir + col * 0.25, 0.14 * share * vol_cine_day() * tv * near_gr);
        } else {
            var direct = vol_cine_direct(dir, col);
            if (SF_AIR_LENS) {
                // (`--air-lens`) the key's phase in the haze by the beam through the deck (`cloud1.w`):
                // capped under the sky's 2.5 x, a veiled sun drew a flat white disc in the haze
                // before the drizzle deck.
                direct = direct * clamp(skyu.cloud1.w, 0.0, 1.0);
            }
            // x the path's transmittance: a far point hazed out meets the sky drawn behind it (the
            // sky pixels take no phase term; at full weight the far land stood darker than the sky
            // above it away from the sun, a line along the horizon from the air).
            col = mix(col, direct + col * VOL_CINE_SKY_SHARE, VOL_CINE_DIRECT_SHARE * share * vol_cine_day() * tv);
        }
    }
    let tl = dot(t, vec3<f32>(0.2126, 0.7152, 0.0722));
    // (`--spectral-air`) the in-scatter's weight in each channel, 1 - T(lambda): the far air's
    // light at every distance by Koschmieder per channel (the blue gone first, so the air a hill
    // 2 km off scatters in is bluer than the horizon's, and they meet at the horizon); without
    // it, 1 - T_lum in all three.
    var ins_w = vec3<f32>(1.0 - tl);
    if (spec_air) {
        ins_w = vol_spectral_air_ins(t, tl);
        // (`--true-sunset`: not after sunset, whose air light has its colour capped already)
        ins_w = mix(ins_w, vec3<f32>(1.0 - tl), dusk_air);
    }
    if (!has_veil) {
        if (SF_AIR_LENS && air_w > 0.0) {
            return mix(vec4<f32>(col * ins_w, tl), air, air_w);
        }
        return vec4<f32>(col * ins_w, tl);
    }
    // (`--spectral-air`) under a veiling deck its grey light takes the clear air's share as before
    ins_w = mix(ins_w, vec3<f32>(1.0 - tl), clamp(skyu.atmo3.x * wk, 0.0, 1.0));
    // the weather's veil takes the light under its deck (the light the
    // rain shafts and the fog bank are drawn with), not the clear-sky table's
    // horizon: the fogged far hills went pale blue against a grey fog bank.
    // and toward the grey of the low sky the weather draws in that azimuth (0.7),
    // neutral: the light under the deck alone came out lighter and bluer than the fog
    // bank, so the fogged far hills stood out pale blue and the sea ended at them in a
    // hard line.
    let above_top = smoothstep(skyu.cloud0.y, skyu.cloud0.y + 100.0, eye_y);
    let cw0 = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.9;
    let cl = dot(dome, vec3<f32>(0.2126, 0.7152, 0.0722));
    // x 0.7: measured against the fog bank drawn over the strait (golden-gate-fog), the
    // dome's low sky is ~1.4 x as bright as the bank the volume draws there.
    // x 0.6: at 0.7 fogged far land read ~1.4 x (linear) the fog sky drawn just above it, at 0.5
    // it stood dark against it.
    let ph_ov_d = smoothstep(0.04, 0.18, skyu.atmo.y);
    var colw = mix(cw0, vec3<f32>(cl) * select(vec3<f32>(0.98, 1.0, 1.02), vec3<f32>(0.97, 0.995, 1.03), SF_PHOTOREAL), 0.7) * select(0.6, mix(0.60, 0.78, ph_ov_d), SF_PHOTOREAL);
    if (cs_storm > 0.001) {
        colw = colw * mix(vec3<f32>(1.0), vec3<f32>(0.30, 0.36, 0.47), cs_storm);
    }
    // seen from above, the fog is its sunlit top: the dome's low-sky brightness, neutral
    if (skyu.atmo2.x > 0.5) {
        // the sky's own horizon colour (its blue-white), so the fog sea meets the sky with no hue step
        colw = mix(colw, mix(vec3<f32>(cl), atmo_col, skyu.atmo2.y), above_top);
    } else {
        colw = mix(colw, vec3<f32>(cl) * vec3<f32>(0.99, 1.0, 1.01), above_top);
    }
    // under a veiling deck the clear air's own in-scatter is lit by the deck
    // too (grey, not the clear sky's blue: the part of a far object the veil left showed
    // bluer and lighter than the fog round it).
    let colc = mix(col, colw, skyu.atmo3.x * wk);
    if (SF_AIR_LENS && air_w > 0.0) {
        return mix(vec4<f32>(colc * ins_w * (1.0 - wv) + colw * wv, tl * (1.0 - wv)), air, air_w);
    }
    return vec4<f32>(colc * ins_w * (1.0 - wv) + colw * wv, tl * (1.0 - wv));
}

/// the sun's transmittance from the top of the atmosphere to a
/// height (m), zero where the planet hides it (a cloud 1.5 km up keeps the sun
/// ~1.2 deg after it has set for the ground).
fn vol_atmo_sun_t(h_m: f32) -> vec3<f32> {
    let r = AT_R + max(h_m, 1.0) * 0.001;
    let mu = skyu.atmo.y;
    if (at_ground_hit(r, mu)) {
        return vec3<f32>(0.0);
    }
    return textureSampleLevel(vol_at_trans, vol_lin, at_trans_uv(r, mu), 0.0).rgb;
}

/// the sun's disc (0.533 deg) through the atmosphere, limb-darkened, in look units.
fn vol_atmo_disc(d: vec3<f32>) -> vec3<f32> {
    let c = dot(d, skyu.atmo.xyz);
    let cr = cos(0.2667 * 0.0174533);
    if (c < cr) {
        return vec3<f32>(0.0);
    }
    let x = clamp((1.0 - c) / (1.0 - cr), 0.0, 1.0);
    let limb = 1.0 - 0.6 * (1.0 - sqrt(1.0 - x));
    return vol_atmo_sun_t(skyu.eye.y) * vol_atmo_gain() * 3000.0 * limb;
}

/// The sky's light on the clouds, from the atmosphere tables: `amb` the whole sky's
/// mean (the light from below takes half of it), `zen` the zenith x 1.2 (a twilight top),
/// `top` the upper sky as a surface facing up sees it (the zenith and a ring 35 deg up: the
/// sky's blue, not the pale horizon), `sun` / `anti` the half of the sky a side faces
/// toward the sun or away from it. Made once a frame by the cloud-shadow pass (sky_clouds
/// `cl_shadow_main`, five table reads) into five texels of its map.
struct ClSky {
    amb: vec3<f32>,
    zen: vec3<f32>,
    top: vec3<f32>,
    sun: vec3<f32>,
    anti: vec3<f32>,
};

fn cl_sky_light() -> ClSky {
    let sun_h = normalize(vec3<f32>(skyu.atmo.x, 0.0, skyu.atmo.z) + vec3<f32>(1e-5, 0.0, 0.0));
    let side = vec3<f32>(-sun_h.z, 0.0, sun_h.x);
    let zz = vol_atmo_sky(vec3<f32>(0.0, 1.0, 0.0));
    let zen = zz * 1.2;
    // the rings 35 deg up: lower rings are pale, near the horizon's white, and the shaded
    // side of a cloud comes out light grey or, at a low sun, brown
    let e2 = 0.7;
    let ss2 = vol_atmo_sky(normalize(sun_h + vec3<f32>(0.0, e2, 0.0)));
    let aa2 = vol_atmo_sky(normalize(-sun_h + vec3<f32>(0.0, e2, 0.0)));
    let s12 = vol_atmo_sky(normalize(side + vec3<f32>(0.0, e2, 0.0)));
    let s22 = vol_atmo_sky(normalize(-side + vec3<f32>(0.0, e2, 0.0)));
    let top = 0.55 * zz + 0.45 * (ss2 + aa2 + s12 + s22) * 0.25;
    // (five table reads: the whole-sky mean from the zenith and the ring)
    let amb = (zz + (ss2 + aa2 + s12 + s22) * 0.25) * 0.5;
    let sun = 0.4 * zz + 0.6 * (0.5 * ss2 + 0.25 * (s12 + s22));
    let anti = 0.4 * zz + 0.6 * (0.5 * aa2 + 0.25 * (s12 + s22));
    return ClSky(amb, zen, top, sun, anti);
}

/// Metres a half-resolution pixel spans at distance `t`.
fn vol_footprint(t: f32) -> f32 {
    return t * 4.0 * skyu.cluster.z * skyu.res.w;
}

fn vol_sun_visibility(p: vec3<f32>) -> f32 {
    let vd = dot(p - look.cam_pos.xyz, look.cam_fwd.xyz);
    let split = look.cascade_split;
    if (lk_regional_view() || vd >= split.z || look.key_dir.w <= 0.0) {
        return 1.0;
    }
    var c = 0;
    if (vd > split.x) {
        c = 1;
    }
    if (vd > split.y) {
        c = 2;
    }
    let clip = look.cascade_vp[c] * vec4<f32>(p, 1.0);
    let uv = vec2<f32>(clip.x * 0.5 + 0.5, 0.5 - clip.y * 0.5);
    let v = textureSampleCompareLevel(vol_shadow, vol_cmp, uv, c, clip.z + look.cascade_bias[c].y);
    return mix(1.0, v, look.key_dir.w);
}

/// (stage L4) sun visibility past the cascades from the far rings (far_shadow.wgsl
/// `lk_far_shadow`'s rings and fades, one compare, no normal offset: a point in the air),
/// 1 without them.
fn vol_far_visibility(p: vec3<f32>) -> f32 {
    if (!(lk_lx_on(LX_BIT_FAR_SHADOWS) && look.lx[9].x > 0.0)) {
        return 1.0;
    }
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
            let v = textureSampleCompareLevel(vol_far_map, vol_cmp, uv, i32(prm.x + 0.5), c.z);
            vis = vis + rest * w * v;
            rest = rest * (1.0 - w);
            if (rest <= 0.0) {
                break;
            }
        }
    }
    return mix(1.0, vis + rest, look.key_dir.w);
}

fn vol_cloud_t(p: vec3<f32>) -> f32 {
    // not under a sun within 3.5 deg of the horizon: the deck's shadow then
    // lands tens of km away and drew a fan of streaks on the low haze.
    if (!sky_on(skyu.flags.x, SKY_CLOUD_SHADOWS) || look.key_dir.y <= 0.06) {
        return 1.0;
    }
    // the cloud-shadow map (the deck's own shape along the key), as the city reads it;
    // under a continuous deck the deck's beam floor (the map is not marched there).
    let tc = sky_cshadow_at(cl_shadow, vol_rep, p, look.key_dir.xyz, look.cam_pos.xyz, SKY_SEA_Y);
    return mix(tc, skyu.cloud1.w, clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0));
}

// Integral of smoothstep(0, roll, depth) from the top of the marine
// bank down to this sample, divided by the density here. Multiplying by
// local extinction gives vertical optical depth without a second march.
fn vol_column_length(depth: f32, roll: f32) -> f32 {
    let x = min(depth / max(roll, 1e-4), 1.0);
    return depth * (1.0 - 0.5 * x) / (3.0 - 2.0 * x) + 0.5 * max(depth - roll, 0.0);
}

// eo_sky::lit_fog::glow_phase and spread_transmittance. Poisson weights
// partition the incoming beam over one, two and higher scattering orders.
// Each HG integrates to unity. The path to the eye broadens the lobe,
// with Beer extinction to the eye already handled in the march.
fn vol_fog_lobes(c: f32) -> vec3f {
    let g = 0.9;
    return vec3f(sky_hg(c, g), sky_hg(c, g * g), sky_hg(c, g * g * g));
}

fn vol_fog_scatter(lobes: vec3f, tau_light: f32, tau_eye: f32, visibility: f32) -> f32 {
    let g = 0.9;
    let tau = tau_light + tau_eye;
    let p0 = exp(-tau);
    let p1 = p0 * tau;
    let p2 = max(0.0, 1.0 - p0 - p1);
    let first = p0 * lobes.x * visibility;
    let spread = p1 * lobes.y + p2 * lobes.z;
    return (first + spread) * exp(-tau_light * (1.0 - g));
}

/// the key scattered at a point under optical depth `tau` toward it:
/// three multiple-scattering octaves (x0.6 scatter, x0.35 extinction, x0.6
/// g), the cloud deck's own law.
fn vol_ms(tau: f32, cos_sun: f32) -> f32 {
    // four octaves, each 0.5 the light, 0.3 the extinction and 0.6 the
    // anisotropy of the one before (three at 0.6 / 0.35 before: the octaves
    // kept a backlit core nearly as bright as its rim); the first octave's
    // phase carries the droplets' strong forward peak (the silver lining).
    var e = 0.0;
    var a = 1.0;
    var b = 1.0;
    var k = 1.0;
    for (var o = 0; o < 4; o = o + 1) {
        e = e + a * exp(-b * tau) * select(sky_cloud_phase(cos_sun, k), vol_droplet_phase(cos_sun), o == 0);
        // 0.42 (0.5 before: a thick core toward a low sun stayed lit cream)
        a = a * 0.42;
        b = b * 0.3;
        k = k * 0.5; // 0.5 (0.6): the deeper octaves near isotropic, a backlit core darker
    }
    return e;
}

/// water droplets' phase, a sharp forward peak over the cloud lobe:
/// 0.2 HG(0.97) + 0.8 (0.85 HG(0.76) + 0.15 HG(-0.25)) (a few-degree forward
/// diffraction peak; the silver lining on a cloud's thin edge toward the sun).
fn vol_droplet_phase(c: f32) -> f32 {
    return 0.2 * sky_hg(c, 0.97) + 0.8 * sky_cloud_phase(c, 1.0);
}

/// light on a cloud or the fog from below and around it that is not
/// the key: the city's glow, only over the city (it fell on the bank and on
/// clouds far out over the Pacific too), and the twilight sky toward the set
/// sun (`twi`), strongest on the side of the cloud toward it.
fn vol_extra_amb(p: vec3<f32>, dir: vec3<f32>) -> vec3<f32> {
    var a = vec3<f32>(0.0);
    let g = skyu.amb_top.w;
    if (g > 0.0) {
        let r = length(p.xz - SKY_CITY_CENTRE);
        a = a + SKY_CITY_BASE_RGB * (g * (1.0 - smoothstep(4500.0, 9500.0, r)));
    }
    if (any(skyu.twi.xyz > vec3<f32>(0.0))) {
        let sh = length(look.sun.xz);
        let dh = length(dir.xz);
        var c = 0.0;
        if (sh > 1e-6 && dh > 1e-6) {
            c = max(dot(dir.xz, look.sun.xz) / (sh * dh), 0.0);
        }
        // only where the sun still reaches the cloud; a cloud in the Earth's
        // shadow is lit by the sky alone (blue-grey), not the warm twilight
        let lit = select(0.5, 1.0, !at_ground_hit(AT_R + max(p.y, 1.0) * 0.001, skyu.atmo.y)); // 0.5 (0.15: soot at blue hour)
        a = a + skyu.twi.xyz * (0.25 + 0.75 * c * c) * lit;
    }
    return a;
}

/// The high deck stands at cirrus height (eo-sky clouds.rs `CIRRUS_ALT_M`, 9.5 km) on a
/// cirrus day; the fair-weather sheet stays at 5.2 km (`FAIR_HIGH_ALT_M`). While the clear
/// sky's state fades with the weather (clouds.rs `Decks::with_sky`), a fair sheet uniform
/// between 5.2 and 6.2 km (`FADE_BAND_M`) is the sheet at 5.2 km at a share of its opacity.
const VOL_CIRRUS_MIN_M: f32 = 7000.0;
const VOL_FAIR_HIGH_M: f32 = 5200.0;
const VOL_FAIR_FADE_M: f32 = 1000.0;

fn vol_cirrus_day() -> bool {
    return skyu.cloud1.y > VOL_CIRRUS_MIN_M && skyu.cloud1.z > 0.0;
}

/// The cirrus's high wind axis (x east, z south): toward a little south of east.
const VOL_CIRRUS_AXIS: vec2<f32> = vec2<f32>(0.95, 0.31);

/// Cirrus fibratus: the streak's shape 0..1 at a point of its plane, `t` metres along the
/// view `dir` (the optical depth is `CIRRUS_TAU` x it). Long, soft, nearly straight bands
/// drawn out along the high wind (the drift `cloud2.zw` moves them; the jet-level
/// westerlies over the coast blow from a little south of west), each band a smooth ridge
/// of the sheet's channels read almost constant along the wind (200 : 1), tapering in and
/// out along its length, with fine parallel fibres inside it; the bands bend slowly and
/// gather in a few patches. (INFERRED shape constants: the stretch, tiles and thresholds
/// are chosen to the reference photographs' streaks, not measured.)
fn vol_cirrus(pxz: vec2<f32>, t: f32, dir: vec3<f32>) -> f32 {
    let w = pxz + skyu.cloud2.zw;
    let ax = VOL_CIRRUS_AXIS;
    let u = dot(w, ax);
    let v = dot(w, vec2<f32>(-ax.y, ax.x));
    // patches: the high channel at 60 km a tile, drawn out 4 : 1 along the wind; most of
    // the sky stays open
    let env = smoothstep(0.6, 0.92, textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / 4.0, v) / 60000.0, 2.0).g);
    if (env <= 0.0) {
        return 0.0;
    }
    // how end-on the view looks along the wind (1: straight along it). A band is a line of
    // constant `vf`; seen end-on, perspective squeezes its length and keeps its width, so
    // its slow bend (kilometres over tens of kilometres) turns into a crisp vertical S
    // curl on screen. End-on, the band term fades to its mean (a soft veil in the patch)
    // and the bend to nothing.
    let dh = dir.xz / max(length(dir.xz), 1e-4);
    let endon = abs(dot(dh, ax));
    let side = 1.0 - smoothstep(0.8, 0.97, endon);
    // a slow bend of the bands (the marine channel, 80 km along the wind; four mips down,
    // so only its broad swing bends them)
    let vf = v + (textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / 80000.0, 0.37), 4.0).b - 0.5) * 6000.0 * side;
    // the footprint across the wind (the band field barely varies along it): the pixel's
    // span across the view, and its span along the view stretched by the grazing angle,
    // each projected on the across-wind axis; its mip on the band tile (12 km across the
    // wind, 256 texels)
    let f0 = max(vol_footprint(t), 1.0);
    let fv = f0 * max(endon, sqrt(max(1.0 - endon * endon, 0.0)) / max(abs(dir.y), 0.05));
    let lod = clamp(log2(fv / 47.0), 0.0, 6.0);
    // bands: a smooth ridge across the wind, a few hundred metres to 2 km wide
    let f1 = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / 200.0, vf) / 12000.0, lod).g;
    let ridge = smoothstep(0.25, 1.0, 1.0 - abs(2.0 * f1 - 1.0));
    // (0.28: the mean of ridge^2 over the equalised channel)
    let band = mix(0.28, ridge * ridge, side);
    // each band tapers in and out along its length (20-60 km)
    let along = smoothstep(0.2, 0.7, textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / 60000.0, vf / 40000.0), 3.0).g);
    // fine parallel fibres inside a band (the detail channel, 1.5 km across)
    let f2 = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / 300.0, vf) / 1500.0 + vec2<f32>(0.5, 0.25), clamp(lod + 3.0, 0.0, 6.0)).a;
    let fibre = mix(0.65, 1.0, mix(0.5, smoothstep(0.2, 0.9, 1.0 - abs(2.0 * f2 - 1.0)), side));
    return clamp(env * band * along * fibre, 0.0, 1.0);
}

/// The second high deck (eo-sky clouds.rs `Decks::cirrus`, sky_common.wgsl `cirrus`): x its
/// height (m; 0: off, round 2's one high deck above), y its amount, the share of the sky it
/// covers (the METAR eighths / 8) x its fade. With it on, the 5.2 km sheet's opacity
/// (`cloud1.z`) comes already faded and floored from the CPU (clouds.rs `with_sky_mix`).
fn vol_ci2_on() -> bool {
    return skyu.cirrus.x > 0.0;
}

/// The cirrus deck's core optical depth (clouds.rs `CIRRUS2_TAU`).
const VOL_CI2_TAU: f32 = 0.3;

/// The second deck's sheet reads, each a tile across the wind (m) and a stretch along it: the
/// patches, the sheets, the bend and the fibres (`vol_cirrus2`). Along the wind (x) every tile is
/// a whole part of 160 km and across it (z) of 80 km, and the high deck's drift wraps at 160 km
/// with the second deck on (eo-sky clouds.rs `CIRRUS2_WRAP_M`, whose test reads these), so the
/// wrap moves no texture and the drifting deck never jumps.
const VOL_CI2_ENV_M: f32 = 80000.0;
const VOL_CI2_ENV_X: f32 = 2.0;
const VOL_CI2_BODY_M: f32 = 10000.0;
const VOL_CI2_BODY_X: f32 = 8.0;
const VOL_CI2_BEND_M: f32 = 20000.0;
const VOL_CI2_BEND_X: f32 = 4.0;
const VOL_CI2_FIBRE_M: f32 = 2000.0;
const VOL_CI2_FIBRE_X: f32 = 20.0;

/// The cirrus deck's cover field (`vol_cirrus2`): the high channel plus this much of the detail
/// channel's departure from its middle, read in the same sample, a zero-mean term that breaks a
/// patch's edge at 2.5-10 km (INFERRED: the round-2 0.3 of the edge term, now from one read).
const VOL_CI2_EDGE: f32 = 0.3;
/// The patch's soft edge: the cover rises from 0 to 1 over this much of the field above the cut
/// (INFERRED: the field moves about 0.08 a kilometre or two across a patch's edge, so a patch's
/// edge thins out over a kilometre or two, not a hard line).
const VOL_CI2_RAMP: f32 = 0.08;
/// How deep into a patch the sheets reach their full thickness: over this much of the field
/// above the cut. A small patch (a FEW day's, cut near the field's top) stays a thin wisp; only a
/// large patch thickens to dense cores (INFERRED: the dense cirrus spissatus patches come with
/// more cover; set before the comparison).
const VOL_CI2_DEEP: f32 = 0.3;

/// The cut of the cover field for an amount (eighths 0..8 across a row) at a mip (rows: mips 1 to
/// 4, the read's range): the field's quantile at `1 - eighths / 8` at that mip (eo-sky clouds.rs `cirrus_cut_table`,
/// whose test checks these against the bake and integrates the cover over the tile), so the deck
/// covers its METAR share of the plane near and far. Box-filtered mips squeeze the field toward
/// its middle: one cut for all mips covered more of the plane far away.
const VOL_CI2_CUT: array<f32, 36> = array<f32, 36>(
    1.1251, 0.8864, 0.7542, 0.6241, 0.4989, 0.3650, 0.2366, 0.1203, -0.2111,
    1.1206, 0.8799, 0.7481, 0.6183, 0.4987, 0.3685, 0.2434, 0.1302, -0.2008,
    1.1072, 0.8591, 0.7321, 0.6037, 0.4953, 0.3803, 0.2663, 0.1544, -0.1581,
    1.0577, 0.8249, 0.6902, 0.5829, 0.4921, 0.4027, 0.3074, 0.2032, -0.1028,
);

/// The cut (`VOL_CI2_CUT`) at an amount 0..1 (linear between eighths) and a mip (linear between rows).
fn vol_ci2_cut(amt: f32, lod: f32) -> f32 {
    let a = clamp(amt, 0.0, 1.0) * 8.0;
    let k = min(u32(a), 7u);
    let fa = a - f32(k);
    let l = clamp(lod, 1.0, 4.0) - 1.0;
    let r = min(u32(l), 2u);
    let fl = l - f32(r);
    let i0 = r * 9u + k;
    let i1 = i0 + 9u;
    return mix(mix(VOL_CI2_CUT[i0], VOL_CI2_CUT[i0 + 1u], fa), mix(VOL_CI2_CUT[i1], VOL_CI2_CUT[i1 + 1u], fa), fl);
}

/// Cirrus as the second deck: how much of the core optical depth (`VOL_CI2_TAU`) a point of
/// its plane carries, 0..1, `t` metres along the view `dir`. Four reads of the sheet, each
/// a channel histogram-equalised at bake time (clouds.rs `bake_sheet`), in the frame of the
/// high wind, toward the east (x; the deck's drift, clouds.rs `DRIFT_HIGH_MS`, 18 m/s east and
/// 2 south: the jet-level westerlies):
///
/// * where the deck is: the high channel over 80 km, drawn out 2 : 1 along the wind, its edge
///   broken by the detail channel of the same read (`VOL_CI2_EDGE`) and cut so the deck covers
///   its METAR share of the plane at the mip it is read at (`VOL_CI2_CUT`): patches of 5-25 km
///   with soft, ragged edges;
/// * the sheets inside it: the low-deck channel over 10 km drawn out 8 : 1, read a mip soft,
///   so a patch is broad thick and thin bands 1-3 km across and 10-20 km long (cirrostratus
///   and cirrus spissatus), not lines; they reach their full thickness only deep inside a
///   patch (`VOL_CI2_DEEP`), so a FEW day's small patches stay thin wisps;
/// * the fibres: the detail channel over 2 km drawn out 20 : 1 along the wind (filaments of
///   60-250 m across, 1-5 km long), which perspective draws converging on the wind's
///   vanishing point; their across-wind coordinate is bent by the marine channel over 20 km
///   across and 80 km along the wind (a slow swing of up to 1.2 km) and by the sheet itself
///   (600 m from its thin to its thick parts), so the fibres curl where they leave a thick
///   head, the fallstreak hooks of cirrus uncinus; the fibres carve up to 70 % out of the thin
///   parts and 25 % out of the thick cores, which read as smooth sheets; seen end-on along the
///   wind the bend and most of the fibres' contrast give way (perspective would squeeze the
///   bend's swing into a marbled swirl);
/// * the fibres' contrast fades as they shrink under a pixel (their mip's mean is not a
///   fibre), toward the zenith (from 30 to 64 degrees up: there the one 2 km fibre tile is seen
///   nearest and least foreshortened, and its regular spacing reads as a repeated grain, which
///   real fibres, each its own width and spacing, do not have; INFERRED, a limit of the one
///   tile, not a property of cirrus), and the whole deck toward the horizon as the round-2 deck did.
///
/// The tiles, stretches and the bend are INFERRED: sizes in the range the WMO
/// International Cloud Atlas (2017) describes for cirrus fibratus, uncinus and spissatus
/// (filaments, hooks and dense patches of the high etage), set before the comparison;
/// the photographs are the check, not the source.
fn vol_cirrus2(pxz: vec2<f32>, t: f32, dir: vec3<f32>) -> f32 {
    let amt = clamp(skyu.cirrus.y, 0.0, 1.0);
    let w = pxz + skyu.cloud2.zw;
    let u = w.x;
    let v = w.y;
    // the pixel's footprint across the wind (as `vol_cirrus`)
    let dh = dir.xz / max(length(dir.xz), 1e-4);
    let endon = abs(dh.x);
    let f0 = max(vol_footprint(t), 1.0);
    let fv = f0 * max(endon, sqrt(max(1.0 - endon * endon, 0.0)) / max(abs(dir.y), 0.05));
    let l2 = log2(fv);
    let lt = log2(1.0 / 256.0);
    // where the deck is: the cover field, cut at the amount for the mip it is read at
    let le = clamp(l2 - log2(VOL_CI2_ENV_M) - lt, 1.0, 4.0);
    let e = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / VOL_CI2_ENV_X, v) / VOL_CI2_ENV_M, le);
    let x = e.g + VOL_CI2_EDGE * (e.a - 0.5);
    let thr = vol_ci2_cut(amt, le);
    let cov = smoothstep(thr, thr + VOL_CI2_RAMP, x) * smoothstep(0.0, 0.12, amt);
    if (cov <= 0.0) {
        return 0.0;
    }
    // how deep inside its patch the point is
    let deep = smoothstep(thr, thr + VOL_CI2_DEEP, x);
    // the sheets (a mip soft)
    let body = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / VOL_CI2_BODY_X, v) / VOL_CI2_BODY_M + vec2<f32>(0.31, 0.62), clamp(l2 - log2(VOL_CI2_BODY_M) - lt + 1.0, 1.0, 7.0)).r;
    let core = smoothstep(0.25, 0.85, body) * deep;
    let thick = mix(0.25, 1.0, core);
    // the bend
    let bend = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / VOL_CI2_BEND_X, v) / VOL_CI2_BEND_M + vec2<f32>(0.17, 0.83), clamp(l2 - log2(VOL_CI2_BEND_M) - lt + 1.0, 2.0, 7.0)).b - 0.5;
    // seen end-on (along the wind) perspective squeezes the along-wind swing of the bend into a
    // few pixels: it and the fibres' contrast give way there (as `vol_cirrus`'s `side`)
    let side = 1.0 - smoothstep(0.8, 0.97, endon);
    let vf = v + (bend * 2400.0 + (body - 0.5) * 600.0) * side;
    // the fibres
    let lf = clamp(l2 - log2(VOL_CI2_FIBRE_M) - lt, 0.0, 7.0);
    let fa = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / VOL_CI2_FIBRE_X, vf) / VOL_CI2_FIBRE_M + vec2<f32>(0.5, 0.25), lf).a;
    let ridge = smoothstep(0.3, 0.95, 1.0 - abs(2.0 * fa - 1.0));
    // the fibres show where the sheet thins (its edges and wisps) and fade into the thick cores,
    // which read as smooth sheets; under a pixel, end-on and toward the zenith they give way
    let fc = (1.0 - smoothstep(2.5, 5.0, lf)) * mix(0.35, 1.0, side) * (1.0 - smoothstep(0.5, 0.9, dir.y));
    let fibre = 1.0 - fc * mix(0.7, 0.25, smoothstep(0.45, 0.85, body)) * (1.0 - ridge);
    return clamp(cov * thick * fibre, 0.0, 1.0);
}

/// (`--deck-law`, `atmo_g.w` bit 8, sky.rs) A continuous deck seen from under it is drawn from
/// its optical depth: the CIE standard overcast distribution over the zenith luminance that
/// gives the ground its sky light, times each cell's diffuse transmittance. Constants and their
/// sources: eo-render sky.rs `deck_law` tests and the sky track's round-3 evidence.
fn vol_deck_law_on() -> bool {
    return (u32(skyu.atmo_g.w + 0.5) & 8u) != 0u;
}

/// CIE S 011/E:2003 type 1 (standard overcast sky, steep gradation): phi(Z) = 1 + a exp(b / cos Z).
const VOL_DECK_CIE_A: f32 = 4.0;
const VOL_DECK_CIE_B: f32 = -0.7;
/// The type-1 dome's horizontal illuminance over its zenith luminance (integral of
/// phi(Z) / phi(0) cos Z dOmega; the Moon-Spencer form gives 7 pi / 9 = 2.443).
const VOL_DECK_K1: f32 = 2.44954;
/// Mean optical depth of the deck: 3 LWP / (2 rho_w r_e) (Stephens 1978) for the mean liquid
/// water path 58 g/m2 of homogeneous coastal stratus off central California (Wood & Hartmann
/// 2006, table 2 scene a, 36N 125W) and r_e 10 um (INFERRED: a typical marine droplet radius).
const VOL_DECK_TAU: f32 = 8.7;
/// The log-normal width of the deck's optical depth: CV_tau = 5/6 CV_LWP (tau ~ LWP^5/6,
/// adiabatic, fixed droplet number), CV_LWP = 1 / sqrt(5.02) (the same scene's mean^2 / variance),
/// sigma = sqrt(ln(1 + CV^2)).
const VOL_DECK_SIGMA: f32 = 0.3600;
/// The droplets' asymmetry parameter in the visible (Hansen & Travis 1974).
const VOL_DECK_G: f32 = 0.85;
/// Mean of T(tau) / T(tau mean) over that log-normal (the cells' mean brightness, held to 1 so
/// the dome's illuminance is the ground's).
const VOL_DECK_CELL_MEAN: f32 = 1.01956;
/// The cells' largest scale: the coastal stratus scene's characteristic mesoscale length (Wood &
/// Hartmann 2006, table 2 scene a: 5.4 km). The base noise's G channel has 4 cells a tile.
const VOL_DECK_CELL_M: f32 = 5400.0;
/// The base noise's Worley fBm channels (G, B, A: 4, 8, 16 cells a tile) on a horizontal slice:
/// mean and standard deviation (Monte Carlo of sky_cloud_noise.wgsl's Worley fBm, round-3
/// evidence `worley-stats.txt`). The channels are summed with weights 1, 2^-1/3, 2^-2/3: a
/// -5/3 spectrum's amplitude per octave (Cahalan & Snider 1989, stratocumulus liquid water),
/// so the field runs from 5.4 km down to 0.34 km, about the radiative smoothing scale of the
/// transmitted light (Davis et al. 1997: 0.2-0.4 km), under which a deck's base shows no cells.
const VOL_DECK_N_MEAN: f32 = 0.4716;
const VOL_DECK_N_STD: f32 = 0.1225;

/// The deck's relative luminance from below at a point of its base `xz` (world m, with the
/// drift): the diffuse transmittance of the column there over the mean column's,
/// T = 1 / (1 + (1 - g) tau / 2) (two-stream, Bohren 1987), with tau log-normal about the mean.
fn vol_deck_cell(xz: vec2<f32>, h: f32, lod: f32) -> f32 {
    let tile = VOL_DECK_CELL_M * 4.0;
    let n = textureSampleLevel(cl_base, vol_rep, vec3<f32>(xz.x, h, xz.y) / tile, lod);
    let w = vec3<f32>(1.0, 0.7937, 0.6300);
    let s = dot(n.gba, w);
    let mean = VOL_DECK_N_MEAN * (w.x + w.y + w.z);
    let sd = VOL_DECK_N_STD * sqrt(dot(w, w));
    let z = (s - mean) / sd;
    let tau = VOL_DECK_TAU * exp(VOL_DECK_SIGMA * z - 0.5 * VOL_DECK_SIGMA * VOL_DECK_SIGMA);
    let k = 0.5 * (1.0 - VOL_DECK_G);
    return (1.0 + k * VOL_DECK_TAU) / (1.0 + k * tau) / VOL_DECK_CELL_MEAN;
}

/// CIE type 1's gradation over the zenith's, for a direction `y` = sin(elevation) (0 to 1).
fn vol_deck_gradation(y: f32) -> f32 {
    let p = 1.0 + VOL_DECK_CIE_A * exp(VOL_DECK_CIE_B / max(y, 1e-3));
    return p / (1.0 + VOL_DECK_CIE_A * exp(VOL_DECK_CIE_B));
}

fn vol_remap(v: f32, lo: f32, hi: f32) -> f32 {
    return clamp((v - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
}

// the low deck's density is sky_clouds.wgsl `cl_density` (the sheet extruded and eroded here before).

fn vol_dir(ndc: vec2<f32>) -> vec3<f32> {
    let p = look.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    return normalize(p.xyz / p.w);
}

@compute @workgroup_size(8, 8)
fn vol_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let od = vec2<i32>(textureDimensions(vol_out));
    let hp = vec2<i32>(gid.xy);
    if (hp.x >= od.x || hp.y >= od.y) {
        return;
    }
    let dd = vec2<i32>(textureDimensions(vol_depth));
    // the depth texel this volume texel stands for (full or half resolution)
    let sc = max(dd.x / max(od.x, 1), 1);
    // at half resolution, this frame's pixel of the 2 x 2 block (the four in turn,
    // sky_recon.wgsl `rc_offset`), traced at its own position; the reconstruction keeps
    // each pixel's samples, so the clouds resolve at full resolution over four frames.
    var offs = array<vec2<i32>, 4>(vec2<i32>(0, 0), vec2<i32>(1, 1), vec2<i32>(1, 0), vec2<i32>(0, 1));
    // (`taa.x` 2, a fast clock: the history is no help, so each texel stands for one pixel
    // and the whole picture is this frame's, sky_recon.wgsl)
    let clock_fast = skyu.taa.x > 1.5;
    let off = select(vec2<i32>(0), offs[skyu.flags.y % 4u], sc == 2 && !clock_fast);
    let px = min(hp * sc + off, dd - 1);
    let d = textureLoad(vol_depth, px, 0);
    let uv = (vec2<f32>(px) + 0.5) / vec2<f32>(dd);
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let dir = vol_dir(ndc);
    var dist = 1e9;
    if (d > 0.0) {
        let w = look.inv_view_proj * vec4<f32>(ndc, d, 1.0);
        dist = length(w.xyz / w.w);
        dist = max(dist, 1e-9 / d / max(dot(dir, look.cam_fwd.xyz), 1e-3)); // past the far plane the far layer's depth is 1e-9 / view depth (DEPTH_K)
    }
    let eye = look.cam_pos.xyz;
    // The air ends at the sea: the water pass does not write depth, so what
    // the depth holds there is the seabed or nothing.
    dist = sky_air_end(eye.y, dir.y, dist);
    let bits = skyu.flags.x;
    // Per-pixel white noise moved along the golden-ratio (R1) sequence each
    // frame: no fixed pattern for the resolve to lock onto.
    // moved along the R1 sequence per trace of this pixel (one frame in four),
    // not per frame, so a pixel's own successive traces are evenly spread over the step.
    // (Interleaved gradient noise here showed through as a diagonal hatching on the rims.)
    // from a blue-noise tile (clouds.rs) rather than white noise: no clumps of
    // equal offsets across neighbouring pixels (the fringe's salt and pepper), no pattern.
    // (a fast clock) the march is half as long again and its start an even dither that stays put
    let jit = cl_jitter(px, select(skyu.flags.y, 0u, clock_fast));
    // `--smooth-time`: the volume's own light direction (`beam.yzw`, eo-render sky.rs:
    // the sun's while its light is the volume's, the moon's after), not the surfaces' key.
    let vol_l = select(look.key_dir.xyz, skyu.beam.yzw, lk_lx_on(LX_BIT_SMOOTH_TIME));
    let cos_sun = dot(dir, vol_l);
    let key = skyu.sun_rad.xyz;
    // with the atmosphere tables the clouds take the sun through the
    // atmosphere at the deck's height (reddened, and kept after the ground's
    // sunset until the planet hides it) and the sky's own light for their ambient.
    let atmo_on = skyu.atmo2.x > 0.5;
    var L = vec3<f32>(0.0);
    var T = 1.0;
    var tdisc = 0.0;

    // (A) Sun shafts in the haze, inside the cascades' reach: in-scatter only
    // (the range fog already attenuates the scene toward the fog colour).
    // (stage L4, the cinematic look) the golden haze (`vol_aerial`) takes the key's in-scatter
    // over the whole path as if every point were lit; inside the cascades' reach the points in
    // the sun's shadow give their share back here (`cine_shade`, taken off the aerial's
    // in-scatter below), the haze's own density and phase: light shafts between the shadows
    // of the buildings with no second haze counted on top of the aerial's. The sky's pixels
    // (no aerial) keep the shafts below as they were: the lit air in front of the sky, the
    // glow round a low sun seen past the buildings.
    // (A) Sun shafts & crepuscular god rays.
    // - `--god-rays` ON (`vol_god_rays_on()`): `lit_fog` froxels integrate 0..froxel_far_t
    //   (`0.5..300 m` view-Z) when `LX_BIT_LIT_FOG` is active, and this pass seamlessly marches
    //   far shafts from `froxel_far_t..900 m` (or `0..900 m` when `--lit-fog 0`) across BOTH
    //   geometry and sky pixels with zero `dist < 1e8` discontinuity.
    // - `--look cinematic` (`vol_cine_on()`): `cine_shade` carves shadow corridors out of
    //   `vol_aerial`'s unshadowed direct haze, faded cleanly by `(1.0 - skyu.atmo3.x)` so dense
    //   weather fog is never subtracted dark, and sky pixels match adjacent buildings smoothly.
    // - `medium` default (`!god_rays && !cine_on`): exact legacy 8-step cascade haze path.
    var cine_shade = vec3<f32>(0.0);
    var far_shaft_L = vec3<f32>(0.0);
    let god_rays = vol_god_rays_on();
    let marine_on = vol_marine_fog_on();
    let cine_on = vol_cine_on();
    let cine = cine_on && dist < 1e8;
    let cine_clear = 1.0 - clamp(skyu.atmo3.x, 0.0, 1.0);
    if (god_rays) {
        if (sky_on(bits, SKY_SHAFTS) && look.key_dir.w > 0.0 && skyu.sun_rad.w < 0.5) {
            let froxel_rays = lk_lx_on(LX_BIT_LIT_FOG);
            let froxel_far_t = skyu.cluster.y / max(dot(dir, skyu.cam_fwd.xyz), 0.25);
            let s0 = select(0.0, froxel_far_t, froxel_rays);
            let s1 = min(dist, VOL_CINE_SHADE_FAR_M);
            if (s1 > s0 + 1.0) {
                let alt_deg = asin(clamp(skyu.atmo.y, -1.0, 1.0)) * 57.29578;
                let cs_on_gr = cl_cloud_sculpt_on();
                let cs_clear_air = cs_on_gr && skyu.atmo3.x < 0.5 && skyu.cloud3.x <= 0.0002;
                let cs_beam_ok = select(1.0, smoothstep(0.04, 0.25, skyu.cloud1.w), cs_on_gr && skyu.wet.z > 6.0);
                let gr_gain = mix(0.28, 0.62, smoothstep(28.0, 6.0, alt_deg) * smoothstep(-3.0, 0.5, alt_deg))
                    * smoothstep(-3.0, 1.5, alt_deg) * cs_beam_ok * select(1.0, 0.16, cs_clear_air);
                if (gr_gain > 0.001) {
                    let cs_dust_sun = select(
                        0.0,
                        smoothstep(0.03, 0.09, skyu.atmo.y) * (1.0 - smoothstep(0.24, 0.34, skyu.atmo.y)) * (1.0 - smoothstep(0.06, 0.22, dir.y)),
                        cs_clear_air,
                    );
                    let ph_base = min(0.80 * sky_hg(cos_sun, 0.78) + 0.20 * sky_hg(cos_sun, -0.25), 2.8);
                    let ph_cs0 = min(sky_hg(cos_sun, 0.92), 2.0) * smoothstep(0.80, 0.975, cos_sun);
                    let ph_dust = min(0.70 * sky_hg(cos_sun, 0.80) + 0.30 * sky_hg(cos_sun, 0.35), 2.2) * smoothstep(0.15, 0.68, cos_sun);
                    let ph_cs = mix(ph_cs0, max(ph_cs0, ph_dust), cs_dust_sun * (1.0 - smoothstep(45.0, 88.0, eye.y)));
                    let ph_sun = select(ph_base, ph_cs, cs_clear_air);
                    let sun_cap = max(lk_luma(key), 0.1) * 1.45;
                    var tr_far = 1.0;
                    if (s0 > 0.0) {
                        let m0 = vol_shaft_medium(eye + dir * (s0 * 0.33), vol_l, bits, atmo_on, cine_on).x;
                        let m1 = vol_shaft_medium(eye + dir * (s0 * 0.67), vol_l, bits, atmo_on, cine_on).x;
                        tr_far = exp(-0.5 * (m0 + m1) * s0);
                    }
                    let n_far = select(12, 10, froxel_rays);
                    let span = s1 - s0;
                    let split = look.cascade_split.z;
                    for (var i = 0; i < n_far; i = i + 1) {
                        let u0 = f32(i) / f32(n_far);
                        let u1 = (f32(i) + 1.0) / f32(n_far);
                        let um = (f32(i) + jit) / f32(n_far);
                        let f0 = 0.5 * u0 + 0.5 * u0 * u0;
                        let f1 = 0.5 * u1 + 0.5 * u1 * u1;
                        let fm = 0.5 * um + 0.5 * um * um;
                        let dt = span * (f1 - f0);
                        let t = s0 + span * fm;
                        let p = eye + dir * t;
                        let med = vol_shaft_medium(p, vol_l, bits, atmo_on, cine_on);
                        var step_med = med.x;
                        if (cs_dust_sun > 0.001 && p.y < 95.0) {
                            // Low-altitude sunlit street-canyon dust / sea-spray handoff (`300..900 m`, `10-golden-dust-haze`).
                            let dh_s = exp(-max(p.y - SKY_SEA_Y, 0.0) / 42.0) * (1.0 - smoothstep(55.0, 95.0, p.y));
                            step_med = step_med + 0.00022 * cs_dust_sun * dh_s;
                        }
                        if (step_med > 1e-6) {
                            let od = step_med * dt;
                            let step_t = exp(-od);
                            let vis = select(vol_far_visibility(p), vol_sun_visibility(p), t < split) * vol_cloud_t(p);
                            var sun_rgb = key * (vis * med.y * ph_sun * gr_gain);
                            let sl = lk_luma(sun_rgb);
                            if (sl > sun_cap) {
                                sun_rgb = sun_rgb * (sun_cap / sl);
                            }
                            far_shaft_L = far_shaft_L + tr_far * sun_rgb * select(od, 1.0 - step_t, od > 1e-4);
                            tr_far = tr_far * step_t;
                            if (tr_far < 0.01) {
                                break;
                            }
                        }
                    }
                }
            }
        }
        // Keep clear-air cinematic shadow carve-out on geometry pixels (`cine_clear` zeroes it in fog).
        if (cine && cine_clear > 0.001 && sky_on(bits, SKY_SHAFTS) && look.key_dir.w > 0.0 && atmo_on) {
            let split = look.cascade_split.z;
            let reach = min(dist, split);
            let n = 8;
            let dt = reach / f32(n);
            let sig0 = vol_cine_aerosol();
            var acc = 0.0;
            for (var i = 0; i < n; i = i + 1) {
                let t = (f32(i) + jit) * dt;
                let p = eye + dir * t;
                acc = acc + sig0 * vol_cine_density_at(p.y) * (1.0 - vol_sun_visibility(p) * vol_cloud_t(p)) * dt;
            }
            let far_end = min(dist, VOL_CINE_SHADE_FAR_M);
            if (far_end > split && lk_lx_on(LX_BIT_FAR_SHADOWS) && look.lx[9].x > 0.0) {
                let span = far_end - split;
                for (var i = 0; i < n; i = i + 1) {
                    let f0 = f32(i) / f32(n);
                    let f1 = (f32(i) + 1.0) / f32(n);
                    let fm = (f32(i) + jit) / f32(n);
                    let t = split + span * fm * fm;
                    let p = eye + dir * t;
                    acc = acc + sig0 * vol_cine_density_at(p.y) * (1.0 - vol_far_visibility(p) * vol_cloud_t(p)) * span * (f1 * f1 - f0 * f0);
                }
            }
            if (acc > 0.0) {
                // Also fade subtractive `cine_shade` inside dense coastal marine banks (`Kind::Marine`).
                let m_mid = vol_sf_marine_params((eye + dir * min(dist * 0.5, 400.0)).xz, 0.5);
                let mar_clear = select(1.0, exp(-m_mid.x * 220.0), sky_on(bits, SKY_FOG) && m_mid.x > 0.0 && eye.y < m_mid.y);
                cine_shade = vol_cine_direct(dir, vol_cine_sky(dir)) * (VOL_CINE_DIRECT_SHARE * vol_cine_day() * cine_clear * mar_clear * acc);
            }
        }
    } else if (cine_on) {
        if (sky_on(bits, SKY_SHAFTS) && look.key_dir.w > 0.0 && atmo_on && cine_clear > 0.001) {
            // Inside the cascades' reach 8 steps on the cascades; past it, with the far rings
            // drawn, 8 more out to VOL_CINE_SHADE_FAR_M on the far map. Both geometry (`dist < 1e8`)
            // and sky (`dist >= 1e8`) share the same 0..900 m reach so building/tree silhouettes
            // never exhibit a sky-pixel seam.
            let split = look.cascade_split.z;
            let eff_dist = min(dist, VOL_CINE_SHADE_FAR_M);
            let reach = min(eff_dist, split);
            let n = 8;
            let dt = reach / f32(n);
            let sig0 = vol_cine_aerosol();
            var acc_shd = 0.0;
            var acc_lit = 0.0;
            for (var i = 0; i < n; i = i + 1) {
                let t = (f32(i) + jit) * dt;
                let p = eye + dir * t;
                let vis = vol_sun_visibility(p) * vol_cloud_t(p);
                let d_air = sig0 * vol_cine_density_at(p.y) * dt;
                acc_shd = acc_shd + d_air * (1.0 - vis);
                acc_lit = acc_lit + d_air * vis;
            }
            if (eff_dist > split && lk_lx_on(LX_BIT_FAR_SHADOWS) && look.lx[9].x > 0.0) {
                let span = eff_dist - split;
                for (var i = 0; i < n; i = i + 1) {
                    let f0 = f32(i) / f32(n);
                    let f1 = (f32(i) + 1.0) / f32(n);
                    let fm = (f32(i) + jit) / f32(n);
                    let t = split + span * fm * fm;
                    let p = eye + dir * t;
                    let vis = vol_far_visibility(p) * vol_cloud_t(p);
                    let d_air = sig0 * vol_cine_density_at(p.y) * span * (f1 * f1 - f0 * f0);
                    acc_shd = acc_shd + d_air * (1.0 - vis);
                    acc_lit = acc_lit + d_air * vis;
                }
            }
            if (cine) {
                if (acc_shd > 0.0) {
                    cine_shade = vol_cine_direct(dir, vol_cine_sky(dir)) * (VOL_CINE_DIRECT_SHARE * vol_cine_day() * cine_clear * acc_shd);
                }
            } else if (acc_lit > 0.0) {
                // Sky pixel: match the sunlit direct-haze contribution of adjacent far geometry.
                L = L + vol_cine_direct(dir, vol_cine_sky(dir)) * (VOL_CINE_DIRECT_SHARE * vol_cine_day() * cine_clear * acc_lit);
            }
        }
    } else if (sky_on(bits, SKY_SHAFTS) && look.key_dir.w > 0.0 && skyu.cloud4.z > 0.0) {
        let reach = min(dist, look.cascade_split.z);
        let n = 8;
        let dt = reach / f32(n);
        let ph = 0.7 * sky_hg(cos_sun, 0.72) + 0.3 / 12.566371;
        var acc = 0.0;
        for (var i = 0; i < n; i = i + 1) {
            let t = (f32(i) + jit) * dt;
            let p = eye + dir * t;
            let sig = skyu.cloud4.z * exp(-max(p.y, 0.0) / skyu.cloud4.w);
            acc = acc + sig * vol_sun_visibility(p) * vol_cloud_t(p) * dt;
        }
        L = L + key * ph * acc;
    }

    let above = eye.y > skyu.cloud0.y;
    let cs_storm = vol_cs_storm();
    // (B) The marine layer: a bank whose top rolls over the hills.
    let billows = skyu.natural.y;
    let top_max = skyu.cloud3.y + skyu.cloud3.z + select(0.0, 45.0, marine_on) + (70.0 - skyu.fog2.x) * billows;
    if (sky_on(bits, SKY_FOG) && (skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {
        var t0 = 0.0;
        var t1 = 0.0;
        if (eye.y <= top_max) {
            t1 = select(1e9, (top_max - eye.y) / max(dir.y, 1e-4), dir.y > 1e-4);
        } else if (dir.y < -1e-4) {
            t0 = (top_max - eye.y) / dir.y;
            t1 = 1e9;
        }
        let mar_span = select(9000.0, 13500.0, cl_cloud_sculpt_on() && marine_on && skyu.cloud3.x > 0.0005 && cs_storm < 0.01);
        t1 = min(min(t1, dist), t0 + mar_span);
        // On clear days (`cloud3.x <= 0`), skip the march whenever no point on [t0, t1] reaches the
        // offshore Pacific / outer Golden Gate mouth bank (`-13000 m` legacy, `-5500 m` under `--marine-fog`).
        let clear_cutoff_x = select(-13000.0, -5500.0, marine_on);
        let marine_reach = skyu.cloud3.x > 0.0 || min(eye.x + dir.x * t0, eye.x + dir.x * t1) < clear_cutoff_x;
        if (t1 > t0 && marine_reach) {
            // Keep `medium` at 10 steps (`fog_elevated_sweep` budget); bump to 16 under `--marine-fog`.
            // (`--fog-billows`) a shaped top needs finer steps than a flat one.
            let n = select(select(10, 16, marine_on), 56, billows > 0.0);
            let cs_mar_on = cl_cloud_sculpt_on();
            // Denser samples near the start of the segment.
            let span = t1 - t0;
            var tprev = t0;
            var eye_tau = 0.0;
            // The ray-to-sun angle is invariant across all 10 or 16 samples.
            let scatter = transport_enabled(256u);
            var lobes: vec3f;
            if (transport_fast() && scatter) {
                lobes = vol_fog_lobes(cos_sun);
            }
            for (var i = 0; i < n; i = i + 1) {
                let f = (f32(i) + jit) / f32(n);
                let t = t0 + span * f * f;
                let tn = t0 + span * ((f32(i) + 1.0) / f32(n)) * ((f32(i) + 1.0) / f32(n));
                let dt = tn - tprev;
                tprev = tn;
                let p = eye + dir * t;
                // (mornings, `fog2.y`) a bank kilometres off lies flat at its top: its rolls and
                // the sheet's swing stood above the horizon as soft blobs, under steps longer
                // than the rolls
                let far_b = smoothstep(2500.0, 9000.0, t) * skyu.fog2.y * min(billows, 1.0);
                var sig = 0.0;
                var top = skyu.cloud3.y;
                var roll = 0.0;
                // (`--fog-billows`) this sample's cell (0 trough, 1 crest) and the bank's own top
                var crest = 0.5;
                var base_top = 0.0;
                if (!marine_on) {
                    let off = select(smoothstep(-13000.0, -16000.0, p.x), 1.0 - smoothstep(-16000.0, -13000.0, p.x), cs_mar_on);
                    let sig0 = max(skyu.cloud3.x, 0.35 * skyu.cloud3.w * off);
                    if (sig0 <= 0.0) {
                        continue;
                    }
                    let s = vol_marine_sheet(p.xz, clamp(log2(max(vol_footprint(t), 1.0) / 37.5), 0.0, 6.0));
                    top = skyu.cloud3.y + skyu.cloud3.z * (s.b * 2.0 - 1.0);
                    if (skyu.cloud3.x <= 0.0) {
                        top = top * 0.55;
                    }
                    let roll_m = mix(70.0, 180.0, off);
                    roll = roll_m;
                    if (billows > 0.0) {
                        base_top = top;
                        // (under the lowest trough the fog is whole, over the highest crest there is none)
                        let mid = top - skyu.fog2.x * billows;
                        if (p.y > mid - 80.0 * billows && p.y < mid + 60.0 * billows) {
                            crest = vol_billow(p.xz, max(vol_footprint(t), 0.5 * dt * skyu.fog2.y));
                        }
                        top = top + (crest * 110.0 - 55.0 - skyu.fog2.x) * billows;
                        roll = mix(roll_m, 22.0, min(billows, 1.0));
                    }
                    top = mix(top, skyu.cloud3.y - skyu.fog2.x, 0.9 * far_b);
                    // (the inversion caps it: crests and the dam bulge stood over an eye at 228 m and
                    // veiled the sky inside the bulge's curved outline)
                    top = mix(top, min(top, skyu.cloud3.y - skyu.fog2.x + 40.0), skyu.fog2.y * min(billows, 1.0));
                    let top_f = select(smoothstep(top, top - roll, p.y), 1.0 - smoothstep(top - roll, top, p.y), cs_mar_on);
                    if (transport_fast() && top_f == 0.0) { continue; }
                    let hi_mar = select(0.0, smoothstep(2200.0, 6200.0, eye.y), at_spectral_sky_on(skyu.atmo_g.w));
                    let fq = mix(
                        textureSampleLevel(vol_noise, vol_rep, (p + vec3<f32>(skyu.cloud4.x, 0.0, skyu.cloud4.y)) / 600.0, 1.0),
                        vec4<f32>(0.5),
                        hi_mar,
                    );
                    sig = sig0 * top_f * (0.55 + 0.9 * s.a) * (0.35 + 1.3 * fq.r);
                } else {
                    let s = vol_marine_sheet(p.xz, clamp(log2(max(vol_footprint(t), 1.0) / 37.5), 0.0, 6.0));
                    let mp = vol_sf_marine_params(p.xz, s.b);
                    if (mp.x <= 0.0) {
                        continue;
                    }
                    top = mp.y;
                    roll = mp.z;
                    // Above the rolling bank, no 3D noise sample can change extinction.
                    if (billows > 0.0) {
                        base_top = top;
                        // (under the lowest trough the fog is whole, over the highest crest there is none)
                        let mid = top - skyu.fog2.x * billows;
                        if (p.y > mid - 80.0 * billows && p.y < mid + 60.0 * billows) {
                            crest = vol_billow(p.xz, max(vol_footprint(t), 0.5 * dt * skyu.fog2.y));
                        }
                        top = top + (crest * 110.0 - 55.0 - skyu.fog2.x) * billows;
                        roll = mix(mp.z, 22.0, min(billows, 1.0));
                    }
                    top = mix(top, skyu.cloud3.y - skyu.fog2.x, 0.9 * far_b);
                    // (the inversion caps it: crests and the dam bulge stood over an eye at 228 m and
                    // veiled the sky inside the bulge's curved outline)
                    top = mix(top, min(top, skyu.cloud3.y - skyu.fog2.x + 40.0), skyu.fog2.y * min(billows, 1.0));
                    let top_f = select(smoothstep(top, top - roll, p.y), 1.0 - smoothstep(top - roll, top, p.y), cs_mar_on);
                    if (transport_fast() && top_f == 0.0) { continue; }
                    let hi_mar = select(0.0, smoothstep(2200.0, 6200.0, eye.y), at_spectral_sky_on(skyu.atmo_g.w));
                    let fq = mix(
                        textureSampleLevel(vol_noise, vol_rep, (p + vec3<f32>(skyu.cloud4.x, 0.0, skyu.cloud4.y)) / 600.0, 1.0),
                        vec4<f32>(0.5),
                        hi_mar,
                    );
                    sig = mp.x * top_f * (0.55 + 0.9 * s.a) * (0.30 + 1.15 * fq.r) * (0.72 + 0.56 * fq.g);
                }
                var bsun = 1.0;
                if (billows > 0.0 && sig > 0.0) {
                    // a little denser in a crest than in a trough
                    sig = sig * mix(1.0, 0.8 + 0.4 * crest, min(billows, 1.0));
                    // shaded by the neighbour toward the sun, one crest's rise up the ray
                    // (mornings, `fog2.y`: the neighbour no farther than 100 m, another part of the same roll)
                    let reach = 40.0 / max(vol_l.y, 0.14);
                    let toward = vol_l.xz * mix(reach, min(reach, 100.0), skyu.fog2.y);
                    let other = vol_billow(p.xz + toward, max(vol_footprint(t), 40.0));
                    let other_top = base_top + (other * 110.0 - 55.0 - skyu.fog2.x) * billows;
                    bsun = 1.0 - 0.85 * min(billows, 1.0) * clamp((other_top - p.y - 10.0) / 50.0, 0.0, 1.0);
                    bsun = mix(bsun, 1.0, far_b);
                }
                if (cs_storm > 0.001) {
                    sig = sig * mix(1.0, 0.18, cs_storm);
                }
                if (sig > 0.0) {
                    let below = max(top - p.y, 0.0);
                    let tau = sig * below / max(vol_l.y, 0.035);
                    let shade = mix(1.0, skyu.cloud1.w, clamp((skyu.cloud0.z - 0.75) / 0.2, 0.0, 1.0));
                    var shadow_v = 1.0;
                    if (marine_on && look.key_dir.w > 0.0 && skyu.sun_rad.w < 0.5) {
                        // (`fog_soft_shadow`, natural_sky.rs) the shadow read from a spread of
                        // places (the history blurs them), most of it filled again by the drops'
                        // own scattering, and gone before the maps' reach ends
                        let soft = skyu.more.x;
                        let spread = vec3<f32>(fract(jit * 7.31 + f32(i) * 0.618) - 0.5, 0.0, fract(jit * 3.17 + f32(i) * 0.755) - 0.5);
                        let sp = p + spread * (180.0 * soft);
                        if (t < look.cascade_split.z) {
                            shadow_v = vol_sun_visibility(sp);
                        } else if (t < 3500.0) {
                            shadow_v = vol_far_visibility(sp);
                        }
                        shadow_v = mix(shadow_v, 1.0, soft * max(0.65, smoothstep(2000.0, 3500.0, t)));
                    }
                    var sun: vec3f;
                    if (scatter) {
                        let tau_up = sig * vol_column_length(below, roll) / max(vol_l.y, 0.035);
                        if (!transport_fast()) { lobes = vol_fog_lobes(cos_sun); }
                        let phase = vol_fog_scatter(lobes, tau_up, eye_tau + sig * dt * 0.5, shadow_v);
                        // vol_cloud_t already includes the deck transmission when mapped.
                        let mapped = sky_on(bits, SKY_CLOUD_SHADOWS) && look.key_dir.y > 0.06;
                        sun = key * phase * select(shade, vol_cloud_t(p), mapped);
                        eye_tau += sig * dt;
                    } else {
                        sun = key * vol_ms(tau, cos_sun) * 2.5 * vol_cloud_t(p) * shade * mix(0.24, 1.0, shadow_v);
                    }
                    let fr = clamp(1.0 - below / 250.0, 0.0, 1.0);
                    var amb = (mix(skyu.amb_base.xyz, skyu.amb_top.xyz, fr) + vol_extra_amb(p, dir)) * (0.45 + 0.55 * fr);
                    if (cs_storm > 0.001) {
                        amb = amb * mix(vec3<f32>(1.0), vec3<f32>(0.44, 0.50, 0.60), cs_storm);
                    } else if (cs_mar_on && marine_on && skyu.cloud3.x > 0.0005) {
                        // Luminous pearly coastal sky-bounce on sunlit Pacific marine fog crests (`09_sf_marine_fog.jpg`).
                        let crest_w = smoothstep(0.25, 0.95, fr) * smoothstep(-0.02, 0.14, skyu.atmo.y);
                        amb = amb * mix(vec3<f32>(0.96, 0.99, 1.04), vec3<f32>(1.10, 1.13, 1.18), crest_w);
                    }
                    if (billows > 0.0) {
                        // troughs see less of the sky than crests, and what they see is its blue
                        // drops scatter every colour alike and many times over: the bank is
                        // whiter than the sun that lights it, and bright where it sees the sun
                        let sun_y = dot(sun, vec3<f32>(0.2126, 0.7152, 0.0722));
                        sun = mix(sun, vec3<f32>(sun_y), 0.4 * min(billows, 1.0)) * (bsun * mix(1.0, 1.2, min(billows, 1.0) * (1.0 - skyu.fog2.y)));
                        amb = amb * mix(vec3<f32>(1.0), mix(vec3<f32>(0.60, 0.68, 0.82), vec3<f32>(1.10), crest), min(billows, 1.0));
                    }
                    let a = 1.0 - exp(-sig * dt);
                    L = L + T * (sun + amb) * a;
                    T = T * (1.0 - a);
                    if (marine_on && T < 0.005) {
                        break;
                    }
                }
            }
        }
    }

    // (E) rain shafts. Under a raining deck, curtains of rain hang
    // from the base to the sea in cells a few km across (the sheet's detail
    // and marine channels at 6 km), denser in the cells and thin between;
    // extinction from the rate (Marshall-Palmer: visibility ~ 2-5 km at 5-20
    // mm/h, sigma = 3.912 / V), lit by the sky under the deck. 8 samples to
    // 20 km. Only with rain on (rate over 0.5 mm/h).
    let rate = skyu.wet.z;
    let vc_on_e = sky_vol_clouds_on(skyu.cirrus);
    if (vc_on_e && sky_on(bits, SKY_RAIN) && rate > 0.5 && skyu.cloud0.z > 0.75) {
        // (`--volumetric-clouds`) Sweeping wind-driven rain curtains & low misty downpour veils:
        // smoother overhead attenuation (`up`) keeps dramatic storm ceilings & volumetric scud
        // clearly visible overhead while dense slanted rain sheets sweep across street canyons & Bay.
        let base = skyu.cloud0.x;
        var t1 = min(dist, 20000.0);
        if (dir.y > 1e-3) {
            t1 = min(t1, max(base - eye.y, 0.0) / dir.y);
        }
        if (t1 > 0.0 && eye.y < base) {
            let storm_r = smoothstep(10.0, 22.0, rate);
            let sig_r = 3.912 / mix(6200.0, 2100.0, clamp(rate / 22.0, 0.0, 1.0)) * mix(1.0, 0.30, cs_storm);
            let flash_r = clamp(skyu.wind.w + select(select(0.0, 0.16, rate >= 19.0), 0.0, cl_cloud_sculpt_on()), 0.0, 1.0);
            let amb = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.90
                * (vec3<f32>(1.0) + vec3<f32>(0.55, 0.74, 1.25) * flash_r * 1.15);
            let wdir = normalize(skyu.wind.xy + vec2<f32>(1e-4, 0.0));
            let perp = vec2<f32>(-wdir.y, wdir.x);
            var tp = 0.0;
            for (var i = 0; i < 16; i = i + 1) {
                let f = (f32(i) + jit) / 16.0;
                let tt = t1 * f * sqrt(f);
                let fn1 = (f32(i) + 1.0) / 16.0;
                let tn = t1 * fn1 * sqrt(fn1);
                let dt = tn - tp;
                tp = tn;
                let q = eye + dir * tt;
                let below = max(base - q.y, 0.0);
                let qs = q.xz - wdir * below * mix(0.35, 0.52, storm_r);
                let c = textureSampleLevel(vol_sheet, vol_rep, (qs + skyu.cloud2.xy * 0.55) / 6000.0, 4.0);
                let c2 = textureSampleLevel(vol_sheet, vol_rep, (qs + skyu.cloud2.xy * 0.85) / 1800.0, 2.2);
                let streak = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(dot(qs, perp) / 520.0, below / 1500.0 + 0.37), 2.0).a;
                let taper = 0.07 * clamp(below / max(base, 1.0), 0.0, 1.0);
                let cell = smoothstep(0.36 + taper, 0.84 + taper, c.b * 0.46 + c.a * 0.22 + c2.g * 0.32) * (0.58 + 0.42 * streak);
                // Low wind-driven mist sheets hugging street canyons & Bay during heavy downpours/storms.
                let mist_h = exp(-max(q.y, 0.0) / 170.0) * smoothstep(6.0, 18.0, rate);
                let mist_n = textureSampleLevel(vol_sheet, vol_rep, (q.xz + skyu.cloud2.xy * 1.15) / 960.0, 2.0).g;
                let mist_sig = (0.00055 * mist_h) * smoothstep(0.22, 0.78, mist_n) * smoothstep(35.0, 240.0, tt) * mix(1.0, 0.12, cs_storm);
                let up_hi = mix(mix(0.46, 0.26, storm_r), 0.08, cs_storm);
                let up = mix(1.0, up_hi, smoothstep(select(0.04, 0.03, cs_storm > 0.001), select(0.22, 0.18, cs_storm > 0.001), dir.y));
                let sig = sig_r * (0.12 + 2.05 * cell * cell) * up * smoothstep(base, base - 140.0, q.y) + mist_sig;
                if (sig > 1e-6) {
                    let a = 1.0 - exp(-sig * dt);
                    let mist_share = mist_sig / sig;
                    var shaft_col = mix(vec3<f32>(0.94, 0.99, 1.06), vec3<f32>(0.60, 0.67, 0.78), cell * (0.72 + 0.28 * storm_r));
                    var mist_col = vec3<f32>(0.86, 0.92, 1.00);
                    if (cs_storm > 0.001) {
                        let st_shaft = mix(vec3<f32>(0.46, 0.52, 0.62), vec3<f32>(0.22, 0.27, 0.36), cell);
                        shaft_col = mix(shaft_col, st_shaft, cs_storm);
                        mist_col = mix(mist_col, vec3<f32>(0.42, 0.48, 0.58), cs_storm);
                    }
                    L = L + T * amb * mix(shaft_col, mist_col, mist_share * 0.65) * a;
                    T = T * (1.0 - a);
                }
            }
        }
    } else if (sky_on(bits, SKY_RAIN) && rate > 0.5 && skyu.cloud0.z > 0.75) {
        let base = skyu.cloud0.x;
        var t1 = min(dist, 20000.0);
        if (dir.y > 1e-3) {
            t1 = min(t1, max(base - eye.y, 0.0) / dir.y);
        }
        if (t1 > 0.0 && eye.y < base) {
            let sig_r = 3.912 / mix(6000.0, 1800.0, clamp(rate / 20.0, 0.0, 1.0));
            let amb = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.9;
            var tp = 0.0;
            // 16 samples spaced as f^1.5 (8 as f^2: the far steps were 2-5 km long
            // and averaged the 1.5-6 km shaft cells into one even grey).
            for (var i = 0; i < 16; i = i + 1) {
                let f = (f32(i) + jit) / 16.0;
                let tt = t1 * f * sqrt(f);
                let fn1 = (f32(i) + 1.0) / 16.0;
                let tn = t1 * fn1 * sqrt(fn1);
                let dt = tn - tp;
                tp = tn;
                let q = eye + dir * tt;
                // a curtain leans with the wind (the cell read at a point drifted along the
                // wind by the height under the base, 0.35 m per m) and frays: straight down the 2D
                // cells drew straight-sided vertical bands from the base to the horizon.
                let wdir = normalize(skyu.wind.xy + vec2<f32>(1e-4, 0.0));
                let below = max(base - q.y, 0.0);
                let qs = q.xz - wdir * below * 0.35;
                let c = textureSampleLevel(vol_sheet, vol_rep, (qs + skyu.cloud2.xy * 0.5) / 6000.0, 4.0);
                // with a 1.5 km octave the shafts are curtains, not one soft gradient
                let c2 = textureSampleLevel(vol_sheet, vol_rep, (qs + skyu.cloud2.xy * 0.7) / 1500.0, 2.0);
                // streaks along the fall: the sheet read across the wind x height (300 m x 1.2 km)
                let perp = vec2<f32>(-wdir.y, wdir.x);
                let streak = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(dot(qs, perp) / 300.0, below / 1200.0 + 0.37), 1.0).a;
                // a soft edge (0.42-0.85) whose threshold rises toward the ground (the curtain
                // tapers and frays as it falls), its density broken into streaks
                let taper = 0.08 * clamp(below / max(base, 1.0), 0.0, 1.0);
                let cell = smoothstep(0.42 + taper, 0.85 + taper, c.b * 0.5 + c.a * 0.2 + c2.g * 0.3) * (0.55 + 0.45 * streak); // 0.45-0.8: curtains with hard walls
                // x 0.25 .. 1.6 with the cell (0.4 .. 1.6: overhead the veil hid the
                // storm's base entirely; between the shafts the base shows through).
                // x 0.12 .. 1.8 with the cell squared, and x 0.6 looking up past 15 deg:
                // curtains standing out of thin rain between them, the base above showing through.
                let up = mix(1.0, 0.6, smoothstep(0.1, 0.35, dir.y));
                // x 0.1 .. 2.2 (0.12 .. 1.8 before)
                let sig = sig_r * (0.1 + 2.1 * cell * cell) * up * smoothstep(base, base - 150.0, q.y); // curtains softer against the veil (0.15 + 2.2 cell: walls)
                // scud: ragged fractus 80-300 m under a storm's base, darker than
                // the deck (lit only by the sky under it), drifting with the low wind.
                let sh = (base - q.y);
                let scud_band = smoothstep(60.0, 120.0, sh) * (1.0 - smoothstep(220.0, 320.0, sh)) * smoothstep(8.0, 15.0, rate);
                var sig_s = 0.0;
                if (scud_band > 0.0) {
                    let sc_n = textureSampleLevel(vol_sheet, vol_rep, (q.xz + skyu.cloud2.xy * 1.3) / 1600.0, 1.0);
                    sig_s = 0.016 * scud_band * smoothstep(0.55, 0.78, sc_n.a * 0.6 + sc_n.r * 0.4); // 0.012 over 0.62-0.8: more of it
                }
                let sig_t = sig + sig_s;
                if (sig_t > 0.0) {
                    let a = 1.0 - exp(-sig_t * dt);
                    // a dense shaft is a darker grey-blue curtain (the light under the deck
                    // reaches its core through itself); scud darker still.
                    let shade = mix(1.0, 0.68, cell) * vec3<f32>(0.96, 1.0, 1.05);
                    L = L + T * amb * shade * mix(1.0, 0.55, sig_s / sig_t) * a;
                    T = T * (1.0 - a);
                }
            }
        }
    } else if (vc_on_e && sky_on(bits, SKY_RAIN) && rate > 0.5 && skyu.cloud0.z > 0.20) {
        // (`--volumetric-clouds`) Localized sunshower rain curtains / virga hanging specifically
        // underneath thick dark cumulus shower bases (`bay-sunshower`, coverage 0.20..0.75):
        // silky backlit silver-gold rain veils with zero rain falling from clear blue sky.
        let base = skyu.cloud0.x;
        var t1 = min(dist, 22000.0);
        if (dir.y > 1e-3) {
            t1 = min(t1, max(base - eye.y, 0.0) / dir.y);
        }
        if (t1 > 200.0 && eye.y < base) {
            let sig_v = 3.912 / mix(7600.0, 2600.0, clamp(rate / 16.0, 0.0, 1.0));
            let amb_v = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.92;
            let cl_lv = cl_light_dir();
            let cl_csv = dot(dir, cl_lv);
            let e_sv = cl_sun(base * 0.5) * smoothstep(0.03, 0.18, skyu.cloud1.w);
            let ph_v = 0.64 * cl_hg(cl_csv, 0.68) + 0.22 / 12.566371;
            let wdir = normalize(skyu.wind.xy + vec2<f32>(1e-4, 0.0));
            let perp = vec2<f32>(-wdir.y, wdir.x);
            var tp = 0.0;
            for (var i = 0; i < 14; i = i + 1) {
                let f = (f32(i) + jit) / 14.0;
                let tt = t1 * pow(f, 1.40);
                let fn1 = (f32(i) + 1.0) / 14.0;
                let tn = t1 * pow(fn1, 1.40);
                let dt = tn - tp;
                tp = tn;
                let q = eye + dir * tt;
                let below = max(base - q.y, 0.0);
                let qs = q.xz - wdir * below * 0.30;
                // Anchor every rain curtain strictly to a thick convective cumulus core overhead.
                let wm_r = vc_weather_at(qs + skyu.cloud2.xy, qs, 260.0, 0.0);
                let shower_core = smoothstep(0.32, 0.74, wm_r.x) * smoothstep(0.16, 0.60, wm_r.y);
                if (shower_core > 0.005) {
                    let streak = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(dot(qs, perp) / 840.0, below / 1900.0 + 0.21), 2.5).a;
                    let gust_n = textureSampleLevel(vol_sheet, vol_rep, (qs + skyu.cloud2.xy * 0.85) / 2800.0, 2.5).g;
                    // Graceful virga taper toward the Bay + smooth feather right below the cloud base.
                    let virga_y = (0.44 + 0.56 * smoothstep(0.0, base * 0.88, q.y)) * smoothstep(base, base - 160.0, q.y);
                    let cell_v = shower_core * smoothstep(0.16, 0.78, gust_n) * (0.62 + 0.38 * streak) * virga_y;
                    let sig = sig_v * cell_v * mix(1.0, 0.50, smoothstep(0.12, 0.42, dir.y));
                    if (sig > 1e-6) {
                        let a = 1.0 - exp(-sig * dt);
                        let sun_lit = e_sv * ph_v * vol_cloud_t(q) * 0.92;
                        let col_v = amb_v * mix(vec3<f32>(0.90, 0.95, 1.04), vec3<f32>(0.65, 0.71, 0.84), cell_v) + sun_lit;
                        L = L + T * col_v * a;
                        T = T * (1.0 - a);
                    }
                }
            }
        }
    }

    // (C) clouds: the low deck, marched through its shell over the curved ground with the
    // density and light of sky_clouds.wgsl.
    // The ambient's three parts (per pixel): the upper sky (a cloud's top), the sky on the
    // side the viewer sees (looking toward the sun, the side away from it), the light from
    // below (the ground's bounce, the sky low round it; the city's glow and the twilight
    // toward the set sun are added per sample, by position).
    let cl_l = cl_light_dir();
    let cl_cs = dot(dir, cl_l);
    let vc_on = sky_vol_clouds_on(skyu.cirrus);
    // `--cloud-depth-haze` (off by default until reviewed under the visual gate; also active with
    // `--volumetric-clouds` so elevated views over terrain and water haze clouds at their own depth):
    let cl_defer = (sky_on(bits, SKY_CLOUD_DEPTH_HAZE) || vc_on) && atmo_on && dist < 1e8 && skyu.atmo3.x < 0.5;
    var cl_rad = vec3<f32>(0.0);
    var cl_a = 0.0;
    var cl_tm = 0.0;
    var cl_sh_att = 1.0;
    var vc_haze_shade = 0.0;
    var vc_sky_shade = 0.0;
    // under a heavy deck (rain, storm) no sun reaches the base or the high sheet
    let heavy = smoothstep(0.03, 0.18, skyu.cloud1.w);
    // (a cirrus day has no low deck: eo-sky clouds.rs `SkyState::Cirrus`)
    if (sky_on(bits, SKY_CLOUDS) && (skyu.cloud0.z > 0.0 || vol_cirrus_day() || (vol_ci2_on() && (skyu.cirrus.y > 0.0 || skyu.cloud1.z > 0.0)))) {
        let base = skyu.cloud0.x;
        let top = select(skyu.cloud0.y, vc_slab_top(), vc_on);
        let strat = select(cl_stratus(), vc_stratus(), vc_on);
        // Where the ray is inside the shell (heights over the curved ground).
        var t0 = -1.0;
        var t1 = -1.0;
        if (eye.y < base) {
            t0 = cl_hit(eye.y, dir, base, false);
            t1 = cl_hit(eye.y, dir, top, false);
        } else if (eye.y > top) {
            t0 = cl_hit(eye.y, dir, top, false);
            if (t0 > 0.0) {
                let tb = cl_hit(eye.y, dir, base, false);
                t1 = select(cl_hit(eye.y, dir, top, true), tb, tb > 0.0);
            }
        } else {
            t0 = 0.0;
            let tt = cl_hit(eye.y, dir, top, false);
            let tb = cl_hit(eye.y, dir, base, false);
            t1 = select(tt, min(tt, tb), tb > 0.0 && tt > 0.0);
            if (tt <= 0.0) {
                t1 = tb;
            }
        }
        if (t1 <= t0) {
            t1 = t0 + select(6000.0, 28000.0, vc_on);
        }
        // Baseline stops at 45 km; `--volumetric-clouds` matches `hor_fade`'s exact zero range
        // (86 km day / 38 km night) so grazing horizon rays never waste steps on fully faded clouds.
        let vc_night_cut = smoothstep(0.08, 0.52, skyu.night.z);
        let vc_max_span = mix(40000.0, 22000.0, vc_night_cut);
        let vc_max_far = mix(88000.0, 40000.0, vc_night_cut);
        let vc_max_entry = mix(85000.0, 38500.0, vc_night_cut);
        let max_span = select(16000.0, vc_max_span, vc_on);
        let max_far = select(45000.0, vc_max_far, vc_on);
        let max_entry = select(60000.0, vc_max_entry, vc_on);
        t1 = min(min(min(t1, t0 + max_span), max_far), dist);
        // no cumulus field unless EO_CUMULUS=1 or `--volumetric-clouds` (sky_clouds `cl_low_deck_on`)
        let march = t0 >= 0.0 && t1 > t0 && t0 < max_entry && cl_low_deck_on();
        let high = dist > 1e8 && dir.y > 0.0 && (skyu.cloud1.z > 0.0 || (vol_ci2_on() && skyu.cirrus.y > 0.0));
        var a_top = skyu.amb_top.xyz;
        var a_side = skyu.amb_top.xyz;
        var a_bot = skyu.amb_base.xyz;
        var sk_amb = a_top;
        var sk_sun = a_top;
        if (atmo_on && (march || high)) {
            // made once a frame by the cloud-shadow pass (sky_clouds `cl_shadow_main`)
            let sk = ClSky(textureLoad(cl_shadow, vec2<i32>(0, 0), 0).gba, textureLoad(cl_shadow, vec2<i32>(1, 0), 0).gba, textureLoad(cl_shadow, vec2<i32>(2, 0), 0).gba, textureLoad(cl_shadow, vec2<i32>(3, 0), 0).gba, textureLoad(cl_shadow, vec2<i32>(4, 0), 0).gba);
            a_top = mix(a_top, sk.top, skyu.atmo2.y);
            // after sunset a cloud's top sees the blue zenith, not the whole-sky average
            a_top = mix(a_top, sk.zen, 0.35 * smoothstep(0.02, -0.06, skyu.atmo.y));
            let lh = normalize(vec2<f32>(cl_l.x, cl_l.z) + vec2<f32>(1e-5, 0.0));
            let vh = normalize(dir.xz + vec2<f32>(1e-5, 0.0));
            a_side = mix(a_side, mix(sk.sun, sk.anti, 0.5 + 0.5 * dot(vh, lh)), skyu.atmo2.y);
            a_bot = mix(a_bot, skyu.amb_base.xyz * 0.4 + sk.amb * 0.5, skyu.atmo2.y);
            sk_amb = mix(sk_amb, sk.amb, skyu.atmo2.y);
            sk_sun = mix(sk_sun, sk.sun, skyu.atmo2.y);
        }
        // Atmospheric crepuscular shafts & shadowed coastal haze curtains below the cloud base
        // (`--volumetric-clouds`): 12 stratified steps out to 22 km combining luminous Mie
        // forward-scattered sunbeams streaming through broken cloud gaps with cool darkened shadow
        // corridors carved out of coastal haze across Bay, Pacific & sunshower views.
        let sh_l = look.key_dir.xyz;
        if (vc_on && !cl_cloud_sculpt_on() && sky_on(bits, SKY_SHAFTS) && sky_on(bits, SKY_CLOUD_SHADOWS) && atmo_on && strat < 0.85 && skyu.cloud0.z > 0.05 && sh_l.y > 0.025 && skyu.sun_rad.w < 0.5) {
            let max_reach = 22000.0;
            var s_start = 150.0;
            var s_end = 0.0;
            if (eye.y < base) {
                s_end = min(dist, max_reach);
                if (dir.y > 0.001) {
                    s_end = min(s_end, (base - eye.y) / dir.y);
                }
            } else if (dir.y < -0.005) {
                s_start = max((base - eye.y) / dir.y, 150.0);
                s_end = min(dist, s_start + 16000.0);
            }
            let span = s_end - s_start;
            if (span > 450.0) {
                let sn = select(6, 10, marine_on || god_rays);
                let map_span = SKY_CSHADOW_RES * SKY_CSHADOW_TEXEL;
                let sun_el_w = smoothstep(0.025, 0.070, sh_l.y);
                var air_tot = 0.0;
                var lit_acc = 0.0;
                var shd_acc = 0.0;
                for (var si = 0; si < sn; si = si + 1) {
                    let u0 = f32(si) / f32(sn);
                    let u1 = (f32(si) + 1.0) / f32(sn);
                    let um = (f32(si) + jit) / f32(sn);
                    let f0 = 0.35 * u0 + 0.65 * u0 * u0;
                    let f1 = 0.35 * u1 + 0.65 * u1 * u1;
                    let fm = 0.35 * um + 0.65 * um * um;
                    let s_dt = span * (f1 - f0);
                    let st_d = s_start + span * fm;
                    let qp = eye + dir * st_d;
                    let g_s = qp.xz - sh_l.xz * (qp.y - SKY_SEA_Y) / max(sh_l.y, 0.02);
                    let raw_cs = textureSampleLevel(cl_shadow, vol_rep, g_s / map_span, 0.0).r;
                    let map_w = (1.0 - smoothstep(0.42, 0.48, length(g_s - eye.xz) / map_span)) * sun_el_w;
                    let cs_v = mix(1.0, clamp(raw_cs, 0.0, 1.0), map_w);
                    // Feather shaft density smoothly approaching `base` so sunbeams blend seamlessly
                    // into sunlit cloud gaps with zero horizontal cutoff shelf below the setting sun.
                    let base_soft = smoothstep(base, base - 420.0, qp.y);
                    let h_air = exp(-max(qp.y, 0.0) / 1150.0) * base_soft;
                    let v_att = exp(-st_d * 0.000040);
                    let w_air = h_air * v_att * s_dt;
                    air_tot = air_tot + w_air;
                    lit_acc = lit_acc + cs_v * w_air;
                    shd_acc = shd_acc + (1.0 - cs_v) * w_air;
                }
                let broken_w = smoothstep(0.05, 0.30, skyu.cloud0.z) * (1.0 - strat);
                let shadow_frac = shd_acc / max(air_tot, 1.0);
                let path_cov = 1.0 - exp(-air_tot / 4500.0);
                // (1) Shadowed coastal haze carve-out: deepens & cools cloud-shadow corridors in
                // aerial perspective (`dist < 1e8`) and low horizon sky haze (`dist > 1e8`).
                let shade_dir = mix(0.58, 0.88, smoothstep(-0.2, 0.85, cl_cs));
                vc_haze_shade = clamp(shadow_frac * path_cov * broken_w * sun_el_w * shade_dir, 0.0, 0.86);
                vc_sky_shade = clamp(shadow_frac * path_cov * broken_w * sun_el_w * smoothstep(0.34, 0.03, dir.y) * 0.64, 0.0, 0.58);
                // (2) Volumetric Mie forward-scattered crepuscular sunbeams streaming through broken gaps:
                // dramatic beside shadowed corridors & humid sunshowers while keeping midday skies crisp.
                if (cl_cs > 0.04) {
                    let ph_raw = 0.72 * cl_hg(cl_cs, 0.80) + 0.28 * cl_hg(cl_cs, 0.36);
                    let ph_s = (ph_raw / (1.0 + 0.52 * ph_raw)) * smoothstep(0.04, 0.45, cl_cs);
                    let el_w = mix(0.28, 1.0, smoothstep(0.62, 0.12, sh_l.y)) * sun_el_w;
                    let shaft_contrast = 0.28 + 0.72 * smoothstep(0.02, 0.28, shadow_frac);
                    let humid_boost = 1.0 + 0.65 * smoothstep(0.5, 4.0, skyu.wet.z);
                    let aer_s = max(skyu.atmo3.y, 0.000055) * mix(0.72, 1.12, smoothstep(0.35, 0.08, sh_l.y)) * humid_boost;
                    // Pure golden-amber warmth keeps low-sun sunbeams luminous gold (zero olive, zero pink).
                    let low_sh = smoothstep(0.26, 0.04, sh_l.y);
                    let e_shaft = cl_sun(max(eye.y + 150.0, 20.0)) * heavy * mix(vec3<f32>(1.0), vec3<f32>(1.12, 0.96, 0.68), low_sh);
                    let shaft_rad = e_shaft * (ph_s * el_w * shaft_contrast * broken_w * aer_s * lit_acc);
                    L = L + T * min(shaft_rad, e_shaft * 0.095);
                }
            }
        }
        let cs_t_pre = T;
        var cs_march_tm = 18000.0;
        var cs_march_a = 0.0;
        if (march && vc_on) {
            // ---- `--volumetric-clouds` physical multi-bounce ambient & outer-skin-refined raymarch ----
            // Respect partial high-veil solar attenuation on broken rain/sunshower decks (`beam < 1.0`,
            // e.g. SunRain 0.74 -> 0.90) while keeping Clear (1.0) at full sun and Storm (0.03) at 0.
            let vc_beam = heavy * pow(clamp(skyu.cloud1.w, 0.0, 1.0), 0.35);
            let night_w = smoothstep(0.08, 0.52, skyu.night.z);
            let day_w = smoothstep(0.02, 0.25, skyu.atmo.y) * (1.0 - strat * 0.78);
            let low_sun = smoothstep(0.42, 0.04, skyu.atmo.y) * smoothstep(-0.08, 0.02, skyu.atmo.y);
            let day_or_gold = clamp(day_w + 0.74 * low_sun * (1.0 - strat * 0.78), 0.0, 1.0);
            let back_w = smoothstep(-0.25, 0.85, cl_cs);

            // Preserve genuine atmospheric sky color in cloud shadows (rich cool cerulean by day,
            // deep indigo-violet at golden hour, velvety midnight navy at night without double city-glow).
            let wrap_w = (0.22 + 0.24 * back_w) * day_or_gold;
            let top_sky = mix(a_top, sk_amb, 0.34 * day_or_gold);
            let side_sky = mix(a_side, mix(sk_amb, sk_sun, 0.36), wrap_w);
            let top_l = dot(top_sky, vec3<f32>(0.2126, 0.7152, 0.0722));
            let side_l = dot(side_sky, vec3<f32>(0.2126, 0.7152, 0.0722));
            // At night, bypass the global pre-baked amber `amb_base` so clouds outside downtown stay
            // velvety midnight blue-slate; downtown underside glow is localized per-sample below.
            let a_bot_eff = mix(a_bot, a_top * vec3<f32>(0.76, 0.84, 1.04), night_w);
            let bot_l = dot(a_bot_eff, vec3<f32>(0.2126, 0.7152, 0.0722));

            let day_hi = smoothstep(0.22, 0.58, cl_l.y) * (1.0 - strat * 0.82);
            let sun_base = cl_sun(base);
            let sun_mid = cl_sun(0.5 * (base + top));
            let sun_cloud_bounce = sun_mid * ((mix(0.011, 0.022, day_hi) * max(cl_l.y, 0.0) + 0.008 * low_sun) * vc_beam * (1.0 - strat * 0.85) * mix(0.62, 1.15, back_w));
            let sun_ground_bounce = sun_base * ((mix(0.014, 0.032, day_hi) * max(cl_l.y, 0.0) + 0.007 * low_sun) * vc_beam * (1.0 - strat * 0.82));
            // Selective molten amber-gold sunset ridge under-bounce (drives high-contrast fiery rims
            // on exposed protruding ridges while deep recessed shadow bellies stay dark steel-indigo).
            let sun_under = sun_base * (0.092 * low_sun * vc_beam * (1.0 - strat * 0.85) * (0.24 + 0.76 * max(cl_cs, 0.0)) * vec3<f32>(1.30, 0.94, 0.36));
            // Warm honey-gold lateral cloud-to-cloud bounce from adjacent sunlit towers onto exposed shaded cheeks.
            let c2c_bounce = sun_mid * ((mix(0.020, 0.034, day_hi) * max(cl_l.y, 0.12) + 0.018 * low_sun) * vc_beam * (1.0 - strat * 0.85)) * mix(vec3<f32>(1.02, 0.99, 0.95), vec3<f32>(1.18, 0.96, 0.56), low_sun);

            let desat_w = mix(0.18, 0.04, low_sun) * day_or_gold;
            let top_gain = mix(mix(1.0, 0.92, night_w), mix(mix(1.02, 1.18, day_hi), 1.08, back_w), day_or_gold);
            let side_gain = mix(mix(1.0, 0.88, night_w), mix(mix(0.94, 1.14, day_hi), 0.96, back_w), day_or_gold);
            let bot_gain = mix(mix(1.0, 0.82, night_w), mix(mix(0.96, 1.24, day_hi), 0.82, back_w), day_or_gold);

            // Clean twilight steel-indigo shadow ambient at golden hour (`R < G < B`, zero magenta cast)
            // creates authentic "fire vs. indigo" contrast against blazing molten amber-gold rims.
            let sunset_cool = mix(vec3<f32>(1.0), vec3<f32>(0.76, 0.85, 1.16), low_sun * (1.0 - strat * 0.8));
            let night_cool = mix(vec3<f32>(1.0), vec3<f32>(0.80, 0.88, 1.16), night_w * (1.0 - strat * 0.5));
            // At night, clouds scatter BOTH the zenith sky and the diffuse ambient metropolitan sky-dome
            // bounce (`SKY_GLOW_RGB` cooled to velvety midnight indigo-slate), preventing near-black ink
            // silhouettes against the glowing San Francisco night horizon.
            let night_dome_fill = SKY_GLOW_RGB * (skyu.amb_top.w * night_w) * vec3<f32>(0.50, 0.58, 0.84);
            let vc_top = mix(top_sky, vec3<f32>(top_l) * vec3<f32>(0.96, 0.98, 1.04), desat_w) * top_gain * sunset_cool * night_cool + night_dome_fill * 0.85 + sun_cloud_bounce * 0.78 + skyu.twi.xyz * (0.08 * low_sun);
            let vc_side = mix(side_sky, vec3<f32>(side_l) * vec3<f32>(0.96, 0.98, 1.04), desat_w) * side_gain * sunset_cool * night_cool + night_dome_fill * 1.15 + sun_cloud_bounce * 0.82 + skyu.twi.xyz * (0.10 * low_sun);
            let vc_bot = mix(a_bot_eff, vec3<f32>(max(bot_l, side_l * 0.80)) * vec3<f32>(0.96, 0.98, 1.04), desat_w * 1.1) * bot_gain * mix(vec3<f32>(1.0), sunset_cool, 0.82) + night_dome_fill * 0.95 + sun_ground_bounce + skyu.twi.xyz * (0.12 * low_sun);

            let hl = length(dir.xz);
            // Slightly softer optical density at night gives velvety, translucent feathery nocturnal cloud
            // margins instead of opaque charcoal cutouts while letting bright stars shimmer through thin edges.
            let sig_max = skyu.cloud1.x * skyu.cloud0.w * VC_DENSITY * mix(1.0, 0.64, night_w * (1.0 - strat * 0.7));
            // Step budget scales cleanly with `--sky-quality` (amb_base.w: 12 low / 18 default / 28 high).
            let q_steps = i32(skyu.amb_base.w);
            let base_budget = select(select(40, 54, q_steps >= 16), 92, q_steps >= 24);
            let max_steps_cu = select(select(base_budget, (base_budget * 3) / 4, t0 > 14000.0), base_budget / 2, t0 > 30000.0);
            // Continuous marine fog / overcast stratus decks saturate in ~26 steps; night clouds in ~38.
            let max_steps = select(select(max_steps_cu, min(max_steps_cu, 38), night_w > 0.5), min(max_steps_cu, 26), strat > 0.45) * select(2, 3, clock_fast) / 2;
            let is_day_lit = night_w < 0.5 && any(cl_sun(top) * vc_beam > vec3<f32>(0.001));
            let moon_key_w = clamp(skyu.sun_rad.w, 0.0, 1.0) * night_w;
            let twi_spike_soft = 1.0 - 0.58 * smoothstep(0.02, -0.05, skyu.atmo.y);
            var Tc = 1.0;
            var Lc = vec3<f32>(0.0);
            var tw = 0.0;
            var twt = 0.0;
            let dt0 = clamp(22.0 + 0.0068 * t0 + 0.0155 * max(t0 - 12000.0, 0.0), 22.0, 1150.0) * select(1.0, 1.0 / 1.5, clock_fast);
            var t = t0 + jit * dt0;
            var t_done = t;
            var fine = 0;
            var prev_skip = 0.0;
            var sun_held = vec3<f32>(-1.0);
            var ao_held = vec2<f32>(1.0, 0.55);
            var hit_n = 0;
            if (cl_cloud_sculpt_on()) {
                // ---- `--cloud-sculpt`: tightened surface-shell raymarch + 3D radiance cache ----
                let cs_sig_max = skyu.cloud1.x * skyu.cloud0.w * CS_DENSITY * mix(1.0, 0.64, night_w * (1.0 - strat * 0.7));
                let cs_max_steps = select(select(min(base_budget + 24, 112), (base_budget * 3) / 4 + 12, t0 > 16000.0), base_budget / 2 + 8, t0 > 34000.0);
                // Give continuous storm/fog stratus decks clean march margin (`36` steps, `1.18x` hit step)
                // so shallow-angle storm rays never step-out prematurely.
                let cs_steps = select(select(cs_max_steps, min(cs_max_steps, 46), night_w > 0.5), min(cs_max_steps, 36), strat > 0.45) * select(2, 3, clock_fast) / 2;
                let cs_strat_step = mix(1.0, 1.18, smoothstep(0.45, 0.85, strat));
                // Luminous cool periwinkle-slate sky-bounce floor for backlit golden-hour cloud bellies
                // (`02`, `07`): prevents crushed charcoal-black undersides while keeping storm (`strat=1`)
                // grounded near muted pewter-slate ambient when seen from below.
                let cs_back_gold = low_sun * smoothstep(-0.015, 0.06, skyu.atmo.y) * (1.0 - strat * 0.90) * (1.0 - night_w) * (0.35 + 0.65 * back_w);
                let cs_bot_fill = mix(sk_amb, vc_side, 0.45) * vec3<f32>(0.88, 0.94, 1.14) * (select(0.28, 0.0, TRUE_SOURCES) * cs_back_gold);
                let st_under = select(0.0, cs_storm, !above);
                let st_amb_cap = vc_bot * vec3<f32>(0.88, 0.94, 1.06);
                let cs_vc_top = mix(vc_top * mix(1.0, 1.06, day_hi * (1.0 - strat)), st_amb_cap, st_under * 0.65);
                let cs_vc_side = mix(vc_side * mix(1.0, 1.04, day_hi * (1.0 - strat)), st_amb_cap, st_under * 0.45);
                let cs_vc_bot = vc_bot + cs_bot_fill;
                var col_held = vec3<f32>(-1.0);
                for (var i = 0; i < cs_steps; i = i + 1) {
                    if (t >= t1) {
                        break;
                    }
                    let dt_skip = clamp(24.0 + 0.0065 * t + 0.0150 * max(t - 12000.0, 0.0), 24.0, 1100.0);
                    // Tightened surface-shell step resolves crisp 25-80 m cauliflower teeth & backlit wisps.
                    let dt_hit = clamp(13.0 + 0.0033 * t + 0.0092 * max(t - 10000.0, 0.0), 13.0, 460.0) * cs_strat_step;
                    let dt = select(dt_skip, dt_hit, fine > 0);
                    let pp = eye + dir * t;
                    let ht = t * hl;
                    let pc = vec3<f32>(pp.x, pp.y + ht * ht / (2.0 * CL_EARTH_R), pp.z);
                    let fp = vol_footprint(t);
                    let lod = clamp(log2(max(fp, 1.0) / 20.0), 0.0, 3.0);
                    let fine_n = select(5, 3, t > 16000.0 || strat > 0.45 || night_w > 0.5);
                    let skirt = mix(0.32, 0.16, strat);
                    var mf = vec4<f32>(0.0);
                    var has_mf = false;
                    if (fine == 0) {
                        if (vc_envelope(pc, fp, 0.14) <= 0.001) {
                            prev_skip = 3.6 * dt_skip;
                            t = t + prev_skip;
                            continue;
                        }
                        mf = cs_macro_sdf(pc, fp, lod);
                        if (mf.x > -skirt) {
                            if (prev_skip > 0.0) {
                                fine = fine_n + 4;
                                t = max(t - prev_skip + 0.45 * dt_hit, t_done);
                                prev_skip = 0.0;
                                continue;
                            }
                            fine = fine_n;
                            has_mf = true;
                        } else {
                            let cm = select(2.2, 2.9, t > 20000.0);
                            prev_skip = cm * dt_skip;
                            t = t + prev_skip;
                            continue;
                        }
                    }
                    prev_skip = 0.0;
                    if (!has_mf) {
                        mf = cs_macro_sdf(pc, fp, lod);
                    }
                    var d_val = mf.x;
                    var cav = 0.5 + 0.45 * mf.z;
                    let want_f = Tc > 0.20 && !(strat > 0.65 && t > 6000.0) && (is_day_lit || low_sun > 0.04 || t < 14000.0);
                    if (d_val > -skirt && d_val < 0.48) {
                        let bd = cs_boundary_detail(pc, d_val, mf.y, mf.z, strat, t, fp, want_f);
                        d_val = bd.x;
                        cav = bd.y;
                    }
                    let rho = cs_density_from_d(d_val, mf.y, mf.z, mf.w, strat, t, pc);
                    if (rho > 0.0012) {
                        fine = fine_n;
                        let sig = cs_sig_max * rho;
                        let reuse_col = (Tc < 0.22 || (Tc < 0.45 && (hit_n & 1) == 1)) && col_held.x >= 0.0;
                        var col: vec3<f32>;
                        if (reuse_col) {
                            col = col_held;
                        } else {
                            let alt_grad = mix(vec3<f32>(1.26, 0.90, 0.42), vec3<f32>(1.12, 1.04, 0.80), smoothstep(0.14, 0.80, mf.y));
                            let sun_alt_tint = mix(vec3<f32>(1.0), alt_grad, low_sun * (1.0 - strat * 0.85));
                            let moon_tint = mix(vec3<f32>(1.0), vec3<f32>(1.95, 2.15, 2.65), moon_key_w);
                            let e_sun = cl_sun(pc.y) * vc_beam * sun_alt_tint * moon_tint;
                            var extra_a = vol_extra_amb(pc, dir) * mix(1.0, 0.65, low_sun);
                            if (night_w > 0.01) {
                                let r_city = length(pc.xz - SKY_CITY_CENTRE);
                                let city_w = skyu.amb_top.w * (1.0 - smoothstep(2600.0, 8200.0, r_city));
                                extra_a = mix(extra_a, vec3<f32>(0.046, 0.035, 0.029) * city_w, night_w);
                            }
                            let twi_dir = 0.34 + 0.66 * max(cl_cs, 0.0);
                            let alpen_tint = mix(vec3<f32>(1.06, 0.94, 0.88), vec3<f32>(1.14, 0.96, 0.72), low_sun);
                            let alpen = skyu.twi.xyz * alpen_tint * smoothstep(0.0, 0.65, mf.y) * twi_dir * 0.24;
                            let spike_w = twi_spike_soft * (1.0 - 0.62 * smoothstep(32000.0, 74000.0, t));
                            let veil_bs = select(
                                1.0,
                                clamp(heavy * clamp(skyu.cloud1.w, 0.0, 1.0) / max(vc_beam, 1e-4), 0.0, 1.0),
                                SF_AIR_LENS && cine_on && skyu.cloud1.w < 0.999 && cl_cs > VOL_AIR_VEIL_COS,
                            );
                            col = cs_scatter(
                                pc, cl_l, cl_cs, rho, mf.y, mf.z, cav, t, fp, lod,
                                cs_sig_max, e_sun, cs_vc_top + alpen, cs_vc_side + alpen * 0.76, cs_vc_bot + extra_a,
                                sun_under, spike_w, low_sun, night_w, strat, Tc > 0.18 && night_w < 0.5, veil_bs,
                            );
                            col_held = col;
                        }
                        hit_n = hit_n + 1;
                        let ext = exp(-sig * dt);
                        let wgt = Tc * (1.0 - ext);
                        Lc = Lc + wgt * col;
                        tw = tw + wgt * t;
                        twt = twt + wgt;
                        Tc = Tc * ext;
                        if (Tc < select(0.024, 0.055, t > 14000.0)) {
                            Tc = 0.0;
                            break;
                        }
                    } else {
                        fine = fine - 1;
                    }
                    t = t + dt;
                    t_done = t;
                }
            } else {
            for (var i = 0; i < max_steps; i = i + 1) {
                if (t >= t1) {
                    break;
                }
                let dt_base = clamp(22.0 + 0.0068 * t + 0.0155 * max(t - 12000.0, 0.0), 22.0, 1150.0);
                // Crisp outer-skin step refinement on close daytime/golden-hour silhouettes (skipped at night).
                let dt = select(dt_base, dt_base * 0.72, fine > 0 && Tc > 0.54 && t < 14000.0 && strat < 0.45 && night_w < 0.45);
                let pp = eye + dir * t;
                let ht = t * hl;
                let pc = vec3<f32>(pp.x, pp.y + ht * ht / (2.0 * CL_EARTH_R), pp.z);
                let fp = vol_footprint(t);
                let lod = clamp(log2(max(fp, 1.0) / 20.0), 0.0, 3.0);
                let fine_n = select(4, 3, t > 15000.0 || strat > 0.45 || night_w > 0.5);
                var pre_shape = vec4<f32>(0.0);
                var has_shape = false;
                if (fine == 0) {
                    // Two-tier conservative empty-space skip; backsteps strictly within the just-skipped
                    // gap (never behind `t_done`, preventing double-integration or ping-pong terraces).
                    if (vc_envelope(pc, fp, 0.14) <= 0.001) {
                        prev_skip = 3.8 * dt_base;
                        t = t + prev_skip;
                        continue;
                    }
                    let cm = select(2.4, 3.0, t > 20000.0);
                    let sh = vc_shape(pc, fp, lod);
                    if (sh.x > 0.001) {
                        if (prev_skip > 0.0) {
                            fine = fine_n + 3;
                            t = max(t - prev_skip + 0.5 * dt_base, t_done);
                            prev_skip = 0.0;
                            continue;
                        }
                        fine = fine_n;
                        pre_shape = sh;
                        has_shape = true;
                    } else {
                        prev_skip = cm * dt_base;
                        t = t + prev_skip;
                        continue;
                    }
                }
                prev_skip = 0.0;
                let want_f = Tc > 0.25 && strat < 0.45 && (is_day_lit || t < 11000.0);
                let allow_m = (is_day_lit || low_sun > 0.05) && night_w < 0.45 && strat < 0.45 && Tc > 0.42;
                var s: vec4<f32>;
                if (has_shape) {
                    s = vc_density_from_shape(pre_shape, pc, t, fp, want_f, allow_m);
                } else {
                    s = vc_density(pc, t, fp, lod, want_f, allow_m);
                }
                if (s.x > 0.0012) {
                    fine = fine_n;
                    let sig = sig_max * s.x;
                    var sun = vec3<f32>(0.0);
                    var sun_slope = 0.24;
                    var ao_res = ao_held;
                    if (night_w < 0.65 && Tc > 0.32 && (hit_n == 0 || (hit_n & 1) == 0)) {
                        ao_res = vc_sky_ao(pc, cl_l, s.y, t, fp, lod, sig_max, strat);
                        ao_held = ao_res;
                    }
                    let reuse_sun = (Tc < 0.26 || (Tc < 0.55 && (hit_n & 1) == 1)) && sun_held.x >= 0.0;
                    if (reuse_sun) {
                        sun = sun_held;
                    } else {
                        // Altitude-stepped golden-hour sunset solar gradient (fiery burnished tangerine-amber on
                        // lower bellies climbing to luminous champagne-gold crowns) + lunar silver-blue at night.
                        let alt_grad = mix(vec3<f32>(1.26, 0.90, 0.38), vec3<f32>(1.12, 1.05, 0.80), smoothstep(0.12, 0.78, s.y));
                        let sun_alt_tint = mix(vec3<f32>(1.0), alt_grad, low_sun * (1.0 - strat * 0.85));
                        let moon_tint = mix(vec3<f32>(1.0), vec3<f32>(1.95, 2.15, 2.65), moon_key_w);
                        let e_sun = cl_sun(pc.y) * vc_beam * sun_alt_tint * moon_tint;
                        if (any(e_sun > vec3<f32>(0.0))) {
                            var tl = vec3<f32>(340.0 * s.x * sig_max / max(cl_l.y, 0.14), 80.0 * s.x * sig_max, 0.24);
                            if (night_w >= 0.55) {
                                // Fast 2-tap lunar light march at night (saves ~2 ms on nocturnal waterfront).
                                var tau_m = 110.0 * s.x;
                                let qm = pc + cl_l * 340.0;
                                if (qm.y < top && vc_envelope(qm, fp + 60.0, 0.12) > 0.001) {
                                    let sm = vc_shape(qm, fp + 60.0, min(lod + 0.7, 2.4));
                                    if (sm.x > 0.002) {
                                        tau_m = tau_m + 460.0 * vc_vapor_curve(sm.x, sm.z, sm.y, smoothstep(0.08, 0.34, sm.y), sm.w, strat, t);
                                    }
                                }
                                tl = vec3<f32>(tau_m * sig_max, 80.0 * s.x * sig_max, 0.24);
                            } else if (t <= 122000.0 && (strat < 0.45 || t < 24000.0)) {
                                tl = vc_light_tau(pc, cl_l, t, fp, lod, s.x, jit);
                            }
                            sun_slope = tl.z;
                            let spike_w = twi_spike_soft * (1.0 - 0.65 * smoothstep(32000.0, 74000.0, t));
                            let sub_top = ao_res.y * mix(1.0, 1.32 - 0.52 * s.z, day_hi);
                            sun = e_sun * vc_ms(tl.x, tl.y, tl.z, s.w, sub_top, spike_w, cl_cs, low_sun, strat) * VC_SUN_GAIN;
                            if (SF_AIR_LENS && cine_on && skyu.cloud1.w < 0.999 && cl_cs > VOL_AIR_VEIL_COS) {
                                // (`--air-lens`) a veiled sun (`cloud1.w`, the beam through the deck over
                                // these clouds) reaches them as the beam, with the droplets' forward lobe, and
                                // as the rest of `vc_beam`, the light the veil scattered, which arrives from a
                                // wide patch of its underside round the sun: no forward lobe past
                                // `VOL_AIR_VEIL_COS` (the drizzle deck's sunward clouds drew a hard white disc
                                // over a shadowless street).
                                let bs = clamp(heavy * clamp(skyu.cloud1.w, 0.0, 1.0) / max(vc_beam, 1e-4), 0.0, 1.0);
                                let veiled = e_sun * vc_ms(tl.x, tl.y, tl.z, s.w, sub_top, spike_w, VOL_AIR_VEIL_COS, low_sun, strat) * VC_SUN_GAIN;
                                sun = sun * bs + veiled * (1.0 - bs);
                            }
                        }
                    }
                    hit_n = hit_n + 1;
                    sun_held = sun;
                    // Restrain warm twilight `vol_extra_amb` inside deep golden-hour shadow cores so they stay
                    // rich indigo-violet while exposed edges & blue-hour clouds keep smooth rose-lavender glow.
                    var extra_a = vol_extra_amb(pc, dir) * mix(1.0, 0.35 + 0.65 * ao_res.x, low_sun);
                    if (night_w > 0.01) {
                        let r_city = length(pc.xz - SKY_CITY_CENTRE);
                        let city_w = skyu.amb_top.w * (1.0 - smoothstep(2600.0, 8200.0, r_city));
                        let city_night = vec3<f32>(0.046, 0.035, 0.029) * city_w;
                        extra_a = mix(extra_a, city_night, night_w);
                    }
                    // Smooth twilight afterglow: warm peach-gold at golden hour, cool lavender-rose at blue hour.
                    let twi_dir = 0.32 + 0.68 * max(cl_cs, 0.0);
                    let alpen_tint = mix(vec3<f32>(1.06, 0.94, 0.88), vec3<f32>(1.12, 0.96, 0.72), low_sun);
                    let alpen = skyu.twi.xyz * alpen_tint * smoothstep(0.0, 0.65, s.y) * twi_dir * (0.42 + 0.58 * ao_res.x) * 0.22;
                    let amb = vc_ambient(vc_top + alpen, vc_side + alpen * 0.72, vc_bot + extra_a, sun_under, c2c_bounce, s.y, s.z, s.x, s.w, sun_slope, ao_res.x, low_sun, night_w, strat);
                    let ext = exp(-sig * dt);
                    let wgt = Tc * (1.0 - ext);
                    Lc = Lc + wgt * (sun + amb);
                    tw = tw + wgt * t;
                    twt = twt + wgt;
                    Tc = Tc * ext;
                    if (Tc < select(0.035, 0.065, t > 12000.0)) {
                        Tc = 0.0;
                        break;
                    }
                } else {
                    fine = fine - 1;
                }
                t = t + dt;
                t_done = t;
            }
            }
            let t_m = select(t0, tw / max(twt, 1e-6), twt > 1e-6);
            let alpha = 1.0 - Tc;
            cs_march_tm = t_m;
            cs_march_a = alpha;
            if (alpha > 0.0005) {
                let cie = 0.72 * (1.0 + 1.8 * clamp(dir.y, 0.0, 1.0)) / 2.8;
                Lc = Lc * mix(1.0, max(cie, 0.34), select(strat, 0.0, above));
                if (!above && strat > 0.0) {
                    if (cl_cloud_sculpt_on() && cs_storm > 0.001) {
                        // (`--cloud-sculpt`) Preserve 3D volumetric convective storm bank relief from
                        // `cs_macro_sdf`/`cs_scatter` without 2D `roll_b` stripes or bright flat `deck`
                        // washout. Add gentle isotropic mesoscale charcoal depth + cool silver-slate
                        // coastal light breaks near the low horizon (`06_storm_sf.jpg`).
                        let pb = eye + dir * t0;
                        let wb = pb.xz + skyu.cloud2.xy;
                        let lod_b = clamp(log2(max(vol_footprint(t0), 1.0) / 32.0), 1.0, 3.2);
                        let nb = textureSampleLevel(cl_base, vol_rep, vec3<f32>(wb.x, base * 0.6, wb.y) / 4200.0, lod_b);
                        let meso = smoothstep(0.24, 0.78, 0.65 * nb.r + 0.35 * nb.g);
                        let gl = dot(Lc, vec3<f32>(0.2126, 0.7152, 0.0722));
                        let storm_col = vec3<f32>(0.84, 0.90, 1.04);
                        let hor_break = (1.0 - smoothstep(0.02, 0.22, dir.y)) * (0.55 + 0.45 * (1.0 - meso));
                        let ov_dark = mix(0.86, 0.76, smoothstep(0.08, 0.32, dir.y)) * mix(1.04, 0.88, meso);
                        let st_gain = mix(ov_dark, 1.02, hor_break * 0.42);
                        Lc = mix(Lc, gl * storm_col, 0.36 * cs_storm) * mix(1.0, st_gain, cs_storm);
                        // Live thunderstorm sheet lightning ONLY when a real flash fires (`wind.w > 0.02`).
                        let live_f = skyu.wind.w;
                        if (skyu.wet.z >= 19.0 && live_f > 0.02) {
                            let lu = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.75;
                            let f_m = clamp(1.0 - meso, 0.06, 1.0);
                            let fissure = f_m * f_m;
                            let flash_col = vec3<f32>(0.54, 0.78, 1.48) * max(lk_luma(lu), 0.045);
                            Lc = Lc + alpha * flash_col * fissure * live_f * 3.8;
                        }
                    } else {
                    // Dry overcast, rain & storm cumulonimbus base sculpture: multi-scale brooding
                    // thunderhead cores + 3.2:1 wind-sheared shelf/arcus roll bands + hanging mammatus
                    // convective pouches alternating with luminous silver-steel storm rifts.
                    let pb = eye + dir * t0;
                    let wb = pb.xz + skyu.cloud2.xy;
                    let fp_b = vol_footprint(t0);
                    let lod_b = clamp(log2(max(fp_b, 1.0) / 28.0), 0.8, 3.0);
                    let storm_w = smoothstep(6.0, 20.0, skyu.wet.z);
                    let rain_w = smoothstep(2.0, 8.0, skyu.wet.z);
                    let nb = textureSampleLevel(cl_base, vol_rep, vec3<f32>(wb.x, base * 0.6, wb.y) / 3456.0, lod_b);
                    let wdir_b = normalize(skyu.wind.xy + vec2<f32>(1.0, 0.35) * 0.25);
                    let wperp_b = vec2<f32>(-wdir_b.y, wdir_b.x);
                    let roll_q = vec2<f32>(dot(wb, wdir_b) * 3.1, dot(wb, wperp_b) * 0.85);
                    let nr = textureSampleLevel(cl_base, vol_rep, vec3<f32>(roll_q.x, base * 0.55, roll_q.y) / 3712.0, max(lod_b, 1.0));
                    let roll_b = smoothstep(0.20, 0.80, 0.58 * nr.g + 0.42 * nr.b);
                    let nd = textureSampleLevel(vc_detail, vol_rep, vec3<f32>(wb.x, base * 0.78, wb.y) / 1120.0, clamp(log2(max(fp_b, 1.0) / 18.0), 0.6, 3.0));
                    let mammatus = smoothstep(0.20, 0.82, 0.55 * (1.0 - nd.r) + 0.45 * (1.0 - nd.b));
                    let thick_m = smoothstep(0.16, 0.84, mix(nb.r, 0.625 * nb.g + 0.25 * nb.b + 0.125 * nb.a, 0.45));
                    let thick_r = mix(thick_m, 0.48 * thick_m + 0.32 * roll_b + 0.20 * mammatus, max(rain_w * 0.72, storm_w));
                    let k_st = strat * mix(mix(0.84, 1.08, storm_w), 0.56, heavy) * smoothstep(0.015, 0.14, dir.y);
                    let mf_st = clamp(1.0 + k_st * (0.52 - thick_r) * mix(1.56, 2.05, storm_w), mix(0.36, 0.24, storm_w), mix(1.54, 1.78, storm_w));
                    let gl = dot(Lc, vec3<f32>(0.2126, 0.7152, 0.0722));
                    let storm_tint = mix(vec3<f32>(0.95, 1.00, 1.07), vec3<f32>(0.84, 0.91, 1.08), storm_w);
                    let dark_storm = mix(1.0, 0.76, storm_w * smoothstep(0.26, 0.78, thick_r));
                    Lc = mix(Lc, gl * storm_tint, (0.44 + 0.22 * storm_w) * strat) * mf_st * dark_storm;
                    let lu = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.90;
                    let deck = alpha * lu * (0.95 + 0.42 * clamp(dir.y, 0.0, 1.0)) * storm_tint * mf_st * dark_storm;
                    let w_rain = strat * (1.0 - heavy) * rain_w;
                    Lc = mix(Lc, deck, w_rain * mix(0.42, 0.24, storm_w));

                    // Internal volumetric thunderhead sheet lightning (`Kind::Storm`, rate >= 19 mm/h):
                    // illuminates thinner storm rifts & mammatus fissures from INSIDE a localized
                    // charged thunderhead cell with brooding electric steel-blue/violet scatter.
                    if (skyu.wet.z >= 19.0 && strat > 0.5) {
                        let slot = floor(skyu.eye.w / 6.0);
                        let h_ang = fract(sin(slot * 12.9898 + 4.1414) * 43758.5453);
                        let h_rad = fract(sin(slot * 78.233 + 1.917) * 43758.5453);
                        let fwd_h = normalize(vec2<f32>(skyu.cam_fwd.x, skyu.cam_fwd.z) + vec2<f32>(1e-4, 0.0));
                        let rgt_h = vec2<f32>(-fwd_h.y, fwd_h.x);
                        // Anchor the charged storm cell ~2.3-3.6 km downrange; shifts per 6 s slot.
                        let cell_xz = eye.xz + fwd_h * mix(2300.0, 3600.0, h_rad) + rgt_h * ((h_ang - 0.5) * 900.0 - 420.0);
                        let d_cell = length(pb.xz - cell_xz);
                        let cell_glow = exp(-(d_cell * d_cell) / (2000.0 * 2000.0));
                        let pulse = 0.74 + 0.26 * sin(skyu.eye.w * 2.1 + 0.7) * sin(skyu.eye.w * 0.83 + 1.2);
                        let live_f = skyu.wind.w;
                        let sheet_e = max(live_f * 3.5, pulse * 1.45);
                        let fissure = pow(clamp(1.04 - thick_r, 0.04, 1.0), 2.10);
                        let flash_col = vec3<f32>(0.52, 0.78, 1.52) * max(lk_luma(lu), 0.055);
                        Lc = Lc + alpha * flash_col * cell_glow * fissure * sheet_e * mix(1.0, 2.4, smoothstep(0.05, 0.5, live_f));
                    }
                    }
                }
                // (`--deck-law`) a dry continuous deck from below: not the march's light (its
                // long low paths gathered as much as the short one overhead, and the dome came
                // out flat from 25 to 80 deg) but the standard overcast distribution over the
                // zenith luminance whose horizontal illuminance is the sky light the ground gets
                // (`amb_top`, sky.rs: the sky irradiance / pi), each cell by its transmittance.
                // A neutral grey: the deck's light is daylight many times scattered (D65, the
                // look's white). Rain keeps the march (its base, veil and scud above).
                var law_w = 0.0;
                var law_lz = 0.0;
                if (vol_deck_law_on() && !above && strat > 0.0) {
                    law_w = strat * (1.0 - smoothstep(2.0, 8.0, skyu.wet.z));
                    if (law_w > 0.0) {
                        let pb = eye + dir * t0;
                        let lod_c = clamp(log2(max(vol_footprint(t0), 1.0) / (VOL_DECK_CELL_M * 4.0 / 128.0)), 0.0, 6.0);
                        let cell = vol_deck_cell(pb.xz + skyu.cloud2.xy, base, lod_c);
                        law_lz = 3.14159265 * lk_luma(skyu.amb_top.xyz) / VOL_DECK_K1;
                        let law = vec3<f32>(alpha * law_lz * vol_deck_gradation(clamp(dir.y, 0.0, 1.0)) * cell);
                        Lc = mix(Lc, law, law_w);
                    }
                }
                // Dedicated soft, wispy 3D volumetric storm scud / shelf fractus (`base - 260..base - 25 m`)
                // drifting rapidly beneath heavy-rain & thunderstorm ceilings: strictly darker charcoal-slate
                // than the brooding storm deck behind it, with ultra-soft feathered vapor edges (zero cutouts;
                // zero cost in clear/fog/night).
                if (!above && strat > 0.45 && skyu.wet.z > 5.0 && dir.y > 0.04 && eye.y < base - 260.0) {
                    let sb0 = cl_hit(eye.y, dir, base - 260.0, false);
                    let sb1 = min(min(cl_hit(eye.y, dir, base - 25.0, false), sb0 + 3000.0), dist);
                    if (sb0 > 0.0 && sb1 > sb0 && sb0 < min(dist, 10000.0)) {
                        let ds = (sb1 - sb0) / 10.0;
                        let scud_rate = smoothstep(5.0, 20.0, skyu.wet.z) * smoothstep(0.04, 0.16, dir.y);
                        let wdir_s = normalize(skyu.wind.xy + vec2<f32>(1.0, 0.35) * 0.25);
                        let wperp_s = vec2<f32>(-wdir_s.y, wdir_s.x);
                        let cs_scud = cl_cloud_sculpt_on() && cs_storm > 0.001;
                        let base_scud = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.25) * 0.85 * select(1.0, 0.78, cs_scud);
                        let scud_core = base_scud * select(
                            mix(vec3<f32>(0.24, 0.28, 0.36), vec3<f32>(0.15, 0.19, 0.28), scud_rate),
                            vec3<f32>(0.24, 0.29, 0.38),
                            cs_scud,
                        ) * (1.0 + vec3<f32>(0.55, 0.75, 1.35) * skyu.wind.w * 2.0);
                        let scud_edge = base_scud * select(
                            mix(vec3<f32>(0.32, 0.37, 0.46), vec3<f32>(0.22, 0.27, 0.37), scud_rate),
                            vec3<f32>(0.30, 0.35, 0.44),
                            cs_scud,
                        );
                        var ts = 1.0;
                        var ls = vec3<f32>(0.0);
                        for (var si = 0; si < 10; si = si + 1) {
                            let st_q = sb0 + (f32(si) + jit) * ds;
                            let q = eye + dir * st_q;
                            let qw = q.xz + skyu.cloud2.xy * 1.35;
                            let qs_s = vec2<f32>(dot(qw, wdir_s) * 0.65, dot(qw, wperp_s) * 1.35);
                            let nq = textureSampleLevel(cl_base, vol_rep, vec3<f32>(qs_s.x, q.y * 1.5, qs_s.y) / 2100.0, 2.1);
                            let ndq = textureSampleLevel(vc_detail, vol_rep, vec3<f32>(qw.x, q.y * 1.6, qw.y) / 960.0, 2.2);
                            let hb = clamp((base - q.y - 25.0) / 235.0, 0.0, 1.0);
                            let v_env = smoothstep(0.0, 0.40, hb) * (1.0 - smoothstep(0.50, 1.0, hb));
                            let raw_w = 0.56 * nq.r + 0.24 * nq.g + 0.20 * (1.0 - ndq.b);
                            let wisp = smoothstep(0.38, 0.90, raw_w);
                            // Soft quadratic vapor ramp keeps outer fractus wisps genuinely silky and feathered.
                            let dn = (wisp * wisp) * v_env * scud_rate * (1.0 - smoothstep(3800.0, 9500.0, st_q)) * select(1.0, 0.48, cs_scud);
                            if (dn > 0.001) {
                                let e = exp(-0.0016 * dn * ds);
                                let col_s = mix(scud_edge, scud_core, smoothstep(0.10, 0.80, wisp));
                                ls = ls + ts * col_s * (1.0 - e);
                                ts = ts * e;
                                if (ts < 0.18) {
                                    break;
                                }
                            }
                        }
                        L = L + T * ls;
                        T = T * ts;
                    }
                }
                // Physical Rayleigh + coastal marine-layer aerial perspective along the path to `t_m`,
                // softening distant East Bay & Pacific horizon banks smoothly into dreamy coastal haze.
                let dh_c = dir.y * t_m;
                let air_d = sky_path_density(dh_c);
                let ray_c = AT_RAY * 0.001 * exp(-max(eye.y + 0.5 * dh_c, 0.0) / 8000.0);
                let graze_h = mix(0.75, 1.25, smoothstep(0.16, 0.02, abs(dir.y)));
                let aer_c = max(skyu.atmo3.y, 0.000028) * air_d * mix(graze_h, 1.05, strat);
                let marine_hz = exp(-t_m * (1.0 - 0.88 * abs(dir.y)) / mix(58000.0, 28000.0, night_w));
                let far_rgb = exp(-(ray_c * mix(0.58, 0.36, low_sun) + vec3<f32>(aer_c)) * t_m) * marine_hz;
                // Feather BOTH radiance and opacity (`alpha_h`) smoothly at extreme horizon range so
                // faded-out clouds never block stars, sun disc, or nocturnal city-skyglow (fixes dark night wall).
                let hor_fade = 1.0 - smoothstep(mix(44000.0, 14000.0, night_w), mix(86000.0, 38000.0, night_w), t_m);
                let alpha_h = alpha * hor_fade;
                let Lc_h = Lc * hor_fade;
                if (cl_defer) {
                    cl_rad = Lc_h;
                    cl_a = alpha_h;
                    cl_tm = t_m;
                } else {
                    var behind = lk_sky_dome(dir);
                    if (atmo_on) {
                        behind = mix(behind, vol_atmo_sky(dir), skyu.atmo2.y);
                    }
                    if (night_w > 0.01 && skyu.amb_top.w > 0.0) {
                        behind = behind + sky_city_glow(dir, eye, skyu.amb_top.w) * (0.5 * night_w);
                    }
                    // (`--deck-law`) the air between the eye and the deck is lit by the deck, not by
                    // the clear sky with its sun: its light tends, over a long path, to the overcast
                    // sky's horizon luminance (Koschmieder 1924: the air light of an infinite path is
                    // the horizon sky's), Lz / phi(0) of the law (a third of the zenith).
                    behind = mix(behind, vec3<f32>(law_lz * vol_deck_gradation(0.0)), law_w);
                    if (cl_cloud_sculpt_on() && cs_storm > 0.001) {
                        // Replace unveiled clear-sky solar glare behind distant storm clouds with
                        // brooding coastal pewter-slate horizon radiance matching the 3D storm ceiling.
                        let st_lum = max(lk_luma(mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.45)), select(0.035, 0.0, TRUE_SOURCES));
                        let st_hz = vec3<f32>(st_lum) * mix(vec3<f32>(0.26, 0.30, 0.38), vec3<f32>(0.18, 0.21, 0.29), smoothstep(0.02, 0.28, dir.y));
                        behind = mix(behind, st_hz, cs_storm);
                    }
                    if (cl_cloud_sculpt_on() && atmo_on && (skyu.atmo3.x < 0.5 || cs_storm > 0.001) && law_w < 0.01) {
                        // Elevated-path `[0, t_m]` aerial perspective: seamlessly matches `cl_defer` at
                        // `dir.y = 0` & far horizon while keeping mid-range backlit clouds (`02`, `07`)
                        // free of ghostly foreground beige washout.
                        let apc_raw = vol_aerial(dir, t_m, eye.y);
                        let ap_elev = mix(1.0, 0.56, smoothstep(0.025, 0.15, dir.y) * (1.0 - smoothstep(18000.0, 48000.0, t_m)));
                        let ap_t = mix(1.0, apc_raw.a, ap_elev);
                        Lc = Lc_h * ap_t + apc_raw.rgb * (ap_elev * alpha_h);
                    } else {
                        Lc = Lc_h * far_rgb + behind * alpha_h * (vec3<f32>(1.0) - far_rgb);
                    }
                    if (above) {
                        L = Lc + (1.0 - alpha_h) * L;
                    } else {
                        L = L + T * Lc;
                    }
                    T = T * (1.0 - alpha_h);
                }
            }
        } else if (march) {
            let hl = length(dir.xz);
            let sig_max = skyu.cloud1.x * skyu.cloud0.w * CL_DENSITY;
            // Steps of ~20 m near the eye growing with distance (a pixel's footprint), up to
            // 4 x the quality's count; empty space crossed 3 x as fast.
            // (a ray that meets the shell farther out takes fewer: the far field is faded into the
            // haze, and the horizon rows are the sea views' cost)
            // (x 3 from 5 km: the elevated and aerial views' main load)
            // (x 1.5 from 15 km, as far at the 4 x empty steps)
            let max_steps = select(select(i32(skyu.amb_base.w) * 4, i32(skyu.amb_base.w) * 3, t0 > 5000.0), (i32(skyu.amb_base.w) * 3) / 2, t0 > 15000.0);
            var Tc = 1.0;
            var Lc = vec3<f32>(0.0);
            var tw = 0.0;
            var twt = 0.0;
            // Coarse steps (3 x) on the shape alone through empty air; on a hit, one coarse step
            // back and fine steps with the full density until 6 come up empty (Schneider 2017).
            // The jitter shifts the whole lattice of a ray's samples by a fraction of a step.
            // past 12 km the empty air is crossed 4 x as fast (the far field's rays reach their
            // step limit otherwise); past 6 km 3 empty fine steps end a cloud, not 6
            var t = t0 + jit * select(3.0, 4.0, t0 > 12000.0) * clamp(16.0 + 0.005 * t0 + 0.004 * max(t0 - 10000.0, 0.0), 16.0, 800.0);
            var fine = 0;
            // the sun's light of the last sample, held once little of the pixel is left
            var sun_held = vec3<f32>(-1.0);
            for (var i = 0; i < max_steps; i = i + 1) {
                if (t >= t1) {
                    break;
                }
                let dt = clamp(16.0 + 0.005 * t + 0.004 * max(t - 10000.0, 0.0), 16.0, 800.0);
                let pp = eye + dir * t;
                let ht = t * hl;
                let pc = vec3<f32>(pp.x, pp.y + ht * ht / (2.0 * CL_EARTH_R), pp.z);
                let lod = clamp(log2(max(vol_footprint(t), 1.0) / 25.0), 0.0, 3.0);
                let fine_n = select(6, 3, t > 6000.0);
                if (fine == 0) {
                    let cm = select(3.0, 4.0, t > 12000.0);
                    if (cl_shape(pc, lod).x > 0.0) {
                        fine = fine_n;
                        t = max(t - cm * dt, t0);
                    } else {
                        t = t + cm * dt;
                    }
                    continue;
                }
                let s = cl_density(pc, t, lod);
                if (s.x > 0.002) {
                    fine = fine_n;
                    let sig = sig_max * s.x;
                    let e_sun = cl_sun(pc.y) * heavy;
                    var sun = vec3<f32>(0.0);
                    if (Tc < 0.3 && sun_held.x >= 0.0) {
                        // under 30 % of the pixel left: the last sample's sun light
                        sun = sun_held;
                    } else if (any(e_sun > vec3<f32>(0.0))) {
                        // past 20 km no light march: the optical depth of ~400 m of
                        // the sample's own density (the far field is faded into the haze)
                        var tl = vec2<f32>(400.0, 80.0) * s.x * sig_max;
                        if (t <= 20000.0) {
                            tl = cl_light_tau(pc, cl_l, t, lod, s.x);
                        }
                        sun = e_sun * cl_ms(tl.x, tl.y, cl_cs) * CL_SUN_GAIN;
                    }
                    sun_held = sun;
                    let amb = cl_ambient(a_top, a_side, a_bot + vol_extra_amb(pc, dir), s.y, s.x);
                    let ext = exp(-sig * dt);
                    let wgt = Tc * (1.0 - ext);
                    Lc = Lc + wgt * (sun + amb);
                    tw = tw + wgt * t;
                    twt = twt + wgt;
                    Tc = Tc * ext;
                    // past 6 km 3 % left ends the ray (1 % near)
                    if (Tc < select(0.01, 0.03, t > 6000.0)) {
                        break;
                    }
                } else {
                    fine = fine - 1;
                }
                t = t + dt;
            }
            let t_m = select(t0, tw / max(twt, 1e-6), twt > 1e-6);
            let alpha = 1.0 - Tc;
            // A continuous deck seen from under it: the CIE overcast law (brightest overhead,
            // a third of it at the horizon) under the weather's own dome, in every weather
            // (not a storm law darkest overhead: a storm or rain deck is
            // brightest overhead too, and darkens low down where the far base, the rain
            // shafts and the veil stack up).
            let cie = 0.68 * (1.0 + 2.0 * clamp(dir.y, 0.0, 1.0)) / 3.0;
            Lc = Lc * mix(1.0, max(cie, 0.3), select(strat, 0.0, above));
            // a deck seen from below is a neutral to cool grey
            if (!above) {
                let gl = dot(Lc, vec3<f32>(0.2126, 0.7152, 0.0722));
                Lc = mix(Lc, gl * vec3<f32>(0.95, 1.0, 1.07), 0.6 * strat);
            }
            // a deck's base from below: thicker cells and rolls darker, thin parts lighter.
            // the cells are the deck's own (its base shape where the ray meets the base),
            // with the sheet's 600 m detail over them; x 0.8 under rain or a storm.
            if (!above && strat > 0.0) {
                let pb = eye + dir * t0;
                let wb = pb.xz + skyu.cloud2.xy;
                let nb = textureSampleLevel(cl_base, vol_rep, vec3<f32>(wb.x, base * 0.6, wb.y) / (CL_BASE_TILE * 2.0), 0.0);
                let thick = smoothstep(0.2, 0.8, mix(nb.r, 0.625 * nb.g + 0.25 * nb.b + 0.125 * nb.a, 0.3));
                // under rain the base also rolls: bands drawn out 3 : 1 along the onshore
                // drift (x), darker where the deck above is thick; and the sheet's 600 m detail is
                // read at the footprint's mip (at mip 0 it aliases into the deck's speckle).
                let nr = textureSampleLevel(cl_base, vol_rep, vec3<f32>(wb.x, base * 0.6, wb.y * 3.0) / (CL_BASE_TILE * 2.0), 0.0);
                let roll = smoothstep(0.25, 0.75, 0.6 * nr.g + 0.4 * nr.b);
                let rain_w = smoothstep(2.0, 8.0, skyu.wet.z);
                let thick2 = mix(thick, 0.55 * thick + 0.45 * roll, rain_w);
                let b2 = textureSampleLevel(vol_sheet, vol_rep, (pb.xz + skyu.cloud2.xy) / 640.0, clamp(log2(max(vol_footprint(t0), 1.0) / 2.5), 0.0, 6.0)).a;
                let k = strat * mix(0.8, 0.15, heavy) * smoothstep(0.02, 0.12, dir.y);
                let mf = max(1.0 + k * ((1.0 - 2.0 * thick2) * 0.85 + (2.0 * b2 - 1.0) * 0.15) * 1.6, 0.2);
                // a raining deck's base is the source of the light under it (the light the
                // rain veil in front of it is drawn with, section E): 1.35 x that light overhead,
                // falling to 0.95 x it at the horizon, where the veil in front takes over, so the
                // sky darkens steadily from the zenith down. Lit by its own march it came out
                // darker than the veil, and the sky under a storm was darkest overhead.
                let lu = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.5) * 0.9;
                let deck = alpha * lu * (0.95 + 0.4 * clamp(dir.y, 0.0, 1.0)) * vec3<f32>(0.96, 1.0, 1.05);
                let w_rain = strat * (1.0 - heavy) * smoothstep(2.0, 8.0, skyu.wet.z);
                Lc = mix(Lc, deck, w_rain) * mf;
            }
            // scud under a raining deck: ragged dark fractus 60-350 m under its base (a
            // 3D noise at 0.8 km), lit only by the light under the deck, in front of the base.
            let rate_s = skyu.wet.z;
            if (!above && strat > 0.5 && rate_s > 4.0 && dir.y > 0.0 && eye.y < base - 350.0) {
                let sb0 = cl_hit(eye.y, dir, base - 350.0, false);
                let sb1 = min(cl_hit(eye.y, dir, base - 60.0, false), sb0 + 4000.0);
                if (sb0 > 0.0 && sb1 > sb0 && sb0 < 20000.0) {
                    // (a 1.6 km tile read a mip softer, ten samples: at 0.8 km and mip 0 the rags are
                    // thinner than the samples' spacing and stipple the deck)
                    let ds = (sb1 - sb0) / 10.0;
                    var ts = 1.0;
                    var ls = vec3<f32>(0.0);
                    let lit = a_bot * 0.55;
                    for (var i = 0; i < 10; i = i + 1) {
                        let q = eye + dir * (sb0 + (f32(i) + jit) * ds);
                        let w = q.xz + skyu.cloud2.xy;
                        let nq = textureSampleLevel(cl_base, vol_rep, vec3<f32>(w.x, q.y * 2.0, w.y) / 1600.0, 1.0);
                        let hb = clamp((base - q.y) / 350.0, 0.0, 1.0);
                        let dn = smoothstep(0.5, 0.85, 0.65 * nq.r + 0.35 * nq.g) * smoothstep(0.1, 0.3, hb) * (1.0 - smoothstep(0.7, 1.0, hb)) * smoothstep(4.0, 15.0, rate_s);
                        let e = exp(-0.02 * dn * ds);
                        ls = ls + ts * lit * (1.0 - e);
                        ts = ts * e;
                    }
                    L = L + T * ls;
                    T = T * ts;
                }
            }
            // Aerial perspective on the cloud: with the distance to its mean depth (the shallow
            // share of the path) it sinks into the sky drawn behind it, so the far field piles
            // up into the horizon haze in the haze's own colour instead of ending on a line.
            if (cl_defer) {
                // held for the aerial step, which hazes it by its depth (`far` is the
                // sky pixels' stand-in for that aerial)
                cl_rad = Lc;
                cl_a = alpha;
                cl_tm = t_m;
            } else {
                let far = exp(-t_m * (1.0 - 0.85 * abs(dir.y)) / mix(24000.0, 16000.0, strat));
                var behind = lk_sky_dome(dir);
                if (atmo_on) {
                    behind = mix(behind, vol_atmo_sky(dir), skyu.atmo2.y);
                }
                Lc = Lc * far + behind * alpha * (1.0 - far);
                if (above) {
                    // Seen from above, the deck is in front of the marine layer.
                    L = Lc + (1.0 - alpha) * L;
                } else {
                    L = L + T * Lc;
                }
                T = T * (1.0 - alpha);
            }
        }
        // (`--cloud-sculpt`) 3D volumetric crepuscular air shafts & cool shadow corridors:
        // single call site covering both open sky gaps AND below-base Bay/skyline sightlines.
        if (vc_on && cl_cloud_sculpt_on() && sky_on(bits, SKY_SHAFTS) && atmo_on && !above) {
            let travel_air = min(mix(26000.0, cs_march_tm, smoothstep(0.04, 0.35, cs_march_a)), dist);
            let low_sun_sh = (1.0 - smoothstep(0.04, 0.42, skyu.atmo.y)) * smoothstep(-0.08, 0.02, skyu.atmo.y);
            let sh3 = cs_air_shafts(eye, dir, cl_l, cl_cs, travel_air, jit, heavy, low_sun_sh, strat);
            cl_sh_att = sh3.a;
            if (!cl_defer) {
                // Restrain foreground shaft veil in front of opaque backlit clouds (`02`) so dark
                // slate-blue cores & silver-gold rims pop cleanly while open sky gaps carry full sunbeams.
                L = L * sh3.a + cs_t_pre * sh3.rgb * (1.0 - 0.65 * cs_march_a);
            } else {
                L = L * sh3.a + cs_t_pre * sh3.rgb * (1.0 - cl_a);
                cl_rad = cl_rad * sh3.a + sh3.rgb * cl_a;
            }
        }
        // (D) The high deck: one sheet at its altitude, sky only; lit by the same
        // sun as the low deck (the atmosphere's transmittance at its own height, the same
        // phase and octaves), so the two layers agree and the high one keeps the sun longest.
        if (high && vc_on && cl_cloud_sculpt_on()) {
            // (`--cloud-sculpt`) Two-tier high-altitude clouds (strict Beer-Lambert, ZERO 64^3
            // `vc_detail` smudges, ZERO parallel ridged worms, ZERO bright anti-solar twilight blotches):
            //  * Layer D1 (6.5 km, golden hour & twilight ONLY): crisp perspective-foreshortened
            //    sunset altocumulus/cirrostratus ribbons toward the solar horizon (`07`, `08`).
            //  * Layer D2 (9.5 km): feathery wind-combed cirrus fibratus / uncinus powered by
            //    512^2 `vc_weather.a` ice silk + 256^2 `vol_sheet` + 128^2 `cl_curl` (`01`, `02`, `04`, `05`, `08`).
            if (T > 0.004 && dir.y > 0.012) {
                let night_d = smoothstep(0.08, 0.52, skyu.night.z);
                let low_sun_d = (1.0 - smoothstep(-0.02, 0.36, skyu.atmo.y)) * smoothstep(-0.12, -0.01, skyu.atmo.y);
                let fair_c = (1.0 - smoothstep(0.20, 0.65, strat)) * (1.0 - 0.90 * night_d);
                if (fair_c > 0.005) {
                    let w_len = length(skyu.wind.xy);
                    let w_unit = select(vec2<f32>(0.70710678, -0.70710678), skyu.wind.xy / max(w_len, 1e-4), w_len > 0.2);
                    let jet_ax = normalize(mix(vec2<f32>(0.70710678, -0.70710678), w_unit, 0.35));
                    let jet_px = vec2<f32>(-jet_ax.y, jet_ax.x);
                    let l_xz = normalize(vec2<f32>(cl_l.x, cl_l.z) + vec2<f32>(1e-5, 0.0));

                    // ---- Layer D1: 6.5 km sunset altocumulus / cirrostratus ribbons (low sun / twilight only) ----
                    let sunset_band = smoothstep(0.20, 0.03, skyu.atmo.y) * smoothstep(-0.085, -0.008, skyu.atmo.y) * fair_c;
                    let az_sun = smoothstep(-0.08, 0.56, cl_cs);
                    let el_band = smoothstep(0.012, 0.055, dir.y) * (1.0 - smoothstep(0.24, 0.44, dir.y));
                    if (sunset_band > 0.01 && az_sun > 0.01 && el_band > 0.01 && T > 0.008) {
                        let t_ac = cl_hit(eye.y, dir, 6500.0, false);
                        if (t_ac > 0.0 && t_ac < 225000.0) {
                            let p_ac = eye + dir * t_ac;
                            let qa = p_ac.xz + skyu.cloud2.zw * 0.72;
                            // Orient ribbons naturally across the sunset horizon with gentle wind coupling.
                            let rib_ax = normalize(vec2<f32>(-l_xz.y, l_xz.x) * 0.82 + jet_ax * 0.18);
                            let rib_px = vec2<f32>(-rib_ax.y, rib_ax.x);
                            let ua = dot(qa, rib_ax);
                            let va = dot(qa, rib_px);
                            let f_ac = max(vol_footprint(t_ac) * 0.55, 1.0);
                            let l_env_a = clamp(log2(f_ac * 256.0 / 42000.0), 0.4, 3.6);
                            let env_a_s = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(ua / 42000.0, va / 26000.0) + vec2<f32>(0.31, 0.17), l_env_a);
                            let env_a = smoothstep(0.36, 0.80, 0.66 * env_a_s.b + 0.34 * env_a_s.g) * az_sun * el_band;
                            if (env_a > 0.004) {
                                let ca = textureSampleLevel(cl_curl, vol_rep, vec2<f32>(ua / 22000.0, va / 14000.0) + vec2<f32>(0.21, 0.49), clamp(log2(f_ac * 128.0 / 16000.0), 0.2, 3.0)).rg - 0.5;
                                let uaw = ua + ca.x * 1650.0;
                                let vaw = va + ca.y * 920.0;
                                let l_r1 = clamp(log2(f_ac * 512.0 / 9500.0), 0.0, 4.2);
                                let rib_uv = vec2<f32>(uaw / 19500.0, vaw / 6800.0) + vec2<f32>(0.47, 0.23);
                                let r1_s = textureSampleLevel(vc_weather, vol_rep, rib_uv, l_r1);
                                let puff_uv = vec2<f32>(uaw / 7600.0, vaw / 3600.0) + vec2<f32>(0.13, 0.71);
                                let l_pf = clamp(log2(f_ac * 256.0 / 3800.0), 0.0, 4.5);
                                let pf_s = textureSampleLevel(vol_sheet, vol_rep, puff_uv, l_pf);
                                let rib_body = smoothstep(0.24, 0.78, 0.58 * r1_s.r + 0.42 * r1_s.g);
                                let puff_cut = mix(0.62, smoothstep(0.20, 0.84, 0.56 * pf_s.a + 0.44 * r1_s.g), 1.0 - smoothstep(2.6, 4.4, l_pf));
                                let ac_d = env_a * rib_body * puff_cut;
                                let tau_ac = ac_d * 0.82 * sunset_band;
                                let a_ac = clamp(1.0 - exp(-tau_ac), 0.0, 0.62);
                                if (a_ac > 0.002) {
                                    // 1-tap directional sun offset: separates incandescent sunlit lower-edges
                                    // from cool dusky slate-indigo shaded altocumulus cores/tops.
                                    let step_ac = l_xz * 680.0;
                                    let dua = dot(step_ac, rib_ax);
                                    let dva = dot(step_ac, rib_px);
                                    let r_sun = textureSampleLevel(vc_weather, vol_rep, rib_uv + vec2<f32>(dua / 19500.0, dva / 6800.0), l_r1 + 0.25);
                                    let ac_sun = smoothstep(0.24, 0.78, 0.58 * r_sun.r + 0.42 * r_sun.g);
                                    let edge_ac = clamp((rib_body - ac_sun) * 1.85 + 0.48, 0.0, 1.0);
                                    let thick_ac = smoothstep(0.18, 0.80, ac_sun * env_a);

                                    let e_ac = cl_sun(6500.0) * heavy;
                                    let fwd_ac = cl_hg(cl_cs, 0.72);
                                    let ph_ac = (0.55 * (fwd_ac / (1.0 + 0.55 * fwd_ac)) + 0.45 * cl_hg(cl_cs, 0.24));
                                    let fire_tint = mix(vec3<f32>(1.22, 0.92, 0.56), vec3<f32>(1.32, 0.78, 0.44), smoothstep(0.06, -0.02, skyu.atmo.y));
                                    let sun_ac = e_ac * fire_tint * exp(-0.65 * tau_ac - 0.85 * thick_ac) * (ph_ac * mix(0.65, 1.38, edge_ac) + 0.14 / 12.566371) * (VC_SUN_GAIN * 0.78);
                                    let twi_ac = skyu.twi.xyz * fire_tint * smoothstep(0.05, 0.82, cl_cs) * (0.28 + 0.72 * edge_ac) * (1.0 - 0.58 * thick_ac) * 0.92;
                                    let shade_ac = mix(a_top, a_side, 0.35 + 0.35 * edge_ac) * vec3<f32>(0.42, 0.48, 0.72) * mix(0.88, 0.48, thick_ac);
                                    let c_ac = sun_ac + twi_ac + shade_ac;

                                    let fh_ac = exp(-t_ac * (1.0 - 0.86 * abs(dir.y)) / 72000.0) * (1.0 - smoothstep(145000.0, 225000.0, t_ac));
                                    let a_ac_vis = a_ac * fh_ac;
                                    L = L + T * a_ac_vis * c_ac;
                                    T = T * (1.0 - a_ac_vis);
                                }
                            }
                        }
                    }

                    // ---- Layer D2: 9.5 km feathery wind-combed cirrus fibratus / uncinus ----
                    if (T > 0.004 && dir.y > 0.025) {
                        let ci2_active = vol_ci2_on() && skyu.cirrus.y > 0.0;
                        let ci_amt = clamp(skyu.cirrus.y, 0.0, 1.0);
                        let ci_alt = select(max(skyu.cloud1.y, 9200.0), max(skyu.cirrus.x, 9500.0), ci2_active);
                        let t = cl_hit(eye.y, dir, ci_alt, false);
                        if (t > 0.0 && t < 245000.0) {
                            let p = eye + dir * t;
                            let qh = p.xz + skyu.cloud2.zw;
                            let u = dot(qh, jet_ax);
                            let v = dot(qh, jet_px);
                            let dh = dir.xz / max(length(dir.xz), 1e-4);
                            let endon = abs(dot(dh, jet_ax));
                            let side = 1.0 - smoothstep(0.74, 0.95, endon);
                            let f0 = max(vol_footprint(t) * 0.5, 1.0);
                            let fv = f0 * max(endon, sqrt(max(1.0 - endon * endon, 0.0)) / max(abs(dir.y), 0.05));

                            // Broad sparse synoptic patch mask (`vol_sheet.bg` over 51.2 km):
                            // keeps ~75-82% open azure sky while letting 1-2 ultra-sparse daytime
                            // tendrils drift gracefully into the upper dome (`05`) and dimming the
                            // anti-solar twilight corner (`08`).
                            let l_env = clamp(log2(max(fv, 1.0) * 256.0 / 51200.0), 0.4, 3.5);
                            let env_s = textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(u / 51200.0, v / 51200.0) + vec2<f32>(0.19, 0.61), l_env);
                            let env_raw = 0.68 * env_s.b + 0.32 * env_s.g;
                            let lo_e = select(0.50, mix(0.72, 0.38, ci_amt), ci2_active);
                            let twi_anti = mix(0.22, 1.0, smoothstep(-0.22, 0.52, cl_cs));
                            let twi_up_dim = 1.0 - 0.28 * smoothstep(0.26, 0.56, dir.y) * smoothstep(0.45, -0.15, cl_cs);
                            let twi_corner_quiet = mix(1.0, twi_anti * twi_up_dim, low_sun_d);
                            let env_hi = smoothstep(0.68, 0.92, env_s.a) * smoothstep(0.28, 0.56, dir.y) * (1.0 - low_sun_d) * 0.42;
                            let env = max(smoothstep(lo_e, lo_e + 0.36, env_raw) * twi_corner_quiet, env_hi);
                            if (env > 0.004) {
                                // Elongated jet-stream curl advection (halved cross-jet bend prevents
                                // circular eddy swirls in `08` while keeping sweeping fibratus arcs).
                                let curl1 = textureSampleLevel(cl_curl, vol_rep, vec2<f32>(u / 64000.0, v / 28000.0) + vec2<f32>(0.11, 0.37), clamp(log2(max(fv, 1.0) * 128.0 / 28000.0), 0.4, 3.0)).rg - 0.5;
                                let curl2 = textureSampleLevel(cl_curl, vol_rep, vec2<f32>(u / 32000.0, v / 14000.0) + vec2<f32>(0.53, 0.19), clamp(log2(max(fv, 1.0) * 128.0 / 16000.0), 0.2, 3.0)).rg - 0.5;
                                let uf = u + (curl1.x * 2400.0 + curl2.x * 420.0) * side;
                                let vf = v + (curl1.y * 1150.0 + curl2.y * 210.0) * side;

                                // Soft translucent cirrostratus bed (`vol_sheet.gr`, 48 x 22 km).
                                let l_veil = clamp(log2(max(fv, 1.0) * 256.0 / 22000.0) + 0.15, 0.0, 4.4);
                                let veil_uv = vec2<f32>(uf / 48000.0, vf / 22000.0) + vec2<f32>(0.41, 0.19);
                                let veil_s = textureSampleLevel(vol_sheet, vol_rep, veil_uv, l_veil);
                                let veil = smoothstep(0.24, 0.86, 0.64 * veil_s.g + 0.36 * veil_s.r);

                                // Hair-fine wind-combed mare's-tail ice silk (512^2 `vc_weather.a`,
                                // pre-sheared & multi-octave curved filaments) at two slightly offset jet scales
                                // so falling ice crystal virga trail naturally off curled uncinus tufts.
                                let l_f1 = clamp(log2(max(fv, 1.0) * 512.0 / 16000.0), 0.0, 4.2);
                                let f1 = textureSampleLevel(vc_weather, vol_rep, vec2<f32>(uf / 30000.0, vf / 16000.0) + vec2<f32>(0.17, 0.63), l_f1).a;
                                let uf2 = uf * 0.94 + vf * 0.34;
                                let vf2 = -uf * 0.34 + vf * 0.94;
                                let l_f2 = clamp(log2(max(fv, 1.0) * 512.0 / 9500.0), 0.0, 4.4);
                                let f2 = textureSampleLevel(vc_weather, vol_rep, vec2<f32>(uf2 / 15500.0, vf2 / 9500.0) + vec2<f32>(0.61, 0.29), l_f2).a;
                                let l_w2 = clamp(log2(max(fv, 1.0) * 256.0 / 11000.0), 0.0, 4.4);
                                let f_soft = smoothstep(0.22, 0.86, textureSampleLevel(vol_sheet, vol_rep, vec2<f32>(uf / 24000.0, vf / 11000.0) + vec2<f32>(0.73, 0.29), l_w2).a);

                                let streak_field = clamp(0.56 * smoothstep(0.06, 0.72, f1) + 0.32 * smoothstep(0.08, 0.76, f2) + 0.12 * f_soft, 0.0, 1.0);
                                let wisp_vis = (1.0 - smoothstep(2.8, 4.6, l_f1)) * mix(0.45, 1.0, side);
                                let wisps = mix(0.48 * veil, mix(veil * 0.30, 1.0, streak_field) * (0.28 + 0.72 * veil), wisp_vis);
                                let raw_shape = env * wisps;
                                let shape = pow(max(raw_shape, 0.0), 1.18);

                                // Real visible cirrus fibratus optical depth (`0.12..0.46`, Sassen & Cho 1992).
                                let ci_tau_scale = select(clamp(skyu.cloud1.z * 4.2, 0.28, 0.52), VOL_CI2_TAU * mix(0.65, 1.45, ci_amt), ci2_active);
                                let tau = shape * ci_tau_scale * fair_c * smoothstep(0.025, 0.14, dir.y);
                                let a = clamp(1.0 - exp(-tau), 0.0, 0.44);
                                if (a > 0.0015) {
                                    // 1-tap directional sun-offset veil relief.
                                    let sun_step = l_xz * mix(900.0, 1500.0, low_sun_d);
                                    let du_s = dot(sun_step, jet_ax);
                                    let dv_s = dot(sun_step, jet_px);
                                    let veil_sun = smoothstep(0.24, 0.86, textureSampleLevel(vol_sheet, vol_rep, veil_uv + vec2<f32>(du_s / 48000.0, dv_s / 22000.0), l_veil + 0.2).g);
                                    let sun_edge = clamp((veil - veil_sun) * 1.45 + 0.48, 0.0, 1.0);
                                    let tau_sun = max(0.0, 0.55 * tau + 0.65 * veil_sun * ci_tau_scale);

                                    let e_sun = cl_sun(ci_alt) * heavy;
                                    let fwd_ice = cl_hg(cl_cs, 0.78);
                                    let halo_ice = fwd_ice / (1.0 + 0.50 * fwd_ice);
                                    // Forward-peaked twilight ice scatter: luminous coral-gold toward sunset while
                                    // anti-solar dusk wisps drop cleanly into quiet twilight slate-indigo.
                                    let anti_mute = mix(1.0, mix(0.14, 1.0, smoothstep(-0.15, 0.65, cl_cs)), low_sun_d);
                                    let ice_phase = (0.48 * halo_ice + 0.34 * cl_hg(cl_cs, 0.28) + 0.18 * cl_hg(cl_cs, -0.22)) * anti_mute;
                                    // Hexagonal ice crystal broad side/back scatter keeps midday cirrus pure white.
                                    let iso_ice = mix(0.58, 0.05, low_sun_d) * exp(-0.22 * tau_sun) / 12.566371;
                                    let sun_tint_ci = mix(vec3<f32>(1.01, 1.01, 1.02), vec3<f32>(1.26, 0.92, 0.62), low_sun_d * smoothstep(-0.10, 0.70, cl_cs));
                                    let sun_lit = e_sun * sun_tint_ci * (exp(-tau_sun) * ice_phase * mix(0.78, 1.24, sun_edge) + iso_ice) * (VC_SUN_GAIN * mix(0.92, 0.68, low_sun_d));
                                    let day_amb_w = mix(vec3<f32>(0.96, 0.99, 1.04), vec3<f32>(0.54, 0.63, 0.90), low_sun_d);
                                    let amb_ice = mix(a_top * mix(0.88, 0.30, low_sun_d), a_side * mix(0.98, 0.38, low_sun_d), 0.35 + 0.40 * sun_edge) * day_amb_w;
                                    let twi_dir = smoothstep(0.05, 0.85, cl_cs) * (0.32 + 0.68 * sun_edge);
                                    let twi_h = skyu.twi.xyz * vec3<f32>(1.20, 0.92, 0.66) * twi_dir * mix(0.20, 0.68, low_sun_d);
                                    let c = sun_lit + amb_ice + twi_h;

                                    // Strict energy-conserving Beer-Lambert blend + seamless horizon sky fade.
                                    let fh = exp(-t * (1.0 - 0.85 * abs(dir.y)) / 82000.0) * (1.0 - smoothstep(160000.0, 240000.0, t));
                                    let a_vis = a * fh;
                                    L = L + T * a_vis * c;
                                    T = T * (1.0 - a_vis);
                                }
                            }
                        }
                    }
                }
            }
        } else if (high && vc_on) {
            if (T > 0.004) {
                let night_d = smoothstep(0.08, 0.52, skyu.night.z);
                let low_sun_d = (1.0 - smoothstep(-0.02, 0.38, skyu.atmo.y)) * smoothstep(-0.14, -0.02, skyu.atmo.y);
                let day_d = smoothstep(0.02, 0.25, skyu.atmo.y) * (1.0 - strat * 0.75);

                // Mid-level 6.4-7.1 km true 3D volumetric broken altocumulus floccus / lenticularis
                // patches (~15-25% sky cover, preserving vast crisp blue sky clearings): 3 jittered 3D
                // vertical slices through the 700 m slab with real 3D billowing thickness, sunlit upper
                // puffs, shaded curved undersides, and parallax (0 extra 3D fetches on clear blue sky).
                let fair_a = (1.0 - smoothstep(0.15, 0.62, strat)) * (1.0 - smoothstep(0.35, 0.72, night_d));
                if (skyu.cloud1.z > 0.001 && fair_a > 0.005) {
                    let ta0 = cl_hit(eye.y, dir, 6400.0, false);
                    let ta1_raw = cl_hit(eye.y, dir, 7100.0, false);
                    if (ta0 > 0.0 && ta0 < 185000.0 && ta1_raw > ta0) {
                        let ta1 = min(ta1_raw, ta0 + 5200.0);
                        let ta_mid = 0.5 * (ta0 + ta1);
                        let pa_mid = eye + dir * ta_mid;
                        // Half low-drift wraps cleanly at 25.6 km; every tile below divides 25.6 km evenly.
                        let qa_mid = pa_mid.xz + skyu.cloud2.xy * 0.5 + vec2<f32>(9600.0, -5400.0);
                        let fp_a = vol_footprint(ta_mid) * 0.5;
                        // Localized synoptic patch archipelago (zero extra texture fetches on open blue sky).
                        let am_uv = vec2<f32>(qa_mid.y, -qa_mid.x) / VC_HIGH_TILE + vec2<f32>(0.29, 0.63);
                        let am = textureSampleLevel(vc_weather, vol_rep, am_uv, clamp(log2(max(fp_a, 1.0) / 50.0), 0.0, 4.0));
                        let env_a = smoothstep(0.55, 0.84, 0.56 * am.r + 0.44 * am.g) * smoothstep(0.28, 0.68, am.b);
                        let elev_a = smoothstep(0.06, 0.24, dir.y);
                        if (env_a > 0.005 && elev_a > 0.002) {
                            let flow_a = (vec2<f32>(am.b, am.g) - 0.5) * 0.24;
                            let lod_ad = clamp(log2(max(fp_a, 1.0) / 42.0), 0.0, 3.0);
                            let e_sa = cl_sun(6750.0) * heavy;
                            let fwd_a = cl_hg(cl_cs, 0.66);
                            let ph_a = 0.56 * (fwd_a / (1.0 + 0.68 * fwd_a)) + 0.44 * cl_hg(cl_cs, -0.22);
                            let top_la = dot(a_top, vec3<f32>(0.2126, 0.7152, 0.0722));
                            let side_la = dot(a_side, vec3<f32>(0.2126, 0.7152, 0.0722));
                            let alto_shd = mix(a_top, vec3<f32>(top_la) * vec3<f32>(0.93, 0.97, 1.05), 0.42 * day_d);
                            let alto_lit_a = mix(a_side, vec3<f32>(side_la) * vec3<f32>(0.99, 0.99, 1.02), 0.45 * day_d);
                            let shadow_tint = mix(vec3<f32>(0.88, 0.93, 1.04), vec3<f32>(0.70, 0.76, 1.24), low_sun_d);
                            let l_xz = normalize(vec2<f32>(cl_l.x, cl_l.z) + vec2<f32>(1e-5, 0.0));
                            let step_a = mix(380.0, 240.0, smoothstep(0.05, 0.65, max(cl_l.y, 0.0)));
                            let dq_a = (l_xz * step_a) / 3200.0;
                            let ds_a = (ta1 - ta0) / 3.0;
                            var Ta_3d = 1.0;
                            var La_3d = vec3<f32>(0.0);
                            for (var ai = 0; ai < 3; ai = ai + 1) {
                                let ha_frac = (f32(ai) + jit) / 3.0;
                                let ta_s = ta0 + (ta1 - ta0) * ha_frac;
                                let pa_s = eye + dir * ta_s;
                                let qa_s = pa_s.xz + skyu.cloud2.xy * 0.5 + vec2<f32>(9600.0, -5400.0);
                                let qn = qa_s / 3200.0;
                                // Vertical dome profile inside the 700 m slab: crisp flat base + rounded upper billow.
                                let v_prof = smoothstep(0.0, 0.24, ha_frac) * (1.0 - smoothstep(0.54, 1.0, ha_frac));
                                let auv0 = vec3<f32>(
                                    0.625 * qn.x + 0.25 * qn.y + flow_a.x,
                                    0.22 + 0.46 * ha_frac + 0.10 * am.b,
                                    -0.375 * qn.x + 0.875 * qn.y + flow_a.y,
                                );
                                let ad0 = textureSampleLevel(vc_detail, vol_rep, auv0, lod_ad);
                                // Subtle altocumulus undulatus gravity-wave ripples (zero extra texture fetches).
                                let wave_rip = 0.78 + 0.22 * sin(dot(qa_s, vec2<f32>(0.62, 0.78)) * 0.0022 + am.b * 5.0);
                                let band0 = (0.42 * ad0.b + 0.32 * ad0.r + 0.26 * ad0.a) * wave_rip;
                                let alto_d0 = env_a * v_prof * smoothstep(0.39, 0.78, band0);
                                if (alto_d0 > 0.005) {
                                    // True 3D directional sun tap (offset horizontally AND vertically toward `cl_l`).
                                    let auv1 = vec3<f32>(
                                        auv0.x + 0.625 * dq_a.x + 0.25 * dq_a.y,
                                        auv0.y + clamp(cl_l.y * 0.22, 0.02, 0.24),
                                        auv0.z - 0.375 * dq_a.x + 0.875 * dq_a.y,
                                    );
                                    let ad1 = textureSampleLevel(vc_detail, vol_rep, auv1, min(lod_ad + 0.35, 3.0));
                                    let alto_d1 = env_a * smoothstep(0.41, 0.80, 0.42 * ad1.b + 0.32 * ad1.r + 0.26 * ad1.a) * (1.0 - smoothstep(0.75, 1.0, ha_frac + 0.18));
                                    let tau_a = (0.32 * alto_d0 + 1.72 * alto_d1) * mix(1.45, 2.25, low_sun_d);
                                    let crest = clamp((alto_d0 - alto_d1) * 2.15 + 0.35 + 0.30 * ha_frac, 0.0, 1.0);
                                    let ms_a = exp(-tau_a) * ph_a + (0.34 * exp(-0.42 * tau_a) + 0.14 * exp(-0.14 * tau_a)) / 12.566371;
                                    let sunset_under = mix(vec3<f32>(1.0), vec3<f32>(1.16, 0.96, 0.62), low_sun_d * (0.45 + 0.55 * crest));
                                    let amb_a = mix(alto_shd * shadow_tint * mix(0.74, 0.92, ha_frac), alto_lit_a * 1.04, 0.22 + 0.52 * crest);
                                    let twi_a = skyu.twi.xyz * (0.40 + 0.78 * crest + 0.48 * max(cl_cs, 0.0)) * mix(0.75, 1.55, low_sun_d);
                                    let ca = e_sa * ms_a * sunset_under * (VC_SUN_GAIN * 0.98) + amb_a + twi_a;
                                    let seg_a = clamp(1.0 - exp(-alto_d0 * 0.00056 * ds_a * fair_a * elev_a), 0.0, 0.36);
                                    La_3d = La_3d + Ta_3d * seg_a * ca;
                                    Ta_3d = Ta_3d * (1.0 - seg_a);
                                }
                            }
                            let aa = clamp(1.0 - Ta_3d, 0.0, 0.52);
                            if (aa > 0.002) {
                                let fa = exp(-ta_mid * (1.0 - 0.82 * abs(dir.y)) / 92000.0) * (1.0 - smoothstep(135000.0, 195000.0, ta_mid));
                                L = L + T * La_3d * fa;
                                T = T * (1.0 - aa * fa);
                            }
                        }
                    }
                }

                // High-altitude 8.8 km jet-stream fibrous cirrus fibratus / uncinus mare's-tail deck
                // (exact 51.2 km wrap tiles: 25600 m, 10240 m, 3200 m). 5:1 jet-stretched ice filaments
                // with gentle fallstreak hooks catch blazing high-altitude golden-hour light.
                let fair_c = (1.0 - smoothstep(0.22, 0.68, strat)) * (1.0 - 0.85 * night_d);
                if (fair_c > 0.005 && T > 0.004) {
                    let ci2_active = vol_ci2_on() && skyu.cirrus.y > 0.0;
                    let ci_amt = clamp(skyu.cirrus.y, 0.0, 1.0);
                    let ci_alt = select(skyu.cloud1.y, max(skyu.cirrus.x, 8800.0), ci2_active);
                    let t = cl_hit(eye.y, dir, ci_alt, false);
                    if (t > 0.0 && t < 245000.0) {
                        let p = eye + dir * t;
                        let qh = p.xz + skyu.cloud2.zw;
                        let fp_h = vol_footprint(t) * 0.65;
                        let c_macro_raw = textureSampleLevel(vc_weather, vol_rep, qh / VC_HIGH_TILE, clamp(log2(max(fp_h, 1.0) / 50.0), 0.0, 4.0)).a;
                        let lo_c = select(0.15, mix(0.58, 0.06, ci_amt), ci2_active);
                        let hi_c = select(0.78, mix(0.88, 0.65, ci_amt), ci2_active);
                        let c_macro = smoothstep(lo_c, hi_c, c_macro_raw);
                        if (c_macro > 0.004) {
                            let c_fine = textureSampleLevel(vc_weather, vol_rep, (qh + vec2<f32>(3200.0, -1900.0)) / 10240.0, clamp(log2(max(fp_h, 1.0) / 20.0), 0.0, 4.0)).a;
                            // Exact 51.2 km integer-periodic 5:1 jet-stream stretch (~18.4 deg WNW->ESE, wraps 3,1 / -5,15)
                            // with curved uncinus fallstreak hooks and zero drift-wrap seam.
                            let cj_along = dot(qh, vec2<f32>(0.75, 0.25));
                            let cj_cross = dot(qh, vec2<f32>(-0.25, 0.75)) + (c_fine - 0.5) * 1200.0;
                            let c_u = vec3<f32>(cj_along / 12800.0, ci_alt / 3200.0, cj_cross / 2560.0);
                            let c_wisp_s = textureSampleLevel(vc_detail, vol_rep, c_u, clamp(log2(max(fp_h, 1.0) / 40.0), 0.0, 3.0));
                            let c_wisp = smoothstep(0.22, 0.86, 0.65 * c_wisp_s.b + 0.35 * c_wisp_s.a);
                            let fil = c_macro * (0.24 + 0.76 * smoothstep(0.14, 0.80, c_fine)) * (0.28 + 0.72 * c_wisp);
                            let ci_op = select(skyu.cloud1.z, max(skyu.cloud1.z, 0.16) * mix(0.65, 1.85, ci_amt), ci2_active);
                            let a = clamp(fil * ci_op * 1.18 * fair_c * smoothstep(0.05, 0.22, dir.y), 0.0, select(0.30, 0.38, ci2_active));
                            if (a > 0.002) {
                                let e_sun = cl_sun(ci_alt) * heavy;
                                let fwd_ice = cl_hg(cl_cs, 0.76);
                                let halo_ice = fwd_ice / (1.0 + 0.48 * fwd_ice);
                                let ice_phase = 0.52 * halo_ice + 0.26 * cl_hg(cl_cs, 0.34) + 0.22 * cl_hg(cl_cs, -0.20);
                                let cirrus_tint = mix(vec3<f32>(1.0), vec3<f32>(1.20, 0.96, 0.64), low_sun_d);
                                let twi_h = skyu.twi.xyz * (0.48 + 0.82 * max(cl_cs, 0.0)) * mix(0.85, 1.48, low_sun_d);
                                let c = e_sun * (exp(-0.38 * a) * ice_phase + 0.30 * exp(-0.16 * a) / 12.566371) * cirrus_tint * (VC_SUN_GAIN * 0.72)
                                    + a_top * mix(0.84, 0.62, low_sun_d) + twi_h;
                                let fh = exp(-t * (1.0 - 0.84 * abs(dir.y)) / 86000.0) * (1.0 - smoothstep(160000.0, 240000.0, t));
                                let a_vis = a * fh;
                                L = L + T * a_vis * c;
                                T = T * (1.0 - 0.42 * a_vis);
                            }
                        }
                    }
                }
            }
        } else if (high && vol_ci2_on()) {
            // two decks, each at its own height: the 5.2 km sheet (its opacity as the CPU faded
            // and floored it), then the cirrus behind it
            if (skyu.cloud1.z > 0.0) {
                let t = cl_hit(eye.y, dir, skyu.cloud1.y, false);
                if (t > 0.0) {
                    let p = eye + dir * t;
                    // (the sheet read 2 : 1 along the high wind, east: round 2 turned it a little,
                    // which made the drift's wrap at the tile a jump; at 160 km it is a whole number of tiles)
                    let q = (p.xz + skyu.cloud2.zw) / SKY_HIGH_TILE;
                    let s = textureSampleLevel(vol_sheet, vol_rep, q * vec2<f32>(0.5, 1.0), 0.0);
                    let ci = clamp((0.3 - skyu.cloud0.z) / 0.3, 0.0, 1.0);
                    let a = vol_remap(s.g, mix(1.0 - min(skyu.cloud0.z + 0.2, 1.0), 0.72, ci), 1.0) * skyu.cloud1.z * smoothstep(0.0, 0.1, dir.y) * (0.5 + 0.5 * s.a);
                    let e_sun = cl_sun(skyu.cloud1.y) * heavy;
                    let c = e_sun * cl_ms(0.6 * a, 0.6 * a, cl_cs) * CL_SUN_GAIN * 0.7 + a_top * 0.85;
                    let fh = exp(-t * (1.0 - 0.85 * abs(dir.y)) / 60000.0);
                    var behind_h = lk_sky_dome(dir);
                    if (atmo_on) {
                        behind_h = mix(behind_h, vol_atmo_sky(dir), skyu.atmo2.y);
                    }
                    L = L + T * a * (c * fh + behind_h * 0.4 * (1.0 - fh));
                    T = T * (1.0 - 0.4 * a);
                }
            }
            if (skyu.cirrus.y > 0.0) {
                let t = cl_hit(eye.y, dir, skyu.cirrus.x, false);
                if (t > 0.0) {
                    let p = eye + dir * t;
                    let tau = vol_cirrus2(p.xz, t, dir) * VOL_CI2_TAU * smoothstep(0.0, 0.08, dir.y);
                    let a = 1.0 - exp(-tau);
                    // lit as round 2's cirrus (below): the sun through the atmosphere to the
                    // deck's height (warm at a low sun), the forward phase, half the top light
                    let e_sun = cl_sun(skyu.cirrus.x) * heavy;
                    let c = e_sun * cl_ms(0.6 * tau, 0.6 * tau, cl_cs) * CL_SUN_GAIN * 0.7 + a_top * 0.5;
                    let fh = exp(-t * (1.0 - 0.85 * abs(dir.y)) / 60000.0);
                    var behind_h = lk_sky_dome(dir);
                    if (atmo_on) {
                        behind_h = mix(behind_h, vol_atmo_sky(dir), skyu.atmo2.y);
                    }
                    L = L + T * a * (c * fh + behind_h * (1.0 - fh));
                    T = T * (1.0 - a);
                }
            }
        } else if (high) {
            // (the fair sheet stands at 5.2 km; above it, the uniform's height is its fade)
            let fair_fade = 1.0 - clamp((skyu.cloud1.y - VOL_FAIR_HIGH_M) / VOL_FAIR_FADE_M, 0.0, 1.0);
            let hh = select(min(skyu.cloud1.y, VOL_FAIR_HIGH_M), skyu.cloud1.y, vol_cirrus_day());
            let t = cl_hit(eye.y, dir, hh, false);
            if (t > 0.0 && vol_cirrus_day()) {
                // a cirrus day: fibrous ice streaks at cirrus height (`vol_cirrus`); the
                // uniform's opacity is the streak core's optical depth (clouds.rs `CIRRUS_TAU`)
                let p = eye + dir * t;
                let tau = vol_cirrus(p.xz, t, dir) * skyu.cloud1.z * smoothstep(0.0, 0.08, dir.y);
                let a = 1.0 - exp(-tau);
                let e_sun = cl_sun(skyu.cloud1.y) * heavy;
                // thin ice, single scattering: the sun through the forward-peaked phase, and the
                // sky round it. The sky at 9.5 km: about 0.29 of the air column is above it (US
                // Standard Atmosphere 1976: 29 kPa of 101 kPa), so the light from above is about
                // a third of the low deck's top light and the rest comes up from the air and sea
                // below: half `a_top` (INFERRED from that split; 0.85 left the sun's share too
                // small at a low sun, where cirrus is the most strongly coloured cloud).
                let c = e_sun * cl_ms(0.6 * tau, 0.6 * tau, cl_cs) * CL_SUN_GAIN * 0.7 + a_top * 0.5;
                let fh = exp(-t * (1.0 - 0.85 * abs(dir.y)) / 60000.0);
                var behind_h = lk_sky_dome(dir);
                if (atmo_on) {
                    behind_h = mix(behind_h, vol_atmo_sky(dir), skyu.atmo2.y);
                }
                // the same opacity hides the sky behind as the streak adds (far away, the
                // streak fades into the sky it stands in)
                L = L + T * a * (c * fh + behind_h * (1.0 - fh));
                T = T * (1.0 - a);
            } else if (t > 0.0) {
                let p = eye + dir * t;
                // cirrus: the sheet read stretched 2 : 1 along the high wind
                let q = (p.xz + skyu.cloud2.zw) / SKY_HIGH_TILE;
                let qs = vec2<f32>(0.95 * q.x + 0.31 * q.y, -0.31 * q.x + 0.95 * q.y) * vec2<f32>(0.5, 1.0);
                let s = textureSampleLevel(vol_sheet, vol_rep, qs, 0.0);
                let ci = clamp((0.3 - skyu.cloud0.z) / 0.3, 0.0, 1.0);
                let hop = max(skyu.cloud1.z, 0.10 * ci);
                let a = vol_remap(s.g, mix(1.0 - min(skyu.cloud0.z + 0.2, 1.0), 0.72, ci), 1.0) * hop * smoothstep(0.0, 0.1, dir.y) * (0.5 + 0.5 * s.a) * fair_fade;
                // thin ice: optical depth ~a across it, toward the sun about as much
                let e_sun = cl_sun(hh) * heavy;
                let c = e_sun * cl_ms(0.6 * a, 0.6 * a, cl_cs) * CL_SUN_GAIN * 0.7 + a_top * 0.85;
                let fh = exp(-t * (1.0 - 0.85 * abs(dir.y)) / 60000.0);
                var behind_h = lk_sky_dome(dir);
                if (atmo_on) {
                    behind_h = mix(behind_h, vol_atmo_sky(dir), skyu.atmo2.y);
                }
                L = L + T * a * (c * fh + behind_h * 0.4 * (1.0 - fh));
                // thin ice scatters mostly forward and hides little of the sky behind it
                T = T * (1.0 - 0.4 * a);
            }
        }
    }
    // the city's skyglow, in front of the decks (it is scattered in the
    // low air under them) and half-hidden by the marine layer; over distant
    // ground as a veil growing with the distance (~9 km to 1 - 1/e).
    // the aerial perspective on the city, the far land and the sea, in
    // front of everything in the volume (the range fog is pushed out of reach).
    if (atmo_on && dist < 1e8) {
        var ap = vol_aerial(dir, dist, eye.y);
        if (vc_on && vc_haze_shade > 0.001) {
            // Cloud-shadowed coastal haze columns shift cool cerulean by day and steel-twilight at golden hour.
            let low_hz = smoothstep(0.32, 0.04, skyu.atmo.y);
            let hz_tint = mix(vec3<f32>(0.48, 0.58, 0.74), vec3<f32>(0.68, 0.68, 0.78), low_hz);
            ap = vec4<f32>(ap.rgb * mix(vec3<f32>(1.0), hz_tint, vc_haze_shade), ap.a);
        }
        if (cl_cloud_sculpt_on() && cl_sh_att < 0.999) {
            // (`--cloud-sculpt`) Carve crisp cool cloud-shadow corridors through coastal aerial haze
            // (`cl_sh_att` in `[0.38, 1.0]` from `cs_air_shafts()`; strictly ascending smoothstep for MSL).
            let sh_w = clamp((1.0 - cl_sh_att) * 1.65, 0.0, 0.84);
            let low_hz = 1.0 - smoothstep(0.04, 0.32, skyu.atmo.y);
            let hz_tint = mix(vec3<f32>(0.48, 0.58, 0.78), vec3<f32>(0.44, 0.52, 0.72), low_hz);
            ap = vec4<f32>(ap.rgb * mix(vec3<f32>(1.0), hz_tint, sh_w), ap.a);
        }
        if (cl_cloud_sculpt_on() && cs_storm > 0.001) {
            // Settle distant SF towers cleanly into cool brooding storm tone (~16% darker/cooler
            // on far skyline so facades never read warm-beige under a dark storm deck).
            let st_far = cs_storm * smoothstep(300.0, 2600.0, dist);
            ap = vec4<f32>(ap.rgb * mix(vec3<f32>(1.0), vec3<f32>(0.88, 0.94, 1.08), cs_storm), ap.a * mix(1.0, 0.84, st_far));
        }
        if (cl_cloud_sculpt_on() && cs_storm < 0.99) {
            // (`--cloud-sculpt`) Closed-form analytical Exponential Height Fog over `[0, dist]`
            // pooling in coastal basins (`09-bay-exp-fog`) while staying zero/ultra-clean on `01..08`.
            let amb_ref = mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.55);
            let ap_col = ap.rgb / max(1.0 - ap.a, 0.04);
            let sky_ref = mix(amb_ref, ap_col, smoothstep(0.03, 0.25, 1.0 - ap.a));
            let ef = vol_exp_height_fog(dir, dist, eye.y, sky_ref, cs_storm);
            ap = vec4<f32>(ap.rgb * ef.a + ef.rgb, ap.a * ef.a);
        }
        if (cine) {
            ap = vec4<f32>(max(ap.rgb - cine_shade, vec3<f32>(0.0)), ap.a); // (stage L4) the shade in the haze
        }
        if (cl_a > 0.0) {
            // (cl_defer) the cloud at its mean depth: the haze in front of it (the
            // aerial to that depth) over it, the haze behind it (the rest of the path's
            // in-scatter) hidden by its opacity. The cloud is in front of what the volume
            // drew before it (the marine layer) when the eye is over the deck (as in the
            // sky's pixels) or over the marine layer's top with the cloud nearer than the
            // ray's way into it: from 1 km up a cumulus 300 m off stood behind the
            // marine bank 20 km out, a bright strip across the cloud at the horizon.
            // With no cloud (cl_a 0) the frame is the one below.
            let apn = vol_aerial(dir, min(cl_tm, dist), eye.y);
            let haze = apn.rgb + (1.0 - cl_a) * max(ap.rgb - apn.rgb, vec3<f32>(0.0));
            let marine_t0 = select(
                select(0.0, 1e9, cl_cloud_sculpt_on() && eye.y > top_max),
                (top_max - eye.y) / min(dir.y, -1e-4),
                eye.y > top_max && dir.y < -1e-4,
            );
            let front = above || cl_tm < marine_t0;
            L = haze + ap.a * L * select(1.0, 1.0 - cl_a, front) + apn.a * select(T, 1.0, front) * cl_rad;
            T = T * ap.a * (1.0 - cl_a);
        } else {
            L = ap.rgb + ap.a * L;
            T = T * ap.a;
        }
    }
    // the sky itself from the atmosphere tables, behind everything in
    // the volume (sky pixels, not the sea's), sharing the sky with the JS dome
    // at deep night (`atmo2.y`), where the dome carries the airglow and the city.
    // the sun's disc is drawn by the resolve at full resolution (here, at
    // half resolution and blended over frames, it was a soft smudge); the volume
    // passes on the share of it that reaches the eye (`tdisc`, in its depth texture).
    if (atmo_on && d <= 0.0 && dist > 1e8 && skyu.atmo2.y > 0.0) {
        let w = skyu.atmo2.y;
        var a = vol_atmo_sky(dir);
        if (SF_AIR_LENS && cine_on) {
            // (`--air-lens`) the twilight's own sky over the city's glow; under a deck, no aureole
            a = vol_air_sky_from(vol_air_veiled(a, dir), dir);
        }
        if (vc_on) {
            // Chappuis-ozone warm rose-peach balance across the low golden-hour horizon transition
            // eliminates any greenish-yellow band where blue Rayleigh sky meets sunset orange
            // (skipped for `--spectral-sky`, which already integrates exact 12-band Chappuis ozone).
            let low_sk = smoothstep(0.28, 0.03, skyu.atmo.y) * smoothstep(-0.08, 0.01, skyu.atmo.y);
            if (!at_spectral_sky_on(skyu.atmo_g.w) && low_sk > 0.001) {
                let hor_band = smoothstep(0.24, 0.02, abs(dir.y));
                let g_excess = max(a.g - max(a.r, a.b) * 0.90, 0.0);
                a = vec3<f32>(a.r + g_excess * 0.28 * low_sk * hor_band, a.g - g_excess * 0.36 * low_sk * hor_band, a.b + g_excess * 0.08 * low_sk * hor_band);
            }
            if (vc_sky_shade > 0.001) {
                let sk_tint = mix(vec3<f32>(0.72, 0.77, 0.86), vec3<f32>(0.82, 0.84, 0.94), low_sk);
                a = a * mix(vec3<f32>(1.0), sk_tint, vc_sky_shade);
            }
            if (cl_cloud_sculpt_on() && cl_sh_att < 0.999) {
                // (`--cloud-sculpt`) Crisp cool slate-blue shadow corridors in sky dome carving
                // radiating crepuscular sunbeam fans (`02`, `07`; strictly ascending smoothstep for MSL).
                let low_sk_cs = (1.0 - smoothstep(0.03, 0.28, skyu.atmo.y)) * smoothstep(-0.08, 0.01, skyu.atmo.y);
                let sk_sh = clamp((1.0 - cl_sh_att) * 1.55, 0.0, 0.82) * (1.0 - smoothstep(0.01, 0.58, dir.y));
                let sk_tint = mix(vec3<f32>(0.50, 0.60, 0.82), vec3<f32>(0.44, 0.54, 0.78), low_sk_cs);
                a = a * mix(vec3<f32>(1.0), sk_tint, sk_sh);
            }
            if (cl_cloud_sculpt_on() && cs_storm > 0.001) {
                // Keep any thin storm break / far storm horizon strictly muted coastal pewter-slate
                // (100% glare-free, never bright paper-white `rs_hdr` dome), matching `06_storm_sf.jpg`.
                let st_lum = max(lk_luma(mix(skyu.amb_base.xyz, skyu.amb_top.xyz, 0.45)), select(0.035, 0.0, TRUE_SOURCES));
                let st_sky = vec3<f32>(st_lum) * mix(vec3<f32>(0.26, 0.30, 0.38), vec3<f32>(0.18, 0.21, 0.29), smoothstep(0.03, 0.24, dir.y));
                a = mix(a, st_sky, cs_storm);
            }
        }
        let w_eff = select(w, mix(w, 1.0, cs_storm), cl_cloud_sculpt_on() && cs_storm > 0.001);
        tdisc = T * w_eff;
        L = L + T * w_eff * sky_night_clear(a, dir.y, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w);
        T = T * (1.0 - w_eff);
        if (cl_cloud_sculpt_on() && skyu.cloud3.x > 0.0005 && cs_storm < 0.01) {
            // Seamless infinite-path closed-form exponential height fog over horizon sky (`09-bay-exp-fog`),
            // matching `dist < 1e8` sea/hills at `dir.y = 0` with zero horizon seam.
            let ef_sky = vol_exp_height_fog(dir, 40000.0, eye.y, a, cs_storm);
            L = ef_sky.rgb + ef_sky.a * L;
            T = T * ef_sky.a;
            tdisc = tdisc * ef_sky.a;
        }
    }
    if (god_rays) {
        // Add 300–900 m far sun shafts uniformly across geometry & sky pixels (already carrying
        // integrated Beer-Lambert transmittance from the eye, matching `rs_lit_fog`).
        L = L + far_shaft_L;
    }
    let before_glow = L;
    if (skyu.amb_top.w > 0.0) {
        let veil = select(1.0 - exp(-dist / 9000.0), 1.0, dist > 1e8);
        // x 0.4 over the ground and the water (the city's glow scattered in over the
        // bay drew it glowing brown, as bright as the horizon sky)
        let dn_g = select(0.0, smoothstep(0.45, 0.85, skyu.night.z) * (1.0 - clamp(skyu.atmo3.x * 2.0, 0.0, 1.0)) * (1.0 - smoothstep(-0.20, -0.10, skyu.atmo.y)), SF_PHOTOREAL);
        let glow_k = select(select(0.4, 1.0, dist > 1e8), select(mix(0.4, 0.14, dn_g), mix(1.0, 0.02, dn_g), dist > 1e8), SF_PHOTOREAL);
        L = L + sky_city_glow(dir, eye, skyu.amb_top.w) * veil * glow_k * mix(1.0, T, 0.5);
    }
    // (the city's skyglow is the clear sky's own light, over the sky alone)
    if (d <= 0.0 && dist > 1e8) {
        L = before_glow + sky_night_clear(L - before_glow, dir.y, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w);
    }
    if (SF_PHOTOREAL && d <= 0.0 && dist > 1e8) {
        // (`--photoreal`) Keep clear deep-night sky authentic obsidian-navy rather than bright slate-blue.
        // Preserve `T + tdisc == T_cloud` so `sky_resolve.wgsl::rs_soft_twi_cloud` never misclassifies
        // the darkened clear sky as a night cloud (`raw_cov_n`) and dissolves it back to full dome/glow.
        // Safe at `atmo.y < -0.12` because `sky_resolve.wgsl` gates solar disc/corona on `el_s > -0.015`.
        let dn_s = smoothstep(0.45, 0.85, skyu.night.z) * (1.0 - clamp(skyu.atmo3.x * 2.0, 0.0, 1.0)) * (1.0 - smoothstep(-0.20, -0.12, skyu.atmo.y));
        if (dn_s > 0.001) {
            let dark_w = 0.94 * dn_s;
            tdisc = clamp(tdisc + T * dark_w, 0.0, 1.0);
            T = T * (1.0 - dark_w);
        }
        // (`--photoreal`) Luminous neutral silver-white SF coastal overcast sky under dry daytime decks.
        let ov_sky = clamp(look.wx.x, 0.0, 1.0) * smoothstep(0.06, 0.22, skyu.atmo.y) * smoothstep(0.35, 0.80, skyu.cloud0.z) * (1.0 - cs_storm);
        if (ov_sky > 0.001) {
            let ll = lk_luma(L);
            L = mix(L, vec3<f32>(ll) * vec3<f32>(0.99, 1.00, 1.015), 0.42 * ov_sky) * mix(1.0, 1.62, ov_sky);
        }
    }
    // (`--weather-fx` / `--volumetric-clouds`) Physical sunshower rainbow: when rain falls while
    // direct sunlight breaks through (`--weather sun-rain`), water droplets disperse sunlight at
    // the antisolar Descartes angles (primary bow ~40.4-42.2 deg, inverted secondary ~50.5-52.7 deg)
    // with Alexander's dark band between them. Never appears under overcast storms or at night.
    if ((sky_weather_fx_on(skyu.cirrus) || vc_on) && sky_on(bits, SKY_RAIN) && skyu.wet.z > 0.5 && skyu.beam.x > 0.35 && skyu.atmo.y > 0.03 && dir.y > -0.02) {
        let sun_d = normalize(skyu.atmo.xyz);
        let cos_anti = clamp(dot(dir, -sun_d), -1.0, 1.0);
        let ang_deg = acos(cos_anti) * 57.29578;
        if (ang_deg > 34.0 && ang_deg < 56.5) {
            let p_r = exp(-pow((ang_deg - 42.20) / 0.80, 2.0));
            let p_g = exp(-pow((ang_deg - 41.30) / 0.80, 2.0));
            let p_b = exp(-pow((ang_deg - 40.40) / 0.80, 2.0));
            let s_r = exp(-pow((ang_deg - 50.55) / 1.15, 2.0));
            let s_g = exp(-pow((ang_deg - 51.60) / 1.15, 2.0));
            let s_b = exp(-pow((ang_deg - 52.65) / 1.15, 2.0));
            let sec_w = select(0.18, 0.20, vc_on);
            let prism_raw = vec3<f32>(p_r + sec_w * s_r, p_g + sec_w * s_g, p_b + sec_w * s_b);
            // Real droplets smear the solar disc (0.53 deg) and scatter white light inside the primary bow.
            let prism_luma = dot(prism_raw, vec3<f32>(0.2126, 0.7152, 0.0722));
            let prism = mix(vec3<f32>(prism_luma), prism_raw, select(0.66, 0.78, vc_on));
            let inner_glow = select(0.16, 0.19, vc_on) * smoothstep(41.6, 36.8, ang_deg) * smoothstep(34.0, 36.2, ang_deg);
            let rain_path = select(smoothstep(420.0, 2200.0, dist), 1.0, dist > 1e8);
            let curtain = 0.78 + 0.22 * sin(dir.x * 6.5 + dir.z * 5.0 + skyu.rain.w * 0.03);
            let bow_w = rain_path * curtain * smoothstep(0.35, 0.72, skyu.beam.x) * smoothstep(0.5, 3.0, skyu.wet.z) * smoothstep(0.03, 0.14, skyu.atmo.y) * smoothstep(-0.01, 0.05, dir.y);
            if (vc_on) {
                // Alexander's dark band (42.8..50.2 deg): fewer single/double internal reflections
                // reach the eye between the primary and secondary Descartes angles.
                let alex_band = smoothstep(42.3, 44.2, ang_deg) * (1.0 - smoothstep(48.8, 50.6, ang_deg));
                L = L * (1.0 - 0.10 * bow_w * alex_band);
            }
            // Tinted by atmospheric sun radiance so golden-hour sunshowers turn warm-gold,
            // and subdued softly over bright sunlit clouds so the arc glows naturally against rain sky.
            let bow_sun = cl_sun(120.0);
            let bow_gain = select(0.022, 0.038, vc_on);
            let bow_bg = select(mix(0.24, 1.0, T), mix(0.32, 1.0, T), vc_on);
            L = L + bow_sun * (prism + vec3<f32>(inner_glow)) * (bow_gain * bow_w) * bow_bg;
        }
    }
    // Temporal accumulation: this result blended (0.12) onto the last frame's
    // at the same world point (the sky by direction), where the last frame
    // saw the same depth; the march's per-frame jitter averages out.
    var res = vec4<f32>(max(L, vec3<f32>(0.0)), clamp(T, 0.0, 1.0));
    // no NaN or infinity into the history (black specks on cloud rims at a low sun).
    if (any(res != res) || any(abs(res) > vec4<f32>(1e5))) {
        res = vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    // the history is the reconstruction's (sky_recon.wgsl); a texel here is a
    // different pixel of its block each frame.
    if (skyu.taa.y > 0.5 && sc == 1) {
        let wp = select(eye + dir * dist, eye + dir * 1e5, d <= 0.0);
        let pc = skyu.prev_vp * vec4<f32>(wp, 1.0);
        if (pc.w > 1e-3) {
            let puv = vec2<f32>(pc.x / pc.w * 0.5 + 0.5, 0.5 - pc.y / pc.w * 0.5);
            if (all(puv >= vec2<f32>(0.0)) && all(puv <= vec2<f32>(1.0))) {
                let pd = vec2<i32>(textureDimensions(vol_prevz));
                let hz = textureLoad(vol_prevz, clamp(vec2<i32>(puv * vec2<f32>(pd)), vec2<i32>(0), pd - 1), 0).r;
                let same = select(hz >= 0.0 && abs(hz - dist) < 0.05 * dist + 1.0, hz < 0.0, d <= 0.0);
                if (same) {
                    let h = textureSampleLevel(vol_prev, vol_lin, puv, 0.0);
                    if (all(h == h)) {
                        // 0.2 -> 0.12 (the march's grain averaged over ~16 frames); an even
                        // average over the frames since a cut until then (`taa.y`).
                        res = mix(h, res, max(0.12, 1.0 / (skyu.taa.y + 1.0)));
                    }
                }
            }
        }
    }
    textureStore(vol_out, hp, res);
    // a sky texel stores -1 - the share of the sun's disc that reaches the eye.
    textureStore(vol_zout, hp, vec4<f32>(select(-1.0 - clamp(tdisc, 0.0, 1.0), dist, dist < 1e8)));
}

// ---- noise module (sky.rs compiles what follows as its own module) ----
// The cloud detail noise (64^3, once): R Perlin-Worley (value fBm remapped by
// Worley), G/B/A inverted Worley at 3, 6 and 12 cells (environment-ibl.js
// cloud noise: 64^3, the same layout).
@group(0) @binding(0) var noise_out: texture_storage_3d<rgba8unorm, write>;
@group(0) @binding(1) var noise_src: texture_3d<f32>;

// One mip of the noise: the mean of the 2 x 2 x 2 texels above it.
@compute @workgroup_size(4, 4, 4)
fn noise_down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(noise_out);
    if (any(gid >= n)) {
        return;
    }
    var acc = vec4<f32>(0.0);
    for (var k = 0u; k < 8u; k = k + 1u) {
        let o = vec3<u32>(k & 1u, (k >> 1u) & 1u, (k >> 2u) & 1u);
        acc = acc + textureLoad(noise_src, vec3<i32>(gid * 2u + o), 0);
    }
    textureStore(noise_out, vec3<i32>(gid), acc / 8.0);
}

fn nz_hash3(p: vec3<i32>) -> vec3<f32> {
    let q = vec3<u32>(p) * vec3<u32>(1597334673u, 3812015801u, 2798796415u);
    let n = (q.x ^ q.y ^ q.z) * 1597334673u;
    let a = vec3<u32>(n, n * 16807u, n * 48271u);
    return vec3<f32>(a) / 4294967296.0;
}

fn nz_worley(p: vec3<f32>, cells: i32) -> f32 {
    let q = p * f32(cells);
    let i = vec3<i32>(floor(q));
    let f = fract(q);
    var best = 1e9;
    for (var z = -1; z <= 1; z = z + 1) {
        for (var y = -1; y <= 1; y = y + 1) {
            for (var x = -1; x <= 1; x = x + 1) {
                let o = vec3<i32>(x, y, z);
                let c = i + o;
                let w = ((c % cells) + cells) % cells;
                let fp = vec3<f32>(o) + nz_hash3(w) - f;
                best = min(best, dot(fp, fp));
            }
        }
    }
    return clamp(1.0 - sqrt(best), 0.0, 1.0);
}

fn nz_value(p: vec3<f32>, period: i32) -> f32 {
    let q = p * f32(period);
    let i = vec3<i32>(floor(q));
    let f = fract(q);
    let u = f * f * (3.0 - 2.0 * f);
    var acc = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let o = vec3<i32>(k & 1, (k >> 1) & 1, (k >> 2) & 1);
        let c = (((i + o) % period) + period) % period;
        let w = select(1.0 - u.x, u.x, o.x == 1) * select(1.0 - u.y, u.y, o.y == 1) * select(1.0 - u.z, u.z, o.z == 1);
        acc = acc + w * nz_hash3(c + vec3<i32>(17, 31, 7)).x;
    }
    return acc;
}

@compute @workgroup_size(4, 4, 4)
fn noise_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(noise_out);
    if (any(gid >= n)) {
        return;
    }
    let p = (vec3<f32>(gid) + 0.5) / vec3<f32>(n);
    var v = 0.0;
    var a = 1.0;
    var norm = 0.0;
    var per = 4;
    for (var o = 0; o < 4; o = o + 1) {
        v = v + a * nz_value(p, per);
        norm = norm + a;
        a = a * 0.52;
        per = per * 2;
    }
    v = v / norm;
    let w3 = nz_worley(p, 3);
    let w6 = nz_worley(p, 6);
    let w12 = nz_worley(p, 12);
    let wf = 0.625 * w3 + 0.25 * w6 + 0.125 * w12;
    // Perlin-Worley: the value fBm remapped by the Worley fBm.
    let pw = clamp((v - (1.0 - wf)) / max(1.0 - (1.0 - wf), 1e-3), 0.0, 1.0) * 0.5 + v * 0.5;
    textureStore(noise_out, vec3<i32>(gid), vec4<f32>(pw, w3, w6, w12));
}
