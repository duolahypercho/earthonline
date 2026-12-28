// sf:NIGHT_SKY+
// (`--night-sky`) The clear night sky from its sources, in the lamps' units (cd/m2 x
// `skyu.bloom_w2.z`): the natural sky, the moon's light scattered by the air, and the city's
// light scattered back by the air over it. No tint, no floor. Appended only with the switch
// (sky.rs `night_sky_wgsl`) to the passes that declare `skyu` and draw the sky: the dome
// (look_sky.wgsl), the probes' sky (probe_sky.wgsl) and the volume (sky_volume.wgsl). The
// uniform's `glow_c`, `glow_l` are declared with it (sky.rs `night_sky_common`). The CPU mirror,
// with every constant's source: eo-sky night_sky.rs.

/// The natural moonless zenith: 174 ucd/m2 = 22.0 mag/arcsec2 (Falchi et al. 2016, Sci. Adv. 2:e1600377).
const NS_NATURAL_CD: f32 = 1.74e-4;
/// (R / (R + 87 km))^2: the airglow layer's van Rhijn rise (eo-look sky.rs `airglow_layer_k2`), held under 4 x.
const NS_AIRGLOW_K2: f32 = 0.97324;
const NS_AIRGLOW_MAX: f32 = 4.0;
/// The moon's colour (eo-sky moon.rs `COLOR`).
const NS_MOON_COLOR: vec3<f32> = vec3<f32>(0.94, 0.95, 1.0);
/// Walker 1977 (PASP 89:405): a city's sky glow falls as distance^-2.5.
const NS_WALKER: f32 = 2.5;

/// 1 at astronomical night under a clear sky, 0 by day: where the atmosphere tables hand the sky to
/// the dome (sky.rs `atmo2.y`: the sun between 9 and 16 degrees under the horizon).
fn ns_weight() -> f32 {
    return (1.0 - smoothstep(-0.2756, -0.1564, skyu.atmo.y)) * clamp(1.0 - skyu.cloud0.z, 0.0, 1.0);
}

/// The medium's vertical optical depth per channel, as the tables integrate it: Rayleigh, and the
/// aerosol's scattering and absorption.
fn ns_tau_r() -> vec3<f32> {
    return skyu.atmo_r.rgb * skyu.atmo_r.w;
}
fn ns_tau_a() -> vec3<f32> {
    return (skyu.atmo_m.x + skyu.atmo_m.y) * skyu.atmo_m.z * skyu.atmo_s.rgb;
}

/// Kasten and Young 1989 relative air mass at an elevation's sine (eo-look rig.rs `direct_beam_transmittance`).
fn ns_airmass(sin_el: f32) -> f32 {
    let s = clamp(sin_el, 0.0, 1.0);
    return 1.0 / (s + 0.50572 * pow(degrees(asin(s)) + 6.07995, -1.6364));
}

/// The natural sky: the airglow and the starlight behind it.
fn ns_natural(d: vec3<f32>) -> vec3<f32> {
    let s = max(d.y, 0.0);
    let rise = min(NS_AIRGLOW_MAX, inverseSqrt(max(1.0 - NS_AIRGLOW_K2 * (1.0 - s * s), 1e-6)));
    return vec3<f32>(NS_NATURAL_CD * rise * skyu.bloom_w2.z) * (1.0 - look.sources.x);
}

/// The moon's light scattered by the air: Krisciunas and Schaefer 1991 (PASP 103:1033) eqs. 3 and
/// 15-21 for its V luminance; its colour from the medium's own Rayleigh and aerosol lobes, the view
/// path's saturation and the moon's beam, per channel.
fn ns_moonlit(d: vec3<f32>) -> vec3<f32> {
    let m = skyu.moon.xyz;
    if (m.y <= 0.0 || d.y <= 0.0) {
        return vec3<f32>(0.0);
    }
    // the phase angle (deg) from the lit fraction
    let alpha = degrees(acos(clamp(2.0 * skyu.stars.z - 1.0, -1.0, 1.0)));
    let a2 = alpha * alpha;
    let i_star = pow(10.0, -0.4 * (3.84 + 0.026 * alpha + 4e-9 * a2 * a2));
    let c = clamp(dot(d, m), -1.0, 1.0);
    let f_r = 229086.8 * (1.06 + c * c);
    let f_m = pow(10.0, 6.15 - degrees(acos(c)) / 40.0);
    let tau_r = ns_tau_r();
    let tau_a = ns_tau_a();
    let tau = tau_r + tau_a;
    // the medium's V extinction (mag per air mass)
    let k_v = 1.086 * tau.g;
    let x_d = inverseSqrt(1.0 - 0.96 * (1.0 - d.y * d.y));
    let x_m = inverseSqrt(1.0 - 0.96 * (1.0 - m.y * m.y));
    // nanolamberts, then cd/m2 (1 nL = 3.1831e-6 cd/m2)
    let l_v = (f_r + f_m) * i_star * pow(10.0, -0.4 * k_v * x_m) * (1.0 - pow(10.0, -0.4 * k_v * x_d)) * 3.1831e-6;
    let lobes = (f_r * tau_r / max(tau_r.g, 1e-6) + f_m * tau_a / max(tau_a.g, 1e-6)) / (f_r + f_m);
    let col = NS_MOON_COLOR * lobes * ((1.0 - exp(-tau * ns_airmass(d.y))) / max(tau, vec3<f32>(1e-6))) * exp(-tau * ns_airmass(m.y));
    return (col * (l_v * skyu.bloom_w2.z / max(lk_luma(col), 1e-9))) * (1.0 - look.sources.x);
}

/// The city's zenith glow over a ground point, over its value at the lamps' centre (`glow_c`: the
/// inventory's flux-weighted centre and RMS radius): Walker's law far out. (The joining form has
/// no reference.)
fn ns_city_zenith(p: vec2<f32>) -> f32 {
    let q = (p - skyu.glow_c.xy) / max(skyu.glow_c.z, 1.0);
    return pow(1.0 + dot(q, q), -0.5 * NS_WALKER);
}

/// The city's light scattered toward the eye along `d`, up to `dist` (m; a sky ray: 1e9): single
/// scattering along the ray, four taps at equal shares of the ray's scattered light, each lit as
/// the zenith over it is; the taps' heights by the aerosol's layer. `glow_l`: the zenith over the
/// centre in the lamps' units.
fn ns_city(d: vec3<f32>, eye: vec3<f32>, dist: f32) -> vec3<f32> {
    if (skyu.glow_c.w <= 0.0) {
        return vec3<f32>(0.0);
    }
    let up = normalize(vec3<f32>(d.x, max(d.y, 1e-4), d.z));
    let x = ns_airmass(up.y);
    let h_a = max(skyu.atmo_m.z, 0.05) * 1000.0;
    let h_r = max(skyu.atmo_r.w, 0.05) * 1000.0;
    let tau_r = ns_tau_r();
    let tau_a = ns_tau_a();
    let tau = tau_r + tau_a;
    // the optical depth in front of the surface, per layer
    let depth = (tau_a * (1.0 - exp(-dist / (h_a * x))) + tau_r * (1.0 - exp(-dist / (h_r * x)))) * x;
    let hz = up.xz / max(length(up.xz), 1e-6);
    let slope = sqrt(max(x * x - 1.0, 0.0));
    let full = 1.0 - exp(-depth.g);
    let t_all = max(tau.g * x, 1e-6);
    var acc = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let t = -log(1.0 - (f32(i) + 0.5) * 0.25 * full);
        let f_t = min(t / t_all, 0.999);
        acc = acc + ns_city_zenith(eye.xz + hz * (-h_a * log(1.0 - f_t) * slope));
    }
    let seen = (vec3<f32>(1.0) - exp(-depth)) / max(vec3<f32>(1.0) - exp(-tau), vec3<f32>(1e-6));
    return skyu.glow_l.rgb * (acc * 0.25) * seen;
}
// sf:end
