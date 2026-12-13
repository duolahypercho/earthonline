// the atmosphere from precomputed tables (Hillaire 2020, "A
// Scalable and Production Ready Sky and Atmosphere Rendering Technique", after
// Bruneton and Neyret 2008): a spherical planet (R 6360 km, top 6460 km) with
// Rayleigh scattering (5.802, 13.558, 33.1) e-3 / km, scale height 8 km; Mie
// (aerosol) scattering 3.996e-3 and absorption 4.4e-3 / km, scale height 1.2
// km, g 0.8 (the medium the tables use is the uniform's, `at_medium_of`); ozone
// absorption (0.650, 1.881, 0.085) e-3 / km in a 30 km tent about 25 km. Three
// tables, all compute: the transmittance to the top of the atmosphere (256 x 64,
// the Bruneton (r, mu) mapping), the multiple-scattering transfer (32 x 32, the
// second order and its geometric series, isotropic), and the sky seen from the
// eye (192 x 108, azimuth about the sun x elevation, dense near the horizon).
// The planet's shadow, the twilight, the Earth's shadow band, the afterglow and
// the reddened sun come out of the integration. Radiance per unit solar
// illuminance; the volume pass scales it to the look's units.
// The sampling helpers here use no uniform: they are appended to every
// module (look.rs `look_common_source`), so any pass that binds the sky-view
// and transmittance tables can read the sky (`at_sky`, `at_sun`). The medium
// and the table passes are in sky_atmo_luts.wgsl.

const AT_R: f32 = 6360.0;
const AT_TOP: f32 = 6460.0;
const AT_RAY: vec3<f32> = vec3<f32>(5.802e-3, 13.558e-3, 33.1e-3);
const AT_DAY_OPTICS: f32 = 0.0;
const AT_MIE_S: f32 = 3.996e-3;
const AT_MIE_A: f32 = 4.40e-3;
// the red channel's ozone is the Chappuis band averaged over the
// sRGB red primary's 580-700 nm (it peaks at 603 nm), not its 680 nm value
// alone (0.650e-3): with it the twilight zenith kept its red, went
// magenta-violet, and was greyed into lavender; ozone is what keeps a blue
// hour blue.
// 1.45e-3 for red (1.70 with grey aerosol it starved the low sky of red;
// the aerosol's own colour, `AT_MIE_ANG`, now reddens the sun and the horizon; at 1.0
// the blue-hour zenith went violet again).
// 1.881e-3, the green's: the blue-hour zenith had red at or above green (lavender)
const AT_OZONE: vec3<f32> = vec3<f32>(1.881e-3, 1.881e-3, 0.085e-3);
const AT_MIE_ANG: vec3<f32> = vec3<f32>(0.76, 1.0, 1.34);
const AT_PI: f32 = 3.14159265;
const AT_SUN_SR: f32 = 6.80e-5;

// Project the solar disk into half-vector space, dOmega_h = dOmega_l / (4 V.H).
// A circular disk convolved with the GGX slope distribution has a central
// peak of 1 / (pi * alpha^2 + disk area). Fit that peak for direct light
// only. An environment reflection already contains its own angular extent.
fn at_solar_roughness(roughness: f32, view_light: f32) -> f32 {
    let vh = sqrt(max(0.0025, 0.5 * (1.0 + view_light)));
    let alpha = roughness * roughness;
    return sqrt(sqrt(min(1.0, alpha * alpha + AT_SUN_SR / (4.0 * AT_PI * vh))));
}

struct AtMedium {
    scat: vec3<f32>,
    ext: vec3<f32>,
    ray: vec3<f32>,
    mie: vec3<f32>,
};

/// the medium at a height (km) for an aerosol `m` (x scattering, y absorption per km
/// at the ground, 550 nm; z scale height km) and spectral factor `sp.rgb`, Rayleigh
/// scattering `ray.rgb` at sea level (scale height `ray.w` km) and ozone's peak
/// absorption `oz.rgb` (sky.rs `atmo_m`, `atmo_s`, `atmo_r`, `atmo_o`: eo-look
/// `atmosphere`; the constants above with `--no-phys-sky`).
fn at_medium_of(h: f32, m: vec4<f32>, sp: vec4<f32>, ray: vec4<f32>, oz: vec4<f32>) -> AtMedium {
    let hh = max(h, 0.0);
    let dr = exp(-hh / max(ray.w, 0.5));
    let dm = exp(-hh / max(m.z, 0.05));
    let doz = max(0.0, 1.0 - abs(hh - 25.0) / 15.0);
    var o: AtMedium;
    o.ray = ray.rgb * dr;
    o.mie = m.x * dm * sp.rgb;
    o.scat = o.ray + o.mie;
    o.ext = o.ray + (m.x + m.y) * dm * sp.rgb + oz.rgb * doz;
    return o;
}

/// the three-channel model's chroma correction (eo-look `atmosphere::RGB_CHROMA`): the
/// colour `k` of the way from its luminance, by weight `w` (the physical daylight's).
const AT_RGB_CHROMA: f32 = 0.8;

fn at_spectral(c: vec3<f32>, w: f32) -> vec3<f32> {
    let l = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    var out = mix(c, vec3<f32>(l) + (c - vec3<f32>(l)) * AT_RGB_CHROMA, w);
    if (AT_DAY_OPTICS > 0.5 && w > 0.001) {
        // (`--dolores-optics`) Crisp sunlit California sky & airy pale-cyan coastal horizon
        // balance on daytime physical sky (`w = 1` by day, `0` at night/twilight). Kept
        // luminance-conservative (<= 1.12x) so `vol_atmo_sky`'s 1.25x horizon cap stays
        // seamless while `look.rs`'s `sun_toa` lift brings the full sky & horizon up together.
        let ol = max(dot(out, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-5);
        let blue_sky = smoothstep(1.04, 1.48, out.b / max(out.r, 1e-5));
        let hor_w = smoothstep(2.75, 1.32, out.b / max(out.r, 1e-5)) * blue_sky;
        let azure = out * mix(vec3<f32>(0.95, 1.06, 1.09), vec3<f32>(1.04, 1.09, 1.05), hor_w);
        let cyan_veil = mix(vec3<f32>(0.80, 0.97, 1.19), vec3<f32>(0.94, 1.02, 1.10), hor_w);
        let lifted = mix(azure, vec3<f32>(ol) * cyan_veil, 0.14 + 0.28 * hor_w);
        out = mix(out, lifted * (1.0 + 0.14 * hor_w), w * blue_sky);
    }
    return out;
}

/// Distance along a ray from radius r (cosine mu to the zenith) to a sphere of radius rs; negative if missed.
fn at_sphere(r: f32, mu: f32, rs: f32) -> f32 {
    let b = r * mu;
    let c = r * r - rs * rs;
    let disc = b * b - c;
    if (disc < 0.0) {
        return -1.0;
    }
    let s = sqrt(disc);
    let t0 = -b - s;
    let t1 = -b + s;
    if (t0 > 0.0) {
        return t0;
    }
    return t1;
}

fn at_ground_hit(r: f32, mu: f32) -> bool {
    return mu < 0.0 && r * r * (mu * mu - 1.0) + AT_R * AT_R >= 0.0;
}

fn at_trans_uv(r: f32, mu: f32) -> vec2<f32> {
    let hh = sqrt(AT_TOP * AT_TOP - AT_R * AT_R);
    let rho = sqrt(max(r * r - AT_R * AT_R, 0.0));
    let disc = r * r * (mu * mu - 1.0) + AT_TOP * AT_TOP;
    let d = max(0.0, -r * mu + sqrt(max(disc, 0.0)));
    let d_min = AT_TOP - r;
    let d_max = rho + hh;
    return vec2<f32>((d - d_min) / max(d_max - d_min, 1e-4), rho / hh);
}

fn at_rayleigh_phase(c: f32) -> f32 {
    return 3.0 / (16.0 * AT_PI) * (1.0 + c * c);
}

fn at_mie_phase(c: f32) -> f32 {
    // 0.75 Cornette-Shanks g 0.7 + 0.25 Henyey-Greenstein g 0.95 (the
    // aerosol's diffraction peak). Cornette-Shanks g 0.8 alone was flat within
    // ~15 deg of the sun (x1.4 from 3 to 10 deg): a clipped glare 20 deg across
    // round a low sun with no compact aureole and no disc standing out of it.
    // 0.55 Cornette-Shanks g 0.6 + 0.45 HG g 0.93 (0.75 CS 0.7 + 0.25 HG 0.95):
    // the broad lobe drew the clipped glare plateau 10-20 deg round a low sun; most of
    // the aerosol's forward light is in its first few degrees, which falls off steeply.
    let g = 0.6;
    let k = 3.0 / (8.0 * AT_PI) * (1.0 - g * g) / (2.0 + g * g);
    let cs = k * (1.0 + c * c) / pow(max(1.0 + g * g - 2.0 * g * c, 1e-4), 1.5);
    let h = 0.93;
    let hg = (1.0 - h * h) / (4.0 * AT_PI * pow(max(1.0 + h * h - 2.0 * h * c, 1e-5), 1.5));
    return 0.55 * cs + 0.45 * hg;
}

/// (`--cloud-sculpt`) Clean coastal maritime aerosol phase (strictly normalized over 4 pi):
/// compact forward diffraction peak (`g = 0.958`) for a tight luminous solar aureole +
/// restrained mid-angle lobe (`g = 0.78`) + soft wide background (`CS g = 0.25`), eliminating
/// the wide milky beige/peach glare skirt across golden-hour and sunset skies.
fn at_mie_phase_cs(c: f32) -> f32 {
    let h1 = 0.958;
    let hg1 = (1.0 - h1 * h1) / (4.0 * AT_PI * pow(max(1.0 + h1 * h1 - 2.0 * h1 * c, 1e-5), 1.5));
    let h2 = 0.78;
    let hg2 = (1.0 - h2 * h2) / (4.0 * AT_PI * pow(max(1.0 + h2 * h2 - 2.0 * h2 * c, 1e-4), 1.5));
    let g3 = 0.25;
    let k3 = 3.0 / (8.0 * AT_PI) * (1.0 - g3 * g3) / (2.0 + g3 * g3);
    let cs3 = k3 * (1.0 + c * c) / pow(max(1.0 + g3 * g3 - 2.0 * g3 * c, 1e-4), 1.5);
    return 0.28 * hg1 + 0.54 * hg2 + 0.18 * cs3;
}

/// The sky table's (u, v) for a view direction: u the azimuth about the sun
/// (0.5 toward it), v the elevation, square-root dense at the horizon.
fn at_view_uv(d: vec3<f32>, sun: vec3<f32>) -> vec2<f32> {
    let el = asin(clamp(d.y, -1.0, 1.0));
    let v = 0.5 + 0.5 * sign(el) * sqrt(abs(el) / (0.5 * AT_PI));
    let a = atan2(d.z, d.x) - atan2(sun.z, sun.x);
    var u = a / (2.0 * AT_PI) + 0.5;
    u = u - floor(u);
    return vec2<f32>(u, v);
}

// The sky and its reflection sample the same direction and use the same
// sky-view table. Limit the low aerosol peak against the sky at four degrees
// in this azimuth, keeping the incident colour ratios.
fn at_horizon_limit(c: vec3f, elevation: f32, reference_luma: f32) -> vec3f {
    let luma = dot(c, vec3f(0.2126, 0.7152, 0.0722));
    let cap = 1.25 * reference_luma;
    if (luma > cap) {
        return c * mix(cap / luma, 1.0, smoothstep(0.035, 0.0698, elevation));
    }
    return c;
}

fn at_day_color(incident: vec3f, elevation: f32, sun_y: f32, veil: f32, cover: f32, photoreal: bool) -> vec3f {
    // Rebalance green-led twilight toward a warm neutral at the same luminance.
    var c = incident;
    let lc = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
    let gex = clamp((c.g - max(c.r, c.b)) / max(c.g, 1e-6) * 12.0, 0.0, 0.9);
    c = mix(c, lc * vec3<f32>(1.08, 0.99, 0.86), gex);
    if (photoreal) {
        // (`--photoreal`) Natural California coastal Rayleigh sky: keep clear midday sky crisp
        // without pale cyan washout, while moderating zenith saturation into coastal
        // blue-slate under partly-cloudy coastal cumulus.
        let clear_day = smoothstep(0.35, 0.65, sun_y) * (1.0 - clamp(veil * 4.0, 0.0, 1.0)) * smoothstep(0.03, 0.26, elevation);
        if (clear_day > 0.001) {
            let cu_cov = clamp(cover, 0.0, 1.0);
            let cu_k = smoothstep(0.15, 0.65, cu_cov);
            let l_sky = dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
            let c_cob = c * mix(vec3<f32>(0.68, 0.95, 1.26), vec3<f32>(0.84, 0.96, 1.12), cu_k);
            let l_cob = max(dot(c_cob, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-6);
            let c_deep = c_cob * ((l_sky * mix(0.73, 0.86, cu_k)) / l_cob);
            c = mix(c, c_deep, clear_day * mix(0.78, 0.56, cu_k));
        }
    }
    return c;
}

fn at_view_color(table: texture_2d<f32>, samp: sampler, incident: vec3f, d: vec3f, sun: vec3f,
                 gain: vec3f, veil: f32, cover: f32, photoreal: bool) -> vec3f {
    var c = incident;
    if (d.y > -0.02 && d.y < 0.0698) {
        let hd4 = sqrt(max(1.0 - d.y * d.y, 1e-6));
        let d4 = vec3<f32>(d.x / hd4 * 0.99756, 0.0698, d.z / hd4 * 0.99756);
        let l4 = dot(textureSampleLevel(table, samp, at_view_uv(d4, sun), 0.0).rgb * gain, vec3<f32>(0.2126, 0.7152, 0.0722));
        c = at_horizon_limit(c, d.y, l4);
    }
    return at_day_color(c, d.y, sun.y, veil, cover, photoreal);
}

fn at_view_dir(uv: vec2<f32>, sun: vec3<f32>) -> vec3<f32> {
    let c = uv.y * 2.0 - 1.0;
    let el = sign(c) * c * c * 0.5 * AT_PI;
    let a = (uv.x - 0.5) * 2.0 * AT_PI + atan2(sun.z, sun.x);
    return vec3<f32>(cos(el) * cos(a), sin(el), cos(el) * sin(a));
}

/// the sky's radiance along a direction from the sky-view table
/// (`tv`, with a clamped linear sampler `s`), in the look's units: the table
/// scaled so its zenith has the luminance `zenith_luma` (the look's own zenith,
/// `lk_luma(look.dome_zenith.xyz)`, which the exposure was made against).
/// `sun`: toward the sun (`look.sun.xyz`).
fn at_sky(tv: texture_2d<f32>, s: sampler, d: vec3<f32>, sun: vec3<f32>, zenith_luma: f32) -> vec3<f32> {
    let z = textureSampleLevel(tv, s, at_view_uv(vec3<f32>(0.0, 1.0, 0.0), sun), 0.0).rgb;
    let g = zenith_luma / max(dot(z, vec3<f32>(0.2126, 0.7152, 0.0722)), 1e-9);
    return textureSampleLevel(tv, s, at_view_uv(d, sun), 0.0).rgb * g;
}

/// the sun's transmittance from space to a height (m) through the
/// transmittance table (`tt`), zero where the planet hides it.
fn at_sun(tt: texture_2d<f32>, s: sampler, h_m: f32, sun_y: f32) -> vec3<f32> {
    let r = AT_R + max(h_m, 1.0) * 0.001;
    if (at_ground_hit(r, sun_y)) {
        return vec3<f32>(0.0);
    }
    return textureSampleLevel(tt, s, at_trans_uv(r, sun_y), 0.0).rgb;
}

/// (`--sky-fit`) The CIE standard general sky's relative luminance (eo-look
/// `atmosphere::cie_sky_relative`, ISO 15469:2004): L / L_zenith at zenith angle
/// `z`, `chi` from the sun, the sun at zenith angle `zs`, gradation (a, b), indicatrix (c, d, e).
fn at_cie_rel(z: f32, chi: f32, zs: f32, a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    let phi_z = 1.0 + a * exp(b / max(cos(z), 1e-6));
    let phi_0 = 1.0 + a * exp(b);
    let half_pi = 1.5707964;
    let f_x = 1.0 + c * (exp(d * chi) - exp(d * half_pi)) + e * cos(chi) * cos(chi);
    let f_s = 1.0 + c * (exp(d * zs) - exp(d * half_pi)) + e * cos(zs) * cos(zs);
    return f_x * phi_z / (f_s * phi_0);
}

/// (`--sky-fit`) eo-look `atmosphere::cie_clear_fit_gain`: the gain that puts a sky
/// luminance `m_rel` (over the zenith's) along `dir` inside the span of the CIE clear
/// skies 11-13, off inside one scanner aperture (11 deg) of the sun, whole by 22 deg, and
/// ramped in over the sun's first 5 deg; under the horizon the horizon's.
fn at_cie_clear_gain(m_rel: f32, dir: vec3<f32>, sun: vec3<f32>) -> f32 {
    let deg = 0.017453292;
    let sun_el = asin(clamp(sun.y, -1.0, 1.0));
    let w_sun = clamp(sun_el / (5.0 * deg), 0.0, 1.0);
    if (w_sun <= 0.0 || !(m_rel > 0.0)) {
        return 1.0;
    }
    var d = dir;
    if (dir.y < 0.0) {
        d = vec3<f32>(dir.x, 0.0, dir.z) / max(length(dir.xz), 1e-6);
    }
    let chi = acos(clamp(dot(d, sun), -1.0, 1.0));
    let w = w_sun * smoothstep(11.0 * deg, 22.0 * deg, chi);
    if (w <= 0.0) {
        return 1.0;
    }
    let z = acos(clamp(d.y, -1.0, 1.0));
    let zs = 0.5 * AT_PI - sun_el;
    let c11 = at_cie_rel(z, chi, zs, -1.0, -0.55, 10.0, -3.0, 0.45);
    let c12 = at_cie_rel(z, chi, zs, -1.0, -0.32, 10.0, -3.0, 0.45);
    let c13 = at_cie_rel(z, chi, zs, -1.0, -0.32, 16.0, -3.0, 0.30);
    let lo = min(c11, min(c12, c13));
    let hi = max(c11, max(c12, c13));
    let held = clamp(m_rel, lo, max(hi, lo));
    return mix(1.0, held / m_rel, w);
}
