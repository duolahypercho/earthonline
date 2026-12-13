// the atmosphere tables' compute passes (appended after
// sky_common.wgsl + sky_atmo.wgsl). Binding 0 the sky uniform, 1 the table
// written, 2-3 the transmittance and multiple-scattering tables read, 4 a
// clamped linear sampler; one bind group per pass.

@group(0) @binding(0) var<uniform> skyu: Sky;
@group(0) @binding(1) var at_out: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var at_trans: texture_2d<f32>;
@group(0) @binding(3) var at_ms: texture_2d<f32>;
@group(0) @binding(4) var at_lin: sampler;
// the aerial-perspective volume's two tables (its pass only; the others bind 1 x 1 x 1 placeholders)
@group(0) @binding(5) var at_ap_in: texture_storage_3d<rgba16float, write>;
@group(0) @binding(6) var at_ap_tr: texture_storage_3d<rgba16float, write>;

// the medium at a height (km): the aerosol's scattering, absorption, scale height
// and spectral factor from the uniform (`atmo_m`, `atmo_s`: eo-look `atmosphere`, the
// clear coastal air with the physical daylight, else the standard aerosol x the haze).
// The coastal aerosol scatters and absorbs more of the blue than the red (the
// Angstrom factor): grey aerosol over a reddened sun mixed with the Rayleigh blue
// into an olive-khaki low sky at golden hour.
/// (`--cloud-sculpt`) Carried in `skyu.cirrus.z` (`3.0` or `4.0` when on, `<= 2.0` when off).
fn at_cloud_sculpt_on() -> bool {
    return skyu.cirrus.z > 2.5;
}

/// (`--cloud-sculpt`) Clean coastal-air weight (`0..1`): full on physical coastal daylight and
/// sunset (`atmo_m.x >= 0.042`), zero on legacy/storm/night tables (`atmo_m.x <= 0.012`),
/// depending strictly on `skyu.atmo_m` (part of `sky.rs`'s `atmo_medium` LUT rebuild key).
fn at_cs_clean_w() -> f32 {
    return select(0.0, smoothstep(0.012, 0.042, skyu.atmo_m.x), at_cloud_sculpt_on());
}

/// (`--cloud-sculpt`) Homogeneous broadband CIE coastal sky calibration applied identically to
/// `at_view_main` and `at_ap_main` so sky dome, `cl_sky_light()`, Bay reflections, and horizon
/// aerial perspective stay 1:1 unified:
///  * Midday & afternoon: compensates 3-band `[680, 550, 440]` nm + `at_spectral(0.8)`
///    desaturation and clean-aerosol luminance drop for luminous California coastal cerulean-azure
///    tapering smoothly to crisp pale cyan-ivory at the horizon.
///  * Golden hour & sunset: purifies upper/off-sun dome into clean velvety cobalt/twilight-indigo
///    (eliminating olive-brown wash) and cleans the low sunward band into warm golden-apricot/coral.
fn at_cs_grade(c_in: vec3<f32>, dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let cw = at_cs_clean_w();
    if (cw <= 0.001) {
        return c_in;
    }
    var c = c_in;
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    let el = max(dir.y, 0.0);
    let cth = clamp(dot(dir, sun), -1.0, 1.0);
    // Positive low-sun golden-hour envelope (`sun_alt ~ 5..15 deg`, strictly `lo < hi` smoothsteps
    // for Apple Metal compliance; full on `02`, strictly `0` on midday `01`/`04`/`05`, `03`, and sunset `08`).
    let gold_w = smoothstep(0.04, 0.11, sun.y) * (1.0 - smoothstep(0.20, 0.27, sun.y)) * cw;

    // (1) Daytime luminous coastal cerulean-azure & pale cyan-ivory horizon.
    let day_w = smoothstep(0.08, 0.42, sun.y) * cw;
    if (day_w > 0.001) {
        let el_up = smoothstep(0.02, 0.34, el);
        let blue_w = smoothstep(1.04, 1.80, c.b / max(c.r, 1e-6));
        let gain_col = mix(vec3<f32>(0.93, 1.02, 1.06), vec3<f32>(0.70, 1.04, 1.18), el_up);
        let c_cer = c * mix(vec3<f32>(1.0), gain_col, blue_w);
        let l0 = dot(c, lw);
        let l1 = max(dot(c_cer, lw), 1e-9);
        let sun_hold = 1.0 - gold_w * smoothstep(0.66, 0.94, cth);
        let lum_lift = mix(1.0, mix(1.08, 1.28, el_up), sun_hold);
        let c_day = c_cer * ((l0 * lum_lift) / l1);
        c = mix(c, c_day, day_w);
    }

    // (2) Positive low-sun golden hour (`02`): confine warm golden glow tightly within ~12-18 deg
    // of the sun and along the low horizon, restrain the broad khaki-beige Mie glare skirt below
    // filmic shoulder whitening, and recover crisp cool coastal sky blue by 20-30 deg off-sun.
    if (gold_w > 0.001) {
        let l0 = dot(c, lw);
        let g_ex = max(c.g - max(c.r, c.b) * 0.94, 0.0);
        let c_clean = max(c + vec3<f32>(0.24, -0.34, 0.12) * (g_ex * gold_w), vec3<f32>(0.0));
        let off_sun_g = 1.0 - smoothstep(0.895, 0.978, cth);
        let el_g = smoothstep(0.05, 0.20, el);
        let de_beige = 1.0 - smoothstep(1.20, 2.55, c_clean.b / max(c_clean.r, 1e-6));
        let blue_rec = gold_w * off_sun_g * el_g * de_beige;
        let c_blue = c_clean * mix(vec3<f32>(1.0), vec3<f32>(0.54, 0.90, 1.48), blue_rec);
        let core_warm = gold_w * smoothstep(0.92, 0.985, cth) * (1.0 - smoothstep(0.02, 0.24, el));
        let c_gold = c_blue * mix(vec3<f32>(1.0), vec3<f32>(1.04, 0.97, 0.90), core_warm);
        let l1 = max(dot(c_gold, lw), 1e-9);
        let glare_mask = smoothstep(0.68, 0.95, cth);
        let glare_cut = mix(1.0, mix(0.78, 0.58, smoothstep(0.02, 0.14, el)), glare_mask * gold_w);
        c = c_gold * ((l0 * glare_cut) / l1);
    }

    // (3) Sunset & twilight purification: velvety cobalt/indigo upper dome + clean warm
    // golden-apricot / coral horizon band with narrowed horizontal spread over distant hills.
    let low_sun_w = smoothstep(0.24, 0.04, sun.y) * smoothstep(-0.14, -0.01, sun.y) * cw;
    let twi_gate = 1.0 - smoothstep(0.05, 0.12, sun.y);
    if (low_sun_w * twi_gate > 0.001) {
        let c_pre_twi = c;
        let l0 = dot(c, lw);
        let twi_up = smoothstep(0.06, 0.30, el);
        let away_sun = smoothstep(0.96, 0.72, cth);
        let cobalt_w = low_sun_w * clamp(max(twi_up * (0.45 + 0.55 * away_sun), away_sun * smoothstep(0.02, 0.14, el)), 0.0, 1.0);
        let c_cob = c * mix(vec3<f32>(1.0), vec3<f32>(0.74, 0.90, 1.26), cobalt_w);
        let hor_sun = low_sun_w * smoothstep(0.22, 0.01, abs(dir.y)) * smoothstep(0.66, 0.96, cth);
        let c_pur = c_cob * mix(vec3<f32>(1.0), vec3<f32>(1.06, 0.94, 0.95), hor_sun);
        let l1 = max(dot(c_pur, lw), 1e-9);
        let twi_lift = 1.0 + 0.14 * cobalt_w * smoothstep(0.14, 0.01, sun.y);
        let twi_wing = smoothstep(0.08, 0.01, sun.y) * smoothstep(-0.04, 0.005, sun.y)
            * smoothstep(0.14, 0.0, abs(dir.y))
            * smoothstep(0.985, 0.90, cth) * smoothstep(0.55, 0.88, cth);
        let wing_cut = mix(1.0, 0.84, twi_wing * cw);
        c = mix(c_pre_twi, c_pur * ((l0 * twi_lift * wing_cut) / l1), twi_gate);
    }

    return max(c, vec3<f32>(0.0));
}

fn at_medium(h: f32) -> AtMedium {
    let cw = at_cs_clean_w();
    if (cw > 0.001) {
        // (`--cloud-sculpt`) Clean Pacific maritime coastal air (AOD_550 ~ 0.020, marine boundary
        // layer ~0.72 km, coastal Chappuis ozone ~360 DU): keeps midday sky crisp cerulean-azure,
        // golden-hour off-sun sky clean coastal blue, and twilight upper sky velvety cobalt-indigo.
        let m = vec4<f32>(
            skyu.atmo_m.x * mix(1.0, 0.34, cw),
            skyu.atmo_m.y * mix(1.0, 0.38, cw),
            skyu.atmo_m.z * mix(1.0, 0.72, cw),
            skyu.atmo_m.w,
        );
        let oz = vec4<f32>(
            skyu.atmo_o.rgb * mix(vec3<f32>(1.0), vec3<f32>(1.36, 1.26, 1.0), cw),
            skyu.atmo_o.w,
        );
        return at_medium_of(h, m, skyu.atmo_s, skyu.atmo_r, oz);
    }
    return at_medium_of(h, skyu.atmo_m, skyu.atmo_s, skyu.atmo_r, skyu.atmo_o);
}


fn at_transmittance(r: f32, mu: f32) -> vec3<f32> {
    if (at_ground_hit(r, mu)) {
        return vec3<f32>(0.0);
    }
    return textureSampleLevel(at_trans, at_lin, at_trans_uv(r, mu), 0.0).rgb;
}

fn at_multi(r: f32, mu_s: f32) -> vec3<f32> {
    let uv = vec2<f32>(mu_s * 0.5 + 0.5, (r - AT_R) / (AT_TOP - AT_R));
    return textureSampleLevel(at_ms, at_lin, uv, 0.0).rgb;
}

@compute @workgroup_size(8, 8)
fn at_trans_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_out);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n);
    let hh = sqrt(AT_TOP * AT_TOP - AT_R * AT_R);
    let rho = hh * uv.y;
    let r = sqrt(rho * rho + AT_R * AT_R);
    let d_min = AT_TOP - r;
    let d_max = rho + hh;
    let d = d_min + uv.x * (d_max - d_min);
    var mu = 1.0;
    if (d > 0.0) {
        mu = clamp((hh * hh - rho * rho - d * d) / (2.0 * r * d), -1.0, 1.0);
    }
    let len = max(at_sphere(r, mu, AT_TOP), 0.0);
    let steps = 40;
    var tau = vec3<f32>(0.0);
    let dt = len / f32(steps);
    for (var i = 0; i < steps; i = i + 1) {
        let t = (f32(i) + 0.5) * dt;
        let h = sqrt(r * r + t * t + 2.0 * r * mu * t) - AT_R;
        tau = tau + at_medium(h).ext * dt;
    }
    textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(exp(-tau), 1.0));
}

/// The multiple-scattering transfer (Hillaire 2020, section 5.5): the second
/// order over 64 directions, isotropic, and its geometric series 1 / (1 - f_ms).
@compute @workgroup_size(8, 8)
fn at_ms_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_out);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n);
    let mu_s = uv.x * 2.0 - 1.0;
    let r = AT_R + max(uv.y, 0.002) * (AT_TOP - AT_R);
    let sun = vec3<f32>(sqrt(max(1.0 - mu_s * mu_s, 0.0)), mu_s, 0.0);
    var l2 = vec3<f32>(0.0);
    var fms = vec3<f32>(0.0);
    let nd = 64;
    for (var k = 0; k < nd; k = k + 1) {
        // A Fibonacci sphere.
        let z = 1.0 - (f32(k) + 0.5) * 2.0 / f32(nd);
        let rr = sqrt(max(1.0 - z * z, 0.0));
        let ph = f32(k) * 2.39996323;
        let dir = vec3<f32>(rr * cos(ph), z, rr * sin(ph));
        let mu = dir.y;
        var len = at_sphere(r, mu, AT_TOP);
        let g = at_sphere(r, mu, AT_R);
        if (g > 0.0) {
            len = g;
        }
        len = max(len, 0.0);
        let steps = 20;
        let dt = len / f32(steps);
        var trans = vec3<f32>(1.0);
        for (var i = 0; i < steps; i = i + 1) {
            let t = (f32(i) + 0.5) * dt;
            let p = vec3<f32>(0.0, r, 0.0) + dir * t;
            let pr = length(p);
            let m = at_medium(pr - AT_R);
            let up = p / pr;
            let ts = at_transmittance(pr, dot(up, sun));
            let st = exp(-m.ext * dt);
            let k_int = (vec3<f32>(1.0) - st) / max(m.ext, vec3<f32>(1e-7));
            l2 = l2 + trans * m.scat * ts * (1.0 / (4.0 * AT_PI)) * k_int;
            fms = fms + trans * m.scat * k_int;
            trans = trans * st;
        }
        // (`--sky-ground-light`, `atmo_g`) a direction that meets the ground gathers the
        // sunlight the ground reflects there (Lambertian), as Hillaire's table does (eo-look
        // `Tables::integrate_ms`, the same term).
        if (g > 0.0 && (u32(skyu.atmo_g.w + 0.5) & 1u) != 0u) {
            let pg = vec3<f32>(0.0, r, 0.0) + dir * len;
            let rg = length(pg);
            let mu_g = dot(pg / rg, sun);
            let tg = at_transmittance(rg + 1e-3, mu_g);
            l2 = l2 + trans * tg * max(mu_g, 0.0) * skyu.atmo_g.rgb * (1.0 / AT_PI);
        }
    }
    l2 = l2 / f32(nd);
    fms = fms / f32(nd);
    let psi = l2 / max(vec3<f32>(1.0) - fms, vec3<f32>(1e-3));
    textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(psi, 1.0));
}

/// the aerial-perspective volume (Hillaire 2020, section 5.4, here by
/// direction about the sun as the sky-view table, not by screen position, so
/// it holds for every pass that knows a direction and a distance): along each
/// of the table's directions from the eye, the light scattered in (single
/// scattering with the planet's shadow plus the multiple-scattering transfer,
/// per unit solar illuminance) and the transmittance over the distance to the
/// end of each slice, slice k ending at reach x ((k + 1) / n)^2. Four steps a slice.
@compute @workgroup_size(8, 8)
fn at_ap_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_ap_in);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n.xy);
    let sun = skyu.atmo.xyz;
    let dir = at_view_dir(uv, sun);
    let r0 = AT_R + max(skyu.eye.y, 1.0) * 0.001;
    let cth = dot(dir, sun);
    let p_ray = at_rayleigh_phase(cth);
    let cw = at_cs_clean_w();
    let p_mie = select(at_mie_phase(cth), mix(at_mie_phase(cth), at_mie_phase_cs(cth), cw), cw > 0.001);
    let reach = skyu.atmo_s.w;
    // (`--sky-fit`) the in-scattered light takes the sky's own gain in its direction, so far
    // ground fades into the fitted sky (the full march's gain on every slice: a stand-in).
    var fit_g = 1.0;
    if (at_fit_on()) {
        fit_g = at_fit_gain(r0, dir, sun, at_view_march(r0, dir, sun));
    }
    var lum = vec3<f32>(0.0);
    var trans = vec3<f32>(1.0);
    var t_prev = 0.0;
    let sub = 4;
    for (var k = 0u; k < n.z; k = k + 1u) {
        let fk = (f32(k) + 1.0) / f32(n.z);
        let t_end = reach * fk * fk;
        let seg = (t_end - t_prev) / f32(sub);
        for (var j = 0; j < sub; j = j + 1) {
            let t = t_prev + (f32(j) + 0.5) * seg;
            let p = vec3<f32>(0.0, r0, 0.0) + dir * t;
            let pr = length(p);
            let m = at_medium(pr - AT_R);
            let up = p / pr;
            let mus = dot(up, sun);
            let ts = at_transmittance(pr, mus);
            let single = (m.ray * p_ray + m.mie * p_mie) * ts;
            let multi = m.scat * at_multi(pr, mus);
            let st = exp(-m.ext * seg);
            let k_int = (vec3<f32>(1.0) - st) / max(m.ext, vec3<f32>(1e-7));
            lum = lum + trans * (single + multi) * k_int;
            trans = trans * st;
        }
        t_prev = t_end;
        var out_lum = lum * fit_g;
        if (cw > 0.001) {
            out_lum = at_cs_grade(out_lum, dir, sun);
        }
        textureStore(at_ap_in, vec3<u32>(gid.xy, k), vec4<f32>(out_lum, 1.0));
        textureStore(at_ap_tr, vec3<u32>(gid.xy, k), vec4<f32>(trans, 1.0));
    }
}

/// The sky seen from the eye (Hillaire 2020, section 5.3): single scattering
/// with the planet's shadow plus the multiple-scattering transfer, 32 steps, from
/// radius `r` along `dir` (eo-look `Tables::sky_radiance_raw`).
fn at_view_march(r: f32, dir: vec3<f32>, sun: vec3<f32>) -> vec3<f32> {
    let mu = dir.y;
    var len = at_sphere(r, mu, AT_TOP);
    let g = at_sphere(r, mu, AT_R);
    if (g > 0.0) {
        len = g;
    }
    len = min(max(len, 0.0), 1200.0);
    let steps = 32;
    var lum = vec3<f32>(0.0);
    var trans = vec3<f32>(1.0);
    let cth = dot(dir, sun);
    let p_ray = at_rayleigh_phase(cth);
    let cw = at_cs_clean_w();
    let p_mie = select(at_mie_phase(cth), mix(at_mie_phase(cth), at_mie_phase_cs(cth), cw), cw > 0.001);
    var t_prev = 0.0;
    for (var i = 0; i < steps; i = i + 1) {
        // Denser near the eye.
        let f = (f32(i) + 0.5) / f32(steps);
        let t = len * f * f;
        let fn1 = (f32(i) + 1.0) / f32(steps);
        let t_next = len * fn1 * fn1;
        let dt = t_next - t_prev;
        t_prev = t_next;
        let p = vec3<f32>(0.0, r, 0.0) + dir * t;
        let pr = length(p);
        let m = at_medium(pr - AT_R);
        let up = p / pr;
        let mus = dot(up, sun);
        let ts = at_transmittance(pr, mus);
        let single = (m.ray * p_ray + m.mie * p_mie) * ts;
        let multi = m.scat * at_multi(pr, mus);
        let st = exp(-m.ext * dt);
        let k_int = (vec3<f32>(1.0) - st) / max(m.ext, vec3<f32>(1e-7));
        lum = lum + trans * (single + multi) * k_int;
        trans = trans * st;
    }
    return lum;
}

/// (`--sky-fit`, `atmo_g.w` bit 2) the clear sky's distribution held inside the CIE clear skies.
fn at_fit_on() -> bool {
    return (u32(skyu.atmo_g.w + 0.5) & 2u) != 0u;
}

/// (`--sky-fit`) the CIE clear-sky gain along `dir` (`at_cie_clear_gain`) for the march
/// `raw` along it, against the zenith's march (eo-look `Tables::fitted`), x the level.
fn at_fit_gain(r: f32, dir: vec3<f32>, sun: vec3<f32>, raw: vec3<f32>) -> f32 {
    let lw = vec3<f32>(0.2126, 0.7152, 0.0722);
    var l = dot(raw, lw);
    if (dir.y < 0.0) {
        let h = vec3<f32>(dir.x, 0.0, dir.z) / max(length(dir.xz), 1e-6);
        l = dot(at_view_march(r, h, sun), lw);
    }
    let z = dot(at_view_march(r, vec3<f32>(0.0, 1.0, 0.0), sun), lw);
    return at_cie_clear_gain(l / max(z, 1e-30), dir, sun) * at_fit_level();
}

/// (`--sky-fit`) the level that keeps the fitted dome's horizontal illuminance (eo-look
/// `Tables::fit_norm`, sky.rs `sky_fit_level`): `atmo_g.w`'s fraction, 0.2 x (level - 0.5).
fn at_fit_level() -> f32 {
    return 0.5 + 5.0 * fract(skyu.atmo_g.w);
}

@compute @workgroup_size(8, 8)
fn at_view_main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let n = textureDimensions(at_out);
    if (gid.x >= n.x || gid.y >= n.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(n);
    let sun = skyu.atmo.xyz;
    let dir = at_view_dir(uv, sun);
    let r = AT_R + max(skyu.eye.y, 1.0) * 0.001;
    var lum = at_view_march(r, dir, sun);
    if (at_fit_on()) {
        lum = lum * at_fit_gain(r, dir, sun, lum);
    }
    if (at_cloud_sculpt_on()) {
        lum = at_cs_grade(lum, dir, sun);
    }
    textureStore(at_out, vec2<i32>(gid.xy), vec4<f32>(lum, 1.0));
}
