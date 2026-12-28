// The sky, drawn inside the city pass after the opaque geometry: a
// full-screen triangle at the far plane (reverse-Z depth 0) that only passes
// where nothing was drawn. Per pixel: the analytic dome (`skyDomeRadiance`)
// and the solar disc (sky-atmosphere.js `placeSkyBodies`: 0.5334 degrees,
// 26 + 46 x daylight times the beam ratio, reddening with the beam). Not
// drawn: clouds, the aureole, stars, the moon.

@group(0) @binding(0) var<uniform> look: Look;
// the moon and the stars (sky.rs uniform).
@group(0) @binding(1) var<uniform> skyu: Sky;

// the star field (environment-ibl.js `starField`, sky-atmosphere.js star
// levels), procedural: one candidate star per cell of a 160 x 160 grid on
// each cube face of the celestial sphere (turned at the sidereal rate about
// San Francisco's pole), brightness 0.12 + 0.88 u^3.4, washed out where the
// sky is brighter than 0.010-0.030 and thinned by the city's glow to the
// brightest (`limit = 1 - urban (1 - 0.7 smoothstep(0.84, 0.95, b))`).
fn sky_stars(d: vec3<f32>) -> vec3<f32> {
    let lat = 37.7749 * LK_DEG;
    let pole = vec3<f32>(0.0, sin(lat), -cos(lat));
    let a = skyu.stars.y;
    let c = cos(a);
    let s = sin(a);
    // Rodrigues: the sky turns about the pole.
    let q = d * c + cross(pole, d) * s + pole * dot(pole, d) * (1.0 - c);
    let aq = abs(q);
    var face = 0u;
    var uv = vec2<f32>(0.0);
    if (aq.x >= aq.y && aq.x >= aq.z) {
        face = select(1u, 0u, q.x > 0.0);
        uv = q.yz / aq.x;
    } else if (aq.y >= aq.z) {
        face = select(3u, 2u, q.y > 0.0);
        uv = q.xz / aq.y;
    } else {
        face = select(5u, 4u, q.z > 0.0);
        uv = q.xy / aq.z;
    }
    let n = 160.0;
    let g = (uv * 0.5 + 0.5) * n;
    let cell = floor(g);
    let id = face * 25600u + u32(cell.y) * 160u + u32(cell.x);
    let h = sky_hash1(id * 4u + 1u);
    if (h > 0.03) {
        return vec3<f32>(0.0);
    }
    let pos = vec2<f32>(sky_hash1(id * 4u + 2u), sky_hash1(id * 4u + 3u)) * 0.7 + 0.15;
    // a power-law spread with more bright stars (pow 3.4 left nearly all of them faint)
    let b = 0.15 + 0.85 * pow(sky_hash1(id * 4u + 4u), 2.2);
    let r = length(g - cell - pos);
    // ~1 px at 1080p: a cell spans ~10 px.
    let core = exp(-r * r / 0.012);
    // how far the city glow washes this part of the sky (directional: the sky over the open sea
    // keeps its stars where the sky over the city loses the faint ones)
    let urban = clamp(look.tw2.z * look.tw.x / 0.5, 0.0, 1.0) * clamp(lk_luma(sky_city_glow(d, look.cam_pos.xyz, skyu.amb_top.w)) / 0.012, 0.0, 1.0);
    // the city glow dims the fainter stars to 0.3, not out (nine stars over the Pacific)
    // over the city the fainter stars go out (r8 kept them at 0.3: too many stars
    // over a lit city); away from it they stay
    let limit = 1.0 - urban * (1.0 - 0.7 * smoothstep(0.84, 0.95, b));
    let t = h / 0.03;
    let tint = mix(vec3<f32>(0.78, 0.86, 1.0), vec3<f32>(1.0, 0.96, 0.84), t);
    // x 0.6 (0.35: about ten faint stars over the open sea)
    return tint * (b * limit * core * 1.3);
}

// (`--urban-sky`; eo-sky `urban_sky`) the stars a city sky leaves: the
// field's candidate in this cell (as `sky_stars`), its magnitude from its
// rank (counts grow as 10^(0.5 m) to the faintest's 6), the sky's surface
// brightness here from the city's glow (its clear zenith US_ZENITH_MAG,
// brighter toward the horizon and under a brighter weather's glow by the
// glow's own shape), the naked eye's limiting magnitude for it (Schaefer
// 1990), and the stars over it drawn at the field's scale by their flux
// relative to a first-magnitude star's (faded in over US_FADE_MAG).
fn sky_stars_urban(d: vec3<f32>) -> vec3<f32> {
    let lat = 37.7749 * LK_DEG;
    let pole = vec3<f32>(0.0, sin(lat), -cos(lat));
    let a = skyu.stars.y;
    let c = cos(a);
    let s = sin(a);
    let q = d * c + cross(pole, d) * s + pole * dot(pole, d) * (1.0 - c);
    let aq = abs(q);
    var face = 0u;
    var uv = vec2<f32>(0.0);
    if (aq.x >= aq.y && aq.x >= aq.z) {
        face = select(1u, 0u, q.x > 0.0);
        uv = q.yz / aq.x;
    } else if (aq.y >= aq.z) {
        face = select(3u, 2u, q.y > 0.0);
        uv = q.xz / aq.y;
    } else {
        face = select(5u, 4u, q.z > 0.0);
        uv = q.xy / aq.z;
    }
    let n = 160.0;
    let g = (uv * 0.5 + 0.5) * n;
    let cell = floor(g);
    let id = face * 25600u + u32(cell.y) * 160u + u32(cell.x);
    let h = sky_hash1(id * 4u + 1u);
    if (h > 0.03) {
        return vec3<f32>(0.0);
    }
    let t = h / 0.03;
    let m = max(US_FAINTEST_MAG + log2(max(t, 1e-9)) * 0.30103 / US_COUNT_SLOPE, US_BRIGHTEST_MAG);
    // the city's glow here over its clear zenith (the weather's glow over clear's: the uniform's
    // `amb_top.w` over the practicals' gain `look.fog.z`, 1 without `--night-photometry`).
    let g_rel = skyu.amb_top.w / max(look.fog.z, 1.0);
    let zen = lk_luma(sky_city_glow(vec3<f32>(0.0, 1.0, 0.0), look.cam_pos.xyz, 1.0));
    let here = lk_luma(sky_city_glow(d, look.cam_pos.xyz, 1.0)) * max(g_rel, 0.02);
    let b = US_ZENITH_MAG - 2.5 * log2(max(here / max(zen, 1e-9), 1e-6)) * 0.30103;
    let nelm = 7.93 - 5.0 * log2(exp2((4.316 - b / 5.0) * 3.321928) + 1.0) * 0.30103;
    let vis = smoothstep(0.0, 1.0, (nelm - m) / US_FADE_MAG);
    if (vis <= 0.0) {
        return vec3<f32>(0.0);
    }
    let bright = clamp(exp2(-0.4 * (m - US_FULL_MAG) * 3.321928), US_FAINTEST_DRAWN, 1.0) * vis;
    let pos = vec2<f32>(sky_hash1(id * 4u + 2u), sky_hash1(id * 4u + 3u)) * 0.7 + 0.15;
    let r = length(g - cell - pos);
    let core = exp(-r * r / 0.012);
    let tint = mix(vec3<f32>(0.78, 0.86, 1.0), vec3<f32>(1.0, 0.96, 0.84), sky_hash1(id * 4u + 4u));
    return tint * (bright * core * 1.3);
}

// (`--cloud-sculpt`) Subtle Planckian blackbody star spectral tint (O/B blue-white -> A/F crisp
// white -> G warm cream -> K/M pale amber-apricot); restrained saturation matching real photography.
fn sky_star_planck(u: f32) -> vec3<f32> {
    if (u < 0.22) {
        return mix(vec3<f32>(0.76, 0.86, 1.04), vec3<f32>(0.94, 0.97, 1.02), u / 0.22);
    } else if (u < 0.62) {
        return mix(vec3<f32>(0.94, 0.97, 1.02), vec3<f32>(1.02, 0.97, 0.88), (u - 0.22) / 0.40);
    }
    return mix(vec3<f32>(1.02, 0.97, 0.88), vec3<f32>(1.06, 0.86, 0.68), (u - 0.62) / 0.38);
}

// (`--cloud-sculpt`) Smooth 3D lattice value noise on the celestial sphere (zero cube-face seams)
// for organic Milky Way star clouds, Great Rift dark dust lanes, and lunar volcanic maria.
fn sky_h3(p: vec3<i32>) -> f32 {
    let n = (bitcast<u32>(p.x) * 1619u) ^ (bitcast<u32>(p.y) * 31337u) ^ (bitcast<u32>(p.z) * 6971u) ^ 1013904223u;
    return sky_hash1(n);
}

fn sky_vnoise3(p: vec3<f32>) -> f32 {
    let i = vec3<i32>(floor(p));
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let n000 = sky_h3(i + vec3<i32>(0, 0, 0));
    let n100 = sky_h3(i + vec3<i32>(1, 0, 0));
    let n010 = sky_h3(i + vec3<i32>(0, 1, 0));
    let n110 = sky_h3(i + vec3<i32>(1, 1, 0));
    let n001 = sky_h3(i + vec3<i32>(0, 0, 1));
    let n101 = sky_h3(i + vec3<i32>(1, 0, 1));
    let n011 = sky_h3(i + vec3<i32>(0, 1, 1));
    let n111 = sky_h3(i + vec3<i32>(1, 1, 1));
    let nx00 = mix(n000, n100, u.x);
    let nx10 = mix(n010, n110, u.x);
    let nx01 = mix(n001, n101, u.x);
    let nx11 = mix(n011, n111, u.x);
    return mix(mix(nx00, nx10, u.y), mix(nx01, nx11, u.y), u.z);
}

// (`--cloud-sculpt`) Celestial-sphere direction rotated at the sidereal rate about SF's pole.
fn sky_celestial_q(d: vec3<f32>) -> vec3<f32> {
    let lat = 37.7749 * LK_DEG;
    let pole = vec3<f32>(0.0, sin(lat), -cos(lat));
    let a = skyu.stars.y;
    let c = cos(a);
    let s = sin(a);
    return d * c + cross(pole, d) * s + pole * dot(pole, d) * (1.0 - c);
}

// (`--cloud-sculpt`) Understated Bortle-attenuated Pacific Milky Way band with sculpted Great Rift
// dark dust lane and subtle star-cloud structure, strictly washed out by SF city skyglow, twilight,
// horizon extinction, and bright lunar glare.
fn sky_milky_way_cs(d: vec3<f32>, q: vec3<f32>, city_g: vec3<f32>) -> vec3<f32> {
    // Galactic North Pole tilted ~56 deg to SF's celestial pole so the summer Milky Way arches
    // gracefully across dark coastal/eastern skies away from downtown SF.
    let g_pole = normalize(vec3<f32>(0.82, -0.44, 0.36));
    let gal_b = dot(q, g_pole);
    let abs_b = abs(gal_b);
    if (abs_b > 0.42) {
        return vec3<f32>(0.0);
    }
    let elev_w = smoothstep(0.05, 0.24, d.y);
    let city_l = lk_luma(city_g);
    let bortle = 1.0 - smoothstep(0.0045, 0.0165, city_l);
    if (elev_w * bortle <= 0.001) {
        return vec3<f32>(0.0);
    }
    let moon_cos = dot(d, skyu.moon.xyz);
    let moon_glare = 1.0 - 0.68 * smoothstep(0.86, 0.992, moon_cos) * smoothstep(0.25, 0.85, skyu.stars.z);
    // 3-octave seamless 3D star-cloud & Great Rift dust structure on celestial direction `q`.
    let n1 = sky_vnoise3(q * 6.5 + vec3<f32>(3.1, 1.7, 5.4));
    let n2 = sky_vnoise3(q * 15.0 + vec3<f32>(7.3, 2.9, 1.2));
    let n3 = sky_vnoise3(q * 31.0 + vec3<f32>(2.4, 8.6, 4.1));
    let cloud_tex = 0.52 * n1 + 0.33 * n2 + 0.15 * n3;
    let band_wide = exp(-gal_b * gal_b / (2.0 * 0.155 * 0.155));
    let band_core = exp(-gal_b * gal_b / (2.0 * 0.064 * 0.064));
    let rift_warp = (n1 - 0.5) * 0.055 + (n2 - 0.5) * 0.022;
    let rift_b = gal_b - rift_warp;
    let rift_lane = exp(-rift_b * rift_b / (2.0 * 0.024 * 0.024)) * smoothstep(0.28, 0.72, 0.65 * n2 + 0.35 * n3);
    // Warm galactic bulge concentration along the plane (pale dusty ivory-amber vs cool silver arms).
    let g_bulge_dir = normalize(vec3<f32>(0.24, 0.76, 0.60));
    let bulge = smoothstep(-0.20, 0.85, dot(q, g_bulge_dir));
    let density = (band_wide * 0.38 + band_core * (0.72 + 0.45 * bulge)) * (0.58 + 0.84 * cloud_tex);
    let dust_absorb = 1.0 - 0.66 * rift_lane * (0.45 + 0.55 * band_core);
    let mw_col = mix(vec3<f32>(0.64, 0.75, 0.94), vec3<f32>(0.96, 0.86, 0.72), bulge * band_core * 0.55);
    let inv_exp = 1.0 / max(look.key.w, 0.25);
    return mw_col * (density * dust_absorb * elev_w * bortle * moon_glare * 0.0145 * inv_exp);
}

// (`--cloud-sculpt`) Pinpoint multi-layer night starfield with subtle Planckian blackbody star
// temperatures, gentle low-elevation atmospheric scintillation, and a fainter secondary micro-star
// layer enriched gently along the galactic band (strictly Bortle-faded over downtown SF).
fn sky_stars_cs(d: vec3<f32>, q: vec3<f32>, city_g: vec3<f32>, urban_mode: bool) -> vec3<f32> {
    let aq = abs(q);
    var face = 0u;
    var uv = vec2<f32>(0.0);
    if (aq.x >= aq.y && aq.x >= aq.z) {
        face = select(1u, 0u, q.x > 0.0);
        uv = q.yz / aq.x;
    } else if (aq.y >= aq.z) {
        face = select(3u, 2u, q.y > 0.0);
        uv = q.xz / aq.y;
    } else {
        face = select(5u, 4u, q.z > 0.0);
        uv = q.xy / aq.z;
    }
    let inv_exp = 1.0 / max(look.key.w, 0.25);
    let moon_glare = 1.0 - 0.55 * smoothstep(0.95, 0.996, dot(d, skyu.moon.xyz)) * smoothstep(0.30, 0.90, skyu.stars.z);
    let tw_amp = 0.22 * (1.0 - smoothstep(0.05, 0.38, d.y));
    var out = vec3<f32>(0.0);

    // Layer 1: Primary naked-eye catalog (160x160 cube-face cells, sharp ~1 px pinpoint cores).
    let n1 = 160.0;
    let g1 = (uv * 0.5 + 0.5) * n1;
    let cell1 = floor(g1);
    let id1 = face * 25600u + u32(cell1.y) * 160u + u32(cell1.x);
    let h1 = sky_hash1(id1 * 4u + 1u);
    if (h1 <= 0.044) {
        let pos1 = vec2<f32>(sky_hash1(id1 * 4u + 2u), sky_hash1(id1 * 4u + 3u)) * 0.7 + 0.15;
        let r1 = length(g1 - cell1 - pos1);
        let core1 = exp(-r1 * r1 / 0.0115);
        let h_col = sky_hash1(id1 * 4u + 4u);
        let tint1 = sky_star_planck(h_col);
        let tw1 = 1.0 + tw_amp * sin(skyu.eye.w * (3.2 + 4.8 * h_col) + f32(id1 & 1023u) * 0.618);
        var flux1 = 0.0;
        if (urban_mode) {
            let t = h1 / 0.044;
            let m = max(US_FAINTEST_MAG + log2(max(t, 1e-9)) * 0.30103 / US_COUNT_SLOPE, US_BRIGHTEST_MAG);
            let g_rel = skyu.amb_top.w / max(look.fog.z, 1.0);
            let zen = lk_luma(sky_city_glow(vec3<f32>(0.0, 1.0, 0.0), look.cam_pos.xyz, 1.0));
            let here = lk_luma(sky_city_glow(d, look.cam_pos.xyz, 1.0)) * max(g_rel, 0.02);
            let b_sky = US_ZENITH_MAG - 2.5 * log2(max(here / max(zen, 1e-9), 1e-6)) * 0.30103;
            let nelm = 7.93 - 5.0 * log2(exp2((4.316 - b_sky / 5.0) * 3.321928) + 1.0) * 0.30103;
            let vis = smoothstep(0.0, 1.0, (nelm - m) / US_FADE_MAG);
            flux1 = clamp(exp2(-0.4 * (m - US_FULL_MAG) * 3.321928), US_FAINTEST_DRAWN, 1.0) * vis;
        } else {
            let b = 0.15 + 0.85 * pow(sky_hash1(id1 * 4u + 4u), 2.2);
            let urban = clamp(look.tw2.z * look.tw.x / 0.5, 0.0, 1.0) * clamp(lk_luma(city_g) / 0.012, 0.0, 1.0);
            let limit = 1.0 - urban * (1.0 - 0.7 * smoothstep(0.84, 0.95, b));
            flux1 = b * limit;
        }
        // Calibrated to exposure so brightest stars shine as crisp ~0.78 linear pinpoints without bloom bloat.
        out = out + tint1 * (flux1 * core1 * tw1 * moon_glare * 0.78 * inv_exp);
    }

    // Layer 2: Secondary fainter pinpoint star dust (280x280 cells) visible away from downtown glow,
    // softly richer along the galactic plane.
    let dark_sky = 1.0 - smoothstep(0.0050, 0.0175, lk_luma(city_g));
    if (dark_sky > 0.01) {
        let g_pole = normalize(vec3<f32>(0.82, -0.44, 0.36));
        let gal_b = dot(q, g_pole);
        let gal_rich = exp(-gal_b * gal_b / (2.0 * 0.17 * 0.17));
        let n2 = 280.0;
        let g2 = (uv * 0.5 + 0.5) * n2;
        let cell2 = floor(g2);
        let id2 = face * 78400u + u32(cell2.y) * 280u + u32(cell2.x) + 17389u;
        let h2 = sky_hash1(id2 * 4u + 1u);
        let thresh2 = mix(0.048, 0.110, gal_rich);
        if (h2 <= thresh2) {
            let pos2 = vec2<f32>(sky_hash1(id2 * 4u + 2u), sky_hash1(id2 * 4u + 3u)) * 0.7 + 0.15;
            let r2 = length(g2 - cell2 - pos2);
            let core2 = exp(-r2 * r2 / 0.014);
            let h_mag = sky_hash1(id2 * 4u + 4u);
            let b2 = 0.09 + 0.32 * pow(h_mag, 2.4);
            let tint2 = sky_star_planck(fract(h_mag * 7.31));
            out = out + tint2 * (b2 * core2 * dark_sky * moon_glare * 0.40 * inv_exp);
        }
    }
    return out;
}

// the moon's disc (0.5181 deg), lit by the sun across it (the phase),
// earthshine on the dark limb (0.022 x the unlit share), and a faint aureole.
fn sky_moon(d: vec3<f32>) -> vec3<f32> {
    let m = skyu.moon.xyz;
    let level = skyu.moon.w;
    let cd = dot(d, m);
    let rad = 0.5181 * 0.5 * LK_DEG;
    let col = vec3<f32>(0.94, 0.95, 1.0);
    if (skyu.cirrus.z > 2.5) {
        // (`--cloud-sculpt`) Crisp exposed lunar disc with recognizable volcanic maria basins,
        // powdery Lommel-Seeliger phase response, cool earthshine on the unlit limb, and strictly
        // ascending anti-aliased limb (close corona & 22 deg ice halo live in `sky_resolve.wgsl`).
        if (cd <= cos(rad * 1.04)) {
            return vec3<f32>(0.0);
        }
        let right = normalize(cross(m, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
        let up = cross(right, m);
        let x = dot(d - m * cd, right) / sin(rad);
        let y = dot(d - m * cd, up) / sin(rad);
        let r2 = x * x + y * y;
        if (r2 >= 1.0) {
            return vec3<f32>(0.0);
        }
        let z = sqrt(max(1.0 - r2, 0.0));
        let n = right * x + up * y - m * z;
        let nl = dot(n, look.sun.xyz);
        let lit = smoothstep(-0.04, 0.09, nl);
        // Powdery lunar regolith reflects nearly flat across the disc (Lommel-Seeliger) with gentle limb taper.
        let regolith = mix(0.76, 1.0, sqrt(max(z, 0.0))) * (0.72 + 0.28 * clamp(nl, 0.0, 1.0));
        // Sculpted macro volcanic maria basins (Imbrium, Serenitatis, Tranquillitatis, Procellarum, Crisium)
        // plus subtle multi-octave cratered highland albedo variation readable cleanly at 10-14 px diameter.
        let s_pt = vec3<f32>(x, y, z);
        let d_imb = length(vec2<f32>(x + 0.22, y - 0.30));
        let d_pro = length(vec2<f32>((x + 0.44) * 0.85, (y - 0.02) * 0.62));
        let d_ser = length(vec2<f32>(x - 0.16, y - 0.26));
        let d_tra = length(vec2<f32>(x - 0.34, y - 0.04));
        let d_cri = length(vec2<f32>(x - 0.64, y - 0.16));
        let d_nub = length(vec2<f32>(x + 0.18, y + 0.34));
        var mare_mask = 0.0;
        mare_mask = max(mare_mask, 1.0 - smoothstep(0.18, 0.38, d_imb));
        mare_mask = max(mare_mask, (1.0 - smoothstep(0.20, 0.44, d_pro)) * 0.88);
        mare_mask = max(mare_mask, (1.0 - smoothstep(0.12, 0.26, d_ser)) * 0.85);
        mare_mask = max(mare_mask, (1.0 - smoothstep(0.14, 0.30, d_tra)) * 0.90);
        mare_mask = max(mare_mask, (1.0 - smoothstep(0.08, 0.17, d_cri)) * 0.82);
        mare_mask = max(mare_mask, (1.0 - smoothstep(0.14, 0.28, d_nub)) * 0.70);
        let crater_n = sky_vnoise3(s_pt * 5.2 + vec3<f32>(1.4, 2.7, 0.9)) * 0.65
            + sky_vnoise3(s_pt * 11.5 + vec3<f32>(6.1, 0.4, 3.8)) * 0.35;
        let tycho = (1.0 - smoothstep(0.04, 0.16, length(vec2<f32>(x + 0.10, y + 0.56)))) * 0.16;
        let albedo = clamp(mix(0.98, 0.56, mare_mask * (0.72 + 0.42 * crater_n)) + (crater_n - 0.5) * 0.14 + tycho, 0.46, 1.12);
        let mare_col = mix(vec3<f32>(0.98, 0.96, 0.92), vec3<f32>(0.76, 0.80, 0.88), mare_mask * 0.55);
        let earthshine = vec3<f32>(0.42, 0.54, 0.78) * (0.018 * (1.0 - skyu.stars.z));
        let edge = 1.0 - smoothstep(0.90, 1.0, r2);
        // Exposure-calibrated peak (~1.75 linear highlands, ~0.95 maria) so lunar craters & maria stay
        // razor-legible instead of blowing out to a solid white bloom blob.
        let inv_exp = 1.0 / max(look.key.w, 0.25);
        let phase_scale = clamp(level / 4.2, 0.22, 1.20);
        let disc_rad = mare_col * (albedo * regolith * 1.65 * phase_scale * inv_exp);
        let out_cs = mix(earthshine * inv_exp, disc_rad, lit) * edge;
        return out_cs * smoothstep(-0.02, 0.01, d.y);
    }
    // the aureole held to ~2 % of the disc within half a degree (it
    // was 1/(1 - cos) to 2500 x: with the bloom a clipped lamp several discs wide).
    var out = col * level * 0.00002 / max(1.0 - cd, 4e-3) * smoothstep(0.995, 1.0, cd);
    if (cd > cos(rad)) {
        // The point on the lunar sphere this ray meets (orthographic: the disc is tiny).
        let right = normalize(cross(m, vec3<f32>(0.0, 1.0, 0.0)) + vec3<f32>(1e-5, 0.0, 0.0));
        let up = cross(right, m);
        let x = dot(d - m * cd, right) / sin(rad);
        let y = dot(d - m * cd, up) / sin(rad);
        let z = sqrt(max(1.0 - x * x - y * y, 0.0));
        let n = right * x + up * y - m * z;
        // The sun as seen from the moon is the sun as seen from here.
        let lit = smoothstep(-0.05, 0.08, dot(n, look.sun.xyz));
        let mare = 0.85 + 0.15 * sin(x * 7.0 + 1.3) * sin(y * 5.0 - 0.4);
        let edge = smoothstep(1.0, 0.92, x * x + y * y);
        out = out + col * level * mare * edge * mix(0.022 * (1.0 - skyu.stars.z), 1.0, lit);
    }
    return out * smoothstep(-0.02, 0.01, d.y);
}

struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn sky_vs(@builtin(vertex_index) vi: u32) -> SkyOut {
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi >> 1u) * 4 - 1);
    var out: SkyOut;
    out.clip = vec4<f32>(x, y, 0.0, 1.0);
    out.ndc = vec2<f32>(x, y);
    return out;
}

fn sky_color(ndc: vec2<f32>) -> vec4<f32> {
    let p = look.inv_view_proj * vec4<f32>(ndc, 1.0, 1.0);
    let d = normalize(p.xyz / p.w);
    var rgb = lk_sky_dome(d);
    // A clear night sky away from the city glow is a deep blue-black, not a neutral grey: the dark
    // dome takes a blue cast with the night (the glow added over it keeps its warm colour).
    let night_dome_w = smoothstep(0.85, 1.0, skyu.night.z) * clamp(1.0 - skyu.cloud0.z, 0.0, 1.0);
    rgb = rgb * mix(vec3<f32>(1.0), vec3<f32>(0.78, 0.9, 1.35), night_dome_w);
    if (SF_AAA_AERIAL) {
        // Photographic deep midnight indigo-navy SF night sky (`06a`, `06b`) with smooth blue-hour
        // transition (`10_neighborhood_dusk_houses`) so twilight clouds stay cohesive and night reads
        // authentic deep navy `#06112d` instead of muddy brown-grey or neon royal blue.
        let deep_n = smoothstep(0.84, 1.0, skyu.night.z) * (1.0 - smoothstep(-0.15, -0.07, look.sun.y));
        let dusk_n = smoothstep(0.45, 0.88, skyu.night.z) * (1.0 - smoothstep(-0.08, 0.01, look.sun.y)) * (1.0 - deep_n);
        let clear_w = 1.0 - clamp(look.wx.x, 0.0, 1.0) * 0.75;
        if (deep_n > 0.001) {
            let nl_d = max(lk_luma(rgb), select(0.0010, 0.0, TRUE_SOURCES));
            let ind_d = mix(vec3<f32>(0.38, 0.52, 1.18), vec3<f32>(0.22, 0.42, 1.38), smoothstep(0.02, 0.48, max(d.y, 0.0)));
            let ind_n = ind_d / max(lk_luma(ind_d), 1e-4);
            rgb = mix(rgb, ind_n * (nl_d * 0.86), deep_n * clear_w * 0.86);
        } else if (dusk_n > 0.001) {
            // Subtle blue-hour twilight slate-indigo cleanup without over-brightening the sky dome behind clouds.
            let nl_tw = lk_luma(rgb);
            let tw_t = mix(vec3<f32>(0.72, 0.78, 1.08), vec3<f32>(0.42, 0.56, 1.24), smoothstep(0.08, 0.55, max(d.y, 0.0)));
            let tw_n = tw_t / max(lk_luma(tw_t), 1e-4);
            rgb = mix(rgb, tw_n * (nl_tw * 0.84), dusk_n * clear_w * 0.34 * smoothstep(0.06, 0.35, max(d.y, 0.0)));
        }
    }
// sf:NIGHT_SKY+
    // (`--night-sky`) at night the dome is its sources' light: the natural sky and the moon's
    // (the city's is the volume's, night_sky.wgsl `ns_city`). The blue cast, the indigo and the
    // table's airglow and glow rows above are replaced, not regraded.
    rgb = mix(rgb, ns_natural(d) + ns_moonlit(d), ns_weight());
// sf:end
    // (the dome's own light; the stars and the moon are added after it, ungraded)
    rgb = sky_night_clear(rgb, d.y, skyu.natural.w, skyu.atmo.y, skyu.fog2.z, skyu.fog2.w);
    if (dot(d, look.sun.xyz) > look.disc.w) {
        rgb = rgb + look.disc.xyz * (1.0 - look.sources.x) * smoothstep(0.15, 0.6, skyu.cloud1.w); // not through a rain deck
    }
    // the stars where the sky is dark enough, and the moon.
    let cs_night_on = skyu.cirrus.z > 2.5;
    let atmo_share = skyu.atmo2.x * skyu.atmo2.y;
    // (`--cloud-sculpt`) Cap twilight volume compensation tightly (`<= 1.35x`) so the Moon never
    // punches unnaturally through opaque night clouds when `atmo2.y > 0`, while preserving full
    // radiance at true dark night (`atmo2.y == 0`) and full 3x3 TAA neighborhood consistency.
    let vol_comp = select(1.0, min(1.0 / max(1.0 - atmo_share, 0.14), 1.35), cs_night_on && skyu.flags.w == 1u);
    if (skyu.stars.x > 0.0 && d.y > 0.0) {
        if (cs_night_on) {
            let g_rel = skyu.amb_top.w / max(look.fog.z, 1.0);
            let city_g_norm = sky_city_glow(d, look.cam_pos.xyz, g_rel);
            let q = sky_celestial_q(d);
            let urban_mode = SF_URBAN_SKY && sky_on(skyu.flags.x, SKY_URBAN_SKY);
            let wash_bg = select(rgb + city_g_norm, rgb, urban_mode);
            let wash = 1.0 - smoothstep(0.010, 0.030, lk_luma(wash_bg));
            let elev = smoothstep(0.0, 0.1045, d.y);
            let night_gate = smoothstep(0.35, 0.85, skyu.night.z);
            let stars_c = sky_stars_cs(d, q, city_g_norm, urban_mode) + sky_milky_way_cs(d, q, city_g_norm);
            rgb = rgb + stars_c * (skyu.stars.x * wash * elev * night_gate * vol_comp);
        } else {
            // washed by the city's skyglow too (the volume pass draws it over this).
            let bg = rgb + sky_city_glow(d, look.cam_pos.xyz, skyu.amb_top.w);
            if (SF_URBAN_SKY && sky_on(skyu.flags.x, SKY_URBAN_SKY)) {
                // (`--urban-sky`) the city's glow sets which stars show (its limiting magnitude); the
                // dome's own twilight still washes them out.
                let wash = 1.0 - smoothstep(0.010, 0.030, lk_luma(rgb));
                rgb = rgb + sky_stars_urban(d) * skyu.stars.x * wash * smoothstep(0.0, 0.1045, d.y);
            } else {
                let wash = 1.0 - smoothstep(0.010, 0.030, lk_luma(bg));
                rgb = rgb + sky_stars(d) * skyu.stars.x * wash * smoothstep(0.0, 0.1045, d.y);
            }
        }
    }
    // (`--spectral-sky`) Full-resolution physical Moon disc, phases, maria & atmospheric halo
    // live in `sky_resolve.wgsl::rs_spectral_moon` (visible across day, twilight, Belt of Venus
    // & night behind exact cloud transmittance `T_cloud`); skip legacy dome Moon to avoid doubling.
    let spec_sky_moon = (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 32u) != 0u;
    if (skyu.moon.w > 0.0 && !spec_sky_moon) {
        // a moon in a bright sky is a pale disc (its contrast with
        // the daylight or twilight sky is low), not a lamp: faded as the sky
        // behind it brightens.
        // and not where the atmosphere tables draw the sky over this pass: the
        // hidden moon still fed the bloom (a second sun with a streak at noon).
        if (cs_night_on) {
            let night_moon = smoothstep(0.45, 0.90, skyu.night.z) * (1.0 - smoothstep(-0.14, -0.06, look.sun.y));
            let atmo_gate = mix(1.0 - atmo_share, vol_comp, night_moon);
            rgb = rgb + sky_moon(d) * (1.0 - 0.9 * smoothstep(0.01, 0.12, lk_luma(rgb))) * atmo_gate;
        } else {
            rgb = rgb + sky_moon(d) * (1.0 - 0.9 * smoothstep(0.01, 0.12, lk_luma(rgb))) * (1.0 - atmo_share);
        }
    }
    return vec4<f32>(rgb, 1.0);
}

@fragment
fn sky_fs(in: SkyOut) -> @location(0) vec4<f32> {
    return sky_color(in.ndc);
}

struct SkyIds {
    @location(0) color: vec4<f32>,
    @location(1) ids: vec2<u32>,
};

@fragment
fn sky_fs_ids(in: SkyOut) -> SkyIds {
    var out: SkyIds;
    out.color = sky_color(in.ndc);
    out.ids = vec2<u32>(4294967295u, 4294967295u);
    return out;
}
