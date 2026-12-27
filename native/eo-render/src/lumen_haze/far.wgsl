// (`--lumen-haze`; lumen_haze/far.rs) The street haze past the lit fog's far (300 m), in the resolve.
// The same height law as `lhz_haze` (dead band, then exp(-h / H)), integrated in closed form along the
// ray: a ray that climbs out of the layer, or a hill top above it, takes less. No texture tap.

// The antiderivative of the law in height: y under the dead band, H (1 - exp(-u / H)) more over it.
fn rs_lhz_column(y: f32, h: f32) -> f32 {
    return min(y, RS_AIR_HAZE_DEAD_M) + h * (1. - exp(-max(y - RS_AIR_HAZE_DEAD_M, 0.) / h));
}

// The metres of ground-level haze a way of length `len` from height `y0` to `y1` holds.
fn rs_lhz_path(y0: f32, y1: f32, len: f32) -> f32 {
    let h = select(RS_AIR_HAZE_H_M, skyu.atmo_o.w, skyu.atmo_o.w > 0.);
    let dy = y1 - y0;
    let level = abs(dy) < 1.;
    let climbs = (rs_lhz_column(y1, h) - rs_lhz_column(y0, h)) / select(dy, 1., level);
    return len * select(climbs, exp(-max(.5 * (y0 + y1) - RS_AIR_HAZE_DEAD_M, 0.) / h), level);
}

// The night sky a pixel 2 degrees over the horizon gets in `ray`'s azimuth, from the same sources as
// the sky pixel itself: the drawn dome with its night casts (look_sky.wgsl `sky_color`), plus the
// city's glow (sky_volume.wgsl, at its sky weight 1) with the deep night's grade on it
// (`rs_aaa_vol`'s clear sky). One colour per azimuth, whatever the pixel's distance. No texture tap.
// `--night-sky` (opt-in, not in play) is not followed: it draws both ungraded, the city's glow from
// `ns_city`, which the resolve does not have (no night_sky.wgsl, no `glow_c`), so under it this is
// not the colour of the sky over the horizon.
fn rs_lhz_night_air(ray: vec3f) -> vec3f {
    let flat_way = normalize(vec2f(ray.x, ray.z) + vec2f(1e-5, 0.));
    let d = vec3f(flat_way.x * .999391, .0349, flat_way.y * .999391);
    var dome = lk_sky_dome(d);
    let clear_sky = clamp(1. - skyu.cloud0.z, 0., 1.);
    dome *= mix(vec3f(1.), vec3f(.78, .9, 1.35), smoothstep(.85, 1., skyu.night.z) * clear_sky);
    let cast_w = smoothstep(.84, 1., skyu.night.z) * (1. - smoothstep(-.15, -.07, look.sun.y)) * (1. - clamp(look.wx.x, 0., 1.) * .75);
    let cast_c = mix(vec3f(.38, .52, 1.18), vec3f(.22, .42, 1.38), smoothstep(.02, .48, d.y));
    let cast_to = cast_c / max(lk_luma(cast_c), 1e-4) * (max(lk_luma(dome), .001) * .86);
    dome = mix(dome, cast_to, select(0., cast_w * .86, SF_AAA_AERIAL));
    let glow = sky_city_glow(d, skyu.eye.xyz, skyu.amb_top.w);
    let deep = smoothstep(.88, 1., skyu.night.z) * (1. - smoothstep(-.24, -.16, look.sun.y));
    let low = exp(-d.y / .11);
    let indigo = mix(vec3f(.24, .44, 1.36), vec3f(.54, .56, 1.08), low * .55);
    let exposure = max(look.key.w, .25);
    let level = max(lk_luma(glow) * mix(.56, .74, low), .0011 / exposure);
    let dark = 1. - smoothstep(.06, .22, lk_luma(glow) * exposure);
    let graded = select(0., deep * .88 * dark, SF_AAA_AERIAL && skyu.atmo3.x <= .5);
    let air = dome + mix(glow, indigo * (level / max(lk_luma(indigo), 1e-4)), graded);
    // (`--night-colors`) no brighter than the sky behind (sky_resolve.wgsl `rs_aaa_vol`)
    if (skyu.fog2.z > 0.0) {
        return mix(air, sky_night_glow(air) * SKY_NIGHT_AIR_SHARE, deep);
    }
    return air;
}

// `lit` and `keep` (rgb, a) with the haze from the lit fog's far to `dist` (< 0, the sky: as they
// were), by day and night alike: the lamps the frame has drawn by now dim with what stands behind
// them (Allard). `vol` is the sky's volume as the pixel takes it: what it took over the clear air (a
// fog bank, the weather's veil) is haze it has counted, and is taken off. The far air has one light
// per direction: while the atmosphere tables draw the sky (the day, `atmo2.y` in twilight) `raw`'s,
// the volume before the skyline's pull-back, over what it hid; at night `rs_lhz_night_air`, and the
// volume's own light on the pixel (which there changes with distance) gives way to it as the street
// haze thickens. The far haze mixes toward what a sky pixel of that colour gets (`rs_lhz_sky` with
// the froxels' own light `own`, not `lit`, which for the sea already holds the pixel's share of that
// sum): by day that colour's brightness, by night that colour and the froxels' light. The ground
// extinction comes from the lit fog's state (0: no lit fog, the air off, or the lab toggle
// `lumen_haze_far` off).
fn rs_lhz_far(lit: vec3f, own: vec3f, keep: f32, vol: vec4f, raw: vec4f, dist: f32, ray: vec3f) -> vec4f {
    let fresh = lk_lx_on(LX_BIT_LIT_FOG) && rs_lit_fog_state[0] == skyu.flags.y;
    let sigma = select(0., bitcast<f32>(rs_lit_fog_state[4]), fresh);
    // the froxels end at a view depth, so farther along a ray off the middle of the view
    let t_near = skyu.cluster.y / max(dot(ray, skyu.cam_fwd.xyz), 1e-3);
    let t_far = max(dist, t_near);
    var t0 = t_near;
    var t1 = t_far;
    // (`thin_fog`, a marine bank) only the part of the way under the inversion has the mist
    if (skyu.lamps.w > 0. && skyu.cloud3.x > .0002) {
        let lid = skyu.cloud3.y - skyu.fog2.x + 25.;
        if (abs(ray.y) > 1e-4) {
            let cross_t = (lid - skyu.eye.y) / ray.y;
            if (ray.y > 0.) { t1 = clamp(cross_t, t_near, t_far); } else { t0 = clamp(cross_t, t_near, t_far); }
        } else if (skyu.eye.y > lid) {
            t1 = t0;
        }
    }
    let tables = max(smoothstep(-.07, 0., skyu.atmo.y), clamp(skyu.atmo2.y, 0., 1.));
    let street = sigma * rs_lhz_path(skyu.eye.y + ray.y * t0, skyu.eye.y + ray.y * t1, t1 - t0);
    let clear_air = rs_spectral_air_tau(t_far, ray).g;
    let taken = max(-log(max(vol.a, 1e-6)) - clear_air, 0.);
    let hid = 1. - raw.a;
    let k = exp(-max(street - taken, 0.) * smoothstep(.002, .01, hid));
    let by_tables = rs_photo_sky(min(raw.rgb / max(hid, .01), vec3f(6e4)), ray);
    let air = mix(rs_lhz_night_air(ray), by_tables, tables);
    let meet = air * keep + rs_lhz_sky(air, own, keep);
    // at night, the air already on the pixel (the volume's, and none for the froxels' 300 m) takes
    // that one colour too: with all of the street haze the pixel is surface x T + air x (1 - T).
    // On the sea (no depth) `lit` also holds the sky rule's share of the pixel itself (`lit - own`),
    // which goes the same way; `max`: a covered deck's `lit` is less than `own`, and takes nothing.
    let turned = (1. - tables) * (1. - exp(-street)) * k;
    let recolour = turned * (air * (1. - vol.a * keep) - vol.rgb * keep - max(lit - own, vec3f(0.)));
    return vec4f(mix(meet, lit, k) + recolour, keep * k);
}
