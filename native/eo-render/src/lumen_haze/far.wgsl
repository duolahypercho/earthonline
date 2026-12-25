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

// `lit` and `keep` (rgb, a) with the haze from the lit fog's far to `dist` (< 0, the sky: as they
// were), by day and night alike: the lamps the frame has drawn by now dim with what stands behind
// them (Allard). `vol` is the sky's volume as the pixel takes it: what it took over the clear air (a
// fog bank, the weather's veil) is haze it has counted, and is taken off. The far air's own light on
// this way is a volume's light over what it hid: by day `raw`'s, the volume before the skyline's
// pull-back (the sky over the horizon in this azimuth); by night `vol`'s, with the night's grade on
// it as the far land is drawn (the dome's horizon, the fog bank's city-lit ambient, the city's glow).
// The far haze mixes toward what a sky pixel of that colour gets (`rs_lhz_sky` with the froxels' own
// light `own`, not `lit`, which for the sea already holds the pixel's share of that sum): by day that
// colour's brightness, by night that colour and the froxels' light. The ground extinction comes from
// the lit fog's state (0: no lit fog, the air off, or the lab toggle `lumen_haze_far` off).
fn rs_lhz_far(lit: vec3f, own: vec3f, keep: f32, vol: vec4f, raw: vec4f, dist: f32, ray: vec3f) -> vec4f {
    let fresh = lk_lx_on(LX_BIT_LIT_FOG) && rs_lit_fog_state[0] == skyu.flags.y;
    let sigma = select(0., bitcast<f32>(rs_lit_fog_state[4]), fresh);
    // the froxels end at a view depth, so farther along a ray off the middle of the view
    let t0 = skyu.cluster.y / max(dot(ray, skyu.cam_fwd.xyz), 1e-3);
    let t1 = max(dist, t0);
    let day = smoothstep(-.07, 0., skyu.atmo.y);
    let street = sigma * rs_lhz_path(skyu.eye.y + ray.y * t0, skyu.eye.y + ray.y * t1, t1 - t0);
    let clear_air = rs_spectral_air_tau(t1, ray).g;
    let taken = max(-log(max(vol.a, 1e-6)) - clear_air, 0.);
    let src = mix(vol, raw, day);
    let hid = 1. - src.a;
    let k = exp(-max(street - taken, 0.) * smoothstep(.002, .01, hid));
    let air = rs_photo_sky(min(src.rgb / max(hid, .01), vec3f(6e4)), ray);
    let meet = air * keep + rs_lhz_sky(air, own, keep);
    return vec4f(mix(meet, lit, k), keep * k);
}
