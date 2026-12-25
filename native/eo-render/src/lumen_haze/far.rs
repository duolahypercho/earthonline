//! (`--lumen-haze`) The street haze past the lit fog's far (lumen_haze/far.wgsl). Lab toggle
//! `lumen_haze_far` (on): off gives the haze that stops growing at 300 m, in a running engine.

use super::swap;

/// What `LhzParams::v.x` holds in a frame with the haze: 1, or 0.75 with the far part off (the
/// shader's `lhz_on` reads both as on).
pub(super) fn on_value() -> f32 {
    if crate::lab::toggle_bool("lumen_haze_far", true) { 1.0 } else { 0.75 }
}

/// lit_fog.wgsl: the integration leaves the haze's extinction at the ground (1/m, the low sun's gain
/// in it) in the state's second word for the resolve; 0 with the far part off.
pub(super) fn fog(text: &mut String) {
    swap(
        text,
        "        lf_state[0] = skyu.flags.y;\n",
        "        lf_state[0] = skyu.flags.y;\n        lf_state[1] = bitcast<u32>(lhz_haze(vec3f(0.)) * step(.9, lhz.v.x));\n",
    );
}

/// sky_resolve.wgsl, after `super::resolve`'s own patches.
pub(super) fn resolve(text: &mut String) {
    swap(text, "    var vol = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n", "    var vol = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n    var lhz_raw = vec4f(0., 0., 0., 1.);\n");
    swap(
        text,
        "        vol = rs_aaa_vol(rs_volume(uv, dist, ray), uv, dist, ray, d, sea_t);\n",
        "        lhz_raw = rs_volume(uv, dist, ray);\n        vol = rs_aaa_vol(lhz_raw, uv, dist, ray, d, sea_t);\n",
    );
    swap(
        text,
        "    let lhz_bare = c;\n",
        "    let lhz_past = rs_lhz_far(lit, lhz_air.rgb, lhz_keep, vol.a, lhz_raw, dist, ray);
    lit = lhz_past.rgb;
    lhz_keep = lhz_past.a;
    let lhz_bare = c;
",
    );
    text.push_str(crate::wgsl!("far.wgsl"));
}
