//! (`--lumen-haze`) The street haze past the lit fog's far (lumen_haze/far.wgsl). Lab toggle
//! `lumen_haze_far` (on): off gives the haze that stops growing at 300 m, in a running engine.

use super::swap;

/// lit_fog.wgsl: the integration leaves the haze's extinction at the ground (1/m, the low sun's gain
/// in it) in the state's fifth word (beams.rs `HEAD`) for the resolve; 0 with the far part off.
pub(super) fn fog(text: &mut String) {
    swap(
        text,
        "        lf_state[0] = skyu.flags.y;\n",
        "        lf_state[0] = skyu.flags.y;\n        lf_state[4] = bitcast<u32>(lhz_haze(vec3f(0.)) * lhz.parts.y);\n        // (natural_sky.rs `far_haze_cut`: with no marine bank, less of the clear day's share)\n        if (lhz.parts.w > 0. && skyu.cloud3.x <= .0002) { lf_state[4] = bitcast<u32>(bitcast<f32>(lf_state[4]) * (1. - lhz.parts.w * min(lhz.v.y / max(lhz_ground(), 1e-9), 1.))); }\n",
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
        "    let lhz_past = rs_lhz_far(lit, lhz_air.rgb, lhz_keep, vol, lhz_raw, dist, ray);
    lit = lhz_past.rgb;
    lhz_keep = lhz_past.a;
    let lhz_bare = c;
",
    );
    text.push_str(crate::wgsl!("far.wgsl"));
}
