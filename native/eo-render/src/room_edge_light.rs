//! `--room-edge-light` (off; lab toggle `room_edge_light`, read when the composite is built): a
//! room's thin things and edges take traced light too.
//!
//! The traced light has half the picture's resolution. The composite gives a pixel the samples of
//! the four half-resolution places round it that lie at its own depth; where none does (a chair's
//! rail, a banister's spindle, the top edge of a shelf or a curtain's hem) it adds nothing, and the
//! pixel keeps the drawn face's own fixed room light. Under `--rooms-by-traced-light` that light is
//! several times a dim room's, so such edges printed rows of bright specks that moved with the
//! camera.
//!
//! The mirror part is the same: with no sample the drawn environment stayed, and with it the volume's
//! fixed light. With the switch a room's face takes the gathered light there.
//!
//! With the switch such a pixel in an interior volume takes the light of the places up to three
//! half-resolution pixels away, the ones near its depth and facing its way first. No ray and no
//! pass more; up to 49 reads for the few pixels that had none.
use crate::rt_waves::swap;

pub const SWITCHES: [&str; 2] = ["--room-edge-light", "--no-room-edge-light"];
const TOGGLE: &str = "room_edge_light";

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

#[cfg(test)]
thread_local! { static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) }; }

/// (tests) The switch for this thread alone, inside `body`.
#[cfg(test)]
pub(crate) fn with<R>(on: bool, body: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            FORCED.set(self.0);
        }
    }
    let _restore = Restore(FORCED.replace(Some(on)));
    body()
}

pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let asked = crate::facade::last_switch(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_bool(TOGGLE, asked)
}

const CALLS: [&str; 2] = [
    "let s = rc_upsample(rc_gi, rc_gi_z, p, vd, n_up, true);",
    "let s = rc_upsample(rc_gi, rc_gi_z, p, vd, true);",
];
const GUARDED: &str = "var s = rc_value(vec4f(0.), 0.);\n        if (lp_owned) {";
const USE: &str = "        if (s.w > 0.0) {\n            let ga = textureLoad(rc_gb_a, p, 0);\n            let gb = textureLoad(rc_gb_b, p, 0);\n            let n = n_up;\n";

/// The composite's source.
pub(crate) fn composite(s: &mut String) {
    let f = crate::look::shader_features();
    if !(on() && f.rt_gi && !f.path_trace && f.interior_volumes_active()) {
        return;
    }
    // With the probes' visibility the call is already a `var s` inside `if (lp_owned)`
    // (lumen/mod.rs `guarded_composite`, which ran first and counts the call's text). A pixel the
    // half-resolution samples do not own is exactly such an edge: it takes the fill as well.
    match CALLS.into_iter().find(|c| s.contains(c)) {
        Some(call) => swap(s, call, &call.replacen("let s", "var s", 1)),
        None => assert!(s.contains(GUARDED), "--room-edge-light: the composite's upsample of the traced light"),
    }
    swap(s, USE, &format!("        if (s.w <= 0.0 && in_box > 0.0) {{ s = rc_room_edge(p, vd, n_up); }}\n{USE}"));
    swap(s, APPLIED, &format!("{NO_MIRROR}{APPLIED}"));
    s.push_str(FILL);
}

const APPLIED: &str = "        if (fade > 0.0 && s.w > 0.0) {\n";
/// A room's face whose mirror ray gave no sample: what the drawn environment would have shown is
/// replaced by the gathered light times the face's reflectance, as a rough face's is.
const NO_MIRROR: &str = "        if (s.w <= 0.0 && fade > 0.0 && in_box > 0.0 && !is_glass && !is_person && !rc_skip_refl && broad.a > 0.) {
            let drawn = textureLoad(rc_gb_c, p, 0);
            let limit = rc_view.misc.y - 1.;
            // (the share the block above has not already replaced)
            var done = 0.;
            if (limit > 0. && drawn.a >= max(0., limit - 0.10)) { done = (1. - rc_ray_weight(drawn.a, limit)) * clamp(broad.a, 0., 1.); }
            add += fade * (clamp(broad.a, 0., 1.) - done) * (textureLoad(rc_gb_d, p, 0).rgb * broad.rgb - drawn.rgb);
            any_term = true;
        }
";
const FILL: &str = "
// (`--room-edge-light`; room_edge_light.rs) The traced light for a pixel no place round it
// shares a depth with.
fn rc_room_edge(p: vec2i, vd: f32, n: vec3f) -> RcSample {
    let hd = vec2i(rc_view.size.xy);
    let fd = vec2i(rc_view.size.zw);
    var sum = vec4f(0.);
    var wsum = 0.;
    var directional = 0.;
    // 3 half-resolution pixels each way first; where no place there holds light, 15 and then 75
    for (var step = 1; step <= 25 && !(wsum > 1e-20); step *= 5) {
    for (var dy = -3; dy <= 3; dy++) {
        for (var dx = -3; dx <= 3; dx++) {
            let q = clamp(p / 2 + vec2i(dx, dy) * step, vec2i(0), hd - 1);
            let z = textureLoad(rc_gi_z, q, 0);
            if (z.r < 0.) { continue; }
            let g = textureLoad(rc_gb_n, min(q * 2, fd - 1), 0);
            let facing = max(dot(n, normalize(g.xyz * 2. - 1.)), 0.);
            let w = exp(-min(abs(z.r - vd) / (.02 * vd + .02), 20.) - f32(dx * dx + dy * dy) / 8.) * (facing * facing + .05);
            sum += textureLoad(rc_gi, q, 0) * w;
            directional += z.g * w;
            wsum += w;
        }
    }
    }
    if (!(wsum > 1e-20)) { return rc_value(vec4f(0.), 0.); }
    return RcSample(sum / wsum, 1., directional / wsum);
}
";

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn room_edge_light_is_off_until_named_and_its_composite_validates() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-edge"));
        for (rt_refine, guarded) in [(false, false), (true, false), (false, true), (true, true)] {
            let features = ShaderFeatures {
                rt_gi: true, rt_refine, surface_lighting: true, interior_pbr: true, interior_volumes: true,
                radiance_cache: true, light_field: true, ..ShaderFeatures::NONE
            };
            with_shader_features(features, || crate::rt_gi::with_lumen_screen_probes(guarded, || crate::rt_gi::with_lumen_probe_visibility(guarded, || {
                let off = with(false, crate::rt_composite::shader_source);
                assert!(!off.contains("rc_room_edge"));
                let source = with(true, crate::rt_composite::shader_source);
                assert!(source.contains("{ s = rc_room_edge(p, vd, n_up); }"));
                assert_eq!(source.contains("if (lp_owned) {"), guarded);
                let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            })));
        }
    }
}
