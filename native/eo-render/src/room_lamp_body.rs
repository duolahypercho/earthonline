//! `--room-lamp-body` (off; lab toggle `room_lamp_body`; follows `--interior-light`): in a room, a
//! glowing face that a lamp of the list stands for gives a gathering ray nothing.
//!
//! A lamp's bulb, globe or lit strip is a few square centimetres of some thousands of cd/m2, and
//! its light is already in the lamp list, which lights every hit with a shadow ray. A probe's ray
//! stands for hundreds of times what such a face fills, so the one probe whose ray met it held a
//! round pale spot, 20 to 40 cm across, on a wall (Beaver Street: the pendant's globe and the
//! hood's strip), and that light came on top of the lamp's own.
//!
//! The rule reads geometry and the list, never names: the hit lies in an interior volume, and a
//! room lamp's glass or `REACH_M` passes it. The eye and mirrors see the face as before. A glowing
//! face that no lamp stands for keeps its light (`--room-lamp-limit` caps it).
pub const SWITCHES: [&str; 2] = ["--room-lamp-body", "--no-room-lamp-body"];
const TOGGLE: &str = "room_lamp_body";
/// How far past a lamp's glass (or its tube's half length) a face is still that lamp's own.
pub const REACH_M: f32 = crate::lamps_once::REACH_M;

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

/// Whether the tracing passes built now hold the rule.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let asked = crate::room_base::part(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_bool(TOGGLE, asked)
}

/// What the text below says, for the tests: a face at `p` is the own face of a lamp at `lamp`
/// whose record carries `size` (a bulb: its glass's radius below 0; a tube: its half length).
#[cfg(test)]
pub(crate) fn stands_for(p: [f32; 3], lamp: [f32; 3], size: f32) -> bool {
    let d: f32 = (0..3).map(|k| (p[k] - lamp[k]).powi(2)).sum::<f32>().sqrt();
    d <= REACH_M + size.abs()
}

/// Where rt_scene.wgsl `rt_hit_ex` has the hit's emission: before the panes' part.
const AT: &str = "    let is_lm_hit = kind == 9u || kind == 10u;\n";

/// A tracing pass and its scene (rt_scene.rs `module_source`). A pass that does not gather, or a
/// scene without interior volumes, keeps its text.
pub(crate) fn module(pass: &str, s: &mut String) {
    // (as room_lamp_limit.rs tells a gathering pass; the world's probes gather too)
    let gathers = pass.contains("fn rc_trace(")
        || if pass.contains("const RT_PASS_GI") { pass.contains("const RT_PASS_GI: bool = true;") } else { pass.contains("fn rt_trace(") };
    if !on() || !gathers || !s.contains("fn rt_iv_eval(") {
        return;
    }
    crate::rt_waves::swap(s, AT, &format!("    r.emissive = rlb_own(r.emissive, o + d * h.t);\n{AT}"));
    s.push_str(&format!(
        "
// (`--room-lamp-body`; room_lamp_body.rs) Nothing where a room lamp of the list stands for the face.
fn rlb_own(e: vec3f, p: vec3f) -> vec3f {{
    if (!any(e > vec3f(0.)) || !(rt_water.lights.x > .5) || !(rt_iv_eval(p).seal_sky > .5)) {{ return e; }}
    let count = min(rt_local_count[0], min(u32(rt_water.lights.z + .5), 1024u));
    var cursor = rt_candidates(p, count);
    for (var i = rt_next_local(&cursor, 0u, count); i < count; i = rt_next_local(&cursor, i + 1u, count)) {{
        let li = rt_fetch_local_light(i);
        if (!((li.kind == 4u || li.kind == 11u) && li.cos_outer < 0. && li.intensity > 0.)) {{ continue; }}
        if (distance(li.pos, p) <= {:?} + abs(li.size)) {{ return vec3f(0.); }}
    }}
    return e;
}}
",
        f64::from(REACH_M)
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    /// Beaver Street's own glowing faces and lamps, parcel metres (terrace.glb and
    /// fitted-room.glb; house.rs `lamps`): each face is its lamp's, so a gathering ray takes
    /// nothing from it and the lamp's lumens alone light the room.
    #[test]
    fn a_lamps_own_face_is_dark_to_gathering_and_a_screen_is_not() {
        let pendant = [3.102, 1.989, 6.522];
        for p in [[3.102, 2.080, 6.522], [3.135, 2.012, 6.522], [3.102, 1.944, 6.522]] {
            assert!(stands_for(p, pendant, -0.08), "the globe {p:?}");
        }
        // the hood's strip, 0.47 m long, and its two lamps
        let hood = [[0.472, 1.652, 9.741], [0.481, 1.652, 9.359]];
        for k in 0..=16 {
            let p = [0.477, 1.664, 9.314 + 0.472 * k as f32 / 16.0];
            assert!(hood.iter().any(|&l| stands_for(p, l, -0.03)), "the strip {p:?}");
        }
        assert!(!stands_for([3.102, 1.2, 6.522], pendant, -0.08), "0.8 m under the pendant");
        assert!(!stands_for([4.0, 1.99, 6.522], pendant, -0.08), "a screen across the table");
    }

    #[test]
    fn room_lamp_body_is_off_until_named_and_its_gathering_pass_validates() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-lamp"));
        let features = ShaderFeatures {
            rt_gi: true, rt_refine: true, surface_lighting: true, interior_pbr: true, interior_volumes: true,
            radiance_cache: true, light_field: true, ..ShaderFeatures::NONE
        };
        with_shader_features(features, || {
            let off = with(false, crate::rt_gi::shader_source);
            assert!(!off.contains("rlb_own"));
            let source = with(true, || crate::room_lamp_limit::with(true, crate::rt_gi::shader_source));
            assert!(source.contains("r.emissive = rlb_own(r.emissive, o + d * h.t);"));
            assert!(source.contains("rll_limit"), "it lives beside --room-lamp-limit");
            let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        });
    }
}
