//! `--room-lamp-limit` (off; lab toggle `room_lamp_limit`, cd/m2, read when the tracing passes are
//! built): what one gathering ray takes from a glowing face in a room has a ceiling.
//!
//! A lamp's bulb or diffuser is some thousands to a hundred thousand cd/m2 on a few square
//! centimetres. A probe's ray stands for a fifth of a steradian, hundreds of times what the lamp
//! fills, so the ray that meets one gives the wall a light that is not there: a pale disc, which
//! the history holds for a while. The lamp's light is in the lamp list already and reaches the
//! room from there, so the ray's share is that light a second time.
//!
//! With the switch a ray that gathers light reads at most `CAP` cd/m2 from a face in an interior
//! volume, in the face's own colour. Lit shades, pendants' opal globes and screens are dimmer and
//! keep their light. The eye and mirrors see every face as it was, and nothing outside the
//! volumes changes. The faces already dark to gathering rays (true-luminance lamp faces, the
//! listed ones of lamps_once.rs) stay so.
pub const SWITCHES: [&str; 2] = ["--room-lamp-limit", "--no-room-lamp-limit"];
const TOGGLE: &str = "room_lamp_limit";
const CAP: u32 = 3000;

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

/// The ceiling in force, cd/m2; 0: as without the switch.
pub fn cap() -> u32 {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return if on { CAP } else { 0 };
    }
    let asked = crate::facade::last_switch(crate::rt_gi::process_args(), SWITCHES[0], SWITCHES[1]);
    crate::lab::toggle_u32(TOGGLE, if asked { CAP } else { 0 })
}

/// Where rt_scene.wgsl `rt_hit_ex` has the hit's emission: before the panes' part.
const AT: &str = "    let is_lm_hit = kind == 9u || kind == 10u;\n";

/// A tracing pass and its scene (rt_scene.rs `module_source`). A pass that does not gather, or a
/// scene without interior volumes, keeps its text.
pub(crate) fn module(pass: &str, s: &mut String) {
    let cap = cap();
    // (as ray_turf.rs tells a gathering pass; the world's probes gather too)
    let gathers = pass.contains("fn rc_trace(")
        || if pass.contains("const RT_PASS_GI") { pass.contains("const RT_PASS_GI: bool = true;") } else { pass.contains("fn rt_trace(") };
    if cap == 0 || !gathers || !s.contains("fn rt_iv_eval(") {
        return;
    }
    crate::rt_waves::swap(s, AT, &format!("    r.emissive = rll_limit(r.emissive, o + d * h.t);\n{AT}"));
    s.push_str(&format!(
        "
// (`--room-lamp-limit`; room_lamp_limit.rs) `e` in scene units, `p` the hit.
fn rll_limit(e: vec3f, p: vec3f) -> vec3f {{
    let y = dot(e, vec3f(.2126, .7152, .0722));
    let most = {:?};
    if (!(y > most) || !(rt_iv_eval(p).seal_sky > .5)) {{ return e; }}
    return e * (most / y);
}}
",
        f64::from(cap) / eo_look::phys::lux_per_unit() as f64
    ));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn room_lamp_limit_is_off_until_named_and_its_gathering_pass_validates() {
        assert!(SWITCHES.iter().all(|s| accepts(s)) && !accepts("--room-lamp"));
        let features = ShaderFeatures {
            rt_gi: true, rt_refine: true, surface_lighting: true, interior_pbr: true, interior_volumes: true,
            radiance_cache: true, light_field: true, ..ShaderFeatures::NONE
        };
        with_shader_features(features, || {
            let off = with(false, crate::rt_gi::shader_source);
            assert!(!off.contains("rll_limit"));
            let source = with(true, crate::rt_gi::shader_source);
            assert!(source.contains("r.emissive = rll_limit(r.emissive, o + d * h.t);"));
            let module = naga::front::wgsl::parse_str(&source).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&source)));
        });
    }
}
