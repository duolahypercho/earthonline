//! `--far-roofs` and `--far-walls`: what the far layer's roofs and walls look
//! like (hlod_draw.wgsl `FL_ROOF_TOPS`, `FL_WALL_LIFE`). Both off by default;
//! off, the far shader draws as before.
//!
//! - `--far-roofs`: a flat roof keeps its own measured colour (dark, grey or
//!   pale, from building to building) and carries plant with height: the sides
//!   the eye sees and the shade the key light throws.
//! - `--window-rule`: one rule for which windows are lit, how brightly and in
//!   what colour, at every distance (rooms.wgsl `wl_window`, `WL_LEVEL`).
//! - `--far-walls`: each window has its own blind and room, stone and precast
//!   windows are darker than the wall, lit windows differ in level and lamp,
//!   and the walls carry the rain's streaks.

pub const SWITCHES: [&str; 8] = ["--eave-lamps", "--no-eave-lamps", "--far-roofs", "--no-far-roofs", "--far-walls", "--no-far-walls", "--window-rule", "--no-window-rule"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// What the last of `on` and `off` among `args` says; off when neither is given.
fn last(args: &[String], on: &str, off: &str) -> bool {
    args.iter().rev().find(|a| *a == on || *a == off).is_some_and(|a| a == on)
}

fn from_env(on: &str, off: &str) -> bool {
    last(&std::env::args().collect::<Vec<_>>(), on, off)
}

/// `--far-roofs`.
pub fn roofs() -> bool {
    from_env("--far-roofs", "--no-far-roofs")
}

/// `--far-walls`.
pub fn walls() -> bool {
    from_env("--far-walls", "--no-far-walls")
}

/// `--window-rule`.
pub fn window_rule() -> bool {
    from_env("--window-rule", "--no-window-rule")
}

/// rooms.wgsl with `--window-rule`'s constant as this process was started (off: the text as it is).
pub fn rooms_wgsl(src: &str) -> String {
    if window_rule() { src.replace(WL_OFF, WL_ONWARD) } else { src.to_string() }
}

/// rooms.wgsl's constant, off and on.
pub const WL_OFF: &str = "const WL_ON: bool = false;";
pub const WL_ONWARD: &str = "const WL_ON: bool = true;";

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn far_wear_is_off_unless_asked_and_the_last_switch_wins() {
        let args = |a: &[&str]| a.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(!last(&args(&["eo-app"]), "--far-roofs", "--no-far-roofs"));
        assert!(last(&args(&["eo-app", "--far-roofs"]), "--far-roofs", "--no-far-roofs"));
        assert!(!last(&args(&["eo-app", "--far-roofs", "--no-far-roofs"]), "--far-roofs", "--no-far-roofs"));
        for s in SWITCHES {
            assert!(accepts(s));
        }
    }

    #[test]
    fn the_far_shader_validates_with_the_switches_off_and_on() {
        use crate::look::{self, ShaderFeatures};
        use wgpu::naga;
        let play = ShaderFeatures { aaa_buildings: look::AAA_ALL, window_depth: true, ..ShaderFeatures::ALL };
        for (label, features) in [("play", play), ("plain", ShaderFeatures::NONE)] {
            let off = look::with_shader_features(features, || {
                format!("{}\n{}{}", look::city_shader_source_far(), crate::hlod::far_constants_wgsl(&Default::default()), crate::hlod::draw_wgsl())
            });
            assert!(off.contains("const FL_ROOF_TOPS: bool = false;") && off.contains("const FL_WALL_LIFE: bool = false;"));
            let on = off.replace("const FL_ROOF_TOPS: bool = false;", "const FL_ROOF_TOPS: bool = true;").replace("const FL_WALL_LIFE: bool = false;", "const FL_WALL_LIFE: bool = true;");
            assert!(off.contains(WL_OFF), "{label}: the far shader holds rooms.wgsl");
            let ruled = off.replace(WL_OFF, WL_ONWARD);
            let near = look::with_shader_features(features, look::city_shader_source);
            assert!(near.contains(WL_OFF) && near.contains("fn lm_authored4("));
            let near_ruled = near.replace(WL_OFF, WL_ONWARD);
            for (side, src) in [("off", &off), ("on", &on), ("window rule, far", &ruled), ("window rule, near", &near_ruled)] {
                let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label} {side}: {}", e.emit_to_string(src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{label} {side}: {}", e.emit_to_string(src)));
            }
        }
    }
}
