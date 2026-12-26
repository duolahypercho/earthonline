//! (`--room-glass`, off by default; `--no-room-glass`) Small glass in a room with windows, such as
//! a clock's face, a picture's pane or a glass on a table, mirrors that room by a traced ray.
//!
//! Near a window a room's volume seals the sky only in part (about a third at the wall itself). Any
//! seal took the ray away, and the open sky stood in for the unsealed share, whichever way the glass
//! faced: a clock 35 cm from the window wall mirrored the sky at 24,000 cd/m2 and showed a white
//! disc in a room of 100. Rooms that seal the sun too (stations) keep their captured reflections.
//! It is a constant of the shaders, so a live A/B job can flip it.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--room-glass", "--no-room-glass"];

/// Whether `args` ask for it (the last of the two wins).
fn asked(args: &[String]) -> bool {
    args.iter().rev().find(|a| SWITCHES.contains(&a.as_str())).is_some_and(|a| a == SWITCHES[0])
}

pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let on = *ON.get_or_init(|| asked(&std::env::args().collect::<Vec<_>>()));
    crate::lab::toggle_bool("room_glass", on) // a live A/B job's side (lab.rs)
}

/// look_light.wgsl's constant.
pub(crate) fn wgsl() -> String {
    text(on())
}

fn text(on: bool) -> String {
    format!("const ROOM_GLASS: bool = {on};\n")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interior_volumes::{IV_MICRO_AO, IV_PARALLAX_PROBE, IV_PORTAL_BACK, IV_SEAL_SKY, InteriorVolume};
    use crate::look::{self, ShaderFeatures};

    #[test]
    fn it_is_off_and_the_last_switch_wins() {
        let a = |s: &[&str]| asked(&s.iter().map(|x| x.to_string()).collect::<Vec<_>>());
        assert!(!a(&[]) && a(&["--room-glass"]) && !a(&["--room-glass", "--no-room-glass"]) && a(&["--no-room-glass", "--room-glass"]));
    }

    /// The room of the fault: a home's storey, its window wall at the back. By the wall it seals a
    /// third of the sky, which is past the 0.05 that took the ray away and leaves most of the sky in.
    #[test]
    fn by_its_window_a_room_seals_a_third_of_the_sky() {
        let storey = InteriorVolume::from_basis([0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [6.94, 13.84], 3.0, 5.77, IV_SEAL_SKY | IV_MICRO_AO | IV_PARALLAX_PROBE)
            .unwrap()
            .with_portal(0.0, 0.0, IV_PORTAL_BACK, 2.1)
            .with_portal_fade(0.05);
        let seal = |from_window: f32| storey.eval_weight([6.0, 3.7, 13.84 - from_window]);
        assert!((0.35..0.42).contains(&seal(0.35)), "{}", seal(0.35));
        assert!(seal(2.2) > 0.999, "{}", seal(2.2));
    }

    /// On and off, the panes' shaders validate, with the ray and without it.
    #[test]
    fn it_validates_in_the_glass() {
        let traced = || look::city_shader_source_blend_rt(&crate::rt_scene::city_blend_trace_wgsl(2));
        let play = ShaderFeatures {
            interior_volumes: true,
            interior_pbr: true,
            glass_rt: true,
            rt_reflect: true,
            unified_reflect: true,
            window_glass: true,
            uv0_maps: true,
            aaa_buildings: look::AAA_ALL,
            ..ShaderFeatures::ALL
        };
        for (name, f, source) in [
            ("traced", play, &traced as &dyn Fn() -> String),
            ("traced, no volumes", ShaderFeatures { interior_volumes: false, ..play }, &traced),
            ("blended", play, &look::city_shader_source_blend),
            ("plain", ShaderFeatures::NONE, &look::city_shader_source),
        ] {
            let off = look::with_shader_features(f, source);
            assert_eq!(off.matches(&text(false)).count(), 1, "{name}: the constant, off by default");
            crate::cache_visibility_test::validate(&off);
            crate::cache_visibility_test::validate(&off.replace(&text(false), &text(true)));
        }
    }
}
