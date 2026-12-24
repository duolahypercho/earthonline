//! `--probe-handover`: the scene probe gives way to the sky's coefficients without a step.
//!
//! A surface's soft reflection is the scene probe below roughness 0.5 and the sky's spherical
//! harmonics from 0.5 on. The blend that hid the change is compiled out with the unified
//! reflections, so a scanned wood or enamel whose roughness wavers about 0.5 broke into pale
//! flakes, worst in rooms, where the sky's coefficients are far brighter than the room. With this
//! switch the change takes the range 0.5 to 0.7 outdoors, and a room that is open to the sun
//! (an interior volume without a sun seal) keeps the probe at every roughness.
//! look_light.wgsl, `PROBE_HANDOVER`.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--probe-handover", "--no-probe-handover"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the command line asks for it (off).
pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| requested(std::env::args()))
}

/// The switch, or the lab's toggle `probe_handover` in a running engine.
pub(crate) fn wanted() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    crate::lab::toggle_bool("probe_handover", on())
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    pub(crate) static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{self, ShaderFeatures};

    #[test]
    fn probe_handover_follows_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()));
        assert!(requested(["--no-probe-handover", "--probe-handover"].into_iter()));
        assert!(!requested(["--probe-handover", "--no-probe-handover"].into_iter()));
    }

    const STEP: &str = "if (!SF_AAA_BRDF || sharp > 0.0 || lk_phys() <= 0.0) {";
    const RANGE: &str = "probe_w = 1.0 - lk_smooth(0.5, 0.7, rough);";
    const ROOM: &str = "probe_w = max(probe_w, iv.weight - iv.seal_sun);";

    fn city(f: ShaderFeatures, handover: bool) -> String {
        FORCED.with(|s| s.set(Some(handover)));
        let src = look::with_shader_features(f, || look::city_shader_source_class(look::CITY_GENERAL));
        FORCED.with(|s| s.set(None));
        src
    }

    /// One text or the other, and the shader builds with both.
    #[test]
    fn the_city_builds_with_and_without_the_handover() {
        use wgpu::naga;
        // (`ShaderFeatures::ALL` is without the building shading, the shared reflections and the
        // interior volumes: these are the text's own)
        let f = ShaderFeatures {
            aaa_buildings: look::AAA_ALL,
            unified_reflect: true,
            interior_volumes: true,
            rt_gi: true,
            rt_reflect: true,
            ..ShaderFeatures::ALL
        };
        for on in [false, true] {
            let src = city(f, on);
            let has = |s: &str| src.matches(s).count();
            assert_eq!((has(STEP), has(RANGE), has(ROOM)), if on { (0, 1, 1) } else { (1, 0, 0) }, "handover {on}");
            let module = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("handover {on}: {}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("handover {on}: {}", e.emit_to_string(&src)));
        }
    }

    /// Without the unified reflections the old blend still runs, and the text stays as it is.
    #[test]
    fn builds_that_keep_the_old_blend_keep_their_text() {
        let f = ShaderFeatures { aaa_buildings: look::AAA_ALL, ..ShaderFeatures::NONE };
        let text = city(f, false);
        assert!(text.contains(STEP), "the building shading is in this build");
        assert_eq!(city(f, true), text);
    }
}
