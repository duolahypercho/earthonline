//! `--lens-streaks` (off): the long level line through each bright lamp under `--anamorphic`.
//!
//! The line is a cinema lens's: up to 560 px each way, held for as long as the lamp is in view.
//! Without the switch a lamp draws the round lens's short diffraction spikes, which the camera
//! has under `--no-anamorphic`, as night photographs taken through ordinary lenses show it
//! (San Francisco, Stockton Tunnel, 2020; New York, 2017). The meter still picks the same
//! sources, and the oval bokeh, the sun and its ghosts stay as `--anamorphic` draws them.
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--lens-streaks", "--no-lens-streaks"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn requested<S: AsRef<str>>(args: impl Iterator<Item = S>) -> bool {
    args.filter(|a| accepts(a.as_ref())).last().is_some_and(|a| a.as_ref() == SWITCHES[0])
}

/// Whether the line is asked for: the command line (off), or the resident lab's toggle
/// `lens_streaks` (an A/B's side; outside the lab, unset).
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(forced) = FORCED.with(|f| f.get()) {
        return forced;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    crate::lab::toggle_bool("lens_streaks", *ON.get_or_init(|| requested(std::env::args())))
}

#[cfg(test)]
thread_local! {
    /// (tests) The switch for the shaders this thread builds, whatever the command line says.
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cine_post::{self, CAM_BITS_ALL};
    use crate::look::{LookOptions, LookProfile, ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn lens_streaks_follow_the_last_switch() {
        assert!(!requested(std::iter::empty::<&str>()), "off by default");
        assert!(requested(["--no-lens-streaks", "--lens-streaks"].into_iter()));
        assert!(!requested(["--lens-streaks", "--no-lens-streaks"].into_iter()));
    }

    #[test]
    fn lens_streaks_follow_the_labs_side() {
        let _held = crate::lab::test_toggles();
        assert!(!on(), "off by default");
        for side in [true, false] {
            crate::lab::set_toggles(Some([("lens_streaks".to_string(), u8::from(side).to_string())].into()));
            assert_eq!(on(), side);
        }
        crate::lab::set_toggles(None);
    }

    fn post(anamorphic: bool, streaks: bool) -> (String, String) {
        let mut o = LookOptions { look: LookProfile::Cinematic, anamorphic, ..Default::default() };
        o.sky.cine_camera = true;
        o.sky.cam_bits = CAM_BITS_ALL;
        FORCED.with(|f| f.set(Some(streaks)));
        let out = with_shader_features(ShaderFeatures::of(&o, false, false, false), || (cine_post::shader_source(), cine_post::camera_compute_source()));
        FORCED.with(|f| f.set(None));
        out
    }

    /// The body of the pass's `cam_spikes`.
    fn spikes(src: &str) -> &str {
        let from = src.find("fn cam_spikes(").expect("the pass has cam_spikes");
        &src[from..from + src[from..].find("\n}\n").expect("its end")]
    }

    #[test]
    fn lens_streaks_change_only_what_a_lamp_draws() {
        let ((on, meter_on), (off, meter_off), (round, _)) = (post(true, true), post(true, false), post(false, false));
        let (line, star) = ("acc += anamorphic_streak(", "vec3<f32>(CAM_FLARE_SPIKE.y)");
        assert!(spikes(&on).contains(line) && !spikes(&on).contains(star), "on: the line");
        assert!(!spikes(&off).contains(line) && spikes(&off).contains(star), "off: the short spikes");
        assert_eq!(spikes(&off), spikes(&round), "the spikes are the round lens's");
        assert_eq!(meter_on, meter_off, "the meter picks the same sources");
        assert_eq!(on.replacen(spikes(&on), "", 1), off.replacen(spikes(&off), "", 1), "nothing else of the pass moves");
        assert!(off.contains("0.625 * cos(th)"), "the oval bokeh stays");
        assert_eq!(post(false, true).0, round, "without --anamorphic there is no line to draw");
        for src in [&on, &off] {
            let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        }
    }
}
