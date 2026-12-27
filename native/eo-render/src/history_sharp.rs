//! `--history-sharp`: a picture that stays sharp while the camera moves and after it stops.
//!
//! The temporal resolve (sky_resolve.wgsl, the `--tsr` path) reads last frame's picture where this
//! pixel was, mostly between two pixels, which softens it; held at full confidence it gave the new
//! frame 6 % whatever had happened, so a slow pan read the same softened picture over and over, and
//! stayed soft long after the camera stopped. With the switch a history read between pixels is
//! trusted that much less (0.8 of its confidence at half way, none of it lost on a centre), so the
//! new frame gets more until the picture is sharp again. A still camera reads on centres: as before.
//! The model: CAMERA's film3/resolve_model.py.
//!
//! The resolve's text is patched only with the switch on or in the lab. Lab toggle `history_sharp`
//! (percent, on from 50).

use std::borrow::Cow;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--history-sharp", "--no-history-sharp"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]))
}

/// Whether the resolve's text carries the rule: the switch, or the lab.
pub(crate) fn compiled() -> bool {
    launched() || crate::lab::enabled()
}

/// The frame's `atmo_g.w` bit (16384): the switch or the lab's toggle.
pub(crate) fn bit() -> f32 {
    if crate::lab::toggle_u32("history_sharp", if launched() { 100 } else { 0 }) >= 50 { 16384.0 } else { 0.0 }
}

const DECAY: &str = "let valid_decay = motion_decay * (1.0 - geom_disocc) * (1.0 - reactive * reactive * 0.75) * (1.0 - moving * 0.25);";

/// sky_resolve.wgsl with the rule (`on`), or as it is.
pub(crate) fn patch(resolve: &str, on: bool) -> Cow<'_, str> {
    // (a frame without `--tsr` keeps no such confidence)
    if !on || !resolve.contains(DECAY) {
        return Cow::Borrowed(resolve);
    }
    let text = resolve.replace(DECAY, "let valid_decay = motion_decay * (1.0 - geom_disocc) * (1.0 - reactive * reactive * 0.75) * (1.0 - moving * 0.25) * hs_trust(prev_uv * hist_dims, reactive);");
    Cow::Owned(text + FUNCTIONS)
}

const FUNCTIONS: &str = r#"
// (`--history-sharp`, history_sharp.rs; `atmo_g.w` bit 16384) How far a history read at `at` (px)
// is trusted: 1 on a pixel's centre, 0.2 half way between two. Reactive water keeps its own rule.
fn hs_trust(at: vec2<f32>, reactive: f32) -> f32 {
    if ((u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 16384u) == 0u) {
        return 1.0;
    }
    let f = fract(at - 0.5);
    let between = 4.0 * f * (1.0 - f);
    return 1.0 - 0.8 * max(between.x, between.y) * (1.0 - clamp(reactive, 0.0, 1.0));
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn history_sharp_off_is_as_it_was_and_on_validates() {
        let raw = crate::wgsl!("sky_resolve.wgsl");
        assert_eq!(patch(raw, false), raw);
        assert!(raw.contains(DECAY));
        let play = ShaderFeatures { taa_polish: true, camera: true, camera_bits: crate::cine_post::CAM_BITS_ALL, ..ShaderFeatures::ALL };
        for features in [ShaderFeatures::NONE, ShaderFeatures::ALL, play] {
            with_shader_features(features, || {
                crate::lab::with_lab(|| {
                    let src = crate::sky::resolve_source(&crate::look::look_common_source());
                    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                });
            });
        }
    }
}
