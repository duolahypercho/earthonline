//! `--history-sharp`: a picture that stays sharp while the camera moves and after it stops.
//!
//! The temporal resolve (sky_resolve.wgsl, the `--tsr` path) reads last frame's picture where this
//! pixel was, mostly between two pixels, which softens it; at full confidence it gave the new frame
//! 6 % whatever had happened, so a slow pan read the same softened picture over and over. With the
//! switch the new frame's weight has a floor where the history is read between pixels: none on a
//! centre (a still camera: as before), `FLOOR` half way. The stored confidence is not touched.
//!
//! (The first rule scaled that confidence by 0.2 half way. It multiplies every frame, so a moving
//! pixel kept about one sample and the raw jittered frame showed: flashing in every moving shot,
//! 18-air 0.66 % of pixels without it, 3.84 % with.) The model: CAMERA's film3/flicker_model.py.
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

/// The least weight of the new frame where the history is read half way between pixels. In the
/// model it flickers 5 % more than without the switch (0.16: 11 %).
pub const FLOOR: f32 = 0.12;

/// The `--tsr` path's alone: the other resolves have a `LAST` too.
const TSR: &str = "let valid_decay = motion_decay * (1.0 - geom_disocc)";
const LAST: &str = "a = max(a, 1.0 / (skyu.taa.y + 1.0));";

/// sky_resolve.wgsl with the rule (`on`), or as it is.
pub(crate) fn patch(resolve: &str, on: bool) -> Cow<'_, str> {
    // (a frame without `--tsr` has no such line)
    let Some(at) = resolve.find(TSR).and_then(|t| resolve[t..].find(LAST).map(|i| t + i)) else {
        return Cow::Borrowed(resolve);
    };
    if !on {
        return Cow::Borrowed(resolve);
    }
    let mut text = resolve.to_string();
    text.insert_str(at, "a = max(a, hs_floor(prev_uv * hist_dims, reactive));\n        ");
    Cow::Owned(text + &functions())
}

fn functions() -> String {
    format!(
        r#"
// (`--history-sharp`, history_sharp.rs; `atmo_g.w` bit 16384) The new frame's least weight for a
// history read at `at` (px): 0 on a pixel's centre. Reactive water keeps its own rule.
fn hs_floor(at: vec2<f32>, reactive: f32) -> f32 {{
    if ((u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 16384u) == 0u) {{
        return 0.0;
    }}
    let f = fract(at - 0.5);
    let between = 4.0 * f * (1.0 - f);
    return {FLOOR:?} * max(between.x, between.y) * (1.0 - clamp(reactive, 0.0, 1.0));
}}
"#
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    /// A moving pixel keeps 6 frames' worth of samples or more, at the worst sub-pixel offset.
    #[test]
    fn history_sharp_keeps_a_moving_pixels_samples() {
        let raw = crate::wgsl!("sky_resolve.wgsl");
        let on = patch(raw, true);
        // nothing the rule adds feeds the stored confidence: it would compound frame on frame
        let stored = "let valid_decay = motion_decay * (1.0 - geom_disocc) * (1.0 - reactive * reactive * 0.75) * (1.0 - moving * 0.25);";
        assert!(on.contains(stored), "the stored confidence is scaled");
        // an exponential blend of weight `a` averages (2 - a) / a samples
        assert!((2.0 - FLOOR) / FLOOR >= 6.0);
    }

    #[test]
    fn history_sharp_off_is_as_it_was_and_on_validates() {
        let raw = crate::wgsl!("sky_resolve.wgsl");
        assert_eq!(patch(raw, false), raw);
        assert!(patch(raw, true).contains("hs_floor(prev_uv"));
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
