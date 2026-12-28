//! `--edge-history`: silhouettes keep their temporal history while the camera moves.
//!
//! The temporal resolve (sky_resolve.wgsl) drops a pixel's history when the
//! history's texel was sky and the pixel is geometry (or the reverse), or stood
//! at another distance, once the camera moves more than a third of a pixel a
//! frame. On a silhouette the jitter does that every other frame: the edge
//! never accumulates and stands as one-pixel stairs (a tower, a cable or a far
//! hill against the sky or the fog, from a flying camera). With the switch a
//! class or distance that one of the pixel's 3 x 3 neighbours holds is no
//! disocclusion; the neighbourhood clip still bounds what the history adds.
//! Only at an edge that stands still in the world (`moving`, the resolve's own measure):
//! behind a walker or a car the background is newly seen, and its old texel is the walker.
//! Kept there, a passing head left its outlines on the night sky for two seconds.
//!
//! The resolve's text is patched only with the switch on or in the lab. Lab
//! toggle `edge_history` (percent, on from 50).

use std::borrow::Cow;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--edge-history", "--no-edge-history"];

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

/// The frame's `atmo_g.w` bit (256): the switch or the lab's toggle.
pub(crate) fn bit() -> f32 {
    if crate::lab::toggle_u32("edge_history", if launched() { 100 } else { 0 }) >= 50 { 256.0 } else { 0.0 }
}

const CLASS: &str = "if (prev_sky != cur_sky) {";
const DIST_ARM: &str = "} else if (!cur_sky) {";
const DIST_TEST: &str = "smoothstep(0.14, 0.35, rel_err) * smoothstep(0.25, 1.2, speed)";

/// sky_resolve.wgsl with the edges' rule (`on`), or as it is.
pub(crate) fn patch(resolve: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(resolve);
    }
    // (a frame with neither `--tsr` nor `--taa-polish` keeps no such history: none of the three)
    let kept = [CLASS, DIST_ARM, DIST_TEST].iter().filter(|a| resolve.contains(**a)).count();
    debug_assert!(kept == 3 || kept == 0, "sky_resolve.wgsl lost an edge-history anchor");
    let text = resolve
        .replace(CLASS, "if (prev_sky != cur_sky && !eh_class(prev_sky, best_d, d_min, moving)) {")
        .replace(DIST_ARM, "} else if (!cur_sky && !prev_sky) {")
        .replace(DIST_TEST, "smoothstep(0.14, 0.35, rel_err) * smoothstep(0.25, 1.2, speed) * eh_far(prev_dist, dist, d, best_d, d_min, moving)");
    Cow::Owned(text + FUNCTIONS)
}

const FUNCTIONS: &str = r#"
// (`--edge-history`, edge_history.rs; `atmo_g.w` bit 256)
fn eh_on() -> bool {
    return (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 256u) != 0u;
}

// `moving` up to which an edge stands still: about a sixth of a pixel a frame.
const EH_STILL: f32 = 0.01;

// Whether a neighbour holds the history's class (reverse depth: 0 is sky).
fn eh_class(prev_sky: bool, best_d: f32, d_min: f32, moving: f32) -> bool {
    return eh_on() && moving <= EH_STILL && select(best_d > 0.0, d_min <= 0.0, prev_sky);
}

// 0 where the history's distance lies between the nearest and farthest surfaces of an edge
// round this pixel (`dist` at depth `d`), else 1.
fn eh_far(prev_dist: f32, dist: f32, d: f32, best_d: f32, d_min: f32, moving: f32) -> f32 {
    if (!eh_on() || d <= 0.0 || moving > EH_STILL) {
        return 1.0;
    }
    let near = dist * d / max(best_d, d);
    var far = 1e12;
    if (d_min > 0.0) {
        far = dist * d / d_min;
    }
    return select(1.0, 0.0, far > 1.2 * near && prev_dist > 0.85 * near && prev_dist < 1.15 * far);
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    /// The rule in the text and the resolve's `moving`: a tower's edge from a flying camera keeps
    /// its history, the sky a passer-by has just left does not keep the passer-by.
    #[test]
    fn the_sky_behind_a_walker_does_not_keep_the_walker() {
        let on = patch(crate::wgsl!("sky_resolve.wgsl"), true).into_owned();
        assert_eq!(on.matches("d_min, moving)").count(), 2 * on.matches("&& !eh_class(").count());
        let still: f32 = on.split("const EH_STILL: f32 = ").nth(1).unwrap().split(';').next().unwrap().parse().unwrap();
        // (536 lines over 50 degrees, 60 frames a second; what the camera's own motion does not explain)
        let moving = |speed_mps: f32, off_m: f32| {
            let px = speed_mps / 60.0 / off_m * 268.0 / 25f32.to_radians().tan();
            let t = ((px - 0.15) / 0.6).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        assert!(moving(0.0, 300.0) <= still, "a tower, however the camera flies");
        for (speed, off) in [(1.2, 1.5), (1.2, 6.0), (0.9, 20.0), (12.0, 80.0)] {
            assert!(moving(speed, off) > still, "{speed} m/s at {off} m");
        }
    }

    #[test]
    fn edge_history_off_is_as_it_was_and_on_validates() {
        let raw = crate::wgsl!("sky_resolve.wgsl");
        assert_eq!(patch(raw, false), raw);
        for anchor in [CLASS, DIST_ARM, DIST_TEST] {
            assert!(raw.contains(anchor), "{anchor}");
        }
        assert_eq!(raw.matches(CLASS).count(), raw.matches(DIST_ARM).count());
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
