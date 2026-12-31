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
//!
//! And sky that something has just left starts afresh, also under a still camera: the
//! resolve knew a new class only by the camera's speed, so behind a passing head the sky
//! began at the noise's dark end (`h = mu - 1.65 sigma`) and took two seconds to clear. A wire
//! the jitter misses for a frame is no such thing: it holds the thin-detail lock (`--tsr`).
//! The sky right beside the passer-by is sky already, but dark from it: it is stored as such
//! (`EH_RING` for its distance) and starts afresh as well. One thin line a frame stayed of it.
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

/// (the `--tsr` path's line for a texel of another class)
const LEFT: &str = "geom_disocc = max(geom_disocc, smoothstep(0.35, 1.5, speed));";

/// (where the `--tsr` path has the pixel's result, and where its distance is stored)
const STORED: &str = "*out_conf = vec2<f32>(new_conf,";
const SKY: &str = "select(65504.0, min(2.0 + dist, 65000.0), dist >= 0.0)";

/// sky_resolve.wgsl with the edges' rule (`on`), or as it is.
pub(crate) fn patch(resolve: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(resolve);
    }
    // (a frame with neither `--tsr` nor `--taa-polish` keeps no such history: none of the three)
    let kept = [CLASS, DIST_ARM, DIST_TEST].iter().filter(|a| resolve.contains(**a)).count();
    debug_assert!(kept == 3 || kept == 0, "sky_resolve.wgsl lost an edge-history anchor");
    let text = resolve
        .replace(LEFT, "geom_disocc = max(geom_disocc, max(smoothstep(0.35, 1.5, speed), eh_left(ha, dist, best_d, prev_lock)));")
        // Preserve the moving-object marker used to uncover the previous frame.
        .replace(STORED, &format!("eh_ring = eh_on() && best_d > 0.0 && moving > EH_STILL;\n        {STORED}"))
        .replace(SKY, "select(select(65504.0, EH_RING, eh_ring), min(2.0 + dist, 65000.0), dist >= 0.0)")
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

// The stored distance of sky with something moving beside it (sky to every reader, over 60000).
const EH_RING: f32 = 64512.0;
var<private> eh_ring: bool = false;

// 1 for sky whose old texel was a surface that is gone from the whole neighbourhood (or sky
// beside a moving one), unless
// that texel was a still thin detail (its lock, 0..1), which the jitter may miss for a frame.
const EH_LOCKED: f32 = 0.02;
fn eh_left(old: f32, dist: f32, best_d: f32, lock: f32) -> f32 {
    let was = old >= 2.0 && old <= 60000.0 || abs(old - EH_RING) < 100.0;
    return select(0.0, 1.0, eh_on() && dist < 0.0 && best_d <= 0.0 && was && lock < EH_LOCKED);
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

    /// A still camera, and a head that has just left this pixel: how dark the sky is after so
    /// many frames, in standard deviations of its noise (the `--tsr` path's own numbers).
    #[test]
    fn sky_a_head_has_left_is_clear_at_once() {
        let on = patch(crate::wgsl!("sky_resolve.wgsl"), true).into_owned();
        assert_eq!(on.matches("eh_left(ha, dist, best_d, prev_lock)").count(), 1);
        let ramp = |a: f32, b: f32, x: f32| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let after = |left: f32, frames: usize| {
            // (the head's own pixels: `moving` 1, so 0.75 of the confidence and a tenth a frame)
            let (mut conf, mut dark) = (0.4f32, f32::MAX);
            for k in 0..frames {
                let gone = if k == 0 { left } else { 0.0 };
                conf *= 1.0 - gone;
                let gamma = 1.65 + (0.72 - 1.65) * gone;
                let fresh = 1.0 / (conf * 10.0 + 1.0) * (1.0 - ramp(0.35, 0.85, conf));
                let a = 0.06f32.max(fresh.min(0.85));
                dark = dark.min(gamma) * (1.0 - (a + (0.85 - a) * gone));
                conf = (conf + 0.1).min(1.0);
            }
            dark
        };
        assert!(after(0.0, 15) > 0.45, "without the rule half a second shows it: {}", after(0.0, 15));
        assert!(after(1.0, 1) < 0.15 && after(1.0, 3) < 0.05, "{} {}", after(1.0, 1), after(1.0, 3));
    }

    /// A head crosses a line of sky pixels under a still camera; the rule's own conditions, from
    /// the text. No pixel it has left keeps its dark, neither its own nor those beside its outline.
    #[test]
    fn no_outline_of_a_passer_by_stays_in_the_sky() {
        let on = patch(crate::wgsl!("sky_resolve.wgsl"), true).into_owned();
        assert!(on.contains("eh_ring = eh_on() && best_d > 0.0 && moving > EH_STILL;"));
        assert!(on.contains("select(select(65504.0, EH_RING, eh_ring), min(2.0 + dist, 65000.0), dist >= 0.0)"));
        let ring: f32 = on.split("const EH_RING: f32 = ").nth(1).unwrap().split(';').next().unwrap().parse().unwrap();
        // (a half float; sky to the resolve and to the camera, also as a quarter of it: cine_camera.wgsl)
        assert_eq!(half(ring), ring);
        assert!(ring > 60000.0 && ring / 4.0 > 16000.0 && ring < 65504.0);
        for step in [1usize, 2, 3, 5] {
            let mut stored = vec![65504.0f32; 200];
            let mut dark = vec![false; 200];
            for frame in 0..20 {
                let head = |x: usize| (40 + frame * step..60 + frame * step).contains(&x);
                let before = stored.clone();
                for x in 1..199 {
                    let near = head(x - 1) || head(x) || head(x + 1);
                    let was = (2.0..=60000.0).contains(&before[x]) || (before[x] - ring).abs() < 100.0;
                    dark[x] = near || (dark[x] && !was);
                    stored[x] = if head(x) { 3.5 } else if near { ring } else { 65504.0 };
                }
                let left: Vec<usize> = (1..199).filter(|x| dark[*x] && !head(x - 1) && !head(*x) && !head(x + 1)).collect();
                assert!(left.is_empty(), "{step} pixels a frame, frame {frame}: {left:?}");
            }
        }
    }

    /// The nearest half float (over 32768: steps of 32).
    fn half(v: f32) -> f32 {
        (v / 32.0).round() * 32.0
    }

    #[test]
    fn edge_history_off_is_as_it_was_and_on_validates() {
        let raw = crate::wgsl!("sky_resolve.wgsl");
        assert_eq!(patch(raw, false), raw);
        let on = patch(raw, true);
        assert_eq!(on.matches(STORED).count(), 1, "keep the uncovered-pixel marker");
        assert_eq!(on.matches("eh_ring = eh_on()").count(), 1, "mark the same resolve result for edge history");
        for anchor in [CLASS, DIST_ARM, DIST_TEST, LEFT, STORED, SKY] {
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
