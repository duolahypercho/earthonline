//! `--carried-history` (off by default; lab toggle `carried_history`, percent, on from 50):
//! what moves with the camera keeps its history.
//!
//! The temporal resolve (sky_resolve.wgsl, the `--tsr` path) reads a moving surface's
//! history where it was (its velocity), and then calls it "moving" by its motion through
//! the world alone. The player's car in the chase camera, its driver, a train ridden
//! alongside: they stand still on the screen and move through the world at road speed, so
//! their history was clipped to 0.72 of the neighbourhood's spread, its confidence capped
//! and its thin-detail lock off. Edges stood as stairs and panel gaps as rows of dots.
//! The other two resolve paths already go by the screen's motion. With the switch a
//! surface is moving only if it moves both through the world and on the screen. What is
//! carried (the first without the second) keeps a narrower box than a still surface,
//! `CARRIED_GAMMA`: the city's reflections do slide over it.

use std::borrow::Cow;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--carried-history", "--no-carried-history"];
/// The history box of a carried surface, in standard deviations (a still one: up to 1.85).
pub const CARRIED_GAMMA: f32 = 1.25;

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

/// The frame's `atmo_g.w` bit (32768): the switch or the lab's toggle.
pub(crate) fn bit() -> f32 {
    if crate::lab::toggle_u32("carried_history", if launched() { 100 } else { 0 }) >= 50 { 32768.0 } else { 0.0 }
}

const MOVING: &str = "moving = smoothstep(0.15, 0.75, length(obj_v * hist_dims));";
const GAMMA: &str = "gamma = mix(gamma, 0.72, max(moving, geom_disocc));";

/// sky_resolve.wgsl with the rule (`on`), or as it is.
pub(crate) fn patch(resolve: &str, on: bool) -> Cow<'_, str> {
    // (a build without `--tsr` has neither line)
    if !on || !resolve.contains(MOVING) {
        return Cow::Borrowed(resolve);
    }
    debug_assert!(resolve.contains(GAMMA), "sky_resolve.wgsl lost a carried-history anchor");
    let text = resolve
        .replace(MOVING, "moving = smoothstep(0.15, 0.75, ch_moving_px(v, obj_v, hist_dims));")
        .replace(GAMMA, &format!("{GAMMA}\n        gamma = min(gamma, ch_box(v, cam_v, cam_proj_ok, hist_dims));"));
    Cow::Owned(text + FUNCTIONS)
}

const FUNCTIONS: &str = r#"
// (`--carried-history`, carried_history.rs; `atmo_g.w` bit 32768)
fn ch_on() -> bool {
    return (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 32768u) != 0u;
}

// The motion (px) that can make a moving surface's history wrong: through the world, and,
// with the switch, on the screen too. `v` is its screen motion, `obj_v` that less the camera's.
fn ch_moving_px(v: vec2<f32>, obj_v: vec2<f32>, dims: vec2<f32>) -> f32 {
    let world = length(obj_v * dims);
    return select(world, min(world, length(v * dims)), ch_on());
}

// The widest history box this pixel may keep: a carried surface's is 1.25.
fn ch_box(v: vec2<f32>, cam_v: vec2<f32>, cam_ok: bool, dims: vec2<f32>) -> f32 {
    if (!ch_on() || !cam_ok || v.x > 1000.0) {
        return 10.0;
    }
    let carried = smoothstep(0.15, 0.75, length((v - cam_v) * dims)) * (1.0 - smoothstep(0.15, 0.75, length(v * dims)));
    return mix(10.0, 1.25, step(0.5, carried));
}
"#;

#[cfg(test)]
mod tests;
