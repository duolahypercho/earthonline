//! `--lawn-patches` / `--no-lawn-patches` (off; with `--one-lawn`): a park lawn is not one even
//! surface from ten metres on. Mown passes of alternate lean show as faint 2 m stripes, clover
//! stands in darker bluer patches a few metres across, dry patches turn to straw, and a worn path
//! wanders through here and there. All from the world's x and z inside the one lawn's colour, which
//! the near blades and the ground both take (one_lawn.wgsl `ol_turf`), so near and far agree.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `lawn_patches`.

use std::sync::OnceLock;

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--lawn-patches" || s == "--no-lawn-patches"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--lawn-patches"));
    crate::lab::toggle_bool("lawn_patches", asked)
}

/// The patterns. `fw` the pixel's span on the ground (m): each fades before it would alias.
/// JUDGED amounts and sizes (a ride-on mower's deck is 1.2-2 m).
const PATTERNS: &str = "
// (`--lawn-patches`, eo-render lawn_patches.rs)
fn lp_tint(p: vec2<f32>, fw: f32) -> vec3<f32> {
    let wander = (cs_noise2(p / 23.0, 0x2c51u).x - 0.5) * 2.4;
    let pass_at = (0.81 * p.x + 0.59 * p.y + wander) * 1.5708;
    let stripe = clamp(sin(pass_at) * 3.0, -1.0, 1.0) * (1.0 - smoothstep(0.5, 1.6, fw));
    let c = 0.65 * cs_noise2(cs_turn(p / 4.6, 0.9) + vec2<f32>(3.1, 7.7), 0x3d17u).x
        + 0.35 * cs_noise2(cs_turn(p / 1.7, 2.1), 0x3d91u).x;
    let clover = smoothstep(0.60, 0.70, c) * (1.0 - smoothstep(1.5, 6.0, fw));
    return (1.0 + 0.085 * stripe) * mix(vec3<f32>(1.0), vec3<f32>(0.70, 0.92, 0.95), clover);
}

fn lp_dry(p: vec2<f32>, fw: f32) -> f32 {
    let d = 0.65 * cs_noise2(cs_turn(p / 8.5, 0.4) + vec2<f32>(9.2, 1.3), 0x4e2bu).x
        + 0.35 * cs_noise2(cs_turn(p / 2.6, 1.7), 0x4ec5u).x;
    return 0.55 * smoothstep(0.60, 0.76, d) * (1.0 - smoothstep(3.0, 12.0, fw));
}

fn lp_path(p: vec2<f32>, fw: f32) -> f32 {
    let line = abs(cs_noise2(cs_turn(p / 37.0, 0.23) + vec2<f32>(5.5, 2.2), 0x5f09u).x - 0.5) * 37.0;
    let here = smoothstep(0.55, 0.68, cs_noise2(cs_turn(p / 61.0, 1.1), 0x5fa3u).x);
    let ragged = (cs_noise2(p / 0.6, 0x60b7u).x - 0.5) * 0.3;
    return 0.6 * (1.0 - smoothstep(0.35, 0.8, line + ragged)) * here * (1.0 - smoothstep(0.6, 2.5, fw));
}
";

/// The lines of one_lawn.wgsl the switch changes, each with what it becomes.
const HOOKS: [(&str, &str); 4] = [
    (
        "return mix(ol_green(f), OL_STRAW, ol_cure(f, cure_base)) * ol_variation(p, fw);",
        "return mix(ol_green(f), OL_STRAW, clamp(ol_cure(f, cure_base) + lp_dry(p, fw), 0.0, 1.0)) * ol_variation(p, fw) * lp_tint(p, fw);",
    ),
    (
        "return mix(ol_turf(f, p, fw, care.x), cs_soil_albedo(f.moisture, 0.5), ol_open(f, care.y));",
        "return mix(ol_turf(f, p, fw, care.x), cs_soil_albedo(f.moisture, 0.5), clamp(ol_open(f, care.y) + lp_path(p, fw), 0.0, 0.95));",
    ),
    (
        "pick < ol_cure(f, care.x)) * ol_variation(p, 0.0)",
        "pick < ol_cure(f, care.x) + lp_dry(p, 0.0)) * ol_variation(p, 0.0) * lp_tint(p, 0.0)",
    ),
    (
        "0.6 * ol_open(f, care.y));",
        "0.6 * clamp(ol_open(f, care.y) + lp_path(p, 0.0), 0.0, 0.95));",
    ),
];

/// one_lawn.wgsl as the modules take it.
pub(crate) fn source(src: &str) -> String {
    if on() { patched(src) } else { src.to_string() }
}

fn patched(src: &str) -> String {
    let mut out = src.to_string();
    for (hook, with) in HOOKS {
        assert_eq!(out.matches(hook).count(), 1, "lawn patches: the text it hooks changed: {hook}");
        out = out.replacen(hook, with, 1);
    }
    out + PATTERNS
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lawn_patches_hook_the_one_lawns_colour_and_the_module_parses() {
        let plain = crate::one_lawn::wgsl();
        let on = patched(&plain);
        assert!(on.contains("* lp_tint(p, fw);") && on.contains("+ lp_path(p, fw)"));
        wgpu::naga::front::wgsl::parse_str(&format!("{}\n{on}", crate::wgsl!("clump_sward.wgsl"))).unwrap();
    }
}
