//! `--true-sources` (off; `--no-true-sources`): nothing glows by itself. Light leaving a surface is
//! what it reflects of the light that reaches it, plus its own only where it is a real source
//! (work/LEAD/NOGLOW.md). Shaders read the constant `TRUE_SOURCES` and the live values
//! `look.sources`: x `lights_out`, y this switch.
//!
//! `lights_out` (lab toggle, 0 or 1, read every frame, no shader rebuild): the test with every source
//! at zero, whose linear picture must be black at every pixel. Each shader's owner multiplies what it
//! owns by `1.0 - look.sources.x`.

/// The switch, and the form that takes it out again.
pub const SWITCHES: [&str; 2] = ["--true-sources", "--no-true-sources"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

/// `--true-sources`, or a lab job's `true_sources` (the constant: at start-up).
pub fn on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let launched = *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]));
    crate::lab::toggle_bool("true_sources", launched)
}

/// Every source out (lab toggle `lights_out`), read each frame.
pub fn lights_out() -> bool {
    crate::lab::toggle_bool("lights_out", false)
}

/// `Look::sources`.
pub fn uniform() -> [f32; 4] {
    [f32::from(u8::from(lights_out())), f32::from(u8::from(on())), 0.0, 0.0]
}

/// The frame's look as the switch and the test take it. The constant ambient is no source: the
/// switch removes it and the test must show it. With `lights_out` the sun or moon, the sky's two
/// hemispheres, its dome and its harmonics are zero (real sources alone).
pub(crate) fn apply<const N: usize>(ambient: &mut [f32; 4], sources: [&mut [f32; 4]; N], sh: &mut [[f32; 4]]) {
    if on() {
        ambient[..3].fill(0.0);
    }
    if lights_out() {
        sources.into_iter().for_each(|v| v[..3].fill(0.0));
        sh.iter_mut().for_each(|v| v[..3].fill(0.0));
    }
}

/// The line look_common.wgsl declares the constant with.
const OFF: &str = "const TRUE_SOURCES: bool = false;";

/// `text` with the constant as this process runs.
pub fn patched(text: &'static str, on: bool) -> &'static str {
    if !on {
        return text;
    }
    static ON_TEXT: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    ON_TEXT.get_or_init(|| text.replace(OFF, "const TRUE_SOURCES: bool = true;"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_is_opt_in_and_the_constant_follows_it() {
        let text = include_str!("look_common.wgsl");
        assert!(text.contains(OFF) && text.contains("sources: vec4<f32>,"));
        assert_eq!(patched(text, false), text);
        assert!(patched(text, true).contains("const TRUE_SOURCES: bool = true;"));
        assert!(!accepts("--true-source") && accepts("--no-true-sources"));
        // a lamp's face past the old clamps (6 diffuse, 16 specular) reaches the ray whole
        let rt = include_str!("rt_scene.wgsl");
        let (lamp, clamp) = (rt.find("    if (TRUE_SOURCES) {\n        return em;").unwrap(), rt.find("return rt_emissive_soft_clamp(em * gain").unwrap());
        assert!(lamp < clamp);
        assert_eq!(uniform(), [0.0; 4]);
        let mut all = [[1.0f32; 4]; 6];
        let [a, k, s, g, r, sh] = &mut all;
        apply(a, [k, s, g, r], std::slice::from_mut(sh));
        assert_eq!(all, [[1.0; 4]; 6], "as built: nothing is touched");
    }
}
