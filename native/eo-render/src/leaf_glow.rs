//! `--leaf-glow` / `--no-leaf-glow` (off; with `--leaf-light`): a leaf between the eye and the sun
//! is lit through as a real one is, so crowns against a low sun show yellow-green rims. The light a
//! leaf passed was its albedo times a broadleaf's ratio, about 6 % red, 11 % green and 1.5 % blue
//! for a mid green leaf, and even in every direction but for a weak forward part. With the switch a
//! mid green leaf passes 7.5 % red, 17 % green and 5 % blue (paler leaves a little more, darker
//! less) and more of it goes on along the beam. The near leaves and the trees' distant pictures
//! take the same numbers.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `leaf_glow`.

use std::sync::OnceLock;

/// The lines of leaf_light.wgsl the switch changes.
const PASS: &str = "return min(a * LL_T_OVER_R, vec3<f32>(1.0) - a);";
const LOBE_G: &str = "let g = 0.5;";
const LOBE: &str = "return 0.7 + 0.3 * hg * LK_PI;";
/// The distant pictures' own copy of the forward lobe (tree_impostors.rs).
const FAR_LOBE: &str = "const TI_FWD_G: f32 = 0.5;\nconst TI_FWD_SHARE: f32 = 0.3;";

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--leaf-glow" || s == "--no-leaf-glow"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--leaf-glow"));
    crate::lab::toggle_bool("leaf_glow", asked)
}

/// leaf_light.wgsl as the modules take it.
pub(crate) fn source(src: &str) -> String {
    if on() { glowing(src) } else { src.to_string() }
}

/// The distant pictures' module (with `--leaf-light`).
pub(crate) fn far(src: String) -> String {
    if on() { glowing_far(&src) } else { src }
}

fn glowing(src: &str) -> String {
    for hook in [PASS, LOBE_G, LOBE] {
        assert_eq!(src.matches(hook).count(), 1, "leaf glow: the text it hooks changed: {hook}");
    }
    src.replacen(PASS, "let k = clamp(dot(a, vec3<f32>(0.2126, 0.7152, 0.0722)) / 0.10, 0.6, 1.2);\n    return min(vec3<f32>(0.075, 0.17, 0.05) * k, vec3<f32>(1.0) - a);", 1)
        .replacen(LOBE_G, "let g = 0.65;", 1)
        .replacen(LOBE, "return 0.55 + 0.45 * hg * LK_PI;", 1)
}

fn glowing_far(src: &str) -> String {
    assert_eq!(src.matches(FAR_LOBE).count(), 1, "leaf glow: the distant lobe's text changed");
    src.replacen(FAR_LOBE, "const TI_FWD_G: f32 = 0.65;\nconst TI_FWD_SHARE: f32 = 0.45;", 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn leaf_glow_changes_the_shared_leaf_light_and_it_still_parses() {
        let src = crate::wgsl!("leaf_light.wgsl");
        let on = glowing(src);
        assert!(on.contains("vec3<f32>(0.075, 0.17, 0.05) * k") && on.contains("let g = 0.65;"));
        wgpu::naga::front::wgsl::parse_str(&format!("const LK_PI: f32 = 3.14159;\n{on}")).unwrap();
        assert!(glowing_far(FAR_LOBE).contains("TI_FWD_G: f32 = 0.65;"));
        assert!(include_str!("tree_impostors.rs").contains("const TI_FWD_G: f32 = 0.5;\\nconst TI_FWD_SHARE: f32 = 0.3;"), "the pictures' lobe as hooked");
    }
}
