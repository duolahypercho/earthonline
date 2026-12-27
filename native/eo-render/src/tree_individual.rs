//! `--tree-individual` / `--no-tree-individual` (off): no two street trees of a row alike. Trees
//! of one species and recorded trunk size drew one mesh at nearly one size, and their crowns read
//! blue-green and even beside photographs (blue over green 0.74 in our frame against 0.25 to 0.38
//! measured on San Francisco street crowns). With the switch each listed tree takes its own crown
//! width and height (eo-app props/surveyed.rs), its form is picked for another size than its own so
//! neighbours differ in branching and outline, one in twelve is small and thin, and (with
//! `--leaf-light`) each has its own leaf tone, with less blue and a darker shade.
//!
//! The shader part changes no file: without the switch every module is the text it was. Lab toggle
//! `tree_individual` (the tone only).

use std::sync::OnceLock;

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--tree-individual" || s == "--no-tree-individual"
}

/// Whether this process asks for it.
pub fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--tree-individual"))
}

/// Where the leaf's colour and occlusion are settled (props_leaf_lit.wgsl).
const HOOK: &str = "let nv = dot(s.n, v);";
const TONE: &str = "{
        // (`--tree-individual`) this tree's own tone; less blue; a darker shade
        let ti = fract(sin(vec2<f32>(dot(pr_instances[in.inst].pos.xz, vec2<f32>(12.9898, 78.233)), dot(pr_instances[in.inst].pos.xz, vec2<f32>(39.346, 11.135)))) * 43758.5453);
        s.albedo = s.albedo * (0.80 + 0.34 * ti.x) * mix(vec3<f32>(0.92, 1.0, 0.58), vec3<f32>(1.12, 1.0, 0.64), ti.y);
        s.ao = s.ao * 0.92;
    }
    let nv = dot(s.n, v);";

/// props_leaf_lit.wgsl as the modules take it.
pub(crate) fn source(src: String) -> String {
    if crate::lab::toggle_bool("tree_individual", on()) { toned(&src) } else { src }
}

fn toned(src: &str) -> String {
    assert_eq!(src.matches(HOOK).count(), 1, "tree individual: the text it hooks changed");
    src.replacen(HOOK, TONE, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tree_individual_tones_the_leaf_once() {
        let on = toned(crate::wgsl!("props_leaf_lit.wgsl"));
        assert!(on.contains("this tree's own tone") && on.matches(HOOK).count() == 1);
    }
}
