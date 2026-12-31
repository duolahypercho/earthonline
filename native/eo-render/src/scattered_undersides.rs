//! `--scattered-undersides` / `--no-scattered-undersides` (off; with `--leaf-pbr`): a leaf whose
//! lower face is much redder than its upper (a southern magnolia's rusty felt) shows that face
//! here and there, not over whole cards. A printed card stands for many leaves turned every way,
//! but it showed one face of all of them at once, so from behind a clump went solid brown. With
//! the switch, where a pixel would show such an underside, only about one place in five (cells of
//! 8 cm) keeps it; the rest show the upper face. Species whose two faces are alike in hue are
//! untouched.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `scattered_undersides`.

use std::sync::OnceLock;

/// The line of props_leaf_pbr.wgsl the switch adds after.
const HOOK: &str = "rough = mix(m.emissive.w, m.params.x, baked_under);\n    }";

const SCATTER: &str = "
    // (`--scattered-undersides`, eo-render scattered_undersides.rs)
    if (ratio.r > 1.25 * ratio.g && select(1.0 - baked_under, baked_under, front) > 0.5
        && fract(sin(dot(floor(in.world * 12.0), vec3<f32>(12.99, 78.23, 37.72))) * 43758.55) > 0.2) {
        albedo = upper;
        rough = m.params.x;
    }";

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--scattered-undersides" || s == "--no-scattered-undersides"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--scattered-undersides"));
    crate::lab::toggle_bool("scattered_undersides", asked)
}

/// props_leaf_pbr.wgsl as the modules take it.
pub(crate) fn source(src: &str) -> String {
    if on() { scattered(src) } else { src.to_string() }
}

pub(crate) fn scattered(src: &str) -> String {
    assert_eq!(src.matches(HOOK).count(), 1, "scattered undersides: the text it hooks changed");
    src.replacen(HOOK, &format!("{HOOK}{SCATTER}"), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scattered_undersides_hooks_the_leaf_pipeline_once() {
        let src = crate::wgsl!("props_leaf_pbr.wgsl");
        let on = scattered(src);
        assert!(on.contains("albedo = upper;") && on.len() > src.len());
    }
}
