//! `--lamp-leaves` / `--no-lamp-leaves` (off; with `--leaf-light`): a crown under a street lamp is
//! a dull olive mostly in its own shade, not a glowing green toy. A lamp lit every leaf of a crown
//! as if nothing stood between them, front and through, at the drawn albedo. With the switch a
//! lamp's light on a leaf is thinned by the crown's own leaves (the share of the sky the leaf
//! sees), and the leaf takes it with a fresh broadleaf's spectrum: reflected (0.09, 0.13, 0.05)
//! and passed (0.075, 0.12, 0.015), never brighter or greener than that. The lamp's own colour is
//! as it was. Every tree, every lamp; the sun and the sky are not touched.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `lamp_leaves`.

use std::sync::OnceLock;

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--lamp-leaves" || s == "--no-lamp-leaves"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--lamp-leaves"));
    crate::lab::toggle_bool("lamp_leaves", asked)
}

/// The lamps' light through a leaf, as props_leaf_lit.wgsl takes it.
const THROUGH: &str = "passed = passed + sky_local_lights_ao(in.world, -n, -n, t, vec3<f32>(0.0), 1.0, 1.0);";
/// Just before the leaf's own face is lit (where the lamps of its front are).
const FRONT: &str = "// carried on the emission, which look_light takes at the practicals' gain and fogs";
const LIGHTS: &str = "fn sky_local_lights_ao(";

/// The props module with the leaves' light in it (with `--leaf-light`).
pub(crate) fn source(src: String) -> String {
    if on() && src.contains(LIGHTS) { lamp_lit(&src) } else { src }
}

fn lamp_lit(src: &str) -> String {
    for hook in [THROUGH, FRONT, LIGHTS] {
        assert_eq!(src.matches(hook).count(), 1, "lamp leaves: the text it hooks changed: {hook}");
    }
    let (head, tail) = src.split_once(LIGHTS).expect("counted");
    assert!(tail.contains("\n    return out;\n}"), "lamp leaves: the lamps' end changed");
    let tail = tail.replacen("\n    return out;\n}", "\n    return out * sky_lamp_leaf;\n}", 1);
    let through = "// (`--lamp-leaves`, eo-render lamp_leaves.rs) through the crown, at a real leaf's spectrum
        let ll_real = min(dot(r, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.12);
        sky_lamp_leaf = vec3<f32>(clamp(seen.x, 0.06, 1.0));
        passed = passed + sky_local_lights_ao(in.world, -n, -n, vec3<f32>(0.075, 0.12, 0.015) * (ll_real / 0.1157), vec3<f32>(0.0), 1.0, 1.0);";
    let front = "sky_lamp_leaf = min(vec3<f32>(0.778, 1.124, 0.432) * min(dot(r, vec3<f32>(0.2126, 0.7152, 0.0722)), 0.12) / max(r, vec3<f32>(1e-3)), vec3<f32>(1.3)) * clamp(seen.x, 0.06, 1.0);
    // carried on the emission, which look_light takes at the practicals' gain and fogs";
    format!("{head}var<private> sky_lamp_leaf: vec3<f32> = vec3<f32>(1.0);\n{LIGHTS}{tail}").replacen(THROUGH, through, 1).replacen(FRONT, front, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lamp_leaves_hook_the_lamps_and_the_leaf() {
        let base = format!("{}\n{}", "fn sky_local_lights_ao() -> vec3<f32> {\n    var out = vec3<f32>(0.0);\n    return out;\n}", crate::wgsl!("props_leaf_lit.wgsl"));
        let on = lamp_lit(&base);
        assert!(on.contains("return out * sky_lamp_leaf;") && on.contains("var<private> sky_lamp_leaf"));
        assert!(on.contains("vec3<f32>(0.075, 0.12, 0.015)") && !on.contains(THROUGH));
        let sky = crate::wgsl!("sky_light.wgsl");
        let lamps = sky.split_once(LIGHTS).unwrap().1;
        assert!(lamps.find("\n    return out;\n}").unwrap() < lamps.find("\nfn ").unwrap(), "the lamps' own end");
    }
}
