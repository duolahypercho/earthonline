//! `--crown-shade` / `--no-crown-shade` (off; with `--leaf-light`): a crown against the sun is dark
//! inside and lit at its rim, and the limbs in it stand in its shade. Every leaf took the sun
//! through itself as if nothing stood behind it (the shadow map holds too little of a crown's own
//! leaves), so a backlit crown was one flat bright green, and the pale limbs inside it showed
//! white. With the switch the sun a leaf passes on is cut by how deep the leaf sits in the crown
//! (the share of the sky it sees), and wood inside the crown is darkened the same way. Leaves at
//! the rim are as before.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `crown_shade`.

use std::sync::OnceLock;

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--crown-shade" || s == "--no-crown-shade"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--crown-shade"));
    crate::lab::toggle_bool("crown_shade", asked)
}

/// The sun through a leaf (props_leaf_lit.wgsl; its room-light form too).
const THROUGH: &str = "behind * ll_forward(dot(-v, l))";
/// A limb inside the crown (props_draw.wgsl).
const LIMB: &str = "s.ao = s.ao * ll_face(pr_ll_shares(in.leaf_seen), s.n.y);";

/// The props module with the leaves' light in it (with `--leaf-light`).
pub(crate) fn source(src: String) -> String {
    if on() && src.contains(LIMB) { shaded(&src) } else { src }
}

fn shaded(src: &str) -> String {
    assert!(src.contains(THROUGH), "crown shade: the leaf's light changed");
    assert_eq!(src.matches(LIMB).count(), 1, "crown shade: the limb's line changed");
    src.replace(THROUGH, &format!("{THROUGH} * smoothstep(0.02, 0.32, seen.x)"))
        .replacen(LIMB, &format!("{LIMB}\n        s.albedo *= mix(0.6, 1.0, smoothstep(0.02, 0.32, pr_ll_shares(in.leaf_seen).x)); // (`--crown-shade`)"), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crown_shade_cuts_the_sun_through_deep_leaves_and_the_limbs() {
        let base = format!("{}\n{}", crate::wgsl!("props_draw.wgsl"), crate::wgsl!("props_leaf_lit.wgsl"));
        let on = shaded(&base);
        assert!(on.contains("ll_forward(dot(-v, l)) * smoothstep(0.02, 0.32, seen.x)"));
        assert_eq!(on.matches("// (`--crown-shade`)").count(), 1);
    }
}
