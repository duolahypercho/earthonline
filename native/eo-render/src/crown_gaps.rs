//! `--crown-gaps` / `--no-crown-gaps` (off; with `--leaf-light`): more of the sky reaches the
//! leaves inside a crown, as the gaps between real shoots let it. `--leaf-light` takes each leaf's
//! share of the sky from the crown's leaf area as if the leaves were spread evenly
//! (eo-props crown_light.rs: `exp(-G * area met)`). Leaves grow in clumps, so a crown lets more
//! through than its area says: the area counts `CLUMPING` of itself, and the share seen becomes
//! `seen ^ CLUMPING`. A leaf that saw a tenth of the sky sees 0.22; one that saw 0.7 sees 0.79.
//! The near leaves and the trees' distant pictures share the one function it changes
//! (leaf_light.wgsl `ll_passed`), so a tree does not change at the hand-over. The sun's own
//! shadow is not touched.
//!
//! No shader file changes: without the switch every module is the text it was. Lab toggle
//! `crown_gaps`.

use std::sync::OnceLock;

/// The share of a broadleaf crown's leaf area that counts, for clumped leaves against evenly
/// spread ones (the clumping index; JUDGED inside the 0.6-0.8 reported for broadleaf canopies).
pub const CLUMPING: f32 = 0.65;

/// The line of leaf_light.wgsl the switch changes.
const SHARE: &str = "return pow(vec3<f32>(max(seen, 1e-4)), sqrt(absorbed));";

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--crown-gaps" || s == "--no-crown-gaps"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--crown-gaps"));
    crate::lab::toggle_bool("crown_gaps", asked)
}

/// leaf_light.wgsl as the modules take it.
pub(crate) fn source(src: &str) -> String {
    let src = if on() { gapped(src) } else { src.to_string() };
    format!("const LL_CANOPY_BOUNCE: bool = {};\n{}", crate::natural_sky::canopy_bounce(), src)
}

fn gapped(src: &str) -> String {
    assert_eq!(src.matches(SHARE).count(), 1, "crown gaps: the text it hooks changed");
    src.replacen(SHARE, &format!("return pow(vec3<f32>(max(seen, 1e-4)), sqrt(absorbed) * {CLUMPING:?});"), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn canopy_bounce_requires_light_and_neighbouring_leaves() {
        let src = String::from("const LK_PI: f32 = 3.14159;\n") + crate::wgsl!("leaf_light.wgsl") + r#"
@group(0) @binding(0) var<storage,read_write> results: array<vec4f>;
@compute @workgroup_size(1)
fn furnace() {
    let a = vec3f(.1, .4, .2);
    let sky = vec3f(1.);
    results[0] = vec4f(ll_bounce(0., a, a, sky).g, ll_bounce(1., a, a, sky).g,
                       ll_bounce(.3, a, a, vec3f(0.)).g, ll_bounce(.3, vec3f(0.), vec3f(0.), sky).g);
    results[1] = vec4f(ll_bounce(.3, a, a, sky), ll_bounce(.3, sky, sky, sky).g);
}
"#;
        let Some(rows) = crate::metal_energy_tests::read_grid(src, 1, 1) else { return };
        let [closed, open, dark, black, r, g, b, white] = rows[0];
        assert_eq!([closed, open, dark, black], [0.; 4]);
        assert!(0. < r && r < b && b < g && g < white && white < 0.7);
    }

    #[test]
    fn crown_gaps_opens_the_crown_in_one_line_of_the_shared_leaf_light() {
        let src = crate::wgsl!("leaf_light.wgsl");
        let on = gapped(src);
        assert_eq!(src.lines().filter(|l| !on.contains(*l)).count(), 1, "one line");
        assert!(on.contains("sqrt(absorbed) * 0.65);"));
        // a leaf deep in the crown gains the most, one in the open next to nothing
        let gain = |seen: f32| seen.powf(0.9 * CLUMPING) / seen.powf(0.9);
        assert!(gain(0.1) > 1.9 && gain(0.7) < 1.15 && (gain(1.0) - 1.0).abs() < 1e-6);
    }
}
