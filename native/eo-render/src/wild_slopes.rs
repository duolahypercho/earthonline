//! `--wild-slopes` / `--no-wild-slopes` (off): a wild hill seen from 200 m to several kilometres. Its
//! ground drew as the maps' classes, flat green, ochre and black with hard edges, or as one smooth
//! sheet. With the switch every grown slope (and all the land across the strait) is composed per
//! pixel from the world's place: coastal scrub gathered on the shaded and hollow ground, grass from
//! green to straw by the side the slope faces, soil slides and rock on the steep faces, and the
//! scrub's own height (lit from the side, shading the ground beside it) so the surface is broken.
//! Every edge is soft and every pattern fades before it is finer than a pixel. Nearer than 60 m the
//! ground is as before. The outline against the sky is the terrain's still.
//!
//! The text is added after the city shader's ground passes (wild_slopes.wgsl.inc). Lab toggle
//! `wild_slopes`.

use std::sync::OnceLock;

/// The same place park_soil_tone.rs adds after.
const HOOK: &str = "cs_apply_ground(&s, in.world, n, in.color, canopy, dpx, dpy, is_park, pre_lw);\n    }\n// sf:end\n";
const BLOCK: &str = include_str!("wild_slopes.wgsl.inc");

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--wild-slopes" || s == "--no-wild-slopes"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--wild-slopes"));
    crate::lab::toggle_bool("wild_slopes", asked)
}

/// draw.wgsl as the city shaders take it.
pub(crate) fn source(src: String) -> String {
    if on() { covered(&src) } else { src }
}

/// World z of the middle of the strait (m; z runs south).
fn marin_z() -> f64 {
    eo_landmarks::vegetation::game_xz(37.8135, -122.4783).1
}

pub(crate) fn covered(src: &str) -> String {
    assert_eq!(src.matches(HOOK).count(), 1, "wild slopes: the text it hooks changed");
    let block = BLOCK.replace("HC_MARIN_Z", &format!("{:.1}", marin_z()));
    src.replacen(HOOK, &format!("{HOOK}{block}"), 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wild_slopes_is_added_once_after_the_ground_passes() {
        let src = crate::wgsl!("draw.wgsl");
        let on = covered(src);
        assert!(on.contains("let hc_w = hc_green") && !on.contains("HC_MARIN_Z"));
        eprintln!("MARIN_Z {:.1}", marin_z());
    }

    #[test]
    fn wild_slopes_block_type_checks_in_the_city_shader() {
        let city = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, crate::look::ShadowLevels::Near, false);
        let anchor = "var g_dpx = dpx;";
        assert_eq!(city.matches(anchor).count(), 1);
        let block = BLOCK.replace("HC_MARIN_Z", "-3925.4");
        let on = city.replacen(anchor, &format!("{block}    {anchor}"), 1);
        let module = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
}
