//! `--bluff-relief` / `--no-bluff-relief` (off): a bluff or wild hill seen from 200 m to a
//! kilometre was a smooth skin with coloured patches. With the switch every grown slope steeper
//! than about 22 degrees carries erosion gullies down its fall with bare sandy beds and a shaded
//! wall, and bushes 1 to 2.6 m across (coyote brush, lupine, ceanothus) as domes that take the
//! light from their side and throw a shadow away from the sun. All per pixel from the world's
//! place, faded before it is finer than a pixel. The terrain's outline is as it was.
//!
//! The text is added after the city shader's ground passes (bluff_relief.wgsl.inc), after
//! `--wild-slopes`. Lab toggle `bluff_relief`.

use std::sync::OnceLock;

/// The same place park_soil_tone.rs adds after.
const HOOK: &str = "cs_apply_ground(&s, in.world, n, in.color, canopy, dpx, dpy, is_park, pre_lw);\n    }\n// sf:end\n";
const BLOCK: &str = include_str!("bluff_relief.wgsl.inc");

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--bluff-relief" || s == "--no-bluff-relief"
}

fn on() -> bool {
    static S: OnceLock<bool> = OnceLock::new();
    let asked = *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--bluff-relief"));
    crate::lab::toggle_bool("bluff_relief", asked)
}

/// draw.wgsl as the city shaders take it.
pub(crate) fn source(src: String) -> String {
    if on() { raised(&src) } else { src }
}

/// The block goes where the ground passes end, or after `--wild-slopes`' block, which starts there.
fn raised(src: &str) -> String {
    assert_eq!(src.matches(HOOK).count(), 1, "bluff relief: the text it hooks changed");
    let wild = src.find("// (`--wild-slopes`, eo-render wild_slopes.rs)");
    match wild {
        // after the whole wild-slopes block: it ends before the park margins
        Some(_) => {
            let after = "    if (SF_PARK_MARGINS && cc0_terrain && !cc0_sand) {";
            assert_eq!(src.matches(after).count(), 1, "bluff relief: the margins' line changed");
            src.replacen(after, &format!("{BLOCK}{after}"), 1)
        }
        None => src.replacen(HOOK, &format!("{HOOK}{BLOCK}"), 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bluff_relief_type_checks_in_the_city_shader_with_and_without_wild_slopes() {
        let src = crate::wgsl!("draw.wgsl");
        for base in [src.to_string(), crate::wild_slopes::covered(src)] {
            assert_eq!(raised(&base).matches("let br_slope").count(), 1);
        }
        let city = crate::look::city_shader_source_variant_probes(crate::ambient::ShaderLevels::Plane, crate::look::ShadowLevels::Near, false);
        let anchor = "var g_dpx = dpx;";
        assert_eq!(city.matches(anchor).count(), 1);
        let on = city.replacen(anchor, &format!("{BLOCK}    {anchor}"), 1);
        let module = wgpu::naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
        wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all()).validate(&module).unwrap();
    }
}
