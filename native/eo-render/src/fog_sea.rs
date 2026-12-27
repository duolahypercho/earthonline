//! `--fog-sea`: a marine fog layer seen from above as a bright sea of billows.
//!
//! The layer's own march (sky_volume.wgsl (B)) holds a fog of 900 m visibility
//! right up to its top, so seen from above light goes 250 m into it, the water
//! shows through and no billow can shade another: a flat grey haze. Summer
//! stratus is far denser near its top (`FS_TOP_SIGMA`, about 100 m visibility).
//! The switch marches fog_sea.wgsl for an eye high enough to look down on the
//! layer: a top with swells and domes of 1800, 500, 250 and 125 m that drift
//! and change, the dense cap under it over the old haze, the sun on the top's
//! own slope with the neighbouring billows' shadow and three scattering
//! octaves, and the sky on the shaded side. From street level (the eye more
//! than 55 m under the mean top) the old march runs alone, so it is unchanged.
//!
//! The volume's text is patched only with the switch on or in the lab, so
//! without it the pass is compiled from the same text as before. Lab toggle
//! `fog_sea` (percent).

use std::borrow::Cow;

/// The line that opens sky_volume.wgsl's marine march.
const MARCH: &str = "    if (sky_on(bits, SKY_FOG) && (skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {\n        var t0 = 0.0;";
/// The first thing after it.
const AFTER_MARCH: &str = "    // (E) rain shafts.";
/// The first thing in front of the whole path's air.
const COMPOSITE: &str = "    if (skyu.amb_top.w > 0.0) {\n        let veil";

const MARCH_PATCH: &str = "    let fs_w = fs_weight(eye.y);\n    if (fs_w < 1.0 && sky_on(bits, SKY_FOG) && (skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {\n        var t0 = 0.0;";
const AFTER_PATCH: &str = "    // (`--fog-sea`) the layer seen from above (fog_sea.wgsl), taking the old march's share\n    var fs = FsHit(vec3<f32>(0.0), 0.0, 0.0);\n    if (fs_w > 0.0) {\n        L = L * (1.0 - fs_w);\n        T = 1.0 - (1.0 - T) * (1.0 - fs_w);\n        fs = fs_march(eye, dir, dist, jit, cos_sun, vol_l, key);\n        fs.light = fs.light * fs_w;\n        fs.a = fs.a * fs_w;\n    }\n\n";
const COMPOSITE_PATCH: &str = "    // (`--fog-sea`) the bank in front of what is behind it, under the air up to the bank\n    // alone: the haze of the whole path to the sea bed washed it grey\n    if (fs.a > 0.0) {\n        var air = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n        if (atmo_on) {\n            air = vol_aerial(dir, fs.t, eye.y);\n        }\n        L = air.rgb * fs.a + air.a * fs.light + (1.0 - fs.a) * L;\n        T = T * (1.0 - fs.a);\n        tdisc = tdisc * (1.0 - fs.a);\n    }\n";

/// Whether the volume's text carries the sea: the switch, or the lab (whose toggle turns it
/// on in a running renderer).
pub(crate) fn compiled() -> bool {
    crate::natural_sky::fog_sea_on() || crate::lab::enabled()
}

/// sky_volume.wgsl with the sea's three changes (`on`), or as it is.
pub(crate) fn patch(vol: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(vol);
    }
    debug_assert!([MARCH, AFTER_MARCH, COMPOSITE].iter().all(|a| vol.matches(a).count() == 1), "sky_volume.wgsl lost a fog-sea anchor");
    Cow::Owned(
        vol.replacen(MARCH, MARCH_PATCH, 1)
            .replacen(AFTER_MARCH, &format!("{AFTER_PATCH}{AFTER_MARCH}"), 1)
            .replacen(COMPOSITE, &format!("{COMPOSITE_PATCH}{COMPOSITE}"), 1),
    )
}

/// The sea's functions, for the end of the volume's module.
pub(crate) fn wgsl(on: bool) -> &'static str {
    if on { crate::wgsl!("fog_sea.wgsl") } else { "" }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    fn vol_src() -> &'static str {
        crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker").0
    }

    #[test]
    fn fog_sea_off_leaves_the_text_as_it_was() {
        for anchor in [MARCH, AFTER_MARCH, COMPOSITE] {
            assert_eq!(vol_src().matches(anchor).count(), 1, "{anchor}");
        }
        assert_eq!(patch(vol_src(), false), vol_src());
        assert_eq!(wgsl(false), "");
    }

    #[test]
    fn fog_sea_volume_validates() {
        for base in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(base, || {
                crate::lab::with_lab(|| {
                    let common = crate::look::look_common_source();
                    let src = crate::sky::volume_source(&common, vol_src());
                    assert!(src.contains("fn fs_march(") && src.contains("fs = fs_march("));
                    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    #[cfg(target_os = "macos")]
                    {
                        let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
                        naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap_or_else(|e| panic!("msl {e}"));
                    }
                    let _ = info;
                });
            });
        }
    }
}
