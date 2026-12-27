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
//! than 70 m under the mean top) the old march runs alone, so it is unchanged.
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

/// The line that opens the clouds, and the first thing after them.
const CLOUDS: &str = "    // (C) clouds: the low deck, marched through its shell over the curved ground with the";
const AFTER_CLOUDS: &str = "    // the city's skyglow, in front of the decks (it is scattered in the";

const CLOUDS_PATCH: &str = "    let dc_l = L;\n    let dc_t = T;\n";
const AFTER_CLOUDS_PATCH: &str = "    // (`--dusk-clouds`) a cloud is no darker than the twilight round it lights it\n    let dc_w = dc_weight();\n    if (dc_w > 0.0) {\n        let least = dc_floor(eye, dir) * dc_w;\n        if (cl_a > 0.0) {\n            cl_rad = max(cl_rad, least * cl_a);\n        }\n        let dc_a = 1.0 - T / max(dc_t, 1e-4);\n        if (dc_a > 0.001 && dc_t > 1e-4) {\n            L = dc_l + max(L - dc_l, least * (dc_t * dc_a));\n        }\n    }\n";

const MARCH_PATCH: &str = "    let fs_w = fs_weight(eye.y);\n    if (fs_w < 1.0 && sky_on(bits, SKY_FOG) && (skyu.cloud3.x > 0.0 || skyu.cloud3.w > 0.0)) {\n        var t0 = 0.0;";
const AFTER_PATCH: &str = "    // (`--fog-sea`) the layer seen from above (fog_sea.wgsl), taking the old march's share\n    var fs = FsHit(vec3<f32>(0.0), 0.0, 0.0);\n    if (fs_w > 0.0) {\n        L = L * (1.0 - fs_w);\n        T = 1.0 - (1.0 - T) * (1.0 - fs_w);\n        fs = fs_march(eye, dir, dist, jit, cos_sun, vol_l, key);\n        fs.light = fs.light * fs_w;\n        fs.a = fs.a * fs_w;\n    }\n\n";
const COMPOSITE_PATCH: &str = "    // (`--fog-sea`) the bank in front of what is behind it, under the air up to the bank\n    // alone: the haze of the whole path to the sea bed washed it grey\n    if (fs.a > 0.0) {\n        var air = vec4<f32>(0.0, 0.0, 0.0, 1.0);\n        if (atmo_on) {\n            air = vol_aerial(dir, fs.t, eye.y);\n        }\n        L = air.rgb * fs.a + air.a * fs.light + (1.0 - fs.a) * L;\n        T = T * (1.0 - fs.a);\n        tdisc = tdisc * (1.0 - fs.a);\n    }\n";

/// Whether the volume's text carries the sea: the switch, or the lab (whose toggle turns it
/// on in a running renderer).
pub(crate) fn compiled() -> bool {
    crate::natural_sky::fog_sea_on() || crate::natural_sky::dusk_clouds_on() || crate::lab::enabled()
}

/// sky_volume.wgsl with the sea's three changes (`on`), or as it is.
pub(crate) fn patch(vol: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(vol);
    }
    debug_assert!([MARCH, AFTER_MARCH, COMPOSITE, CLOUDS, AFTER_CLOUDS].iter().all(|a| vol.matches(a).count() == 1), "sky_volume.wgsl lost a fog-sea anchor");
    Cow::Owned(
        vol.replacen(MARCH, MARCH_PATCH, 1)
            .replacen(AFTER_MARCH, &format!("{AFTER_PATCH}{AFTER_MARCH}"), 1)
            .replacen(COMPOSITE, &format!("{COMPOSITE_PATCH}{COMPOSITE}"), 1)
            .replacen(CLOUDS, &format!("{CLOUDS_PATCH}{CLOUDS}"), 1)
            .replacen(AFTER_CLOUDS, &format!("{AFTER_CLOUDS_PATCH}{AFTER_CLOUDS}"), 1),
    )
}

/// The sea's functions, for the end of the volume's module.
pub(crate) fn wgsl(on: bool) -> &'static str {
    if on { crate::wgsl!("fog_sea.wgsl") } else { "" }
}

/// landmarks_wire.wgsl's line for the bank in front of a wire.
const WIRE_THROUGH: &str = "    let through = mix(1.0, sky_marine_through(cam, p), skyu.lamps.w);";
/// The march's line in `sky_marine_through`.
const WIRE_TAU: &str = "        tau = tau + m.x * smoothstep(tp, tp - m.z, q.y) * ds;\n";
/// The first thing after a wire is lit.
const WIRE_AIR: &str = "    if (LM_AIR_ON && skyu.flags.w == 1u && skyu.atmo2.x > 0.5) {\n        // the volume's aerial perspective at the member's distance";

const WIRE_THROUGH_PATCH: &str = "    // (`--fog-sea`) a wire takes the fog as solid steel at its depth does: its colour goes to\n    // the bank's, and it is gone only deep inside, not drawn as a thin pink line over the fog\n    let sea_on = (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 64u) != 0u;\n    var through = mix(1.0, sky_marine_through(cam, p), select(skyu.lamps.w, 1.0, sea_on));\n    if (sea_on && through < 1.0) {\n        var bank = skyu.sun_rad.xyz * 0.09 + skyu.amb_top.xyz;\n        if (skyu.atmo2.x > 0.5) {\n            bank = skyu.sun_rad.xyz * 0.09 + 0.65 * lm_atmo_sky(vec3<f32>(0.0, 1.0, 0.0), in.atmo_gain);\n        }\n        c = mix(bank, c, through);\n        through = min(through / 0.15, 1.0);\n    }";
const WIRE_TAU_PATCH: &str = "        // (`--fog-sea`) for an eye high enough to see the sea (`fs_weight`), its dense top\n        // and thin haze (fog_sea.wgsl, without the billows: their mean) in place of the old\n        var here = m.x * smoothstep(tp, tp - m.z, q.y);\n        let h0 = skyu.cloud3.y - 60.0 * skyu.fog2.y;\n        let sea = select(0.0, 1.0, (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 64u) != 0u) * smoothstep(h0 - 70.0, h0 - 35.0, eye.y);\n        if (sea > 0.0) {\n            var spatial = m.x / max(skyu.cloud3.x, 1e-6);\n            var bulge = 0.0;\n            if (skyu.cam_right.w > 1.5) {\n                bulge = 1.0 - smoothstep(-5350.0, -4850.0, q.x);\n                spatial = max(spatial, bulge);\n            }\n            let cov = smoothstep(0.18, 0.75, spatial);\n            let under = m.y + 30.0 * bulge - 60.0 * skyu.fog2.y - (1.0 - cov) * 35.0 - q.y;\n            let cap = 0.035 * cov * smoothstep(0.0, 14.0, under) * (1.0 - smoothstep(70.0, 130.0, under));\n            here = mix(here, max(cap, m.x * smoothstep(0.0, 45.0, under)), sea);\n        }\n        tau = tau + here * ds;\n";
const WIRE_AIR_PATCH: &str = "    // (`--fog-sea`) in a veiling fog a thin member is lit by the fog round it, no brighter\n    // than its colour under that light: without the scene's occlusion the rig's fill stood a\n    // hanger at nearly three times the rail beside it, a flat self-lit red\n    if ((u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 64u) != 0u && skyu.atmo3.x > 0.5 && skyu.atmo2.x > 0.5) {\n        let rel = p - cam;\n        let around = lm_aerial_sky(rel / max(length(rel), 1e-3), cam.y, in.atmo_gain).colw;\n        let lw = vec3<f32>(0.2126, 0.7152, 0.0722);\n        let most = dot(s.albedo * around, lw) * 0.75;\n        c = c * min(most / max(dot(c, lw), 1e-9), 1.0);\n    }\n";

/// landmarks_wire.wgsl with the sea's three changes (`on`), or as it is.
pub(crate) fn patch_wire(wire: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(wire);
    }
    debug_assert!([WIRE_THROUGH, WIRE_TAU, WIRE_AIR].iter().all(|a| wire.matches(a).count() == 1), "landmarks_wire.wgsl lost a fog-sea anchor");
    Cow::Owned(
        wire.replacen(WIRE_THROUGH, WIRE_THROUGH_PATCH, 1)
            .replacen(WIRE_TAU, WIRE_TAU_PATCH, 1)
            .replacen(WIRE_AIR, &format!("{WIRE_AIR_PATCH}{WIRE_AIR}"), 1),
    )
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
        for anchor in [MARCH, AFTER_MARCH, COMPOSITE, CLOUDS, AFTER_CLOUDS] {
            assert_eq!(vol_src().matches(anchor).count(), 1, "{anchor}");
        }
        assert_eq!(patch(vol_src(), false), vol_src());
        assert_eq!(wgsl(false), "");
    }

    fn validate(src: &str) {
        let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&m)
            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(src)));
        #[cfg(target_os = "macos")]
        {
            let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap_or_else(|e| panic!("msl {e}"));
        }
        let _ = info;
    }

    #[test]
    fn fog_sea_wires_validate() {
        let wire = crate::wgsl!("landmarks_wire.wgsl");
        assert_eq!(patch_wire(wire, false), wire);
        for anchor in [WIRE_THROUGH, WIRE_TAU, WIRE_AIR] {
            assert_eq!(wire.matches(anchor).count(), 1, "{anchor}");
        }
        for round in [false, true] {
            let src = format!("{}\nconst LM_WIRE_JOINTS: bool = false;\nconst LM_WIRE_ROUND: bool = {round};\nconst LM_WIRE_AERIAL_VERTEX: bool = true;\n{}", crate::look::city_shader_source_wire(), patch_wire(wire, true));
            // (the module's usual validation, without naga's MSL writer: bindless arrays need
            // the device's binding map)
            let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                .validate(&m)
                .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
        }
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
