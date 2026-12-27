//! `--cloud-form`: cumulus of unequal lobes, soft where thin, over the night sky.
//!
//! Three faults of the sculpted march. Its detail was three octaves of nearly one size (tiles of
//! 320, 200 and 80 m) at nearly one strength, on at full to 10 km and more: an even popcorn grain.
//! Its rim ended within a few metres of the body. And by night a cloud past the city's glow drew
//! as a flat fill darker than the sky (cloud 32 against sky 40 to 43 on the film's ferry frame).
//! With the switch the same three reads take tiles of 1024, 400 and 128 m at falling strength and
//! fade by the pixel's size sooner; vapour hangs farther outside a thin body; and by night the
//! cloud is the sky's level plus its own shading and the city's glow, its thin parts fading.
//! The weather's 2.56 km field now sets how broad and tall each cloud is, the base is flat at
//! the condensation level, the lower half tears into curl and the upper boils, the sun's taps
//! reach 32, 105 and 300 m and a deep base is darker.
//! No density read is added.
//!
//! The volume's text is patched only with the switch on or in the lab. Lab toggle `cloud_form`
//! (percent, on from 50).

use std::borrow::Cow;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--cloud-form", "--no-cloud-form"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

fn launched() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().filter(|a| accepts(a)).last().is_some_and(|a| a == SWITCHES[0]))
}

pub(crate) fn compiled() -> bool {
    launched() || crate::lab::enabled()
}

/// The frame's `atmo_g.w` bit (8192): the switch or the lab's toggle.
pub(crate) fn bit() -> f32 {
    if crate::lab::toggle_u32("cloud_form", if launched() { 100 } else { 0 }) >= 50 { 8192.0 } else { 0.0 }
}

/// sky_clouds.wgsl's lines and what stands in their place.
const CLOUDS: [(&str, &str); 20] = [
    ("let lod1 = clamp(log2(max(fp_full, 1.0) / 9.5), 0.0, 2.5);\n    let u1 = VC_ROT1 * (dq0 / 320.0)",
     "let cf = cf_on();\n    let lod1 = clamp(log2(max(fp_full, 1.0) / select(9.5, 30.4, cf)), 0.0, 2.5);\n    let u1 = VC_ROT1 * (dq0 / select(320.0, 1024.0, cf))"),
    ("var disp = oct1 * 0.56;\n    var cav_acc = (src1 - 0.50) * 0.68;",
     "var disp = oct1 * select(0.56, 0.72, cf);\n    var cav_acc = (src1 - 0.50) * select(0.68, 0.88, cf);"),
    ("let fine_fade = (1.0 - smoothstep(22000.0, 42000.0, t)) * (1.0 - smoothstep(18.0, 72.0, fp_full));",
     "let fine_fade = (1.0 - smoothstep(22000.0, 42000.0, t)) * (1.0 - smoothstep(select(18.0, 9.0, cf), select(72.0, 30.0, cf), fp_full));"),
    ("let lod2 = clamp(log2(max(fp_full, 1.0) / 4.2), 0.0, 2.5);\n            let u2 = VC_ROT2 * (dq2 / VC_FINE_TILE)",
     "let lod2 = clamp(log2(max(fp_full, 1.0) / select(4.2, 8.4, cf)), 0.0, 2.5);\n            let u2 = VC_ROT2 * (dq2 / select(VC_FINE_TILE, 400.0, cf))"),
    ("disp = disp + oct2 * mix(0.42, 0.56, max(iso_puff, 0.35 * billow_h)) * fine_fade;\n            cav_acc = cav_acc + (src2 - 0.50) * 0.50 * fine_fade;",
     "disp = disp + oct2 * mix(0.42, 0.56, max(iso_puff, 0.35 * billow_h)) * fine_fade * select(1.0, 0.6, cf);\n            cav_acc = cav_acc + (src2 - 0.50) * select(0.50, 0.28, cf) * fine_fade;"),
    ("let micro_fade = (1.0 - smoothstep(8500.0, 16000.0, t)) * (1.0 - smoothstep(3.5, 18.0, fp_full));",
     "let micro_fade = (1.0 - smoothstep(8500.0, 16000.0, t)) * (1.0 - smoothstep(select(3.5, 2.0, cf), select(18.0, 8.0, cf), fp_full));"),
    ("let lod3 = clamp(log2(max(fp_full, 1.0) / 2.2), 0.15, 2.4);\n                    let u3 = VC_ROT3 * (dq3 / VC_MICRO_TILE)",
     "let lod3 = clamp(log2(max(fp_full, 1.0) / select(2.2, 3.5, cf)), 0.15, 2.4);\n                    let u3 = VC_ROT3 * (dq3 / select(VC_MICRO_TILE, 128.0, cf))"),
    ("disp = disp + oct3 * mix(0.28, 0.38, iso_puff) * micro_fade;\n                    cav_acc = cav_acc + (m3_src - 0.50) * mix(0.28, 0.18, under_w) * micro_fade;",
     "disp = disp + oct3 * mix(0.28, 0.38, iso_puff) * micro_fade * select(1.0, 0.45, cf);\n                    cav_acc = cav_acc + (m3_src - 0.50) * mix(0.28, 0.18, under_w) * micro_fade * select(1.0, 0.4, cf);"),
    ("    if (d <= -0.016) {\n        return 0.0;\n    }\n    let far_w",
     "    let cf = cf_on();\n    // how far outside the body vapour still hangs: more where the cloud is thin\n    let thin = 1.0 - smoothstep(0.14, 0.55, dp);\n    let lo = select(-0.016, -mix(0.035, 0.09, thin), cf);\n    if (d <= lo) {\n        return 0.0;\n    }\n    let far_w"),
    ("let k_halo = smoothstep(-0.016, ramp_hi * 1.38, d);",
     "let k_halo = smoothstep(lo, ramp_hi * select(1.38, mix(1.5, 2.4, thin), cf), d);"),
    ("let ceil_frac = clamp(0.52 * wm.y + 0.24 * tur_plume + 0.14 * breadth + 0.08 * sub_lobe, 0.0, 1.0);",
     "let ceil_frac = clamp(select(0.52, 0.30, cf_on()) * wm.y + select(0.24, 0.52, cf_on()) * tur_plume + 0.14 * breadth + 0.08 * sub_lobe, 0.0, 1.0);"),
    ("let cov_w = smoothstep(0.125, 0.80, wm.x);",
     "let cov_w = clamp(smoothstep(0.125, 0.80, wm.x) * select(1.0, mix(0.45, 1.45, tur_plume), cf_on()), 0.0, 1.0);"),
    ("let floor_sdf = (hc - 0.015 + base_wave) * 1.28;",
     "let floor_sdf = (hc - 0.015 + base_wave * select(1.0, 0.35, cf_on())) * select(1.28, 2.6, cf_on());"),
    ("let billow_h = smoothstep(0.05, 0.26, hc) * (1.0 - 0.48 * iso_puff);",
     "let billow_h = smoothstep(select(0.05, 0.14, cf_on()), select(0.26, 0.62, cf_on()), hc) * (1.0 - 0.48 * iso_puff);"),
    ("let pt = p + l * CS_LIGHT_TAP_D[ti];",
     "let pt = p + l * CS_LIGHT_TAP_D[ti] * select(1.0, 2.3, cf_on());"),
    ("let tau_near = (8.0 * k0 + 24.0 * k1 + 48.0 * k2) * sig;\n    let tau_local = tau_near + (125.0 * k3) * sig;",
     "let tau_near = select(8.0 * k0 + 24.0 * k1 + 48.0 * k2, 18.0 * k0 + 55.0 * k1 + 110.0 * k2, cf_on()) * sig;\n    let tau_local = tau_near + (select(125.0, 230.0, cf_on()) * k3) * sig;"),
    ("cs_rad_uv(p + l * 235.0)",
     "cs_rad_uv(p + l * select(235.0, 520.0, cf_on()))"),
    ("let p3 = p + l * 460.0;",
     "let p3 = p + l * select(460.0, 700.0, cf_on());"),
    ("let slope_gain = max(0.32, 1.0 + 1.18 * sun_slope * front_w);",
     "let slope_gain = max(0.32, 1.0 + select(1.18, 0.6, cf_on()) * sun_slope * front_w);"),
    ("let base_core = mix(1.0, mix(0.86, 0.84, low_sun),",
     "let base_core = mix(1.0, select(mix(0.86, 0.84, low_sun), 0.62, cf_on()),"),
];
const FUNCTIONS: &str = "\n// (`--cloud-form`, cloud_form.rs; `atmo_g.w` bit 8192)\nfn cf_on() -> bool {\n    return (u32(max(skyu.atmo_g.w, 0.0) + 0.5) & 8192u) != 0u;\n}\n";
/// The first thing after the clouds in sky_volume.wgsl.
/// The reach of the city's glow on a night cloud.
const CITY: &str = "let city_w = skyu.amb_top.w * (1.0 - smoothstep(2600.0, 8200.0, r_city));";
const CITY_FAR: &str = "let city_w = skyu.amb_top.w * (1.0 - smoothstep(select(2600.0, 5000.0, cf_on()), select(8200.0, 16000.0, cf_on()), r_city));";
const AFTER_CLOUDS: &str = "    // the city's skyglow, in front of the decks (it is scattered in the";
const NIGHT: &str = "    // (`--cloud-form`) from a low sun to full night the one march answers: a cloud is the\n    // clear sky behind it times 0.55 at dusk (slate under a bright horizon) to 1.2 at night (over a\n    // city it stands above the sky), plus what the march gave it (its shading), the city's glow and,\n    // at dusk, the low sky toward the set sun through its thin parts\n    if (cl_a > 0.001 && atmo_on && cf_on()) {\n        let cf_w = 1.0 - smoothstep(-0.03, 0.06, skyu.atmo.y);\n        if (cf_w > 0.0) {\n            let cf_a = mix(cl_a, pow(cl_a, 1.8), cf_w);\n            let deep = 1.0 - smoothstep(-0.2, -0.05, skyu.atmo.y);\n            let sh = normalize(skyu.atmo.xz + vec2<f32>(1e-5, 0.0));\n            let low = vol_atmo_sky(normalize(vec3<f32>(sh.x, 0.06, sh.y)));\n            let facing = 0.5 + 0.5 * dot(normalize(dir.xz + vec2<f32>(1e-5, 0.0)), sh);\n            let cf_col = mix(0.55, 1.2, deep) * vol_atmo_sky(dir) + 0.6 * (cl_rad / cl_a)\n                + 0.5 * vol_extra_amb(eye + dir * cl_tm, dir)\n                + low * (0.35 * (1.0 - deep) * facing * (1.0 - 0.8 * cl_a));\n            cl_rad = mix(cl_rad * (cf_a / cl_a), cf_col * cf_a, cf_w);\n            cl_a = cf_a;\n        }\n    }\n";

/// sky_resolve.wgsl's cloud repaints, left out: they filled dusk and night clouds with one flat
/// blurred tone, darker than the sky round them.
const RESOLVE: [(&str, &str); 4] = [
    ("if (raw_cov_n > 0.001) {",
     "if (raw_cov_n > 0.001 && !cf_on()) {"),
    ("if (raw_cov > 0.001) {",
     "if (raw_cov > 0.001 && !cf_on()) {"),
    ("let w = skyu.natural.w * (1.0 - smoothstep(0.03, 0.10, look.sun.y)) * smoothstep(0.02, 0.80, cover);",
     "let w = skyu.natural.w * (1.0 - smoothstep(0.03, 0.10, look.sun.y)) * smoothstep(0.02, 0.80, cover) * select(1.0, 0.0, cf_on());"),
    ("out_rgb = mix(out_rgb, ind_rgb, blend_n * dark_veil);",
     "out_rgb = mix(out_rgb, ind_rgb, blend_n * dark_veil * select(1.0, smoothstep(0.5, 0.95, vol_in.a), cf_on() && is_sky));"),
];
/// sky_recon.wgsl: beside thin things, and how fast a view settles.
const RECON: [(&str, &str); 3] = [
    ("    var spatial = acc / max(wsum, 1e-6);",
     "    if (cf_on() && nbox < 0.5) {\n        var best = select(1.0, 0.25 * dist + 5.0, geo);\n        for (var k = 0; k < 16; k = k + 1) {\n            let q = clamp(b + vec2<i32>(k % 4 - 1, k / 4 - 1), vec2<i32>(0), vd - 1);\n            let z = textureLoad(rc_volz, q, 0).r;\n            var err = 1e30;\n            if (geo && z >= 0.0) {\n                err = abs(z - dist);\n            } else if (!geo && z < 0.0) {\n                err = 0.0;\n            }\n            if (err < best) {\n                best = err;\n                acc = textureLoad(rc_vol, q, 0);\n                wsum = 1.0;\n            }\n        }\n    }\n    var spatial = acc / max(wsum, 1e-6);"),
    ("var a = select(stale_a, max(mix(fresh_move, 0.08, still), 1.0 / (n + 1.0)), fresh);",
     "var a = select(stale_a, max(mix(fresh_move, select(0.08, 0.03, cf_on()), still), 1.0 / (n + 1.0)), fresh);"),
    ("let move_blend = mix(mix(0.24, 0.42, edge), mix(0.06, 0.18, edge), still);",
     "let move_blend = mix(mix(select(0.24, 0.45, cf_on()), select(0.42, 0.6, cf_on()), edge), mix(0.06, 0.18, edge), still);"),
];
/// The dusk light `--dusk-clouds` put on top of the march: the march answers alone.
const DUSK_CALL: &str = "if (dk_w > 0.0 && cl_a";
const DUSK_OFF: &str = "if (dk_w > 0.0 && !cf_on() && cl_a";

fn swap(text: &str, pairs: &[(&str, &str)]) -> String {
    let mut out = text.replace("\r\n", "\n");
    for (old, new) in pairs {
        debug_assert!(out.matches(old).count() == 1, "a cloud-form anchor is gone: {old}");
        out = out.replacen(old, new, 1);
    }
    out.push_str(FUNCTIONS);
    out
}

/// The resolve's text (`on`), or as it is. Its anchors stand in the compiled source.
pub(crate) fn resolve(text: String, on: bool) -> String {
    if !on {
        return text;
    }
    // (a build without the aerial blocks holds none of these lines)
    let pairs: Vec<(&str, &str)> = RESOLVE.iter().copied().filter(|(old, _)| text.contains(old)).collect();
    swap(&text, &pairs)
}

/// The reconstruction's text (`on`), or as it is.
pub(crate) fn recon(text: String, on: bool) -> String {
    if !on {
        return text;
    }
    swap(&text, &RECON)
}

/// sky_clouds.wgsl with the lobes and the rim (`on`), or as it is.
pub(crate) fn clouds(text: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(text);
    }
    let mut out = text.replace("\r\n", "\n");
    for (old, new) in CLOUDS {
        debug_assert!(out.matches(old).count() == 1, "sky_clouds.wgsl lost a cloud-form anchor: {old}");
        out = out.replacen(old, new, 1);
    }
    out.push_str(FUNCTIONS);
    Cow::Owned(out)
}

/// sky_volume.wgsl with the night cloud (`on`), or as it is.
pub(crate) fn volume(text: &str, on: bool) -> Cow<'_, str> {
    if !on {
        return Cow::Borrowed(text);
    }
    debug_assert!(text.contains(AFTER_CLOUDS), "sky_volume.wgsl lost the cloud-form anchor");
    Cow::Owned(text.replace(DUSK_CALL, DUSK_OFF).replace(CITY, CITY_FAR).replacen(AFTER_CLOUDS, &format!("{NIGHT}{AFTER_CLOUDS}"), 1))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::look::{ShaderFeatures, with_shader_features};
    use wgpu::naga;

    #[test]
    fn cloud_form_off_is_as_it_was_and_every_anchor_stands_once() {
        let raw = crate::wgsl!("sky_clouds.wgsl").replace("\r\n", "\n");
        assert_eq!(clouds(&raw, false), raw.as_str());
        for (old, _) in CLOUDS {
            assert_eq!(raw.matches(old).count(), 1, "{old}");
        }
    }

    #[test]
    fn cloud_form_resolve_and_reconstruction_validate() {
        let raw = crate::wgsl!("sky_resolve.wgsl").replace("\r\n", "\n");
        for (old, _) in RESOLVE {
            assert_eq!(raw.matches(old).count(), 1, "{old}");
        }
        let raw = crate::wgsl!("sky_recon.wgsl").replace("\r\n", "\n");
        for (old, _) in RECON {
            assert_eq!(raw.matches(old).count(), 1, "{old}");
        }
        for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(features, || {
                crate::lab::with_lab(|| {
                    let common = crate::look::look_common_source();
                    for src in [crate::sky::resolve_source(&common), crate::sky::recon_source(&common)] {
                        assert!(src.contains("fn cf_on()"));
                        let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                        naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                            .validate(&m)
                            .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    }
                });
            });
        }
    }

    #[test]
    fn cloud_form_volume_validates() {
        for features in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
            with_shader_features(features, || {
                crate::lab::with_lab(|| {
                    let vol = crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker").0;
                    let src = crate::sky::volume_source(&crate::look::look_common_source(), vol);
                    assert!(src.contains("fn cf_on()") && src.contains("cf_w") && src.contains(DUSK_OFF));
                    let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                    naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                        .validate(&m)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                });
            });
        }
    }
}
