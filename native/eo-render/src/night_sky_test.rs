//! (`--night-sky`) Off, every shader the switch touches is the text it was; on, they validate.
use crate::look::{ShaderFeatures, sf_select, with_shader_features};
use wgpu::naga;

/// The files with `// sf:NIGHT_SKY` blocks.
fn files() -> [(&'static str, &'static str); 4] {
    [
        ("look_sky.wgsl", crate::wgsl!("look_sky.wgsl")),
        ("probe_sky.wgsl", crate::wgsl!("probe_sky.wgsl")),
        ("sky_resolve.wgsl", crate::wgsl!("sky_resolve.wgsl")),
        ("night_sky.wgsl", crate::wgsl!("night_sky.wgsl")),
    ]
}

/// The text without the switch, by hand: its `+` blocks and the marker lines of its `-` blocks
/// dropped (independent of `sf_select`).
fn without_night_sky(src: &str) -> String {
    let (mut out, mut keep, mut in_block) = (String::new(), true, false);
    for line in src.split_inclusive('\n') {
        match line.trim() {
            "// sf:NIGHT_SKY+" => (keep, in_block) = (false, true),
            "// sf:NIGHT_SKY-" => (keep, in_block) = (true, true),
            "// sf:end" if in_block => (keep, in_block) = (true, false),
            _ if keep => out.push_str(line),
            _ => {}
        }
    }
    out
}

/// Whether a text holds any of the switch's code.
fn has_night_sky(src: &str) -> bool {
    ["ns_weight(", "ns_natural(", "ns_moonlit(", "ns_city(", "skyu.glow_", "glow_c: vec4", "NIGHT_SKY"].iter().any(|k| src.contains(k))
}

fn vol_src() -> &'static str {
    crate::wgsl!("sky_volume.wgsl").split_once("// ---- noise module").expect("noise marker").0
}

/// Every assembled source the switch reaches.
fn sources() -> [(&'static str, String); 4] {
    let common = crate::look::look_common_source();
    [
        ("dome", crate::look::sky_dome_source()),
        ("probe sky", crate::probe_grid::sky_source()),
        ("volume", crate::sky::volume_source(&common, vol_src())),
        ("resolve", crate::sky::resolve_source(&common)),
    ]
}

fn validate(label: &str, src: &str) {
    let m = naga::front::wgsl::parse_str(src).unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
        .validate(&m)
        .unwrap_or_else(|e| panic!("{label}: {}", e.emit_to_string(src)));
    #[cfg(target_os = "macos")]
    {
        let opts = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
        naga::back::msl::write_string(&m, &info, &opts, &Default::default()).unwrap_or_else(|e| panic!("{label}: msl {e}"));
    }
    let _ = info;
}

#[test]
fn without_the_switch_every_text_is_as_it_was() {
    assert!(!ShaderFeatures::NONE.night_sky && !ShaderFeatures::ALL.night_sky, "opt-in");
    // the two files the switch changes by text, not by blocks, hold their anchors once
    let common = crate::wgsl!("sky_common.wgsl");
    assert_eq!(common.matches(crate::sky::NIGHT_SKY_STRUCT_ANCHOR).count(), 1, "sky_common.wgsl's anchor");
    assert_eq!(vol_src().matches(crate::sky::NIGHT_SKY_VOLUME_GLOW).count(), 1, "sky_volume.wgsl's glow line");
    assert_eq!(vol_src().matches(crate::sky::NIGHT_SKY_VOLUME_DARK).count(), 1, "sky_volume.wgsl's darkening line");
    for (name, f) in [("none", ShaderFeatures::NONE), ("all", ShaderFeatures::ALL)] {
        with_shader_features(f, || {
            for (file, src) in files() {
                // the switch's blocks go and nothing else changes
                assert_eq!(sf_select(src), sf_select(&without_night_sky(src)), "{name} {file}");
                assert!(!has_night_sky(&sf_select(src)), "{name} {file}");
            }
            // look_sky.wgsl and probe_sky.wgsl had no blocks: without the switch they are the file as it was
            for (file, src) in [("look_sky.wgsl", crate::wgsl!("look_sky.wgsl")), ("probe_sky.wgsl", crate::wgsl!("probe_sky.wgsl"))] {
                assert!(!without_night_sky(src).contains("// sf:"), "{file}");
                assert_eq!(sf_select(src), without_night_sky(src), "{name} {file}");
            }
            assert_eq!(crate::sky::night_sky_wgsl(), "", "{name}");
            assert_eq!(crate::sky::night_sky_common(common), common, "{name}");
            assert_eq!(crate::sky::night_sky_volume(vol_src()), vol_src(), "{name}");
            for (label, src) in sources() {
                assert!(!has_night_sky(&src), "{name} {label}");
            }
            // the volume as sky.rs made it before the switch
            let c = crate::look::look_common_source();
            assert_eq!(crate::sky::volume_source(&c, vol_src()), format!("{c}\n{}\n{}", vol_src(), crate::wgsl!("sky_clouds.wgsl")), "{name}");
        });
    }
}

#[test]
fn with_the_switch_the_sky_passes_validate() {
    for (name, base) in [("none", ShaderFeatures::NONE), ("all", ShaderFeatures::ALL)] {
        with_shader_features(ShaderFeatures { night_sky: true, ..base }, || {
            let common = crate::look::look_common_source();
            assert!(common.contains("    glow_c: vec4<f32>,\n    glow_l: vec4<f32>,\n};"), "{name}: the uniform's fields");
            let [dome, probe, volume, resolve] = sources();
            assert!(dome.1.contains("rgb = mix(rgb, ns_natural(d) + ns_moonlit(d), ns_weight());"), "{name}");
            assert!(probe.1.contains("ns_city(du,") && !probe.1.contains("sky_city_glow(du,"), "{name}");
            assert!(volume.1.contains("ns_city(dir, eye, min(dist, 1e9))") && !volume.1.contains(crate::sky::NIGHT_SKY_VOLUME_GLOW), "{name}");
            assert!(volume.1.contains("0.94 * dn_s * (1.0 - ns_weight())"), "{name}");
            assert!(resolve.1.contains("out_rgb = mix(out_rgb, vol_in.rgb, ns_clear);"), "{name}");
            for (label, src) in [dome, probe, volume, resolve] {
                validate(&format!("{name} {label}"), &src);
            }
        });
    }
}
