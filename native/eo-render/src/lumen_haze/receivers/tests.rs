use super::*;
use crate::{
    look::{self, ShaderFeatures},
    sky::glass_history::Mode,
};
use wgpu::naga;

fn validate(source: &str) {
    let module = naga::front::wgsl::parse_str(source)
        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    )
    .validate(&module)
    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(source)));
    let slot = module
        .global_variables
        .iter()
        .find(|(_, v)| {
            v.binding
                .as_ref()
                .is_some_and(|at| at.group == 0 && at.binding == BINDING)
        })
        .unwrap()
        .1;
    let naga::TypeInner::Struct { span, .. } = &module.types[slot.ty].inner else {
        panic!()
    };
    assert_eq!(u64::from(*span), BYTES);
}

#[test]
fn haze_receivers_require_explicit_fixed_shot_controls_not_play_defaults() {
    let requested_for = |args: &[&str]| crate::rt_gi::with_process_args(args, requested);
    crate::rt_scene::lumen_evidence::with_test_observer(|| {
        let mut args = vec![
            "--lumen-haze",
            "--measured-defaults",
            "--shots",
            "list",
            "--light-samples",
            "--scene-light-capture",
        ];
        assert!(!requested_for(&args));
        args.push("--no-lumen-haze");
        assert!(requested_for(&args));
        args[6] = "--lumen-haze";
        assert!(requested_for(&args));
        args[2] = "--play";
        assert!(!requested_for(&args));
    });
}

#[test]
fn haze_receivers_validate_actual_water_and_sky_with_glass_and_fallbacks() {
    for haze in [false, true] {
        super::super::with_launched(haze, || {
            for glass in [false, true] {
                let features = ShaderFeatures {
                    rt_reflect: glass,
                    glass_rt: glass,
                    glass_reproject: glass,
                    ..ShaderFeatures::NONE
                };
                crate::rt_reflect::with_lumen_reflections(glass, || {
                    look::with_shader_features(features, || {
                        let raw = crate::sky::resolve_source(&look::look_common_source());
                        assert_eq!(resolve(raw.clone(), false), raw);
                        if glass {
                            validate(&resolve(Mode::Counted.reader(raw.clone()), true));
                            validate(&resolve(Mode::Unavailable.reader(raw), true));
                        } else {
                            validate(&resolve(Mode::Legacy.reader(raw), true));
                        }
                    })
                });
            }
        });
    }
    let opts = look::LookOptions::default();
    look::with_shader_features(ShaderFeatures::of(&opts, false, false, false), || {
        let common = crate::water::common_source(
            false,
            crate::water::ShaderBits {
                features: 0,
                parts: 0,
                debug: 0.,
                optics: false,
            },
        );
        let raw = crate::water::draw_source(&common, &opts);
        assert_eq!(water(raw.clone(), false), raw);
        validate(&water(raw, true));
    });
}

#[test]
fn haze_receivers_only_count_a_single_current_draw_on_the_sample_grid() {
    let mut words = vec![0u32; BYTES as usize / 4];
    words[0] = 8;
    let read = |w: &[u32]| report(bytemuck::cast_slice(w), 8, 99);
    assert_eq!(read(&words).unwrap()["state"], "no_native_resolve");
    words[4..12].copy_from_slice(&[
        1,
        1,
        0x3c003c00,
        0x3c003c00,
        0,
        99,
        64 | (36 << 16),
        0x8000_0001,
    ]);
    let sample = &read(&words).unwrap()["samples"][0];
    assert_eq!(sample["uses"], 1);
    assert_eq!(sample["sea_stop"], true);
    assert_eq!(sample["water_rgb"], json!([1., 1., 1.]));
    words[4] = 2;
    assert!(read(&words).unwrap()["samples"][0]["water_rgb"].is_null());
    for (offset, value) in [
        (0, 7),
        (5, 2),
        (8, 1),
        (9, 98),
        (12, f32::INFINITY.to_bits()),
    ] {
        let mut bad = words.clone();
        bad[offset] = value;
        assert!(read(&bad).is_err(), "offset {offset}");
    }
}
