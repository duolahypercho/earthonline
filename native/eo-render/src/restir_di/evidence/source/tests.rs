use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use crate::restir_di::{identity_source, sky_window};

#[test]
fn source_probe_validates_every_primary_binding_and_row_stride() {
    use wgpu::naga;
    for flags in [ShaderFeatures::NONE, ShaderFeatures::ALL] {
        with_shader_features(flags, || {
            for (validate, ordered, split) in [
                (false, false, false),
                (true, false, false),
                (true, true, false),
                (true, true, true),
            ] {
                for sky in [false, true] {
                    let mut code =
                        sky_window(identity_source(true, ordered, split, validate, ""), sky);
                    code.push_str(shader());
                    let module = naga::front::wgsl::parse_str(&code)
                        .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    naga::valid::Validator::new(
                        naga::valid::ValidationFlags::all(),
                        naga::valid::Capabilities::all(),
                    )
                    .validate(&module)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&code)));
                    let tap = module
                        .global_variables
                        .iter()
                        .find_map(|(_, var)| {
                            var.binding
                                .as_ref()
                                .filter(|b| b.group == 2 && b.binding == 10)
                                .map(|_| var)
                        })
                        .unwrap();
                    let naga::TypeInner::Array { stride, .. } = module.types[tap.ty].inner else {
                        panic!("DI records must be an array");
                    };
                    assert_eq!(stride as usize, STRIDE);
                }
            }
        });
    }
}

#[test]
fn source_probe_reports_raw_slots_unsupported_and_occluded_separately() {
    let rows = [
        GpuLight {
            kind: 3,
            ..Default::default()
        },
        GpuLight {
            kind: 4,
            ..Default::default()
        },
    ];
    let xy = pixels(&[[0.25, 0.75], [1., 1.]], [960, 540, 1920, 1080]);
    assert_eq!(xy, [[240, 405], [959, 539]]);
    let mut data = vec![0u8; bytes(2)];
    data[..16].copy_from_slice(bytemuck::bytes_of(&[240u32, 405, 2, 2]));
    data[STRIDE..STRIDE + 16].copy_from_slice(bytemuck::bytes_of(&[959u32, 539, 1, 2]));
    data[48..64].copy_from_slice(bytemuck::bytes_of(&[4f32, 3., 1., -0.25]));
    data[80..112].copy_from_slice(bytemuck::bytes_of(&[4f32, 0., 1., 1., 0., 3., 0., 2.]));
    let inspect = |b: &[u8]| report(b, 7, &xy, &rows, true);
    let v = inspect(&data).unwrap();
    assert_eq!(v["mover_encoding"], "signed");
    let mut variant = data.clone();
    for alpha in [-1.0f32, -1.0 / 2048.0, 0.0, 1.0 / 2048.0, 1.0, 2.0] {
        variant[60..64].copy_from_slice(&alpha.to_ne_bytes());
        let expected = if alpha == 2.0 { 0.0 } else { alpha.abs() };
        let out = inspect(&variant).unwrap();
        assert_eq!(out["samples"][0]["current_share"], json!(expected));
        assert_eq!(out["samples"][0]["prefilter_rgba"][3], json!(alpha));
    }
    variant[60..64].copy_from_slice(&(-2.0f32).to_ne_bytes());
    let fresh = report(&variant, 7, &xy, &rows, false).unwrap();
    assert!(fresh.get("mover_encoding").is_none());
    assert!(fresh["samples"][0].get("current_share").is_none());
    let sample = &v["samples"][0];
    assert_eq!(sample["full_xy"], json!([480, 810]));
    assert_eq!(sample["current_share"], 0.25);
    assert_eq!(sample["unshadowed_rgb"], json!([4., 3., 1.]));
    assert_eq!(sample["centre_visible_rgb"], json!([0., 3., 0.]));
    assert_eq!(sample["sources"][0]["centre_visible"], false);
    assert_eq!(sample["sources"][1]["kind"], 4);
    assert_eq!(v["samples"][1]["state"], "no_primary_receiver");
    assert!(v["samples"][1].get("sources").is_none());
    assert!(inspect(&data[..STRIDE]).is_err());
    for (at, value) in [
        (0, 241u32),
        (8, 0),
        (12, 1),
        (12, 3),
        (60, 2.25f32.to_bits()),
        (60, (-2.0f32).to_bits()),
        (60, 1.25f32.to_bits()),
        (92, 0),
        (92, 0.5f32.to_bits()),
        (80, f32::NAN.to_bits()),
        (STRIDE + 80, 1f32.to_bits()),
    ] {
        let mut corrupt = data.clone();
        corrupt[at..at + 4].copy_from_slice(&value.to_le_bytes());
        assert!(
            inspect(&corrupt).is_err(),
            "accepted invalid source at {at}"
        );
    }
}
