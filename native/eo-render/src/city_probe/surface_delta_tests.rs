use super::*;

fn half_texels(texels: &[[u16; 4]]) -> Vec<u8> {
    texels
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

#[test]
fn half_counts_positions_and_ordered_ulps() {
    let a = half_texels(&[
        [0x3c00, 0x0000, 0x8001, 0],
        [0; 4],
        [0; 4],
        [0x3c00, 0, 0, 0],
    ]);
    let b = half_texels(&[
        [0x3c01, 0x8000, 0x0001, 0],
        [0; 4],
        [0; 4],
        [0x4000, 0, 0, 0],
    ]);
    let result = compare(wgpu::TextureFormat::Rgba16Float, 2, &a, &b).unwrap();
    assert_eq!(result["different_texels"], 2);
    assert_eq!(result["different_channels"], 4);
    assert_eq!(result["bbox_xyxy_inclusive"], json!([0, 0, 1, 1]));
    assert_eq!(result["channels"]["r"]["max_finite_abs"], json!(1.0));
    assert_eq!(result["channels"]["r"]["max_ulp"], 1024);
    assert_eq!(result["channels"]["r"]["max_ulp_at"], json!([1, 1]));
    assert_eq!(result["channels"]["g"]["differing"], 1); // Signed zeros differ in binary.
    assert_eq!(result["channels"]["g"]["max_finite_abs"], json!(0.0));
    assert_eq!(result["channels"]["g"]["max_ulp"], 0);
    assert_eq!(result["channels"]["b"]["max_ulp"], 2); // Opposite subnormals, shared zero rank.
    assert_eq!(
        result["first_mismatches"][0]["reference_codes"],
        json!([0x3c00, 0, 0x8001, 0])
    );
    assert_eq!(result["peak_finite_absolute"]["at"], json!([1, 1]));
}

#[test]
fn half_nonfinites_are_counted_separately_from_finite_errors() {
    let a = half_texels(&[[0x7e00, 0x7e00, 0x7c00, 0], [0x7c00, 0, 0, 0]]);
    let b = half_texels(&[[0x7e01, 0x7e00, 0, 0xfc00], [0x7c00, 0, 0, 0]]);
    let result = compare(wgpu::TextureFormat::Rgba16Float, 2, &a, &b).unwrap();
    assert_eq!(result["different_texels"], 1);
    assert_eq!(result["channels"]["r"]["both_nonfinite"], 2);
    assert_eq!(result["channels"]["r"]["differing_nonfinite"], 1);
    assert!(result["channels"]["r"]["max_finite_abs"].is_null());
    assert!(result["channels"]["r"]["max_ulp"].is_null());
    assert_eq!(result["channels"]["g"]["differing"], 0);
    assert_eq!(result["channels"]["g"]["both_nonfinite"], 1);
    assert_eq!(result["channels"]["b"]["reference_nonfinite"], 1);
    assert_eq!(result["channels"]["b"]["control_nonfinite"], 0);
    assert_eq!(result["channels"]["a"]["control_nonfinite"], 1);
    assert!(result["peak_finite_absolute"].is_null());
}

#[test]
fn packed_and_byte_formats_decode_exact_integer_steps() {
    let pack = |r: u32, g: u32, b: u32, a: u32| r | (g << 10) | (b << 20) | (a << 30);
    let a = pack(5, 1023, 12, 1).to_le_bytes();
    let b = pack(7, 1020, 12, 3).to_le_bytes();
    let result = compare(wgpu::TextureFormat::Rgb10a2Unorm, 1, &a, &b).unwrap();
    assert_eq!(result["different_channels"], 3);
    assert_eq!(result["channels"]["g"]["max_integer_steps"], 3);
    assert_eq!(
        result["channels"]["g"]["max_finite_abs"],
        json!(3.0 / 1023.0)
    );
    assert_eq!(result["channels"]["a"]["max_integer_steps"], 2);
    assert_eq!(result["channels"]["a"]["max_finite_abs"], json!(2.0 / 3.0));
    assert_eq!(
        result["first_mismatches"][0]["control_codes"],
        json!([7, 1020, 12, 3])
    );
    let result = compare(
        wgpu::TextureFormat::Rgba8Unorm,
        1,
        &[255, 5, 0, 0],
        &[0, 5, 1, 0],
    )
    .unwrap();
    assert_eq!(result["different_channels"], 2);
    assert_eq!(result["channels"]["r"]["max_integer_steps"], 255);
    assert_eq!(result["channels"]["r"]["max_finite_abs"], json!(1.0));
    assert_eq!(
        result["channels"]["b"]["max_finite_abs"],
        json!(1.0 / 255.0)
    );
}

#[test]
fn exact_match_and_malformed_lengths() {
    let format = wgpu::TextureFormat::Rgba8Unorm;
    let bytes = [1, 2, 3, 4];
    let result = compare(format, 1, &bytes, &bytes).unwrap();
    assert_eq!(result["identical"], true);
    assert_eq!(result["different_channels"], 0);
    assert_eq!(result["channels"]["r"]["max_finite_abs"], json!(0.0));
    assert!(result["bbox_xyxy_inclusive"].is_null());
    assert!(result["peak_finite_absolute"].is_null());
    assert!(compare(format, 0, &bytes, &bytes).is_none());
    assert!(compare(format, 1, &[], &[]).is_none());
    assert!(compare(format, 1, &bytes[..3], &bytes[..3]).is_none());
    assert!(compare(format, 1, &bytes, &bytes[..3]).is_none());
    assert!(compare(format, 2, &bytes, &bytes).is_none());
    assert!(compare(wgpu::TextureFormat::Bgra8Unorm, 1, &bytes, &bytes).is_none());
}

#[test]
fn depth_uses_one_f32_channel_with_exact_binary_and_ulp_deltas() {
    let encode = |values: [u32; 4]| {
        values
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<_>>()
    };
    let a = encode([0x3f800000, 0, 0x80000001, 0x7fc00000]);
    let b = encode([0x3f800001, 0x80000000, 1, 0x7fc00001]);
    let result = compare(wgpu::TextureFormat::Depth32Float, 2, &a, &b).unwrap();
    assert_eq!(result["different_texels"], 4);
    assert_eq!(result["different_channels"], 4);
    assert_eq!(result["channels"].as_object().unwrap().len(), 1);
    assert_eq!(result["channels"]["depth"]["max_ulp"], 2);
    assert_eq!(result["channels"]["depth"]["max_ulp_at"], json!([0, 1]));
    assert_eq!(
        result["channels"]["depth"]["max_finite_abs"],
        json!(2f64.powi(-23))
    );
    assert_eq!(result["channels"]["depth"]["both_nonfinite"], 1);
    assert_eq!(
        result["first_mismatches"][0]["reference_codes"],
        json!([0x3f800000u32])
    );
}
