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
    assert_eq!(result["channels"]["g"]["max_finite_abs_reference_code"], 0);
    assert_eq!(
        result["channels"]["g"]["max_finite_abs_control_code"],
        0x8000
    );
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
    assert!(result["channels"]["r"]["ulp_percentiles"].is_null());
    assert!(result["channels"]["r"]["finite_abs_percentiles"].is_null());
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
        result["channels"]["a"]["integer_step_percentiles"],
        json!({"p50":2,"p95":2,"p99":2})
    );
    assert_eq!(
        result["channels"]["a"]["finite_abs_percentiles"],
        json!({"p50":2.0/3.0,"p95":2.0/3.0,"p99":2.0/3.0})
    );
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

#[test]
fn nearest_rank_percentiles_exclude_identical_channels_and_keep_exact_peak_codes() {
    let reference = vec![0u8; 104 * 4];
    let mut control = reference.clone();
    for (i, step) in (1..=100).rev().enumerate() {
        control[4 * i] = step;
    }
    let result = compare(wgpu::TextureFormat::Rgba8Unorm, 104, &reference, &control).unwrap();
    let red = &result["channels"]["r"];
    assert_eq!(red["finite_differences"], 100);
    assert_eq!(
        red["integer_step_percentiles"],
        json!({"p50":50,"p95":95,"p99":99})
    );
    assert_eq!(
        red["finite_abs_percentiles"],
        json!({"p50":50.0/255.0,"p95":95.0/255.0,"p99":99.0/255.0})
    );
    assert_eq!(red["max_finite_abs_reference_code"], 0);
    assert_eq!(red["max_finite_abs_control_code"], 100);
    assert_eq!(red["max_finite_abs_at"], json!([0, 0]));
    assert!(result["channels"]["g"]["finite_abs_percentiles"].is_null());
    assert!(result["channels"]["g"]["integer_step_percentiles"].is_null());
    assert!(result["channels"]["g"]["max_finite_abs_reference_code"].is_null());
}

#[test]
fn signed_zero_participates_but_nonfinite_and_equal_codes_do_not() {
    let reference = half_texels(&[
        [0, 0, 0, 0],
        [0x3c00, 0, 0, 0],
        [0x7e00, 0, 0, 0],
        [0, 0, 0, 0],
    ]);
    let control = half_texels(&[
        [0x8000, 0, 0, 0],
        [0x3c01, 0, 0, 0],
        [0x7e01, 0, 0, 0],
        [0, 0, 0, 0],
    ]);
    let result = compare(wgpu::TextureFormat::Rgba16Float, 4, &reference, &control).unwrap();
    let red = &result["channels"]["r"];
    assert_eq!(red["differing"], 3);
    assert_eq!(red["finite_differences"], 2);
    assert_eq!(red["ulp_percentiles"], json!({"p50":0,"p95":1,"p99":1}));
    assert_eq!(
        red["finite_abs_percentiles"],
        json!({"p50":0.0,"p95":1.0/1024.0,"p99":1.0/1024.0})
    );
    assert_eq!(red["max_finite_abs_reference_code"], 0x3c00);
    assert_eq!(red["max_finite_abs_control_code"], 0x3c01);
}

#[test]
fn absolute_percentiles_retain_f64_precision_and_depth_ulp_fits_u32() {
    let reference = half_texels(&[[0x7bff, 0, 0, 0]]);
    let control = half_texels(&[[0x0001, 0, 0, 0]]);
    let abs = 65504.0 - 2f64.powi(-24);
    let result = compare(wgpu::TextureFormat::Rgba16Float, 1, &reference, &control).unwrap();
    assert_eq!(
        result["channels"]["r"]["finite_abs_percentiles"],
        json!({"p50":abs,"p95":abs,"p99":abs})
    );
    let a = 0xff7fffffu32.to_le_bytes();
    let b = 0x7f7fffffu32.to_le_bytes();
    let result = compare(wgpu::TextureFormat::Depth32Float, 1, &a, &b).unwrap();
    let ulp = 0xfefffffeu32;
    assert_eq!(
        result["channels"]["depth"]["ulp_percentiles"],
        json!({"p50":ulp,"p95":ulp,"p99":ulp})
    );
    assert_eq!(
        result["channels"]["depth"]["max_finite_abs_reference_code"],
        0xff7fffffu32
    );
}

#[test]
fn fixed_space_radix_matches_exact_selection_for_duplicate_and_wide_keys() {
    let keys = [u64::MAX, 0, 1, 0, 0x0102030405060708, u64::MAX, 2, 1, 99];
    let values = || keys.iter().copied();
    let exact = select_percentiles(keys.len(), 8, values).unwrap();
    assert_eq!(exact, [2, u64::MAX, u64::MAX]);
    assert_eq!(radix_percentiles(keys.len(), 8, values), Some(exact));
    assert!(radix_percentiles(keys.len() + 1, 8, values).is_none());
    let keys32 = [0u32, u32::MAX, 1, 1, 256, 255];
    let values32 = || keys32.iter().copied();
    assert_eq!(
        radix_percentiles(keys32.len(), 4, values32),
        select_percentiles(keys32.len(), 4, values32)
    );
}
