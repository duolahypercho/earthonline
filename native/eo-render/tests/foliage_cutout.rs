//! CPU checks on the shared vegetation atlas. Sample the actual source cells
//! with the native cascade/RT coverage filter through the coarsest card mip.
use eo_render::rt_leaf::{RtLeafMask, alpha_mip, mask_alpha};
use std::io::Cursor;

#[test]
fn foliage_cutout_keeps_grass_and_tree_masks_open() {
    let js = eo_props::JsProps::load().unwrap();
    let atlas = &js.consts["vegetationAtlas"];
    let threshold = atlas["alphaTest"].as_f64().unwrap() as f32;
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../public")
        .join(atlas["url"].as_str().unwrap());
    let mut reader = png::Decoder::new(Cursor::new(std::fs::read(path).unwrap()))
        .read_info()
        .unwrap();
    let mut pixels = vec![0; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut pixels).unwrap();
    assert_eq!(info.color_type, png::ColorType::Rgba);
    assert_eq!(info.bit_depth, png::BitDepth::Eight);
    assert_eq!(info.width, info.height);
    let res = info.width;
    let mask = |mip| RtLeafMask {
        res: res >> mip,
        alpha: alpha_mip(&pixels, res as usize, mip, true, threshold),
    };
    let base = mask(0);
    let caster = mask(1);
    // A quarter-width tile needs eight texels across its narrowest axis.
    let edge = mask((res / (4 * 8)).ilog2());
    for name in ["grass", "oak", "ash", "aspen", "pine"] {
        let cell = &atlas["pixels"][name];
        let origin = ["x", "y"].map(|axis| cell[axis].as_u64().unwrap() as f32);
        let width = cell["size"]
            .as_u64()
            .or_else(|| cell["width"].as_u64())
            .unwrap() as f32;
        let coverage = |m: &RtLeafMask| {
            let mut count = 0;
            for y in 0..128 {
                for x in 0..128 {
                    let uv = std::array::from_fn(|i| {
                        (origin[i] + ([x, y][i] as f32 + 0.5) * width / 128.0) / res as f32
                    });
                    count += u32::from(mask_alpha(m, uv) >= threshold);
                }
            }
            count as f32 / (128.0 * 128.0)
        };
        let [near, sun, grazing] = [&base, &caster, &edge].map(coverage);
        assert!(
            (0.10..0.35).contains(&near),
            "{name} source coverage {near}"
        );
        assert!(
            (sun - near).abs() < 0.02,
            "{name} sun {sun} vs camera {near}"
        );
        assert!(
            (grazing - near).abs() < 0.05,
            "{name} grazing {grazing} vs camera {near}"
        );
    }
}
