use super::*;
use crate::wgsl_cpu::{Shader, V};

/// The shader's own three functions, run on the processor.
fn blend() -> Shader {
    let src = crate::wgsl!("../cc0.wgsl");
    let body = |name: &str| {
        let start = src.find(&format!("fn {name}(")).unwrap();
        &src[start..start + src[start..].find("\n}\n").unwrap() + 3]
    };
    let text = [body("cc0_hex_weights"), body("cc0_hex_unseen")].concat();
    Shader::new(wgpu::naga::front::wgsl::parse_str(&text).unwrap())
}

fn weights(s: &Shader, h: [f32; 3], w: [f32; 3]) -> [u32; 3] {
    let v = |a: [f32; 3]| V::L(a.map(V::F).to_vec());
    let out = s.call("cc0_hex_weights", vec![v(h), v(w)]).unwrap();
    let V::L(parts) = out else { panic!("{out:?}") };
    std::array::from_fn(|k| match parts[k] {
        V::F(f) => f.to_bits(),
        ref other => panic!("{other:?}"),
    })
}

fn unseen(s: &Shader, first: f32, w: f32, most: f32) -> bool {
    matches!(s.call("cc0_hex_unseen", vec![V::F(first), V::F(w), V::F(most)]).unwrap(), V::B(true))
}

/// Over weights and heights: with the cells that are left unread given the height the shader
/// gives them (-100), every share is the share to the bit, and an unread cell's is +0.
/// The read passes explicit gradients, so a pixel's neighbours play no part.
#[test]
fn the_blend_is_the_same_bits_without_the_unread_cells() {
    let s = blend();
    let mut seed = 0x2545_f491u32;
    let mut random = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        (seed >> 8) as f32 / 16_777_216.0
    };
    // the largest texels of shipped scans (pad/hexskip/ranges.py): asphalt_04, red_bricks_04,
    // road_damaged, seaside_rock, clean_asphalt, a full range, a flat sheet
    let scans = [231u32, 90, 190, 191, 154, 255, 129];
    let (mut skipped, mut read) = (0, 0);
    for round in 0..3000 {
        let top = scans[round % scans.len()] as f32 / 255.0;
        let most = 1.0 - short_of_one(top);
        let (a, b) = (random(), random());
        let (a, b) = if a + b > 1.0 { (1.0 - a, 1.0 - b) } else { (a, b) };
        let w = [1.0 - a - b, a, b];
        // heights as texels are: up to the scan's largest, often at it or at nothing
        let h: [f32; 3] = std::array::from_fn(|_| match (random() * 6.0) as u32 {
            0 => top,
            1 => 0.0,
            _ => (random() * top * 255.0).round() / 255.0,
        });
        let first = (0..3).max_by(|&i, &j| w[i].total_cmp(&w[j])).unwrap();
        let sum = h[first] + w[first] * 1.45;
        let mut seen = h;
        for k in 0..3 {
            if k != first && w[k] > 0.02 && unseen(&s, sum, w[k], most) {
                seen[k] = -100.0;
                skipped += 1;
            } else if w[k] > 0.02 {
                read += 1;
            }
        }
        let (full, cut) = (weights(&s, h, w), weights(&s, seen, w));
        assert_eq!(full, cut, "h {h:?} w {w:?} most {most}");
        for k in 0..3 {
            assert!(seen[k] != -100.0 || cut[k] == 0, "an unread cell has +0: {h:?} {w:?}");
        }
    }
    assert!(skipped > read / 20, "{skipped} of {read}: the test skips too little to prove anything");
}

#[test]
fn a_scan_nobody_measured_counts_as_the_whole_range() {
    assert_eq!(short_of_one(f32::NAN), 0.0);
    assert_eq!(short_of_one(1.0), 0.0);
    assert!((short_of_one(0.5) - (0.5 - 1.0 / 255.0)).abs() < 1e-6);
}

/// The city's shader with the path in it validates.
#[test]
fn the_cc0_shader_with_the_skip_validates() {
    let src = crate::wgsl!("../cc0.wgsl");
    assert!(src.contains("if (CC0_HEX_SKIP && cc0_on(CC0_RUN_HEX_SKIP))"));
    let text = crate::look::with_shader_features(crate::city_bins::traced_near::tests::play(), || {
        crate::city_bins::traced_near::tests::list_source(crate::look::CITY_STREET, true)
    });
    for on in ["false", "true"] {
        let own = text.replace("const CC0_HEX_SKIP: bool = false;", &format!("const CC0_HEX_SKIP: bool = {on};"));
        assert!(own.contains(&format!("const CC0_HEX_SKIP: bool = {on};")), "the constant is in the city's text");
        crate::cache_visibility_test::validate(&own);
    }
}
