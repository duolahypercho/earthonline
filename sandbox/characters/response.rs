// SPDX-License-Identifier: Apache-2.0
//! Evaluate three existing display paths on the same input texels.
//! This is a numeric readback only. The renderer owns the saved image.

use eo_look::tone::{self, camera};
use serde_json::json;

// Numeric probes on the same scene-linear input. The application's LUT
// stores half floats. Match that quantization before trilinear sampling.
fn app_table() -> &'static [[f32; 3]] {
    static TABLE: std::sync::OnceLock<Vec<[f32; 3]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        camera::lut()
            .iter()
            .map(|v| v.map(|c| eo_farshore::half::f16::from_f32(c).to_f32()))
            .collect()
    })
}

pub fn responses(
    scene: &eo_render::scene_light::SceneLight,
    centers: &[[u32; 2]],
) -> serde_json::Value {
    let wb = tone::filmic_white_balance();
    let exposure = f64::from(scene.exposure as f32);
    let mut patches = Vec::new();
    for &[cx, cy] in centers {
        let mut sums = [[0.; 3]; 5];
        let mut high = [[0u32; 3]; 4];
        let mut loss = [0.; 3];
        let mut peak = [0.; 3];
        for y in cy - 8..cy + 8 {
            for x in cx - 8..cx + 8 {
                let c = scene.rgb[(y * scene.width + x) as usize].map(f64::from);
                let uv = [
                    (f64::from(x) + 0.5) / f64::from(scene.width),
                    (f64::from(y) + 0.5) / f64::from(scene.height),
                ];
                let source = c.map(|v| v.max(0.0));
                let input = wb.map(|row| {
                    (row[0] * source[0] + row[1] * source[1] + row[2] * source[2]).max(0.)
                        * exposure
                        / 0.6
                });
                let values = [
                    tone::display(source, exposure, uv),
                    tone::display_filmic(source, exposure),
                    camera::display_camera(source, exposure),
                    camera::lut_sample(app_table(), camera::LUT_SIZE, input),
                ];
                for i in 0..3 {
                    sums[0][i] += source[i];
                    for (k, rgb) in values.iter().enumerate() {
                        sums[k + 1][i] += rgb[i] * 255.;
                        high[k][i] += u32::from(rgb[i] * 255. >= 253.5);
                    }
                    let error = (values[2][i] - values[3][i]).abs() * 255.;
                    loss[i] += error;
                    peak[i] = f64::max(peak[i], error);
                }
            }
        }
        patches.push(json!({
            "center_xy": [cx, cy], "size": [16, 16],
            "mean_linear_rgb": sums[0].map(|v| v / 256.),
            "mean_srgb8": sums[1..].iter().map(|v| v.map(|a| a / 256.)).collect::<Vec<_>>(),
            "count_srgb8_at_least_254": high,
            "camera_lut_mean_abs_error": loss.map(|v| v / 256.),
            "camera_lut_max_abs_error": peak
        }));
    }
    json!({
        "exposure": exposure, "source": scene.source_label,
        "order": ["legacy", "filmic", "camera_exact", "camera_lut_f16"],
        "sampling": "scene-linear, before dither, no lens, bloom or mesopic correction",
        "patches": patches
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trilinear_camera_matches_the_neutral_reference_ramp() {
        for x in camera::NEUTRAL_RAMP {
            let source = [x; 3];
            let wb = tone::filmic_white_balance();
            let input = wb.map(|row| row.iter().sum::<f64>() * x / 0.6);
            let exact = camera::display_camera(source, 1.);
            let table = camera::lut_sample(app_table(), camera::LUT_SIZE, input);
            for i in 0..3 {
                assert!((exact[i] - table[i]).abs() < 1. / 255.);
            }
        }
    }
}
