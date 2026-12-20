//! Daylight shadow latitude for the cinematic camera. The legacy camera uses
//! its bilateral meter. The hyper camera uses a single scene-to-display
//! response, retaining the irradiance contrast of shaded surfaces. Neither
//! path changes exposure compensation or the bright side of the tone curve.

use super::CineUniform;

impl CineUniform {
    pub(super) fn apply_shade_exposure(&mut self, sun_alt_deg: f64, indoor: f64, overcast: f64) {
        if !sun_alt_deg.is_finite() || !indoor.is_finite() || !overcast.is_finite() {
            return;
        }
        // Keep the existing night and interior calibration. Ease in after
        // sunrise so the meter has no step when the sun clears the horizon.
        let day = eo_look::math::smoothstep(0.0, 15.0, sun_alt_deg);
        let weight = (day * (1.0 - indoor.clamp(0.0, 1.0))) as f32;
        if weight <= 0.0 {
            return;
        }
        // The photographic curve darkens both the base and the pixel in
        // overcast shade. Match its cloud transition, giving the base half
        // a stop more recovery under cloud. Keep the detail band intact.
        // k_shadow = clamp(room / scene_range, slope, 1). At four stops
        // below grey this recovers 1.75 stops in sun and 2.25 in cloud.
        let cloud = eo_look::math::smoothstep(0.30, 0.85, overcast) as f32;
        let room = 2.25 - 0.5 * cloud;
        let slope = 0.55 - 0.125 * cloud;
        self.cam3[0] -= weight * (self.cam3[0] - room).max(0.);
        self.cam0[0] -= weight * (self.cam0[0] - slope).max(0.);
    }

    /// The hyper camera does not read the bilateral meter's shadow slope.
    /// Carry the outdoor daylight weight in the legacy print toe offset,
    /// which the hyper path otherwise never uses.
    pub(super) fn apply_hyper_shade_exposure(&mut self, sun_alt_deg: f64, indoor: f64) {
        self.cam8[1] = hyper_daylight_weight(sun_alt_deg, indoor) as f32;
    }
}

fn hyper_daylight_weight(sun_alt_deg: f64, indoor: f64) -> f64 {
    if !sun_alt_deg.is_finite() || !indoor.is_finite() {
        return 0.0;
    }
    eo_look::math::smoothstep(0.0, 15.0, sun_alt_deg) * (1.0 - indoor.clamp(0.0, 1.0))
}

/// CPU reference of the hyper camera's daylight shade response. The same
/// exposed scene luminance a neutral photographic response would record
/// determines the target display luminance, anchored at the camera's
/// middle grey. The taper leaves middle grey and highlights unaffected.
#[cfg(test)]
pub(super) fn hyper_shade_response(graded: [f64; 3], exposed: [f64; 3], weight: f64) -> [f64; 3] {
    use eo_look::math::{luminance, smoothstep};
    let e = luminance(exposed);
    let y = luminance(graded);
    let exposed_peak = exposed[0].max(exposed[1]).max(exposed[2]);
    if weight <= 0.0 || e <= 0.0 || e >= 0.18 || exposed_peak >= 1.0 || y <= 0.0 {
        return graded;
    }
    let reference_y = e * (crate::hyper_tonemap::MID_GREY_OUT / 0.18);
    let recovery = (reference_y - y).max(0.0) * weight
        * (1.0 - smoothstep(0.09, 0.18, e)) * (1.0 - smoothstep(0.18, 1.0, exposed_peak));
    let peak = graded[0].max(graded[1]).max(graded[2]);
    let gain = (1.0 + recovery / y).min(1.0 / peak);
    graded.map(|v| v * gain)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cine_post::*;

    fn shade_slope(u: &CineUniform, range: f32) -> f32 {
        (u.cam3[0] / range).clamp(u.cam0[0], 1.)
    }

    #[test]
    fn shade_exposure_preserves_midtones_highlights_and_texture() {
        let mut u = CineUniform::with_camera_v2(60., CAM_BITS_ALL, true, None, false);
        photo_tonemap_terms(&mut u, 60., 0.);
        let reference = u;
        u.apply_shade_exposure(60., 0., 0.);
        assert_eq!(shade_slope(&u, 2.), 1.);
        assert_eq!(shade_slope(&u, 4.), 2.25 / 4.);
        assert!((shade_slope(&u, 10.) - 0.55).abs() < 1e-6);
        assert!(shade_slope(&u, 4.) < shade_slope(&reference, 4.));
        // The exposure key, adaptation, detail band, colour and shoulder
        // must be identical down to the bytes sent to the GPU.
        u.cam0[0] = reference.cam0[0];
        u.cam3[0] = reference.cam3[0];
        assert_eq!(bytemuck::bytes_of(&u), bytemuck::bytes_of(&reference));
    }

    #[test]
    fn shade_exposure_leaves_night_and_interiors_unchanged() {
        let base = CineUniform::with_camera_bits(60., CAM_BITS_ALL);
        for (alt, indoor) in [(-15., 0.), (0., 0.), (60., 1.), (f64::NAN, 0.)] {
            let mut u = base;
            u.apply_shade_exposure(alt, indoor, 1.);
            assert_eq!(bytemuck::bytes_of(&u), bytemuck::bytes_of(&base));
        }
        let mut prev = 1.;
        for i in 0..=150 {
            let mut u = base;
            u.apply_shade_exposure(f64::from(i) / 10., 0., 0.);
            let slope = shade_slope(&u, 5.);
            assert!(slope <= prev && slope >= 0.55);
            if i > 0 {
                assert!(prev - slope < 0.01);
            }
            prev = slope;
        }
    }

    #[test]
    fn shade_exposure_preserves_contrast_through_cloud_changes() {
        let mut prev = 2.25 / 4.;
        for i in 0..=200 {
            let cloud = f64::from(i) / 200.;
            let mut u = CineUniform::with_camera_v2(60., CAM_BITS_ALL, true, None, false);
            photo_tonemap_terms(&mut u, 60., cloud);
            let reference = u;
            u.apply_shade_exposure(60., 0., cloud);
            let slope = shade_slope(&u, 4.);
            assert!(slope <= prev && prev - slope < 0.002);
            assert_eq!(shade_slope(&u, 1.5), 1.);
            assert!(shade_slope(&u, 8.) >= 0.425);
            assert_eq!(u.cam1, reference.cam1);
            assert_eq!(u.cam3[1..], reference.cam3[1..]);
            prev = slope;
        }
        assert_eq!(prev, 1.75 / 4.);
    }

    #[test]
    fn hyper_shade_exposure_recovers_daylight_latitude_without_changing_exposure_or_chroma() {
        use crate::hyper_tonemap::{MID_GREY_OUT, tonemap};
        use crate::look::{ShaderFeatures, with_shader_features};
        use eo_look::math::luminance;

        assert_eq!(hyper_daylight_weight(50.0, 0.0), 1.0);
        assert_eq!(hyper_daylight_weight(50.0, 0.5), 0.5);
        assert_eq!(hyper_daylight_weight(50.0, 1.0), 0.0);
        assert_eq!(hyper_daylight_weight(-10.0, 0.0), 0.0);
        assert_eq!(hyper_daylight_weight(0.0, 0.0), 0.0);
        assert_eq!(hyper_daylight_weight(7.5, 0.0), 0.5);

        let base = CineUniform::with_camera_bits(50.0, CAM_BITS_ALL);
        let mut u = base;
        u.apply_hyper_shade_exposure(50.0, 0.0);
        assert_eq!(u.cam8[1], 1.0);
        u.cam8[1] = base.cam8[1];
        assert_eq!(bytemuck::bytes_of(&u), bytemuck::bytes_of(&base));

        for (scene_tonemap, natural_grade) in [(false, false), (false, true), (true, false)] {
            let features = ShaderFeatures { hyper_tonemap: true, scene_tonemap, natural_grade, ..ShaderFeatures::NONE };
            with_shader_features(features, || {
                for ev in [-4.0, -2.0] {
                    let x = [0.18 * 2f64.powf(ev); 3];
                    let graded = tonemap(x, 1.0);
                    let result = hyper_shade_response(graded, x, 1.0);
                    assert!((luminance(result) - MID_GREY_OUT * 2f64.powf(ev)).abs() < 1e-8);
                    assert!(luminance(result) > luminance(graded));
                }
                for x in [[0.0; 3], [0.18; 3], [0.4, 0.25, 0.19], [4.0, 1.0, 0.4], [0.0, 0.0, 1.2]] {
                    let graded = tonemap(x, 1.0);
                    assert_eq!(hyper_shade_response(graded, x, 1.0), graded);
                }
                for weight in [0.0, 0.5, 1.0] {
                    let mut previous = 0.0;
                    for step in -96..=64 {
                        let exposed = [0.18 * 2f64.powf(f64::from(step) / 8.0); 3];
                        let graded = tonemap(exposed, 1.0);
                        let result = hyper_shade_response(graded, exposed, weight);
                        assert!(luminance(result) >= previous && result.iter().all(|v| (0.0..=1.0).contains(v)));
                        previous = luminance(result);
                    }
                }
                for x in [[0.012, 0.023, 0.052], [0.04, 0.03, 0.02], [0.04, 0.001, 0.0002]] {
                    let graded = tonemap(x, 1.0);
                    let result = hyper_shade_response(graded, x, 1.0);
                    assert_eq!(hyper_shade_response(graded, x, 0.0), graded);
                    let gain = luminance(result) / luminance(graded);
                    assert!(gain >= 1.0);
                    for i in 0..3 {
                        assert!((result[i] - graded[i] * gain).abs() < 1e-12);
                    }
                }
                // Bright primaries have a low luminance relative to their
                // brightest channel. Recovering their shadows must not
                // reverse an otherwise increasing exposure response.
                for color in [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0],
                    [0.15, 0.28, 0.45], [0.59, 0.05, 0.03], [0.3, 0.3, 0.33]] {
                    let mut previous_base = 0.0;
                    let mut previous_recovered = 0.0;
                    for step in -512..=512 {
                        let x = color.map(|v| v * 2f64.powf(f64::from(step) / 64.0));
                        let graded = tonemap(x, 1.0);
                        let recovered = hyper_shade_response(graded, x, 1.0);
                        let base_y = luminance(graded);
                        let recovered_y = luminance(recovered);
                        if base_y >= previous_base {
                            assert!(recovered_y >= previous_recovered - 1e-10);
                        }
                        previous_base = base_y;
                        previous_recovered = recovered_y;
                    }
                }
            });
        }
    }

    #[test]
    fn hyper_shade_exposure_specializes_only_the_display_shader() {
        use crate::look::{ShaderFeatures, with_shader_features};
        use wgpu::naga;
        let base = ShaderFeatures {
            cinematic: true,
            camera: true,
            camera_bits: CAM_BITS_ALL,
            hyper_tonemap: true,
            ..ShaderFeatures::NONE
        };
        let source = |features| with_shader_features(features, || (shader_source(), camera_compute_source()));
        let (off, meter_off) = source(base);
        let (on, meter_on) = source(ShaderFeatures {
            camera_bits: CAM_BITS_ALL | CAM_BIT_SHADE_EXPOSURE,
            ..base
        });
        assert!(!off.contains("cam_hyper_shade_response"));
        assert!(on.contains("cam_hyper_shade_response(cam_hyper_tonemap(x, day), x, cine.cam8.y)"));
        assert_eq!(meter_on, meter_off);
        let module = naga::front::wgsl::parse_str(&on).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&on)));
        let info = naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
            .validate(&module).unwrap();
        #[cfg(target_os = "macos")]
        {
            let options = naga::back::msl::Options { lang_version: (2, 4), ..Default::default() };
            naga::back::msl::write_string(&module, &info, &options, &naga::back::msl::PipelineOptions::default()).unwrap();
        }
        #[cfg(not(target_os = "macos"))]
        let _ = info;
    }

    #[test]
    fn shade_exposure_reuses_the_camera_shaders() {
        assert_eq!(CAM_BIT_SHADE_EXPOSURE & CAM_BITS_ALL, 0);
        let source = |camera_bits| {
            let f = crate::look::ShaderFeatures {
                cinematic: true,
                camera: true,
                camera_bits,
                ..crate::look::ShaderFeatures::NONE
            };
            crate::look::with_shader_features(f, || (shader_source(), camera_compute_source()))
        };
        assert_eq!(
            source(CAM_BITS_ALL),
            source(CAM_BITS_ALL | CAM_BIT_SHADE_EXPOSURE)
        );
    }
}
