//! Daylight shadow latitude for the cinematic camera. This uses the existing
//! bilateral meter. It leaves exposure compensation and the bright side of
//! the tone curve alone, so a dark crown cannot push its sky towards white.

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
