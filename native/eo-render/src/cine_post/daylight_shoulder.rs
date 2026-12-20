//! Display response only. The Hyper camera has already metered the scene and
//! applied its shadow response. No changes to scene radiance or exposure history.
use eo_look::math::smoothstep;

pub(super) fn weight(alt_deg: f64, overcast: f64, indoor: f64) -> f32 {
    if !alt_deg.is_finite() || !overcast.is_finite() || !indoor.is_finite() {
        return 0.0;
    }
    // Same clear-midday range as hyper_tonemap::apply_uniform.
    (smoothstep(12.0, 28.0, alt_deg)
        * (1.0 - smoothstep(0.15, 0.55, overcast))
        * (1.0 - indoor.clamp(0.0, 1.0))) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cine_post::{
        camera_compute_source, shader_source, shade_exposure::hyper_shade_response,
        CAM_BITS_ALL, CAM_BIT_DAYLIGHT_SHOULDER, CAM_BIT_METER, CAM_BIT_SHADE_EXPOSURE,
    };
    use crate::hyper_tonemap::tonemap;
    use crate::look::{with_shader_features, ShaderFeatures};
    use eo_look::math::luminance;

    type Rgb = [f64; 3];

    fn peak(x: Rgb) -> f64 {
        x[0].max(x[1]).max(x[2])
    }

    // Scalar reference for cam_daylight_shoulder in hyper_tonemap.wgsl.
    fn response(graded: Rgb, x: Rgb, gain: f64, outdoor: f32) -> Rgb {
        let y = luminance(graded);
        if outdoor <= 0.0 || gain <= 1.0 || y <= 0.125 || peak(x) >= 2.16 {
            return graded;
        }
        let lift = (gain.log2() / 2.5).min(1.0);
        let body = smoothstep(-3.0, (2.0_f64 / 3.0).log2(), y.log2());
        let protect = smoothstep(0.72_f64.log2(), 2.16_f64.log2(), peak(x).max(1e-8).log2());
        let scale = (-0.85 * f64::from(outdoor) * lift * body * (1.0 - protect)).exp2();
        graded.map(|v| v * scale)
    }

    // Match display_output.wgsl including its per-channel output ceiling.
    fn display(graded: Rgb, x: Rgb, headroom: f64) -> Rgb {
        let p = peak(x);
        if headroom <= 1.0 || p <= 1.0 {
            return graded;
        }
        let rise = (p - 1.0).powi(2) / p;
        let room = headroom - 1.0;
        let extra = room * rise / (room + rise);
        std::array::from_fn(|i| (graded[i] + x[i] * (extra / p)).min(headroom))
    }

    #[test]
    fn daylight_shoulder_limits_only_lifted_clear_day_midtones() {
        let g = 2.5_f64.exp2();
        let x = [0.72; 3];
        let rgb = [0.78, 0.67, 0.48];
        for (alt, cloud, inside) in [
            (-8., 0., 0.), (10., 0., 0.), (55., 0.55, 0.), (55., 0., 1.),
            (f64::NAN, 0., 0.), (55., f64::NAN, 0.), (55., 0., f64::NAN),
        ] {
            assert_eq!(response(rgb, x, g, weight(alt, cloud, inside)), rgb);
        }
        let w = weight(52.73, 0., 0.);
        assert_eq!(w, 1.);
        assert_eq!(weight(52.73, 0., 0.5), 0.5);
        assert_eq!(response(rgb, x, 1., w), rgb);
        assert_eq!(response(rgb, [0.2, 2.16, 0.5], g, w), rgb);
        assert_eq!(response([0.08; 3], x, g, w), [0.08; 3]);
        let result = response(rgb, x, g, w);
        assert!((luminance(result) / luminance(rgb) - (-0.85_f64).exp2()).abs() < 1e-10);
        for i in 0..3 {
            assert!((result[i] * rgb[0] - rgb[i] * result[0]).abs() < 1e-12);
        }
    }

    fn check_ramp(color: Rgb, shade: bool, steps: impl Iterator<Item = (f64, f64)>) {
        let mut previous = [0.0; 4];
        for (radiance, gain) in steps {
            let x = color.map(|v| v * radiance * gain);
            let mut graded = tonemap(x, 1.);
            if shade {
                graded = hyper_shade_response(graded, x, 1.);
            }
            let mapped = response(graded, x, gain, 1.);
            for (i, room) in [1., 1.25, 2., 4.].into_iter().enumerate() {
                let out = display(mapped, x, room);
                assert!(out.iter().all(|v| (0.0..=room).contains(v)));
                let y = luminance(out);
                assert!(y + 1e-8 >= previous[i], "reversal at {x:?}, gain {gain}, headroom {room}");
                if room == 1. && color == [1.; 3] && (0.72..=2.16).contains(&x[0]) && previous[i] > 0. {
                    // At 1/32-stop input steps, avoid a sharp jump as peak protection takes over.
                    assert!((y / previous[i]).log2() * 32. < 1.2);
                }
                previous[i] = y;
            }
        }
    }

    #[test]
    fn daylight_shoulder_orders_radiance_and_meter_transitions_in_sdr_and_hdr() {
        with_shader_features(ShaderFeatures::NONE, || {
            for c in [
                [1.; 3], [1.15, 0.95, 0.77], [0.55, 0.92, 1.53], [1.8, 0.7, 0.2],
                [1., 0.1, 0.04], [0.03, 0.1, 1.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                [0., 1., 1.], [1., 0., 1.], [1., 1., 0.],
            ] {
                for shade in [false, true] {
                    for ev in 0..=5 {
                        let g = (f64::from(ev) / 2.).exp2();
                        check_ramp(c, shade, (-256..=100).map(|i| ((f64::from(i) / 32.).exp2(), g)));
                    }
                    for ev in -24..=4 {
                        let r = (f64::from(ev) / 4.).exp2();
                        check_ramp(c, shade, (0..=80).map(|i| (r, (f64::from(i) / 32.).exp2())));
                    }
                }
            }
        });
    }

    #[test]
    fn daylight_shoulder_specializes_only_hyper_display_and_restores_both_shade_modes() {
        use wgpu::naga;
        let source = |f| with_shader_features(f, || (shader_source(), camera_compute_source()));
        for shade in [0, CAM_BIT_SHADE_EXPOSURE] {
            let base = ShaderFeatures {
                cinematic: true, camera: true, hyper_tonemap: true,
                camera_bits: CAM_BITS_ALL | shade, ..ShaderFeatures::NONE
            };
            let enable = |mut f: ShaderFeatures| {
                f.camera_bits |= CAM_BIT_DAYLIGHT_SHOULDER;
                f
            };
            let (old, meter) = source(base);
            let (new, new_meter) = source(enable(base));
            assert_eq!(new_meter, meter);
            assert!(!old.contains("cam_daylight_shoulder"));
            assert!(new.contains("cam_daylight_shoulder"));
            for f in [
                ShaderFeatures { hyper_tonemap: false, ..base },
                ShaderFeatures { scene_tonemap: true, ..base },
                ShaderFeatures { camera_bits: base.camera_bits & !CAM_BIT_METER, ..base },
            ] {
                assert_eq!(source(f), source(enable(f)));
            }
            let module = naga::front::wgsl::parse_str(&new).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&new)));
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
    }
}
