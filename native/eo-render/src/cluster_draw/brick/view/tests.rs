use super::*;
use eo_look::shadow::{CascadeCamera, fit_cascades};
use glam::Vec2;

const SITE: Vec3 = Vec3::new(-1987.625, 17.375, 428.25);

fn site_matrix() -> Mat4 {
    Mat4::from_scale_rotation_translation(
        Vec3::new(0.73, 1.42, 0.92),
        Quat::from_rotation_y(-0.68),
        SITE,
    )
}

// The pixel-centre convention and ray parameterization of brick_intersection.
fn ray(p: &Params, x: u32, y: u32) -> (Vec3, Vec3) {
    let u = (x as f32 + 0.5) * 2. / p.viewport[0] as f32 - 1.;
    let v = 1. - (y as f32 + 0.5) * 2. / p.viewport[1] as f32;
    let xyz = |a| Vec4::from_array(a).truncate();
    let q = xyz(p.center) + xyz(p.right) * u + xyz(p.up) * v;
    if p.eye[3] == 0. {
        (xyz(p.eye), q)
    } else {
        (q, xyz(p.eye))
    }
}

fn project(p: &Params, point: Vec3) -> (Vec2, f32) {
    let clip = Mat4::from_cols_array_2d(&p.clip) * point.extend(1.);
    let ndc = clip.truncate() / clip.w;
    let size = Vec2::new(p.viewport[0] as f32, p.viewport[1] as f32);
    (Vec2::new(1. + ndc.x, 1. - ndc.y) * 0.5 * size, ndc.z)
}

#[test]
fn rolled_jittered_camera_recovers_pixel_centres_at_city_scale() {
    let local = site_matrix();
    let (w, h) = (1919, 1079);
    let mut cam = Camera::new(SITE, 0.51, -0.12, w as f32 / h as f32);
    cam.eye -= cam.forward() * 118.;
    cam.roll = 0.37;
    cam.jitter = [0.63 / w as f32, -0.81 / h as f32];
    for fov in [62., 14.] {
        cam.fov_y_deg = fov;
        let p = perspective(&cam, local, (w, h)).unwrap();
        assert_eq!(p.viewport, [w, h, 0, PIXELS]);
        assert_eq!(p.eye[3], 0.);
        for (x, y) in [(0, 0), (w - 1, h - 1), (w / 2, h / 2), (249, 787)] {
            let (start, delta) = ray(&p, x, y);
            let pixel = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let point = start + delta * 118.;
            let (back, _) = project(&p, point);
            assert!(back.distance(pixel) < 0.01, "{fov}° {pixel:?} → {back:?}");

            // Check against the independent camera axes. Matched mistakes in
            // the projection and inverse can also make a round trip succeed.
            let sx = (2. * pixel.x / w as f32 - 1. - cam.jitter[0]) * cam.aspect;
            let sy = 1. - 2. * pixel.y / h as f32 - cam.jitter[1];
            let slope = (0.5 * fov.to_radians()).tan();
            let expected = cam.forward() + (cam.right() * sx + cam.up() * sy) * slope;
            let offset = local.transform_vector3(point) + (SITE - cam.eye);
            assert!(offset.distance(118. * expected) < 0.0002);
        }
    }
}

#[test]
fn camera_ray_limits_match_reversed_depth() {
    let mut cam = Camera::new(SITE, -0.4, 0.12, 16. / 9.);
    cam.near = 0.25;
    cam.far = 13000.;
    let p = perspective(&cam, site_matrix(), (1920, 1080)).unwrap();
    assert_eq!(&p.step[..2], &[cam.near, cam.far]);
    let (start, delta) = ray(&p, 1777, 77);
    let depth = |t| project(&p, start + delta * t).1;
    assert!((depth(cam.near) - 1.).abs() < 1e-6);
    assert!(depth(cam.far).abs() < 1e-9);
    assert!(depth(cam.near * 0.9) > 1. && depth(cam.far * 1.1) < 0.);
}

#[test]
fn axial_projection_matches_the_one_pixel_brick_pitch() {
    // The front edge is 1.25 m closer than the instance origin. A 12.5 cm
    // voxel there crosses one pixel between the two central wide shots.
    for d in [109., 113., 114., 118., 150.] {
        let mut cam = Camera::new(SITE + Vec3::Z * d, 0., 0., 16. / 9.);
        for fov in [62., 14.] {
            cam.fov_y_deg = fov;
            let p = perspective(&cam, Mat4::from_translation(SITE), (1920, 1080)).unwrap();
            let a = Vec3::Z * 1.25;
            let (pa, z) = project(&p, a);
            let (pb, _) = project(&p, a + Vec3::Y * 0.125);
            let pitch_px = pa.y - pb.y;
            assert_eq!(pitch_px >= 1., fov == 14. || d <= 113., "{d} m at {fov}°");
            assert!((pitch_px - p.step[2] * 0.125 / (d - 1.25)).abs() < 0.0001);
            let expected = cam.near * (cam.far - (d - 1.25)) / ((d - 1.25) * (cam.far - cam.near));
            assert!((z - expected).abs() < 1e-8);
        }
    }
}

#[test]
fn first_sun_cascade_casts_parallel_rays_in_forward_depth() {
    let cam = Camera::new(SITE + 18. * Vec3::Z, 0., 0., 16. / 9.);
    let camera = CascadeCamera {
        eye: cam.eye.as_dvec3().to_array(),
        forward: cam.forward().as_dvec3().to_array(),
        right: cam.right().as_dvec3().to_array(),
        up: cam.up().as_dvec3().to_array(),
        fov_y_deg: cam.fov_y_deg.into(),
        aspect: cam.aspect.into(),
        near: cam.near.into(),
        far: cam.far.into(),
    };
    let sun = Vec3::new(-0.3, 0.8, 0.45).normalize();
    let side = 2048;
    let first = fit_cascades(&camera, sun.as_dvec3().to_array(), side)[0];
    let vp = Mat4::from_cols_array_2d(&first.view_proj);
    let local = site_matrix();
    let p = orthographic(vp, local, side).unwrap();
    assert_eq!(p.viewport, [side, side, 1, PIXELS]);
    assert_eq!(&p.step[..2], &[0., 1.]);
    assert!((p.step[2] * first.texel_world as f32 - 1.).abs() < 1e-6);
    for (x, y) in [(0, 0), (999, 1013), (side - 1, side - 1)] {
        let (start, delta) = ray(&p, x, y);
        let world = local.transform_vector3(delta);
        assert!(world.distance(-sun * first.depth_range as f32) < 0.001);
        for t in [0., 0.38, 1.] {
            let (px, z) = project(&p, start + delta * t);
            assert!(px.distance(Vec2::new(x as f32 + 0.5, y as f32 + 0.5)) < 0.01);
            assert!((z - t).abs() < 1e-6);
        }
    }
    assert!(orthographic(cam.view_proj_rel(), local, side).is_none());
    assert!(orthographic(vp, local, 0).is_none());
}

#[test]
fn crop_clamps_padded_bounds_and_distinguishes_empty_from_over_budget() {
    let bounds = |a, b| [Vec3::new(a, a, 0.), Vec3::new(b, b, 1.)];
    let rect = |a, b| crop(Mat4::IDENTITY, bounds(a, b), (256, 128)).unwrap();
    assert_eq!(rect(-2., 0.), [0, 62, 130, 66]);
    assert_eq!(rect(0., 2.), [126, 0, 130, 66]);
    let [_, _, w, h] = rect(2., 3.);
    assert_eq!(w * h, 0);
    for z in [-0.25, 1.25] {
        assert_eq!(
            crop(Mat4::IDENTITY, [Vec3::Z * z; 2], (256, 128)),
            Some([0; 4])
        );
    }
    let full = |size| crop(Mat4::IDENTITY, bounds(-1., 1.), size);
    assert_eq!(full((512, 256)), Some([0, 0, 512, 256]));
    for size in [
        (513, 256),
        (65535, 65535),
        (65536, 1),
        (1, u32::MAX),
        (0, 1),
        (1, 0),
    ] {
        assert!(full(size).is_none(), "{size:?}");
    }
}

#[test]
fn a_box_touching_or_behind_the_eye_requires_fallback() {
    let cam = Camera::new(SITE, 0., 0., 1.);
    let p = perspective(&cam, Mat4::from_translation(SITE), (256, 256)).unwrap();
    let clip = Mat4::from_cols_array_2d(&p.clip);
    let rect = |a, b| {
        crop(
            clip,
            [Vec3::new(-1., -1., a), Vec3::new(1., 1., b)],
            (256, 256),
        )
    };
    assert!(rect(-2., -1.).is_some());
    assert_eq!(rect(-0.4, -0.1), Some([0; 4]));
    for (a, b) in [(-2., 0.), (-1., 1.), (1., 2.)] {
        assert!(rect(a, b).is_none());
    }
}
