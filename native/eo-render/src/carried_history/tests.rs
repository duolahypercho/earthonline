use super::*;
use crate::look::{ShaderFeatures, with_shader_features};
use glam::{DVec3, Vec2};
use wgpu::naga;

fn smooth(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// The screen place (0..1, y down) of `p` seen from `eye` looking along +x.
fn uv(eye: DVec3, p: DVec3) -> Vec2 {
    let d = p - eye;
    let t = 25f64.to_radians().tan();
    Vec2::new((0.5 + 0.5 * d.z / (d.x * t * 1280.0 / 536.0)) as f32, (0.5 - 0.5 * d.y / (d.x * t)) as f32)
}

/// The resolve's motion of one point over a 60 Hz frame: (screen px, the part the camera
/// does not explain px), the camera going `cam` m and the point `body` m along the road.
fn motion(point: DVec3, cam: f64, body: f64) -> (f32, f32) {
    let (was, now) = (DVec3::new(0.0, 2.2, 0.0), DVec3::new(cam, 2.2, 0.0));
    let (p0, p1) = (point, point + DVec3::X * body);
    let dims = Vec2::new(1280.0, 536.0);
    let v = uv(now, p1) - uv(was, p0);
    let cam_v = uv(now, p1) - uv(was, p1);
    ((v * dims).length(), ((v - cam_v) * dims).length())
}

/// The share of history the `--tsr` path keeps for a settled pixel of a moving surface.
fn kept(speed: f32, moving: f32) -> f32 {
    let a = 0.06 + (0.35 - 0.06) * ((speed / 35.0).clamp(0.0, 1.0) * 0.55 + moving * 0.20);
    1.0 - a
}

#[test]
fn a_car_that_follows_the_camera_keeps_its_history() {
    let step = 45.0 / 3.6 / 60.0;
    // the boot lid, the far roof corner and a wheel arch of the car 4.5 to 8 m ahead
    for point in [DVec3::new(4.5, 1.0, 0.0), DVec3::new(7.0, 1.4, 0.8), DVec3::new(5.0, 0.4, -0.9)] {
        let (screen, world) = motion(point, step, step);
        assert!(screen < 0.05, "on the screen it stands: {screen}");
        assert!(world > 1.0, "through the world it moves: {world}");
        let old = smooth(0.15, 0.75, world);
        let new = smooth(0.15, 0.75, world.min(screen));
        assert_eq!((old, new), (1.0, 0.0));
        assert!(kept(screen, new) > 0.85, "{}", kept(screen, new));
    }
    // a car passing a still camera is moving as before; a parked one under a moving camera still is not
    let side = DVec3::new(12.0, 1.0, 4.0);
    let (screen, world) = motion(side, 0.0, step);
    assert_eq!(smooth(0.15, 0.75, world.min(screen)), smooth(0.15, 0.75, world));
    let (screen, world) = motion(side, step, 0.0);
    assert!(screen > 1.0 && world < 1e-3);
    assert_eq!(smooth(0.15, 0.75, world.min(screen)), 0.0);
}

#[test]
fn carried_history_off_is_as_it_was_and_on_validates() {
    let raw = crate::wgsl!("../sky_resolve.wgsl");
    assert_eq!(patch(raw, false), raw);
    for anchor in [MOVING, GAMMA] {
        assert_eq!(raw.matches(anchor).count(), 1, "{anchor}");
    }
    assert!(FUNCTIONS.contains(&format!("mix(10.0, {CARRIED_GAMMA}, ")));
    let play = ShaderFeatures { taa_polish: true, camera: true, camera_bits: crate::cine_post::CAM_BITS_ALL, ..ShaderFeatures::ALL };
    for features in [ShaderFeatures::NONE, ShaderFeatures::ALL, play] {
        with_shader_features(features, || {
            crate::lab::with_lab(|| {
                let src = crate::sky::resolve_source(&crate::look::look_common_source());
                let m = naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                naga::valid::Validator::new(naga::valid::ValidationFlags::all(), naga::valid::Capabilities::all())
                    .validate(&m)
                    .unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
                if features.tsr {
                    assert!(src.contains("ch_moving_px(v, obj_v, hist_dims)"));
                }
            });
        });
    }
}
