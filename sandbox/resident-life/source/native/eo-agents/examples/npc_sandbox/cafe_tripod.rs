//! Follow a resident from the listener's fixed position. Only static
//! fixtures are cached. Skin, props and their depth tests are evaluated
//! from the actual direction of view on every frame.
use super::{Camera3D, FrameBuf, Panel};
use glam::{Vec2, Vec3};

/// Camera-space slopes to the subject and the tangent of half the
/// vertical field of view. The two damped stages never read a future tick.
pub(crate) struct Tripod {
    target: Vec3,
    view: Vec3,
    cached: Option<([f32; 4], Panel)>,
}

impl Default for Tripod {
    fn default() -> Self {
        Self {
            target: Self::REST,
            view: Self::REST,
            cached: None,
        }
    }
}

impl Tripod {
    const REST: Vec3 = Vec3::new(0., 0., 0.56);

    /// Keep every corner inside the source. If the subject approaches
    /// an edge of the room, preserve the field of view and give up only
    /// as much centering as necessary. A corner check suffices because
    /// all rays between the corners lie inside their convex cone.
    fn aim(source: Camera3D, view: Vec3) -> Vec3 {
        let at = |a: f32| {
            (source.forward + source.right * (view.x * a) + source.up * (view.y * a)).normalize()
        };
        let fits = |f: Vec3| {
            let right = f.cross(Vec3::Y).normalize_or(source.right);
            let up = right.cross(f);
            let width = view.z * source.w as f32 / source.h as f32;
            [-1., 1.].iter().all(|&x| {
                [-1., 1.].iter().all(|&y| {
                    let ray = f + right * (x * width) + up * (y * view.z);
                    let z = 0.998 * source.forward.dot(ray);
                    source.right.dot(ray).abs() < z * source.tan_half_x
                        && source.up.dot(ray).abs() < z * source.tan_half_y
                })
            })
        };
        if fits(at(1.)) {
            return at(1.);
        }
        let mut lo = 0.;
        let mut hi = 1.;
        for _ in 0..14 {
            let mid = 0.5 * (lo + hi);
            if fits(at(mid)) { lo = mid } else { hi = mid }
        }
        at(lo)
    }

    pub fn advance(&mut self, panel: &Panel, feet: Option<Vec3>, dt: f32) -> [f32; 4] {
        let camera = panel.camera;
        let desired = feet
            .and_then(|p| {
                let delta = p + Vec3::Y * 1.10 - camera.eye;
                let depth = delta.dot(camera.forward);
                if !delta.is_finite() || depth <= 0.12 {
                    return None;
                }
                let slope = Vec2::new(delta.dot(camera.right), delta.dot(camera.up)) / depth;
                let extent = Vec2::new(camera.tan_half_x, camera.tan_half_y);
                let inside = (slope.abs() / extent).max_element();
                // Ease back to the room as a guest leaves the observed space.
                let weight = ((1.80 - inside) / 0.90).clamp(0., 1.);
                let half = (1.30 / delta.length()).clamp(0.24, 0.62);
                Some(Self::REST.lerp(
                    (slope / inside.max(1.)).extend(half),
                    weight * weight * (3. - 2. * weight),
                ))
            })
            .unwrap_or(Self::REST);
        let dt = dt.clamp(0., 0.125);
        let blend = 1. - (-7.0 * dt).exp();
        self.target = self.target.lerp(desired, blend);
        self.view += ((self.target - self.view) * blend).clamp_length_max(1.05 * dt);
        let f = Self::aim(camera, self.view);
        [f.x, f.y, f.z, self.view.z]
    }

    pub fn frame(&mut self, source: &Panel, view: [f32; 4], w: usize, h: usize) -> Panel {
        if let Some((last, scene)) = &self.cached
            && view.iter().zip(last).all(|(a, b)| (a - b).abs() <= 1e-6)
            && scene.buffer.w == 2 * w
            && scene.buffer.h == 2 * h
        {
            return scene.clone();
        }
        let base = source.camera;
        let camera = Camera3D::new(
            base.eye,
            base.eye + Vec3::from_slice(&view),
            2. * view[3].atan().to_degrees(),
            2 * w,
            2 * h,
        );
        let mut scene = Panel {
            camera,
            buffer: FrameBuf::new(camera.w, camera.h),
            lights: source.lights.clone(),
            floor: source.floor,
            normals: Vec::new(),
            visible_floor: Vec::new(),
        };
        // The two cameras have the same eye. Express the new rays in
        // homogeneous pixel coordinates of the cached room. The stored
        // depth is Euclidean distance along a ray, independent of yaw.
        let half = Vec2::new(base.w as f32, base.h as f32) * 0.5;
        let project = |dir: Vec3| {
            let z = dir.dot(base.forward);
            Vec3::new(
                (dir.dot(base.right) / base.tan_half_x + z) * half.x - 0.5 * z,
                (z - dir.dot(base.up) / base.tan_half_y) * half.y - 0.5 * z,
                z,
            )
        };
        let centre = project(camera.forward);
        let dx = project(camera.right) * (2. * camera.tan_half_x / camera.w as f32);
        let dy = project(camera.up) * (-2. * camera.tan_half_y / camera.h as f32);
        let start = centre - dx * (w as f32 - 0.5) - dy * (h as f32 - 0.5);
        let src = &source.buffer;
        for y in 0..camera.h {
            let origin = start + dy * y as f32;
            for x in 0..camera.w {
                let ray = origin + dx * x as f32;
                let pixel = ray.truncate() / ray.z;
                let u = (pixel.x as usize).min(base.w - 2);
                let v = (pixel.y as usize).min(base.h - 2);
                let a = (pixel.x - u as f32).clamp(0., 1.);
                let b = (pixel.y - v as f32).clamp(0., 1.);
                let i = u + base.w * v;
                let row = |i: usize| Vec3::from(src.rgb[i]).lerp(Vec3::from(src.rgb[i + 1]), a);
                let out = y * camera.w + x;
                scene.buffer.rgb[out] = row(i).lerp(row(i + base.w), b).to_array();
                // Never interpolate a wall's depth through a gap in a chair.
                let nearest = i + usize::from(a >= 0.5) + base.w * usize::from(b >= 0.5);
                // Nearest depth is measured on a *different* ray. On the
                // visible floor that error makes a planted shoe float and
                // punches holes into the contact shadow as we pan. Only
                // re-intersect that plane where the baked ray hit it.
                let floor = source
                    .visible_floor
                    .get(nearest / 64)
                    .is_some_and(|bits| *bits & (1u64 << (nearest % 64)) != 0);
                scene.buffer.zbuf[out] = if floor {
                    let y_dir = camera.ray_dir(x as f32 + 0.5, y as f32 + 0.5).y;
                    let d = (source.floor - camera.eye.y) / y_dir;
                    if d.is_finite() && d > 0. {
                        d
                    } else {
                        src.zbuf[nearest]
                    }
                } else {
                    src.zbuf[nearest]
                };
            }
        }
        self.cached = Some((view, scene.clone()));
        scene
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn panning_keeps_contacts_on_the_floor_and_depth_on_the_occluder() {
        // A nonzero deck height and a narrow block in front of it.
        let eye = Vec3::new(-0.28, 2., 1.8);
        let target = Vec3::new(0., 0.1, -0.5);
        let mut room = Panel::new(eye, target, 75., 160, 90, vec![], 0.17);
        let base = room.camera;
        let stripe = |x: usize| (151..160).contains(&x);
        for (i, depth) in room.buffer.zbuf.iter_mut().enumerate() {
            let x = i % base.w;
            let y = i / base.w;
            let ray = base.ray_dir(x as f32 + 0.5, y as f32 + 0.5);
            if stripe(x) {
                *depth = 1.25;
                room.normals[i] = [0, 0, 127];
            } else if ray.y < -0.01 {
                *depth = (room.floor - eye.y) / ray.y;
                room.normals[i] = [0, 127, 0];
            }
        }
        room.contact_shading();
        let mut tripod = Tripod::default();
        let seen = (target - eye + Vec3::new(0.16, -0.2, 0.13)).normalize();
        let mut shot = tripod.frame(&room, [seen.x, seen.y, seen.z, 0.31], 96, 54);
        let cam = shot.camera;
        shot.buffer.rgb.fill([1.; 3]);
        let centre = eye + cam.forward * ((room.floor - eye.y) / cam.forward.y);
        shot.floor_shade(centre, 0.68, 0.6);
        let mut worst = 0f32;
        let (mut blocked, mut floor, mut holes) = (0, 0, 0);
        for (i, &depth) in shot.buffer.zbuf.iter().enumerate() {
            let x = i % cam.w;
            let y = i / cam.w;
            let ray = cam.ray_dir(x as f32 + 0.5, y as f32 + 0.5);
            let (u, _, _) = base.project(eye + ray).unwrap();
            if stripe(u as usize) {
                assert_eq!(depth, 1.25);
                assert_eq!(shot.buffer.rgb[i], [1.; 3]);
                blocked += 1;
                continue;
            }
            let contact = eye + ray * ((room.floor - eye.y) / ray.y);
            worst = worst.max((eye.y + ray.y * depth - room.floor).abs());
            if contact.distance(centre) < 0.55 {
                floor += 1;
                holes += usize::from(shot.buffer.rgb[i][0] >= 1.);
            }
        }
        assert!(floor > 500 && blocked > 200);
        assert!(
            worst < 2e-6 && holes == 0,
            "plane error {worst} m, {holes}/{floor} missing"
        );
    }

    #[test]
    fn tracking_has_a_fixed_eye_and_never_samples_past_the_baked_room() {
        let eye = Vec3::new(-2.47, 1.93, -0.42);
        let target = Vec3::new(-0.05, 1.08, -2.40);
        let mut scene = Panel::new(eye, target, 88., 160, 90, vec![], 0.);
        // A sphere at a known distance around the same observation point.
        for (i, pixel) in scene.buffer.rgb.iter_mut().enumerate() {
            let x = i % scene.buffer.w;
            let y = i / scene.buffer.w;
            let dir = scene.camera.ray_dir(x as f32 + 0.5, y as f32 + 0.5);
            *pixel = dir.to_array();
            scene.buffer.zbuf[i] = 1.5;
        }
        let mut lens = Tripod::default();
        for target in [
            None,
            Some(Vec3::new(0.4, 0., 0.)),
            Some(Vec3::new(1.2, 0., -4.1)),
            Some(Vec3::new(-1.75, 0., -4.22)),
            Some(eye),
            Some(Vec3::NAN),
            None,
        ] {
            for _ in 0..36 {
                let aim = lens.advance(&scene, target, 1. / 30.);
                let view = lens.frame(&scene, aim, 32, 18);
                assert_eq!(view.camera.eye, eye);
                for x in [0, view.buffer.w / 2, view.buffer.w - 1] {
                    for y in [0, view.buffer.h / 2, view.buffer.h - 1] {
                        let ray = view.camera.ray_dir(x as f32 + 0.5, y as f32 + 0.5);
                        let (u, v, _) = scene.camera.project(eye + ray).unwrap();
                        assert!(
                            u > 0.
                                && v > 0.
                                && u < scene.buffer.w as f32
                                && v < scene.buffer.h as f32
                        );
                        let i = y * view.buffer.w + x;
                        assert!(Vec3::from(view.buffer.rgb[i]).distance(ray) < 0.001);
                        assert_eq!(view.buffer.zbuf[i], 1.5);
                    }
                }
                assert_eq!(view.image().rgb.len(), 32 * 18 * 3);
            }
        }
        assert!(lens.view.distance(Tripod::REST) < 0.001);
    }
}
