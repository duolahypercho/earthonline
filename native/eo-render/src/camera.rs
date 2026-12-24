//! Camera, projection and the frustum test the cull shader mirrors.

use glam::{Mat4, Vec3, Vec4};

/// Vertical field of view of the game's city camera
/// (`new THREE.PerspectiveCamera(52, 1, 0.5, 4200)` in src/citygen/renderer.js).
pub const GAME_FOV_Y_DEG: f32 = 52.0;
pub const GAME_NEAR_M: f32 = 0.5;
/// The near plane in a room or a doorway, where a wall can be an arm's length off.
pub const INDOOR_NEAR_M: f32 = 0.075;
pub const GAME_FAR_M: f32 = 4200.0;
/// (`--far-city`) the play camera's far plane: across the Bay to the East Bay
/// shore and its hills (about 12-15 km from the city's hills; reverse-Z
/// Depth32Float keeps the near depth exact).
pub const FAR_CITY_FAR_M: f32 = 13000.0;

#[derive(Clone, Copy, Debug)]
pub struct Camera {
    pub eye: Vec3,
    /// Radians; 0 looks north (-z), positive turns toward east (+x).
    pub yaw: f32,
    /// Radians; positive looks up.
    pub pitch: f32,
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub aspect: f32,
    /// NDC offset of the optical centre. Rendering adds the temporal sample's subpixel jitter.
    pub jitter: [f32; 2],
    /// Radians about the view axis: positive rolls the camera clockwise as
    /// seen from behind (its right side down), so the horizon in the image
    /// rises to the right; photo mode's roll. 0 everywhere else.
    pub roll: f32,
}

/// Histories are valid across ordinary panning, lens motion and subpixel jitter.
/// A teleport, a turn through a right angle, a flipped image or a jump of more
/// than two in focal length should start a new sample. In a perspective VP
/// matrix row 3 gives the view direction and row 1 gives the scaled up axis.
pub(crate) fn history_continues(old: Mat4, old_eye: Vec3, new: Mat4, eye: Vec3) -> bool {
    let old_up = old.row(1).truncate();
    let new_up = new.row(1).truncate();
    let a = old_up.length_squared();
    let b = new_up.length_squared();
    old_eye.distance_squared(eye) <= 25.0 * 25.0
        && old.row(3).truncate().dot(new.row(3).truncate()) > 0.
        && old_up.dot(new_up) > 0.
        && a <= 4. * b && b <= 4. * a
}

impl Camera {
    pub fn new(eye: Vec3, yaw: f32, pitch: f32, aspect: f32) -> Self {
        Self { eye, yaw, pitch, fov_y_deg: GAME_FOV_Y_DEG, near: GAME_NEAR_M, far: GAME_FAR_M, aspect, jitter: [0.0; 2], roll: 0.0 }
    }

    pub fn forward(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let (sp, cp) = self.pitch.sin_cos();
        Vec3::new(sy * cp, sp, -cy * cp)
    }

    /// The image's right, rolled about the view axis by `roll` (level: in the ground plane).
    pub fn right(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        let level = Vec3::new(cy, 0.0, sy);
        if self.roll == 0.0 {
            return level;
        }
        let (sr, cr) = self.roll.sin_cos();
        level * cr - self.level_up() * sr
    }

    /// The image's up (rolled with `right`).
    pub fn up(&self) -> Vec3 {
        if self.roll == 0.0 {
            return self.level_up();
        }
        self.right().cross(self.forward())
    }

    /// The up of the level (unrolled) camera.
    fn level_up(&self) -> Vec3 {
        let (sy, cy) = self.yaw.sin_cos();
        Vec3::new(cy, 0.0, sy).cross(self.forward())
    }

    pub fn view(&self) -> Mat4 {
        // a level camera keeps world up exactly (the output before roll existed).
        let up = if self.roll == 0.0 { Vec3::Y } else { self.up() };
        glam::camera::rh::view::look_to_mat4(self.eye, self.forward(), up)
    }

    /// Reversed-Z perspective: near maps to depth 1, far to depth 0.
    pub fn proj(&self) -> Mat4 {
        let p = glam::camera::rh::proj::directx::perspective(self.fov_y_deg.to_radians(), self.aspect, self.far, self.near);
        // the jitter moves clip x/y by jitter x w (identity at zero).
        if self.jitter == [0.0; 2] { p } else { Mat4::from_translation(Vec3::new(self.jitter[0], self.jitter[1], 0.0)) * p }
    }

    pub fn view_proj(&self) -> Mat4 {
        self.proj() * self.view()
    }

    /// Camera-relative (Relative-To-Eye) reversed-Z view-projection matrix:
    /// rotation-only view at the origin times perspective projection + jitter,
    /// computed in `f64` and cast to `Mat4` so shaders can project
    /// `view_proj_rel * vec4(world - cam_pos, 1.0)` without city-scale `f32`
    /// translation cancellation.
    pub fn view_proj_rel(&self) -> Mat4 {
        let f = glam::DVec3::from(self.forward()).normalize();
        let up = if self.roll == 0.0 { glam::DVec3::Y } else { glam::DVec3::from(self.up()).normalize() };
        let s = f.cross(up).normalize();
        let u = s.cross(f);
        // Right-handed look-to matrix at the origin (matching glam's look_to_rh).
        let view = glam::DMat4::from_cols(
            glam::DVec4::new(s.x, u.x, -f.x, 0.0),
            glam::DVec4::new(s.y, u.y, -f.y, 0.0),
            glam::DVec4::new(s.z, u.z, -f.z, 0.0),
            glam::DVec4::new(0.0, 0.0, 0.0, 1.0),
        );
        // Right-handed DirectX reversed-Z perspective: near -> 1, far -> 0.
        let fov = (self.fov_y_deg as f64).to_radians();
        let h = 1.0 / (0.5 * fov).tan();
        let w = h / (self.aspect as f64);
        let near = self.near as f64;
        let far = self.far as f64;
        let r = near / (far - near);
        let mut proj = glam::DMat4::from_cols(
            glam::DVec4::new(w, 0.0, 0.0, 0.0),
            glam::DVec4::new(0.0, h, 0.0, 0.0),
            glam::DVec4::new(0.0, 0.0, r, -1.0),
            glam::DVec4::new(0.0, 0.0, far * r, 0.0),
        );
        if self.jitter != [0.0; 2] {
            let j = glam::DMat4::from_translation(glam::DVec3::new(self.jitter[0] as f64, self.jitter[1] as f64, 0.0));
            proj = j * proj;
        }
        (proj * view).as_mat4()
    }
}

/// Six normalised planes (n.xyz, d) with inside where n.p + d >= 0, extracted
/// from a clip-space matrix whose depth range is [0, 1] (Gribb-Hartmann).
pub fn frustum_planes(view_proj: Mat4) -> [Vec4; 6] {
    let r0 = view_proj.row(0);
    let r1 = view_proj.row(1);
    let r2 = view_proj.row(2);
    let r3 = view_proj.row(3);
    let mut planes = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r2, r3 - r2];
    for p in &mut planes {
        let l = p.truncate().length();
        if l > 1e-12 {
            *p /= l;
        } else {
            // Degenerate plane (e.g. an infinite far plane): accept everything.
            *p = Vec4::new(0.0, 0.0, 0.0, 1.0);
        }
    }
    planes
}

/// CPU reference of the shader's AABB-vs-frustum test.
pub fn aabb_visible(planes: &[Vec4; 6], min: Vec3, max: Vec3) -> bool {
    planes.iter().all(|pl| {
        let n = pl.truncate();
        let p = Vec3::new(
            if n.x >= 0.0 { max.x } else { min.x },
            if n.y >= 0.0 { max.y } else { min.y },
            if n.z >= 0.0 { max.z } else { min.z },
        );
        n.dot(p) + pl.w >= 0.0
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn temporal_history_keeps_smooth_motion_and_breaks_on_camera_cuts() {
        let first = Camera::new(Vec3::new(-1840., 25., 170.), 0.3, -0.15, 16. / 9.);
        let follows = |next: &Camera| history_continues(first.view_proj(), first.eye, next.view_proj(), next.eye);
        let mut pan = first;
        pan.eye.x += 2.;
        pan.yaw += 0.19;
        pan.fov_y_deg -= 3.;
        pan.jitter = [0.5 / 1920., -0.5 / 1080.];
        assert!(follows(&pan));
        let mut jump = first;
        jump.eye.z += 25.;
        assert!(follows(&jump));
        jump.eye.z += 0.1;
        assert!(!follows(&jump));
        let mut reverse = first;
        reverse.yaw += std::f32::consts::PI;
        assert!(!follows(&reverse));
        let mut flip = first;
        flip.roll = std::f32::consts::PI;
        assert!(!follows(&flip));
        let mut zoom = first;
        zoom.fov_y_deg *= 0.35;
        assert!(!follows(&zoom));
        assert!(!history_continues(zoom.view_proj(), zoom.eye, first.view_proj(), first.eye));
        assert!(history_continues(zoom.view_proj(), zoom.eye, zoom.view_proj(), zoom.eye));
    }

    fn clip(c: &Camera, p: Vec3) -> glam::Vec2 {
        let q = c.view_proj() * p.extend(1.0);
        glam::Vec2::new(q.x / q.w, q.y / q.w)
    }

    #[test]
    fn a_level_camera_is_the_camera_before_roll() {
        let c = Camera::new(Vec3::new(10.0, 2.0, -5.0), 0.7, -0.2, 16.0 / 9.0);
        assert_eq!(c.view(), glam::camera::rh::view::look_to_mat4(c.eye, c.forward(), Vec3::Y));
        let (sy, cy) = c.yaw.sin_cos();
        assert_eq!(c.right(), Vec3::new(cy, 0.0, sy));
    }

    #[test]
    fn roll_turns_the_image_about_the_view_axis() {
        let level = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        let rolled = Camera { roll: std::f32::consts::FRAC_PI_2, ..level };
        // looking north: a point to the east is right of centre level; rolled a
        // quarter turn clockwise (right side down) it is at the top.
        let p = Vec3::new(1.0, 0.0, -10.0);
        let a = clip(&level, p);
        let b = clip(&rolled, p);
        assert!(a.x > 0.05 && a.y.abs() < 1e-5, "{a}");
        assert!(b.y > 0.05 && b.x.abs() < 1e-5, "{b}");
        // the view axis does not move, the basis stays orthonormal.
        assert!((rolled.forward() - level.forward()).length() < 1e-6);
        assert!(rolled.right().dot(rolled.up()).abs() < 1e-6 && rolled.right().dot(rolled.forward()).abs() < 1e-6);
        assert!((rolled.right().length() - 1.0).abs() < 1e-5 && (rolled.up().length() - 1.0).abs() < 1e-5);
    }

    #[test]
    fn view_proj_rel_matches_view_proj_and_keeps_city_scale_depth_precision() {
        let mut c = Camera::new(Vec3::new(4850.37, 42.19, -3920.81), 0.73, -0.18, 16.0 / 9.0);
        c.jitter = [0.0004, -0.0003];
        let vpr = c.view_proj_rel();
        let vp = c.view_proj();
        // Close to origin: both paths agree to f32 precision.
        let near_cam = Camera { eye: Vec3::new(1.5, 2.0, -3.0), ..c };
        let p0 = Vec3::new(4.2, 1.8, -11.5);
        let q_world = near_cam.view_proj() * p0.extend(1.0);
        let q_rel = near_cam.view_proj_rel() * (p0 - near_cam.eye).extend(1.0);
        assert!((q_world - q_rel).length() < 1e-4, "world={q_world} rel={q_rel}");

        // Far from world origin (SF scale): evaluate against the exact f64 projection of
        // the actual f32 vertices (Sterbenz's lemma makes `p - eye` exact when close to the
        // camera, whereas `vp * p` loses mantissa bits cancelling ~5 km translations).
        let fwd = c.forward();
        let a = c.eye + fwd * 8.0;
        let b = c.eye + fwd * 8.001;
        let ca = vpr * (a - c.eye).extend(1.0);
        let cb = vpr * (b - c.eye).extend(1.0);
        let za = ca.z / ca.w;
        let zb = cb.z / cb.w;
        let d_f64 = |p: Vec3| -> f64 {
            let f64_fwd = glam::DVec3::from(fwd).normalize();
            (glam::DVec3::from(p) - glam::DVec3::from(c.eye)).dot(f64_fwd)
        };
        let exact = |d: f64| -> f64 { (c.near as f64) * ((c.far as f64) / d - 1.0) / ((c.far - c.near) as f64) };
        let exact_za = exact(d_f64(a)) as f32;
        let exact_zb = exact(d_f64(b)) as f32;
        assert!(za > zb, "closer point must have strictly greater reversed-Z: za={za} zb={zb}");
        let rel_err = (za - exact_za).abs().max((zb - exact_zb).abs());
        let wa = vp * a.extend(1.0);
        let wb = vp * b.extend(1.0);
        let world_err = ((wa.z / wa.w) - exact_za).abs().max(((wb.z / wb.w) - exact_zb).abs());
        assert!(rel_err < 1e-6 && rel_err < world_err, "RTE must beat world-space f32 projection: rel_err={rel_err} world_err={world_err}");
    }
}
