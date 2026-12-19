//! Views in producer-local metres. A perspective ray is parameterized by
//! positive eye depth. The sun uses linear hardware depth (near 0, far 1).
#[cfg(test)]
mod tests;

use super::{BrickView, Camera, LookGpu, PIXELS};
use bytemuck::{Pod, Zeroable};
use glam::{Mat4, Quat, Vec3, Vec4};

#[repr(C)]
#[derive(Clone, Copy, Default, Pod, Zeroable)]
pub(super) struct Params {
    clip: [[f32; 4]; 4],
    eye: [f32; 4],
    center: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    step: [f32; 4],
    viewport: [u32; 4],
    pub(super) rect: [u32; 4],
    pub(super) source: [u32; 4],
    pub(super) range: [u32; 4],
    pub(super) storage: [u32; 4],
    pub(super) stamp: [u32; 4],
    pub(super) instance: [u32; 4],
    translation: [f32; 4],
    scale: [f32; 3],
    pub(super) phase: u32,
    sphere: [f32; 4],
    forward: [f32; 4],
}
const _: () = assert!(size_of::<Params>() == 320);

/// Crop the reduction to the full swept volume, including joint corners.
/// Failure to fit is distinct from a valid off-screen projection.
fn crop(clip: Mat4, bounds: [Vec3; 2], size: (u32, u32)) -> Option<[u32; 4]> {
    let (w, h) = size;
    if w == 0 || h == 0 || w > 65535 || h > 65535 {
        return None;
    }
    let mut lo = Vec3::splat(f32::INFINITY);
    let mut hi = Vec3::splat(f32::NEG_INFINITY);
    for i in 0..8 {
        let c = Vec4::new(
            bounds[i & 1].x,
            bounds[(i >> 1) & 1].y,
            bounds[(i >> 2) & 1].z,
            1.,
        );
        let p = clip * c;
        if p.w <= 0. || !p.is_finite() {
            return None;
        }
        let q = p.truncate() / p.w;
        lo = lo.min(q);
        hi = hi.max(q);
    }
    if hi.z < 0. || lo.z > 1. {
        return Some([0; 4]);
    }
    let to_x = |x: f32| (x + 1.) * (w as f32 * 0.5);
    let to_y = |y: f32| (1. - y) * (h as f32 * 0.5);
    let x = (to_x(lo.x).floor() - 2.).clamp(0., w as f32) as u32;
    let y = (to_y(hi.y).floor() - 2.).clamp(0., h as f32) as u32;
    let width = (to_x(hi.x).ceil() + 2.).clamp(0., w as f32) as u32 - x;
    let height = (to_y(lo.y).ceil() + 2.).clamp(0., h as f32) as u32 - y;
    (width * height <= PIXELS).then_some([x, y, width, height])
}

fn perspective(camera: &Camera, local: Mat4, size: (u32, u32)) -> Option<Params> {
    let mut transform = local;
    transform.w_axis -= camera.eye.extend(0.);
    let vp = camera.view_proj_rel();
    let inverse = transform.inverse();
    let img = vp.inverse();
    let eye = inverse.w_axis.truncate();
    // Work in a rotation-only frame when unprojecting the direction.
    // Subtracting two world-space f32 points is inaccurate at kilometre scales.
    let center = img * Vec4::new(0., 0., 1., 1.);
    let k = center.w * camera.near;
    let axis = |v: Vec4| {
        (inverse.transform_vector3(v.truncate()) / k)
            .extend(0.)
            .to_array()
    };
    if !k.is_finite()
        || k <= 0.
        || !img.is_finite()
        || !(camera.near > 0. && camera.far > camera.near)
    {
        return None;
    }
    Some(Params {
        clip: (vp * transform).to_cols_array_2d(),
        eye: eye.extend(0.).to_array(),
        center: axis(center),
        right: axis(img.x_axis),
        up: axis(img.y_axis),
        step: [
            camera.near,
            camera.far,
            0.5 * size.1 as f32 * camera.proj().y_axis.y.abs(),
            0.,
        ],
        viewport: [size.0, size.1, 0, PIXELS],
        ..Params::default()
    })
}

fn orthographic(vp: Mat4, local: Mat4, size: u32) -> Option<Params> {
    let clip = vp * local;
    let inv = clip.inverse();
    if !inv.is_finite() || !clip.row(3).abs_diff_eq(Vec4::W, 1e-5) || size == 0 {
        return None;
    }
    Some(Params {
        clip: clip.to_cols_array_2d(),
        eye: inv.z_axis.truncate().extend(1.).to_array(),
        center: inv.w_axis.to_array(),
        right: inv.x_axis.to_array(),
        up: inv.y_axis.to_array(),
        step: [
            0.,
            1.,
            vp.row(1).truncate().length() * 0.5 * size as f32,
            0.,
        ],
        viewport: [size, size, 1, PIXELS],
        ..Params::default()
    })
}

pub(super) fn build(
    v: &BrickView<'_>,
    camera: &Camera,
    look: &LookGpu,
    n: u32,
) -> Option<[Params; 2]> {
    let viewport = look.render_size();
    let site = v.placement;
    let origin = Vec3::from_array(site.origin_m.map(|x| x as f32));
    let scale = Vec3::from_array(site.scale);
    if !scale.is_finite() || scale.min_element() <= 0. || !origin.is_finite() {
        return None;
    }
    let local =
        Mat4::from_scale_rotation_translation(scale, Quat::from_rotation_y(site.yaw), origin);
    let (center, radius) = v.world_swept_sphere();
    let rel = Vec3::from_array(center) - camera.eye;
    if !rel.is_finite() || !radius.is_finite() || radius <= 0. {
        return None;
    }
    let bounds = v.bricks.swept();
    let extent = [Vec3::from_array(bounds.min), Vec3::from_array(bounds.max)];
    let mut primary = perspective(camera, local, viewport)?;
    let mut shadow = Params::default();
    let camera_rect = crop(Mat4::from_cols_array_2d(&primary.clip), extent, viewport);
    let mut fits = camera_rect.is_some();
    primary.rect = camera_rect.unwrap_or_default();
    // A cached cascade still constrains the same cut. A refresh changes
    // whether we draw it this frame, never the camera's capacity test.
    if look.options.shadows {
        let side = look.options.shadow_map;
        shadow = orthographic(
            Mat4::from_cols_array_2d(&look.shadow_cascade_vps()[0]),
            local,
            side,
        )?;
        let rect = crop(Mat4::from_cols_array_2d(&shadow.clip), extent, (side, side));
        if look.encoded_shadow_mask() & 1 != 0 {
            shadow.rect = rect.unwrap_or_default();
        }
        fits &= rect.is_some();
    }
    for p in [&mut primary, &mut shadow] {
        p.step[3] = v.bricks.pitch_m();
        p.instance = [n, v.model, scale.max_element().to_bits(), u32::from(fits)];
        p.translation = origin.extend(site.yaw).to_array();
        p.scale = scale.to_array();
        p.sphere = rel.extend(radius).to_array();
        p.forward = camera.forward().extend(1.).to_array();
    }
    Some([primary, shadow])
}
