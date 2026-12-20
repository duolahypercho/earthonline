//! Optional high-resolution self-shadow of one close, calibrated head.
//! Independent implementation of the per-object shadow principle. Keep
//! the regular city cascades intact for the subject and its surroundings.

use super::{
    ActiveHeroDraw, Camera, HERO_MAX_INSTANCES, HERO_MAX_JOINTS, HeroInstanceData, LookGpu,
    PeopleHeroGpu,
};
use eo_agents::pose_pool::J_HEAD;
use glam::{Mat4, Quat, Vec3, Vec4};
use std::sync::Mutex;

const SIDE: u32 = 1024;
pub(super) const DEPTH_BYTES: u64 = SIDE as u64 * SIDE as u64 * 2;
// Body-scale independent margin around the bind-space eye midpoint.
// Fade out within the close cascade's high-quality PCF distance.
const REACH: f32 = 5.0;

#[derive(Clone, Copy)]
struct View {
    eye: Vec3,
    planes: [Vec4; 6],
    key: Vec3,
}

#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniform {
    vp: [[f32; 4]; 4],
    params: [f32; 4],
}
const _: () = assert!(size_of::<Uniform>() == 80);

pub(super) fn head_center(
    inst: &HeroInstanceData,
    bones: &[[f32; 4]],
    origin: [f32; 4],
) -> Option<Vec3> {
    let live = inst.rig_info[0] as usize;
    if live >= HERO_MAX_INSTANCES || inst.rig_info[1] as usize <= J_HEAD || origin[3] <= 0.0 {
        return None;
    }
    let at = (live * HERO_MAX_JOINTS + J_HEAD) * 3;
    let rows = bones.get(at..at + 3)?;
    let p = Vec3::from_slice(&origin).extend(1.0);
    let local = Vec3::new(
        Vec4::from(rows[0]).dot(p),
        Vec4::from(rows[1]).dot(p),
        Vec4::from(rows[2]).dot(p),
    );
    let world = Vec3::from_slice(&inst.pos_scale)
        + Quat::from_array(inst.rot) * (local * inst.pos_scale[3]);
    (world.is_finite() && inst.pos_scale[3] > 0.0).then_some(world)
}

fn select(view: View, draws: &[ActiveHeroDraw]) -> Option<(ActiveHeroDraw, Uniform)> {
    let key = view.key.try_normalize()?;
    let mut nearest = REACH;
    let mut selected = None;
    for (slot, d) in draws.iter().enumerate() {
        let Some(center) = d.inset_center else {
            continue;
        };
        let distance = view.eye.distance(center);
        let radius = d.split.head_origin[3] * d.scale;
        if d.split.skin_count == 0
            || !distance.is_finite()
            || distance >= nearest
            || !(0.05..=1.0).contains(&radius)
            || view
                .planes
                .iter()
                .any(|p| p.dot(center.extend(1.0)) < -radius)
        {
            continue;
        }
        nearest = distance;
        selected = Some((slot, *d, center, radius));
    }
    let (slot, draw, center, radius) = selected?;
    let up = if key.y.abs() > 0.95 { Vec3::X } else { Vec3::Y };
    let span = 2.0 * radius;
    let right = up.cross(key).normalize();
    let vertical = key.cross(right);
    let row = |axis: Vec3| axis.extend(-axis.dot(center));
    // Forward depth, matching the cascade comparison sampler (LessEqual).
    let vp = Mat4::from_rows(
        row(right / radius),
        row(vertical / radius),
        row(-key / span) + Vec4::W * 0.5,
        Vec4::W,
    );
    let fade = (REACH - nearest).clamp(0., 1.);
    Some((
        draw,
        Uniform {
            vp: vp.to_cols_array_2d(),
            params: [
                slot as f32,
                fade * fade * (3.0 - 2.0 * fade),
                span / SIDE as f32,
                span.recip(),
            ],
        },
    ))
}

#[derive(Default)]
struct State {
    view: Option<View>,
    caster: Option<ActiveHeroDraw>,
}

pub(super) struct Shadow {
    depth: wgpu::TextureView,
    uniform: wgpu::Buffer,
    caster_bg: wgpu::BindGroup,
    state: Mutex<State>,
}

impl Shadow {
    pub(super) fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Option<Self> {
        let limits = device.limits();
        // Group 0 has 21 sampled textures, LookGpu has 18 (+1 for physical materials).
        if limits.max_sampled_textures_per_shader_stage
            < 40 + u32::from(crate::look::shader_features().physical_materials)
            || limits.max_bindings_per_bind_group < 32
            || limits.max_texture_dimension_2d < SIDE
        {
            eprintln!("people-inset-shadows: adapter limits require ordinary cascades");
            return None;
        }
        let depth = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("portrait key shadow"),
                size: wgpu::Extent3d {
                    width: SIDE,
                    height: SIDE,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: crate::look::SHADOW_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::RENDER_ATTACHMENT,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("portrait shadow view"),
            size: size_of::<Uniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let caster_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("portrait shadow view"),
            layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform.as_entire_binding(),
            }],
        });
        Some(Self {
            depth,
            uniform,
            caster_bg,
            state: Mutex::default(),
        })
    }

    pub(super) fn bindings(&self) -> [wgpu::BindGroupEntry<'_>; 2] {
        [
            wgpu::BindGroupEntry {
                binding: 30,
                resource: wgpu::BindingResource::TextureView(&self.depth),
            },
            wgpu::BindGroupEntry {
                binding: 31,
                resource: self.uniform.as_entire_binding(),
            },
        ]
    }

    // Re-evaluate on camera changes even if the game holds the pose, and
    // on a newly compacted pose list even if the camera hasn't moved.
    pub(super) fn update(
        &self,
        q: &wgpu::Queue,
        draws: &[ActiveHeroDraw],
        update: Option<(&Camera, &LookGpu)>,
    ) {
        let mut state = self.state.lock().unwrap();
        if let Some((cam, look)) = update {
            state.view = look.shadows_on().then(|| View {
                eye: cam.eye,
                planes: crate::camera::frustum_planes(cam.view_proj()),
                key: Vec3::from(look.frame().key_dir.map(|v| v as f32)),
            });
        }
        let selected = state.view.and_then(|view| select(view, draws));
        state.caster = selected.map(|(d, _)| d);
        let uniform = selected.map(|(_, u)| u).unwrap_or_default();
        q.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniform));
    }

    pub(super) fn caster_base(&self) -> Option<u32> {
        self.state
            .lock()
            .unwrap()
            .caster
            .map(|d| d.split.base_vertex)
    }

    /// The output stream, unlike the source mesh, is unique per draw.
    pub(super) fn caster_destination(&self) -> Option<i32> {
        self.state.lock().unwrap().caster.map(|d| d.dst_base)
    }

    pub(super) fn encode(&self, gpu: &PeopleHeroGpu, enc: &mut wgpu::CommandEncoder) {
        let Some(d) = self.state.lock().unwrap().caster else {
            return;
        };
        let indices = gpu.hero_ibuf.lock().unwrap();
        let mut pass = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("portrait key shadow"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            ..Default::default()
        });
        pass.set_pipeline(&gpu.pipes.shadow_pipe);
        pass.set_bind_group(0, &self.caster_bg, &[0]);
        pass.set_vertex_buffer(0, gpu.skinned_vb.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        pass.draw_indexed(
            d.split.skin_first..d.split.skin_first + d.split.skin_count,
            d.dst_base,
            0..1,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn draw(center: Vec3) -> ActiveHeroDraw {
        let mut d = ActiveHeroDraw {
            inset_center: Some(center),
            scale: 1.0,
            ..Default::default()
        };
        d.split.skin_count = 3;
        d.split.head_origin[3] = 0.25;
        d
    }

    #[test]
    fn inset_uses_original_head_palette_after_compaction() {
        let mut bones = vec![[0.; 4]; 2 * HERO_MAX_JOINTS * 3];
        let at = (HERO_MAX_JOINTS + J_HEAD) * 3;
        bones[at..at + 3].copy_from_slice(&[
            [1., 0., 0., 0.1],
            [0., 1., 0., 0.2],
            [0., 0., 1., 0.],
        ]);
        let mut inst = HeroInstanceData::default();
        inst.rig_info = [1, 55, 0, 0];
        inst.rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        inst.pos_scale = [10., 2., 3., 0.5];
        let p = [0., 1.6, 0.12, 0.25];
        assert!(
            head_center(&inst, &bones, p)
                .unwrap()
                .abs_diff_eq(Vec3::new(10.06, 2.9, 2.95), 1e-5)
        );
        assert!(head_center(&inst, &bones[..at + 2], p).is_none());
        inst.rig_info[0] = u32::MAX;
        assert!(head_center(&inst, &bones, p).is_none());
    }

    #[test]
    fn inset_clips_offscreen_and_selects_nearest_live_subject() {
        let cam = Camera::new(Vec3::ZERO, 0.0, 0.0, 1.0);
        let view = View {
            eye: cam.eye,
            planes: crate::camera::frustum_planes(cam.view_proj()),
            key: Vec3::Y,
        };
        let axis = cam.forward();
        let mut unmarked = draw(axis);
        unmarked.inset_center = None;
        let hidden = [draw(-axis), draw(axis * 6.), unmarked, draw(Vec3::X * 4.)];
        assert!(select(view, &hidden).is_none());
        let slots = [unmarked, draw(axis * 4.5), draw(axis * 1.3)];
        let (_, u) = select(view, &slots).unwrap();
        assert_eq!(u.params[..2], [2., 1.]);
        assert_eq!(select(view, &slots[..2]).unwrap().1.params[..2], [1., 0.5]);
        assert!(
            select(
                View {
                    key: Vec3::ZERO,
                    ..view
                },
                &slots
            )
            .is_none()
        );
    }

    #[test]
    fn inset_lookup_matches_less_equal_depth_and_uv_orientation() {
        let center = Vec3::new(128., 1.6, -47.);
        for key in [Vec3::Y, Vec3::Z, Vec3::new(-0.3, 0.9, 0.4).normalize()] {
            let view = View {
                eye: center + Vec3::Z,
                planes: [Vec4::W; 6],
                key,
            };
            let (_, u) = select(view, &[draw(center)]).unwrap();
            let vp = Mat4::from_cols_array_2d(&u.vp);
            let lookup = |point| {
                let ndc = vp.transform_point3(point);
                Vec3::new(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z)
            };
            assert!(lookup(center).abs_diff_eq(Vec3::splat(0.5), 1e-4));
            assert!(lookup(center + key * 0.1).z < lookup(center).z);
            assert!(lookup(center - key * 0.1).z > lookup(center).z);
            assert!(lookup(center + key * 0.3).z < 0.);
            if key == Vec3::Z {
                assert!(
                    (lookup(center + Vec3::X * u.params[2]).x - 0.5 - 1. / SIDE as f32).abs()
                        < 1e-6
                );
                assert!(lookup(center + Vec3::Y * 0.1).y < 0.5);
            }
        }
    }
}
