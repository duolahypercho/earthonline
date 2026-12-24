//! Optional ray geometry for the single verified posed tree. This uses the
//! existing dynamic binding, foliage ownership and TLAS. A joint instance
//! references a rigid, immutable set of shoot triangles. Only the two base
//! roles with corners attached to different joints need a new BLAS on motion.

mod layout;
mod upload;

use super::{RtDynInstGpu, RtPropInstance, encode_dyn_custom_data, prop_transform_3x4};
use crate::rigid_vegetation::{
    draw::BrickView,
    skeleton::{Palette, Transform},
};
use layout::GROUPS;

pub(super) use layout::TOTAL_WORDS;
pub(crate) use upload::Input;
pub(super) const COUNT: usize = GROUPS;

/// The handoff is all-or-nothing. An unbuilt or retiring tree never owns
/// a subset of a TLAS. The ordinary street model remains the fallback.
#[derive(Clone, Copy, Debug, Default)]
pub struct PosedFigStats {
    pub active: bool,
    pub generation: u64,
    pub pending: usize,
    pub groups: usize,
    pub triangles: u64,
    pub frame_serial: u64,
    pub deformation_key: u64,
    pub materials: [u32; 6],
    pub scene_ids: [u32; 6],
    /// Word range of the registered geometry's source face remap.
    pub faces: [u32; 2],
    pub owner: Option<u32>,
}

#[derive(Debug, PartialEq)]
struct Source {
    model: u32,
    revision: [u8; 32],
    scene_ids: [u32; 6],
    materials: [u32; 6],
    pos: [f32; 3],
    yaw: f32,
    scale: [f32; 3],
}

pub(crate) struct Frame {
    source: Source,
    serial: u64,
    key: u64,
    pose: Palette,
    sphere: [f32; 4],
}

impl Frame {
    /// Called with the exact published brick set and both banks of matrices
    /// from the pose that supplied the raster and its velocity.
    pub(crate) fn new(view: &BrickView<'_>, serial: u64, scene_ids: [u32; 6]) -> Option<Self> {
        let (center, radius) = view.world_swept_sphere();
        let p = &view.placement;
        let pos = p.origin_m.map(|x| x as f32);
        if view.palette.current().len() != 637
            || view.palette.previous().len() != 637
            || serial == 0
            || view.deformation_key == 0
            || !p.yaw.is_finite()
            || !p.scale.iter().all(|s| s.is_finite() && *s > 0.)
            || !pos.into_iter().chain(center).all(f32::is_finite)
            || !radius.is_finite()
            || radius <= 0.
        {
            return None;
        }
        Some(Self {
            source: Source {
                model: view.model,
                revision: view.bricks.revision(),
                scene_ids,
                materials: view.materials,
                pos,
                yaw: p.yaw,
                scale: p.scale,
            },
            serial,
            key: view.deformation_key,
            pose: view.palette.snapshot(),
            sphere: [center[0], center[1], center[2], radius],
        })
    }
}

impl Source {
    fn matches(&self, p: &RtPropInstance) -> bool {
        self.model == p.model && self.pos == p.pos && self.yaw == p.yaw && self.scale == p.scale
    }
}

type Owner = (u32, RtPropInstance);

/// A model id is not a placement. The sole resident arena entry has to
/// survive both distance ranking and the total cap.
fn ranked_owner(model: u32, owner: Option<Owner>, ranked: &[RtPropInstance]) -> Option<Owner> {
    let o = owner?;
    let mut candidates = ranked.iter().filter(|p| p.model == model);
    (candidates.next() == Some(&o.1) && candidates.next().is_none()).then_some(o)
}

#[derive(Default)]
struct Binding {
    owner: Option<Owner>,
    latest: Option<Frame>,
    active: bool,
    generation: u64,
    dirty: bool,
}

impl Binding {
    fn sync(&mut self, owner: Option<Owner>) -> bool {
        if self.owner == owner {
            return false;
        }
        self.owner = owner;
        self.latest = None;
        self.dirty = true;
        true
    }

    fn transition(&mut self, ready: bool) -> bool {
        let changed = self.active != ready || self.dirty;
        if changed && (self.active || ready) {
            self.generation = self.generation.wrapping_add(1).max(1);
        }
        self.active = ready;
        self.dirty = false;
        changed
    }
}

pub(super) struct State {
    gpu: upload::Gpu,
    binding: Binding,
    // Groups 1..next are immutable. Group zero depends on joints 0..97.
    next: usize,
    root: Vec<Transform>,
}

#[derive(Default)]
pub(super) struct Decision {
    pub changed: bool,
    pub groups: usize,
    pub triangles: u64,
    pub builds: u64,
    pub built_triangles: u64,
    pub replace: Option<RtPropInstance>,
}

impl State {
    pub(super) fn install(
        input: Input,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
    ) -> anyhow::Result<Self> {
        Ok(Self::new(input.install(device, queue, buffer)?))
    }

    fn new(gpu: upload::Gpu) -> Self {
        Self {
            gpu,
            binding: Binding::default(),
            next: 1,
            root: Vec::new(),
        }
    }

    pub(super) fn model(&self) -> u32 {
        self.gpu.model
    }

    pub(super) fn sync(&mut self, owner: Option<Owner>, ranked: &[RtPropInstance]) -> bool {
        self.binding
            .sync(ranked_owner(self.gpu.model, owner, ranked))
    }

    pub(super) fn stage(&mut self, frame: Option<Frame>) {
        let b = &mut self.binding;
        let frame = frame.filter(|f| {
            b.owner.is_some_and(|(_, p)| f.source.matches(&p))
                && f.source.model == self.gpu.model
                && f.source.materials == self.gpu.materials
        });
        if let (Some(old), Some(new)) = (&b.latest, &frame) {
            b.dirty |= old.source != new.source
                || old.key != new.key
                || old.pose.current() != new.pose.current();
        }
        b.latest = frame;
    }

    /// Next indivisible build, including a changed deformed root at
    /// steady state. The admission snapshot can precede this frame's
    /// palette, so retain room for one root on an installed tree.
    pub(super) fn next_build_triangles(&self) -> u64 {
        if self.binding.owner.is_none() { return 0; }
        let next = self.gpu.groups.get(self.next).unwrap_or(&self.gpu.groups[0]);
        u64::from(next.triangles)
    }

    pub(super) fn pending(&self) -> usize {
        self.binding.latest.as_ref().map_or(0, |f| {
            GROUPS - self.next + usize::from(self.root != f.pose.current()[..97])
        })
    }

    pub(super) fn stats(&self) -> PosedFigStats {
        let b = &self.binding;
        let active = b.active && b.latest.is_some();
        PosedFigStats {
            active,
            generation: b.generation,
            pending: self.pending(),
            groups: if active { GROUPS } else { 0 },
            triangles: if active { self.triangles() } else { 0 },
            frame_serial: b.latest.as_ref().map_or(0, |f| f.serial),
            deformation_key: b.latest.as_ref().map_or(0, |f| f.key),
            materials: self.gpu.materials,
            scene_ids: b
                .latest
                .as_ref()
                .map_or([u32::MAX; 6], |f| f.source.scene_ids),
            faces: [layout::FACES as u32, TOTAL_WORDS as u32],
            owner: b.owner.map(|o| o.0),
        }
    }

    fn triangles(&self) -> u64 {
        self.gpu.groups.iter().map(|g| u64::from(g.triangles)).sum()
    }

    /// Use only the remaining scene budget after ordinary geometry. Defer
    /// the changing root until every static child has a BLAS, so a cold
    /// tree cannot consume the last budget slot on every frame.
    pub(super) fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        buffer: &wgpu::Buffer,
        mut budget: u64,
        alone: bool,
        room: bool,
    ) -> Decision {
        let mut decision = Decision::default();
        if let Some(f) = &self.binding.latest {
            let start = self.next;
            while self.next < GROUPS {
                let triangles = u64::from(self.gpu.groups[self.next].triangles);
                if triangles > budget && (!alone || start != self.next) {
                    break;
                }
                budget = budget.saturating_sub(triangles);
                decision.built_triangles += triangles;
                self.next += 1;
            }
            let root = &f.pose.current()[..97];
            let cost = u64::from(self.gpu.groups[0].triangles);
            let refresh = self.next == GROUPS
                && self.root != root
                && (cost <= budget || (alone && start == self.next));
            if refresh {
                self.root.clear();
                self.root.extend_from_slice(root);
                decision.built_triangles += cost;
            }
            decision.builds = (self.next - start + usize::from(refresh)) as u64;
            if decision.builds != 0 {
                // Metal references these BLASes by resource ID in an indirect
                // TLAS. Submit their writes before building that TLAS. Reusing
                // the parent encoder can omit the entire last batch, including
                // the deforming root. The palette was queued by PropsGpu.
                let mut build = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("posed fig BLAS publication"),
                });
                if refresh {
                    self.gpu.refresh(&mut build);
                }
                self.gpu.build(
                    &mut build,
                    buffer,
                    (start..self.next).chain(refresh.then_some(0)),
                );
                queue.submit([build.finish()]);
            }
        }
        let ready = self.binding.latest.is_some() && room && self.pending() == 0;
        decision.changed = self.binding.transition(ready);
        if ready {
            decision.groups = GROUPS;
            decision.triangles = self.triangles();
            decision.replace = self.binding.owner.map(|o| o.1);
        }
        decision
    }

    pub(super) fn place(
        &self,
        tlas: &mut wgpu::Tlas,
        first: usize,
        records: &mut Vec<RtDynInstGpu>,
    ) {
        if !self.binding.active {
            return;
        }
        let f = self
            .binding
            .latest
            .as_ref()
            .expect("active BLASes have a current pose");
        let site = prop_transform_3x4(f.source.pos, f.source.yaw, f.source.scale);
        for (group, blas) in self.gpu.groups.iter().zip(&self.gpu.blas) {
            let transform = group.joint.map_or(site, |joint| {
                compose(site, &f.pose.current()[joint as usize])
            });
            let di = records.len();
            records.push(RtDynInstGpu {
                color_flags: [1., 1., 1., 0.],
                meta: [
                    group.base,
                    super::RT_DYN_KIND_FIG,
                    self.binding.generation as u32,
                    0,
                ],
                pos_radius: f.sphere,
            });
            tlas[first + di] = Some(wgpu::TlasInstance::new(
                blas,
                transform,
                encode_dyn_custom_data(di as u32),
                crate::reflected_city::detailed(super::RT_MASK_SCENE as u8),
            ));
        }
    }
}

// Multiply the full affine matrices. The site scale is nonuniform, so
// rotating the shoot after application of the site scale is incorrect.
fn compose(site: [f32; 12], pose: &Transform) -> [f32; 12] {
    std::array::from_fn(|i| {
        let r = (i / 4) * 4;
        let c = i % 4;
        site[r] * pose[0][c]
            + site[r + 1] * pose[1][c]
            + site[r + 2] * pose[2][c]
            + if c == 3 { site[r + 3] } else { 0. }
    })
}

#[cfg(test)]
mod tests;
