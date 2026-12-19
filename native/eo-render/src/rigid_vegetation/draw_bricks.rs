//! Optional admitted brick data and read-only views of the exact raster pose.
use super::{FigSelection, Palette, Poses, VerifiedFig, Wind};
use crate::rigid_vegetation::{
    assembly::voxel::{
        Triangle, for_each_triangle,
        material::{self, BakedSurfaces},
        sampling::Sampling,
    },
    brick_adapter::FigBricks,
    motion::Bounds,
    source::Placement,
};
use anyhow::{Result, ensure};
use glam::DVec3;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicU64, Ordering},
};

// A live instance must never share a key with a different committed pose.
// Zero is reserved for an unplaced or exhausted stream and fails closed.
fn next_key() -> u64 {
    static NEXT: AtomicU64 = AtomicU64::new(1);
    NEXT.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .unwrap_or(0)
}

#[derive(Debug, Default)]
pub(super) struct Site {
    revision: AtomicU64,
    placement: Mutex<Option<Placement>>,
}

impl Site {
    pub(super) fn bind(&self, selection: &FigSelection, next: Option<Placement>) {
        let mut guard = self.placement.lock().expect("fig placement lock");
        if let (Some(a), Some(b)) = (*guard, next) {
            if a.tree_id == b.tree_id
                && a.row == b.row
                && a.origin_m == b.origin_m
                && a.scale == b.scale
                && a.yaw == b.yaw
            {
                return;
            }
        }
        *guard = next;
        selection.yaw.store(
            next.map_or(f32::NAN, |p| p.yaw).to_bits(),
            Ordering::Release,
        );
        self.revision.store(
            if next.is_some() { next_key() } else { 0 },
            Ordering::Release,
        );
    }
    pub(super) fn revision(&self) -> u64 {
        self.revision.load(Ordering::Acquire)
    }
    fn current(&self, revision: u64) -> Option<Placement> {
        let guard = self.placement.lock().ok()?;
        if revision == 0 || revision != self.revision() {
            return None;
        }
        *guard
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct FrameInput {
    pub(super) revision: u64,
    values: [u32; 6],
    history: Option<u32>,
}

impl FrameInput {
    pub(super) fn new(revision: u64, wind: Wind, prior: Option<f32>) -> Self {
        let [x, z] = wind.direction_xz;
        Self {
            revision,
            values: [
                x,
                z,
                wind.amplitude_m,
                wind.speed,
                wind.speed_m_s,
                wind.seconds,
            ]
            .map(f32::to_bits),
            history: prior.map(f32::to_bits),
        }
    }
    pub(super) fn publish(self) -> Option<(Self, u64)> {
        let key = next_key();
        (key != 0 && self.revision != 0).then_some((self, key))
    }
}

pub(super) struct Resident {
    bricks: FigBricks,
    baked: BakedSurfaces,
    materials: [u32; 6],
    pub(super) swept: Bounds,
    lod: [f32; 4],
    proxy: bool,
}

impl Resident {
    pub(super) fn cook(
        source: &VerifiedFig,
        first: u32,
        limits: &wgpu::Limits,
        rig: Bounds,
        lod: [f32; 4],
        proxy: bool,
    ) -> Result<Self> {
        ensure!(
            first.checked_add(5).is_some(),
            "prop material slot overflow"
        );
        ensure!(
            lod.iter().all(|d| d.is_finite() && *d > 0.),
            "invalid fig clip limits"
        );
        let mut triangles = Vec::<Triangle>::new();
        for_each_triangle(source, |tri| {
            triangles.push(tri);
            Ok(())
        })?;
        let pitch_m = 0.125;
        let baked = material::bake(
            source,
            &triangles,
            Sampling {
                pitch_m,
                rays: 16,
                backup_cells: 0.,
                entry_budget: 8_000_000,
            },
        )?;
        drop(triangles);
        ensure!(
            !baked.surfaces.is_empty()
                && baked.samples.len() == baked.surfaces.len()
                && baked.mapped.len() == baked.surfaces.len(),
            "incomplete fig brick attributes"
        );
        let cap = limits
            .max_buffer_size
            .min(u64::from(limits.max_storage_buffer_binding_size));
        for bytes in [
            std::mem::size_of_val(&*baked.samples),
            std::mem::size_of_val(&*baked.mapped),
        ] {
            ensure!(
                (bytes as u64) <= cap,
                "fig brick attributes {bytes} exceed device binding {cap}"
            );
        }
        let bricks = FigBricks::from_surfaces(source, &baked.surfaces, pitch_m)?;
        ensure!(
            !bricks.runs().is_empty() && bricks.runs().iter().all(|r| r.role() < 6),
            "invalid fig brick roles"
        );
        let mut swept = bricks.swept();
        for axis in 0..3 {
            ensure!(
                swept.min[axis].is_finite()
                    && swept.max[axis].is_finite()
                    && swept.min[axis] <= swept.max[axis],
                "invalid brick extent"
            );
            swept.min[axis] = swept.min[axis].min(rig.min[axis]);
            swept.max[axis] = swept.max[axis].max(rig.max[axis]);
        }
        Ok(Self {
            bricks,
            baked,
            materials: std::array::from_fn(|i| first + i as u32),
            swept,
            lod,
            proxy,
        })
    }
}

/// Immutable receiver input. Material indices belong to PropLibrary; the
/// generic scene must map its own object and surface IDs independently.
pub struct BrickView<'a> {
    pub palette: &'a Palette,
    pub placement: &'a Placement,
    pub bricks: &'a FigBricks,
    pub baked: &'a BakedSurfaces,
    pub materials: [u32; 6],
    pub deformation_key: u64,
    pub model: u32,
    pub donor: u32,
    /// Near, medium, close, terminal distances from the donor sphere.
    pub lod: [f32; 4],
    pub has_impostor: bool,
    sweep: ([f32; 3], f32),
}

impl BrickView<'_> {
    /// Conservative world metres for visibility only. LOD uses the original
    /// donor sphere even when the animated sweep is substantially larger.
    pub fn world_swept_sphere(&self) -> ([f32; 3], f32) {
        self.sweep
    }
}

fn world_sphere(placement: &Placement, bounds: Bounds) -> Option<([f32; 3], f32)> {
    let min = DVec3::from_array(bounds.min.map(f64::from));
    let max = DVec3::from_array(bounds.max.map(f64::from));
    let scale = DVec3::from_array(placement.scale.map(f64::from));
    let local = 0.5 * (min + max) * scale;
    let half = 0.5 * (max - min) * scale;
    let (sn, cs) = f64::from(placement.yaw).sin_cos();
    let center = DVec3::from_array(placement.origin_m)
        + DVec3::new(
            local.x * cs + local.z * sn,
            local.y,
            local.z * cs - local.x * sn,
        );
    let rounded = center.as_vec3();
    let extent = half.length() + center.distance(rounded.as_dvec3());
    // Include GPU float conversion of world origin and transformed corners.
    let margin =
        (1. + extent + center.abs().max_element() + local.length()) * 8. * f64::from(f32::EPSILON);
    let radius = (extent + margin) as f32;
    (rounded.is_finite() && radius.is_finite() && radius > 0.)
        .then_some((rounded.to_array(), radius))
}

impl Poses {
    /// Observe the last completed upload. Caller must also require a live
    /// instance in its resident tile and its own matching frame serial.
    /// The visitor runs without either mutex. The short-lived snapshot shares
    /// read-only matrix storage and never copies the mechanical solver.
    pub(crate) fn with_bricks<R>(&self, visit: impl FnOnce(BrickView<'_>) -> R) -> Option<R> {
        let data = self.bricks.as_deref()?;
        let site = self.selection.site.as_deref()?;
        let (palette, input, key) = {
            let lock = self.palette.lock().ok()?;
            let (input, key) = lock.2?;
            (lock.0.snapshot(), input, key)
        };
        let placement = site.current(input.revision)?;
        data.bricks.at(&placement)?;
        let sweep = world_sphere(&placement, data.swept)?;
        Some(visit(BrickView {
            palette: &palette,
            placement: &placement,
            bricks: &data.bricks,
            baked: &data.baked,
            materials: data.materials,
            deformation_key: key,
            model: self.selection.model,
            donor: self.selection.original,
            lod: data.lod,
            has_impostor: data.proxy,
            sweep,
        }))
    }
}
