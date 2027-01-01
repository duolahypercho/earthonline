//! Camera selection for a single resident regional cut. Every buffer and
//! diagnostic belongs to this cut. The city page tables are never borrowed.
use super::{Draw, Renderer, Scene, buildings::spans::Plan};
use crate::{authored::MaterialTable, cluster_draw::regional::Gpu, cluster_geometry::submission};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub(super) mod terrain;

impl Scene {
    /// Run on the streaming worker after optional lighting has admitted its
    /// final prefix. A failed admission leaves the entire direct path intact.
    pub fn with_regional_clusters(mut self, materials: Option<&MaterialTable>) -> Self {
        self.cluster_request = Some(self.plan_clusters(materials));
        self.terrain_plan = terrain::Terrain::plan(&self);
        self
    }

    pub(in crate::planet) fn refresh_path_clusters(&mut self) {
        if self.cluster_request.is_some() {
            self.terrain_plan = terrain::Terrain::plan(self);
        }
    }

    fn plan_clusters(&self, materials: Option<&MaterialTable>) -> Result<Plan, &'static str> {
        let b = &self.buildings;
        if b.objects.is_empty() {
            return Err("no resident kit objects");
        }
        if b.objects.len() > crate::cluster_draw::regional::NATIVE_CAP {
            return Err("kit object cap exceeded");
        }
        let materials = materials.ok_or("no surface kit palette")?;
        let batch = submission::validate(
            &b.vertices, &b.indices, &b.objects, materials, &b.primitives,
        )?;
        let opaque = b.objects.iter().filter(|o| !crate::kit::is_glass_part(o)).count();
        if opaque == 0 || opaque != batch.object_ids.len() {
            return Err("incomplete opaque admission");
        }
        Plan::from_batch(b, &batch).ok_or("unsupported spans or leaf cap exceeded")
    }

    pub(super) fn cluster_plan(&self) -> Option<&Plan> {
        self.cluster_request.as_ref()?.as_ref().ok()
    }

    /// Keep the identical admitted geometry, lighting and material bindings.
    pub fn without_regional_clusters(mut self) -> Self {
        self.cluster_request = None;
        self.terrain_plan = None;
        self
    }

    /// Validate selected command slots against this exact resident cut.
    pub fn terrain_path_receipt(&self, selected: &[u8]) -> anyhow::Result<serde_json::Value> {
        self.terrain_plan.as_ref().ok_or_else(|| anyhow::anyhow!("terrain cut unavailable"))?
            .support_receipt(self, selected)
    }

    pub(super) fn cluster_bytes(&self) -> usize {
        let terrain = self.terrain_plan.as_ref().map_or(0, |p|
            p.leaves.capacity() * size_of::<crate::cluster_geometry::Cluster>() + p.path_bytes());
        terrain + self.cluster_plan().map_or(0, |plan| {
            plan.routes.capacity() * size_of::<u32>()
                + plan.leaves.capacity() * size_of::<crate::cluster_geometry::Cluster>()
        })
    }
}

pub(super) struct Selection {
    pub(super) gpu: Gpu,
    active: AtomicBool,
    submissions: AtomicU64,
}

impl Selection {
    pub(super) fn new(gpu: Gpu) -> Self {
        Self { gpu, active: AtomicBool::new(false), submissions: AtomicU64::new(0) }
    }

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>) -> bool {
        if !self.gpu.draw(pass) {
            return false;
        }
        self.submissions.fetch_add(1, Ordering::Relaxed);
        self.active.store(true, Ordering::Release);
        true
    }
}

impl Draw {
    pub(super) fn selection(&self) -> Option<&Selection> {
        self.buildings.as_ref()?.selection.as_ref()
    }

    // Keep the established Kit receipt when both routes exist. Cuts without
    // Kit geometry can still export the terrain command list in the same ABI.
    fn evidence_selection(&self) -> Option<&Selection> {
        self.selection().or(self.terrain_selection.as_ref())
    }

    pub(super) fn invalidate_clusters(&self) {
        for s in self.selection().into_iter().chain(&self.terrain_selection) {
            s.active.store(false, Ordering::Release);
            s.gpu.invalidate_camera();
        }
    }

    pub(crate) fn update_clusters(&self, queue: &wgpu::Queue, planes: [[f32; 4]; 6], eye: [f32; 3]) {
        for s in self.selection().into_iter().chain(&self.terrain_selection) {
            s.active.store(false, Ordering::Release);
            s.gpu.update(queue, planes, eye);
        }
    }

    pub(crate) fn encode_clusters(&self, enc: &mut wgpu::CommandEncoder, ts: crate::lighting::Ts<'_>) -> bool {
        let mut cuts = self.selection().into_iter().chain(&self.terrain_selection);
        let Some(first) = cuts.next() else { return false };
        let second = cuts.next();
        first.active.store(false, Ordering::Release);
        if let Some(s) = second { s.active.store(false, Ordering::Release); }
        first.gpu.encode_pair(enc, ts, second.map(|s| &s.gpu))
    }
}

impl Renderer {
    /// The active bit means this camera encoded the indirect draw. It says
    /// nothing about visible pixels. Read the counters separately in proofs.
    pub fn planet_cluster_status(&self) -> Option<serde_json::Value> {
        let draw = self.planet.as_ref()?;
        let scene = &draw._scene;
        let plan = scene.cluster_plan();
        let selected = draw.selection();
        let active = selected.is_some_and(|s| s.active.load(Ordering::Acquire));
        let kit_route = if scene.cluster_request.is_none() {
            "not requested for this cut"
        } else if draw.space {
            "orbital view"
        } else if let Some(Err(reason)) = &scene.cluster_request {
            *reason
        } else if selected.is_none() {
            "device or allocation unavailable"
        } else if !active {
            "no current camera draw"
        } else {
            "indirect"
        };
        let ground = draw.terrain_selection.as_ref();
        let terrain_active = ground.is_some_and(|s| s.active.load(Ordering::Acquire));
        let terrain = scene.terrain_plan.as_ref();
        let terrain_route = if scene.cluster_request.is_none() || draw.space {
            kit_route
        } else if terrain.is_none() {
            "unsupported terrain or leaf cap exceeded"
        } else if ground.is_none() {
            "device or allocation unavailable"
        } else if !terrain_active {
            "no current camera draw"
        } else {
            "indirect"
        };
        let covered = terrain.map_or(0, |p| p.count() as usize);
        let recorded = draw.evidence_selection();
        let terrain_owner = selected.is_none() && ground.is_some();
        Some(serde_json::json!({
            "requested":scene.cluster_request.is_some(), "attached":recorded.is_some(),
            "active":active || terrain_active,
            "route":if terrain_active && !active { "terrain indirect" }
                else if terrain_owner { terrain_route } else { kit_route },
            "kit":{"attached":selected.is_some(), "active":active, "route":kit_route},
            "evidence_owner":recorded.map(|_| if terrain_owner { "terrain" } else { "kit" }),
            "submissions":recorded.map_or(0, |s| s.submissions.load(Ordering::Relaxed)),
            "leaves":if terrain_owner { terrain.map_or(0, |p| p.leaves.len()) }
                else { plan.map_or(0, |p| p.leaves.len()) },
            "routed_objects":plan.map_or(0, |p| p.routes.iter().filter(|&&r| r == 2).count()),
            "glass_objects":scene.buildings.objects.iter().filter(|o| crate::kit::is_glass_part(o)).count(),
            "cpu_bytes":scene.cluster_bytes(),
            "gpu_bytes":selected.map_or(0, |s| s.gpu.bytes())
                + draw.terrain_selection.as_ref().map_or(0, |s| s.gpu.bytes() + size_of::<crate::scene::GpuObject>() as u64),
            "terrain":{
                "attached":ground.is_some(), "active":terrain_active, "route":terrain_route,
                "submissions":ground.map_or(0, |s| s.submissions.load(Ordering::Relaxed)),
                "leaves":terrain.map_or(0, |p| p.leaves.len()),
                "indices":covered, "stitched_indices":scene.terrain_indices,
                "preview_pieces":scene.fixed_previews,
                "planned_preview_pieces":terrain.map_or(0, |p| p.previews),
                "paths":terrain.map(|p| p.path_status(terrain_active)),
                "projected_ways":scene.surveyed_paths().len(),
                "direct_indices":scene.indices.len() - if terrain_active { covered } else { 0 },
            },
        }))
    }

    /// The v2 primary receipt belongs to Kit whenever that route exists.
    /// Only add terrain to the same mapping if the primary is a different draw.
    pub fn planet_secondary_terrain_bytes(&self) -> Option<u64> {
        let draw = self.planet.as_ref()?;
        draw.selection()?;
        Some(draw.terrain_selection.as_ref()?.gpu.evidence_bytes(true))
    }

    pub fn copy_planet_secondary_terrain(
        &self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, offset: u64,
    ) -> bool {
        self.planet.as_ref().filter(|d| d.selection().is_some())
            .and_then(|d| d.terrain_selection.as_ref()).is_some_and(|s| {
                s.active.load(Ordering::Acquire) && s.gpu.copy_evidence(enc, dst, offset, true)
            })
    }

    /// With commands, the 28-word header is followed by two arrays of
    /// N DrawIndexedIndirect records: selected leaves, then submitted runs.
    pub fn planet_cluster_evidence_bytes(&self, commands: bool) -> Option<u64> {
        Some(self.planet.as_ref()?.evidence_selection()?.gpu.evidence_bytes(commands))
    }

    /// Copy in the same encoder after the camera draw. No per-frame staging
    /// or readback is needed in play.
    pub fn copy_planet_cluster_evidence(
        &self, enc: &mut wgpu::CommandEncoder, dst: &wgpu::Buffer, offset: u64, commands: bool,
    ) -> bool {
        self.planet.as_ref().and_then(Draw::evidence_selection).is_some_and(|s| {
            s.active.load(Ordering::Acquire) && s.gpu.copy_evidence(enc, dst, offset, commands)
        })
    }
}
