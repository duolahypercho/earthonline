//! Bounded extension of the static draw for buildings that arrive after
//! launch. Worker output is local to a building. Only the resident callback
//! knows the live object offset. Glass and Tier A stay separate. Moving
//! door faces always read the original live vertices, never a reduction.
use super::{Camera, Cluster, ClusterDraw, ClusterSample, Cooked, KitConfig, Stream, Zeroable};
use crate::{
    cluster_geometry::{CLUSTER_TRIANGLES, MISSING, PAGE_INDICES, cook_kit_cached},
    kit::{PackArrival, RUNG_NEAR},
    scene::{GpuObject, ObjectKind, Vertex},
};
use glam::Vec3;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

#[path = "cluster_kit/replay.rs"]
mod replay;
use replay::Catalog;
pub(crate) use replay::{ModelPages, Upload};

pub(crate) const BANKS: usize = 16;
pub(super) const CLUSTERS: usize = 128;
pub(super) const WORDS: usize = CLUSTERS * CLUSTER_TRIANGLES * 3;
// Two 128-face visibility slots per exact node. The immutable pinned
// buffer stays at WORDS. Only the camera's expanded index tails can grow.
pub(super) const CAMERA_WORDS: usize = 2 * WORDS;
pub(super) const CAMERA_SLOTS: usize = CAMERA_WORDS / (3 * 128);
pub(super) const PAGES: usize = CLUSTERS.div_ceil(PAGE_INDICES / (3 * CLUSTER_TRIANGLES));
// At most one group per four leaves and one per pair of groups.
// Each group can require at most one new page. Physical slots stay fixed.
const GROUPS: usize = CLUSTERS / 4 + CLUSTERS / 8;
pub(super) fn capacity(virtual_geometry: bool) -> (usize, usize) {
    let extra = if virtual_geometry { GROUPS } else { 0 };
    (CLUSTERS + extra, PAGES + extra)
}
const PER_TILE: usize = 4;
const OFFERS: usize = BANKS * 4;
const MIN_COOK: usize = CLUSTER_TRIANGLES * 3 * 2;

// Attached to the resident source recipe, never to a reusable bank or
// cached mesh. The observed value and limit apply only to capacity checks.
#[derive(Clone, Copy, Debug)]
struct CookCheck {
    reason: &'static str,
    observed: u32,
    limit: u32,
}

impl CookCheck {
    fn new(reason: &'static str) -> Self {
        Self { reason, observed: 0, limit: 0 }
    }

    fn budget(reason: &'static str, observed: usize, limit: usize) -> Self {
        Self { reason, observed: observed as u32, limit: limit as u32 }
    }
}

// Reject before appending corners to the tile. Even a leaf-only cut
// can need more raster blocks than an exact replay when the two halves
// split the same material at different face offsets.
fn capacity_failure(mesh: &Cooked, virtual_geometry: bool, camera: bool) -> Option<CookCheck> {
    let (nodes, pages) = capacity(virtual_geometry);
    for (reason, observed, limit) in [
        ("nodes", mesh.clusters.len(), nodes),
        ("pinned_words", mesh.coarse_indices.len(), WORDS),
        ("pages", mesh.pages.len(), pages),
        ("extra_vertices", mesh.extra_vertices.len(), 2048),
    ] {
        if observed > limit {
            return Some(CookCheck::budget(reason, observed, limit));
        }
    }
    if camera {
        let slots = mesh.camera_slots();
        if slots > CAMERA_SLOTS {
            return Some(CookCheck::budget("raster_slots", slots, CAMERA_SLOTS));
        }
    }
    None
}

pub(crate) struct Candidate {
    pub(super) object: u32,
    pub(super) kind: ObjectKind,
    pub(super) materials: Vec<u32>,
    pub(super) vertex_start: u32,
    pub(super) vertex_count: u32,
    pub(super) min: Vec3,
    pub(super) max: Vec3,
    pub(super) mesh: Arc<Cooked>,
}

impl Candidate {
    fn score(&self, r: &Roster) -> (bool, u32) {
        let d = r.eye.clamp(self.min, self.max) - r.eye;
        let outside = !crate::camera::aabb_visible(&r.planes, self.min, self.max);
        (outside, (1. + d.length_squared()).to_bits())
    }
}

/// Order a pack's eligible opaque parents before cooking any of them.
/// Keep the worker's widened pitch and aim for the actual horizontal
/// view first. The view never enters the building's bake or cache key.
fn priority(view: Option<&crate::view_detail::ViewCone>, min: Vec3, max: Vec3) -> (bool, u32) {
    let Some(view) = view.filter(|v| !v.blind) else {
        return (false, 0);
    };
    let distance = view.eye.distance(view.eye.clamp(min, max));
    let outside = !view.sees_box(min, max) || view.off_centre(min, max) > view.half_h;
    (outside, view.importance(min, max, distance).to_bits())
}

/// Runs on the kit worker after the exact opaque/glass partition. Counts
/// use the same order as KitRuntime::make_job. A cache miss or unsupported
/// layout always leaves the original draw available.
#[cfg(test)]
fn prepare(
    a: &PackArrival,
    config: &KitConfig,
    view: Option<&crate::view_detail::ViewCone>,
) -> Vec<Candidate> {
    prepare_pack(a, config, view, 0)
}

#[cfg(test)]
pub(crate) fn prepare_pack(
    a: &PackArrival,
    config: &KitConfig,
    view: Option<&crate::view_detail::ViewCone>,
    palette_base: u32,
) -> Vec<Candidate> {
    prepare_filtered(a, config, view, palette_base, |_| true, None)
}

fn prepare_filtered(
    a: &PackArrival,
    config: &KitConfig,
    view: Option<&crate::view_detail::ViewCone>,
    palette_base: u32,
    eligible: impl Fn(u32) -> bool,
    mut sources: Option<&mut [(u32, replay::Source)]>,
) -> Vec<Candidate> {
    if a.pack.rung != RUNG_NEAR {
        return Vec::new();
    }
    let (Ok(vertices), Ok(indices)) = (
        bytemuck::try_cast_slice::<u8, Vertex>(&a.vbytes),
        bytemuck::try_cast_slice::<u8, u32>(&a.ibytes),
    ) else {
        return Vec::new();
    };
    let camera = config.camera && config.storage == crate::cluster_geometry::Storage::Shared;
    let limit = if camera { CAMERA_WORDS } else { WORDS };
    let mut offsets = Vec::with_capacity(PER_TILE);
    let mut object = 0;
    for (bi, b) in a.pack.buildings.iter().enumerate() {
        let glass = a.opaque_glass_counts.get(bi).copied().unwrap_or(0);
        let count = b
            .index_count
            .saturating_sub(b.tier_a_index_count)
            .saturating_sub(glass);
        if (camera || b.door_count == 0)
            && eligible(b.building)
            && sources.as_deref().is_none_or(|s| s.binary_search_by_key(&object, |(id, _)| *id).is_ok())
            && (MIN_COOK..=limit).contains(&(count as usize))
        {
            let key = (
                priority(view, b.min.into(), b.max.into()),
                std::cmp::Reverse(count),
                object,
                bi,
            );
            let rank = offsets.partition_point(|v| v < &key);
            if rank < PER_TILE {
                if offsets.len() == PER_TILE {
                    offsets.pop();
                }
                offsets.insert(rank, key);
            }
        }
        object += u32::from(count > 0) + u32::from(glass > 0) + b.clear_objects();
    }
    offsets
        .into_iter()
        .filter_map(|(_, size, object, bi)| {
            let b = &a.pack.buildings[bi];
            let mut record = |check| {
                if let Some(s) = sources.as_deref_mut()
                    && let Ok(at) = s.binary_search_by_key(&object, |(id, _)| *id)
                {
                    s[at].1.check = check;
                }
            };
            let v = vertices
                .get(b.vertex_start as usize..)?
                .get(..b.vertex_count as usize)?;
            let i = indices
                .get(b.index_start as usize..)?
                .get(..size.0 as usize)?;
            let mut mesh = if camera {
                match replay::cook_near(b, v, i, palette_base, config) {
                    Ok(mesh) => mesh,
                    Err(check) => {
                        record(check);
                        return None;
                    }
                }
            } else {
                let parent = GpuObject::new(ObjectKind::Kit, b.min, b.max, 0, size.0, 0);
                cook_kit_cached(v, i, parent, config).ok()?
            };
            let fitted = if camera && i.len() > WORDS {
                replay::fit_wide_kit(&mut mesh)
            } else {
                None
            };
            let virtual_geometry = config.storage != crate::cluster_geometry::Storage::Indices;
            if let Some(failure) = capacity_failure(&mesh, virtual_geometry, camera) {
                record(failure);
                return None;
            }
            if mesh.object_ids != [0] || mesh.clusters.is_empty()
                || mesh.clusters.iter().any(|c| c.coarse_count == 0)
            {
                record(CookCheck::new("invalid_cut"));
                return None;
            }
            let materials = if config.camera {
                let Some(materials) = palette_materials(&mesh, v, i, palette_base) else {
                    record(CookCheck::new("mixed_palette"));
                    return None;
                };
                record(fitted.unwrap_or_else(|| CookCheck::new(if mesh.pages.is_empty() {
                    "cooked_exact"
                } else {
                    "cooked_paged"
                })));
                materials
            } else {
                Vec::new()
            };
            Some(Candidate {
                kind: ObjectKind::Kit,
                materials,
                object,
                vertex_start: b.vertex_start,
                vertex_count: b.vertex_count,
                min: b.min.into(),
                max: b.max.into(),
                mesh: Arc::new(mesh),
            })
        })
        .collect()
}

/// Check every replacement cut against the same per-vertex material
/// used by the city shader before rebasing any synthesized corners.
fn palette_materials(mesh: &Cooked, v: &[Vertex], indices: &[u32], base: u32) -> Option<Vec<u32>> {
    if !mesh.shared {
        return None;
    }
    let material = |index: u32| {
        let i = index as usize;
        let vertex = if i < v.len() {
            v.get(i)
        } else {
            mesh.extra_vertices.get(i - v.len())
        }?;
        base.checked_add(vertex.color >> 24)
    };
    mesh.clusters
        .iter()
        .map(|c| {
            let mut id = None;
            let mut check = |i| {
                let m = material(i)?;
                (*id.get_or_insert(m) == m).then_some(())
            };
            if c.children == 0 {
                for &face in crate::cluster_geometry::shared::faces(mesh, c) {
                    for &index in indices.get(face as usize..)?.get(..3)? {
                        check(index)?;
                    }
                }
            }
            if c.page != MISSING {
                let src = if c.parent == 0 {
                    &mesh.coarse_indices
                } else {
                    &mesh.pages[mesh.clusters[c.parent as usize - 1].page as usize]
                };
                for &index in src
                    .get(c.coarse_first as usize..)?
                    .get(..c.coarse_count as usize)?
                {
                    check(index)?;
                }
            }
            id
        })
        .collect()
}

/// Keep the original pack indices, door and RT ranges unchanged. Coarse
/// corner copies share the ordinary per-frame kit vertex upload budget.
pub(crate) fn pack_corners(a: &mut PackArrival, candidates: &mut [Candidate]) {
    for candidate in candidates {
        let mesh = Arc::get_mut(&mut candidate.mesh).expect("the kit worker owns the fresh cook");
        if mesh.extra_vertices.is_empty() {
            continue;
        }
        let offset = a.nv - candidate.vertex_start - candidate.vertex_count;
        // Only simplified ranges can reference a new corner. Exact face
        // offsets may also exceed the vertex count and must stay untouched.
        for c in &mesh.clusters {
            if c.page == MISSING {
                continue;
            }
            let src = if c.parent == 0 {
                &mut mesh.coarse_indices
            } else {
                let parent = mesh.clusters[c.parent as usize - 1];
                &mut mesh.pages[parent.page as usize]
            };
            for index in &mut src[c.coarse_first as usize..][..c.coarse_count as usize] {
                if *index >= candidate.vertex_count {
                    *index += offset;
                }
            }
        }
        a.vbytes
            .extend_from_slice(bytemuck::cast_slice(&mesh.extra_vertices));
        a.nv += mesh.extra_vertices.len() as u32;
        mesh.extra_vertices = Vec::new();
    }
}

#[derive(Default)]
pub(super) struct Roster {
    // A bounded shortlist keyed by live GPU object address.
    candidates: BTreeMap<u32, (u32, Candidate)>,
    active: [Option<u32>; BANKS],
    // Feedback from a previous owner cannot fault in pages or identify
    // samples for its successor, even if both have the same object ID.
    born: [u64; BANKS],
    secondary_leaves: [u32; BANKS],
    eye: Vec3,
    planes: [glam::Vec4; 6],
    pub(super) pinned: BTreeSet<u32>,
    catalog: Catalog,
    dirty: bool,
}

// A visible model, rigid landmark, shell and generated kit can each win
// one bank. Spare slots follow distance. No slot is held for absent work.
fn bank_class(kind: ObjectKind) -> usize {
    match kind {
        ObjectKind::Kit => 0,
        ObjectKind::Model => 1,
        ObjectKind::Landmark => 2,
        ObjectKind::Building => 3,
        _ => unreachable!("unsupported camera bank kind"),
    }
}

#[derive(Default)]
struct BankChoices {
    free: Option<usize>,
    visible: [u8; 4],
    // Farthest eligible owner per class, with offscreen owners first.
    far: [Option<(bool, u32, u32, usize)>; 4],
}

impl BankChoices {
    fn destination(&self, class: usize, (outside, distance): (bool, u32)) -> Option<usize> {
        if self.free.is_some() { return self.free; }
        let (old_outside, old_distance, _, bank) = self.far.iter().enumerate()
            .filter_map(|(k, &row)| {
                let row = row?;
                (row.0 || k == class || self.visible[k] > 1).then_some(row)
            })
            .max()?;
        let first = !outside && self.visible[class] == 0;
        (first || outside < old_outside || (outside == old_outside
            && f32::from_bits(distance) * 1.25 < f32::from_bits(old_distance)))
            .then_some(bank)
    }
}

impl Roster {
    pub(super) fn new(pinned: &[u32]) -> Self {
        Self {
            pinned: pinned.iter().copied().collect(),
            ..Self::default()
        }
    }

    fn view(&mut self, cam: &Camera) {
        self.eye = cam.eye;
        // Renderer::update passes the source camera before adding TAA or
        // MetalFX jitter. Keep its optical centre for camera-bank admission.
        // The widened draw-count guard is not a visibility vote.
        let mut lens = *cam;
        if !self.catalog.enabled() {
            lens.jitter = [0.; 2];
        }
        self.planes = crate::camera::frustum_planes(lens.view_proj());
    }

    fn offer(&mut self, id: u32, owner: u32, c: Candidate) {
        if self.pinned.contains(&id) {
            return;
        }
        self.candidates.entry(id).or_insert((owner, c));
        if self.candidates.len() > OFFERS {
            // Active owners already have a place. Retain the nearest
            // visible challenger of each class too, so a closer model
            // can replace an older one even in a wall of landmarks.
            let mut best = [(u32::MAX, u32::MAX); 4];
            if self.catalog.enabled() {
                for (&object, (_, c)) in &self.candidates {
                    if !self.catalog.visible(object) || self.active.contains(&Some(object)) {
                        continue;
                    }
                    let (outside, distance) = c.score(self);
                    if !outside {
                        let k = bank_class(c.kind);
                        best[k] = best[k].min((distance, object));
                    }
                }
            }
            let victim = self
                .candidates
                .iter()
                .filter(|&(id, _)| !self.active.contains(&Some(*id)))
                .max_by_key(|(id, (_, c))| {
                    let score = c.score(self);
                    let absent = !self.catalog.visible(**id);
                    let replaceable = absent || score.0 || best[bank_class(c.kind)].1 != **id;
                    (absent, score.0, replaceable, score.1, **id)
                })
                .map(|(&id, _)| id)
                .unwrap();
            let (owner, candidate) = self.candidates.remove(&victim).unwrap();
            self.catalog.keep_evicted(victim, owner, candidate);
        }
    }

    pub(super) fn current(&self, bank: usize, serial: u64) -> bool {
        self.active[bank].is_some() && self.born[bank] <= serial
    }

    fn choices(&self) -> BankChoices {
        let mut choices = BankChoices::default();
        for (bank, &slot) in self.active.iter().enumerate() {
            let Some(id) = slot else {
                choices.free.get_or_insert(bank);
                continue;
            };
            let c = &self.candidates[&id].1;
            let k = bank_class(c.kind);
            let (outside, distance) = c.score(self);
            let absent = outside || !self.catalog.visible(id);
            choices.visible[k] += u8::from(!absent);
            choices.far[k] = choices.far[k].max(Some((absent, distance, id, bank)));
        }
        if !self.catalog.enabled() {
            // The original distance rule still owns non-camera streams.
            choices.visible.fill(2);
        }
        choices
    }

    fn next(&self) -> Option<(usize, u32)> {
        let choices = self.choices();
        self.candidates.iter().filter_map(|(&id, (_, c))| {
            if self.active.contains(&Some(id)) || !self.catalog.visible(id) {
                return None;
            }
            let score = c.score(self);
            if self.catalog.enabled() && score.0 { return None; }
            let k = bank_class(c.kind);
            let bank = choices.destination(k, score)?;
            Some((choices.visible[k] != 0, score, id, bank))
        }).min().map(|(_, _, id, bank)| (bank, id))
    }
}

// Immutable source offsets are enough to reproduce the exact GPU draw.
// These parents have no independent simplification or corner stream. The
// current city object still supplies its signed base and first index.
fn exact(id: u32, kind: ObjectKind, o: &GpuObject) -> Option<Candidate> {
    let count = o.index_count as usize;
    let min = Vec3::from(o.min);
    let max = Vec3::from(o.max);
    let limit = if kind == ObjectKind::Model { WORDS } else { CAMERA_WORDS };
    if !(12..=limit).contains(&count)
        || count % 3 != 0
        || o.kind != kind as u32
        || o.copy != 0
        || !min.is_finite()
        || !max.is_finite()
        || !min.cmple(max).all()
        || !matches!(kind, ObjectKind::Building | ObjectKind::Model | ObjectKind::Landmark)
    {
        return None;
    }
    let mut mesh = Cooked {
        shared: true,
        object_ids: vec![0],
        coarse_indices: (0..o.index_count).step_by(3).collect(),
        ..Default::default()
    };
    // As in Source::ordered, paired 128-triangle runs share one bounds
    // record. The visibility pass still emits a separate block per run.
    let step = CLUSTER_TRIANGLES * 3 * if count > WORDS { 2 } else { 1 };
    for first in (0..count).step_by(step) {
        mesh.clusters.push(Cluster {
            min: o.min,
            max: o.max,
            page: MISSING,
            coarse_first: (first / 3) as u32,
            coarse_count: (count - first).min(step) as u32,
            ..Cluster::zeroed()
        });
    }
    Some(Candidate {
        object: id,
        kind,
        min,
        max,
        vertex_start: 0,
        vertex_count: 0,
        materials: vec![o.material; mesh.clusters.len()],
        mesh: Arc::new(mesh),
    })
}

/// Frozen for the sampled early pass only. Keep the local cluster layout
/// and the CPU mirror of the page table, never a geometry payload or lease.
pub(crate) struct CapturedBank {
    pub object: u32,
    // Frozen only for coverage evidence. Missing or malformed replay data
    // invalidates the supplemental identity, never the original issued join.
    pub exact_order: Option<ReplayOrder>,
    pub first_serial: u64,
    pub serial: u64,
    pub cluster_base: u32,
    pub exact_replay: bool,
    pub clusters: Box<[Cluster]>,
    pub slots: Box<[u32]>,
}

/// Source::ordered may regroup faces by material. A visibility ordinal is
/// meaningful only together with this exact sequence of source index offsets.
#[derive(Clone, Copy)]
pub(crate) struct ReplayOrder {
    pub triangles: u32,
    pub sha256: [u8; 32],
}

impl ReplayOrder {
    pub(crate) const MAX_TRIANGLES: usize = CAMERA_WORDS / 3;

    pub(crate) fn capture(offsets: &[u32]) -> Option<Self> {
        use sha2::{Digest, Sha256};
        if offsets.is_empty() || offsets.len() > Self::MAX_TRIANGLES { return None; }
        // Each whole-triangle source offset must occur exactly once. This
        // bounded bitset is temporary, no copy of the source list is retained.
        let mut seen = [0u64; Self::MAX_TRIANGLES.div_ceil(64)];
        for &offset in offsets {
            let i = (offset / 3) as usize;
            if offset % 3 != 0 || i >= offsets.len() { return None; }
            let bit = 1u64 << (i % 64);
            if seen[i / 64] & bit != 0 { return None; }
            seen[i / 64] |= bit;
        }
        // Hash the actual upload order as little-endian u32 values.
        #[cfg(target_endian = "little")]
        let digest = Sha256::digest(bytemuck::cast_slice::<u32, u8>(offsets));
        #[cfg(target_endian = "big")]
        let digest = {
            let mut hash = Sha256::new();
            for offset in offsets { hash.update(offset.to_le_bytes()); }
            hash.finalize()
        };
        Some(Self { triangles: offsets.len() as u32, sha256: digest.into() })
    }
}

/// Frozen CPU addresses used by the camera material pass. A bank may be
/// reused between sampled frames, so keep the generation with its owner.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShadedBank {
    pub bank: usize,
    pub object: u32,
    pub kind: u32,
    pub born: u64,
    pub serial: u64,
    pub clusters: std::ops::Range<u32>,
    pub source_limit: u32,
    pub source_count: u32,
    pub shaded_first: u32,
}

/// Static cutouts use the immutable assembly prefix, outside the streamed
/// banks. The late cull can reset the early route to 1, so the submitted
/// draw's first index, not the route alone, identifies the camera cut.
pub(crate) struct PlantOrigins {
    serial: u64,
    source_limit: u32,
    bank_base: u32,
    delta: Option<u32>,
    index_capacity: u64,
    objects: u32,
    material_objects: Option<u32>,
    owner_rows: usize,
    rows: usize,
}

impl PlantOrigins {
    pub(crate) const MAX_ROW_BYTES: u64 = 12;

    pub(crate) fn bytes(&self) -> u64 {
        self.rows as u64 * 8 + self.owner_rows as u64 * 4
    }

    pub(crate) fn report(&self, bytes: &[u8], ids: &BTreeSet<u32>) -> serde_json::Value {
        use serde_json::json;
        let material_limit = self.material_objects.unwrap_or(0);
        if bytes.len() as u64 != self.bytes() || ids.len() != self.rows
            || ids.range(..material_limit).count() != self.owner_rows {
            return serde_json::Value::Null;
        }
        let mut words = bytes.chunks_exact(4).map(|w| u32::from_le_bytes(w.try_into().unwrap()));
        let rows = ids.iter().map(|&id| {
            let route = words.next().unwrap();
            let assembly_first = words.next().unwrap();
            let owner = (id < material_limit).then(|| words.next().unwrap());
            json!({
                "scene_id": id, "route": route, "assembly_first": assembly_first,
                "material_owner": owner,
            })
        }).collect::<Vec<_>>();
        json!({
            "serial": self.serial, "source_limit": self.source_limit, "bank_base": self.bank_base,
            "material_delta": self.delta, "index_capacity": self.index_capacity,
            "object_count": self.objects, "shading_active": self.material_objects.is_some(),
            "material_object_count": self.material_objects, "rows": rows,
        })
    }
}

#[test]
fn plant_origins_keep_the_late_route_separate_from_the_material_cut() {
    let ids = BTreeSet::from([7, 21]);
    let mut layout = PlantOrigins {
        serial: 6, source_limit: 100, bank_base: 200, delta: Some(200),
        index_capacity: 500, objects: 48, material_objects: Some(48), owner_rows: 2, rows: 2,
    };
    let words = [1u32, 120, 73, 105, 156, 0];
    let report = layout.report(bytemuck::cast_slice(&words), &ids);
    assert_eq!(report["serial"], 6);
    assert_eq!(report["rows"], serde_json::json!([
        {"scene_id":7, "route":1, "assembly_first":120, "material_owner":73},
        {"scene_id":21, "route":105, "assembly_first":156, "material_owner":0},
    ]));
    assert!(layout.report(bytemuck::cast_slice(&words[..4]), &ids).is_null());
    layout.material_objects = Some(12);
    layout.owner_rows = 1;
    let short = layout.report(bytemuck::cast_slice(&words[..5]), &ids);
    assert_eq!(short["rows"][0]["material_owner"], 73);
    assert_eq!(short["rows"][1]["assembly_first"], 156);
    assert!(short["rows"][1]["material_owner"].is_null());
    layout.material_objects = None;
    layout.owner_rows = 0;
    let unshaded = layout.report(bytemuck::cast_slice(&[0u32, 0, 1, 156]), &ids);
    assert_eq!(unshaded["rows"][1]["assembly_first"], 156);
    assert!(unshaded["rows"][1]["material_owner"].is_null());
}

/// The assembly and visible-material ranges are disjoint. The actual
/// per-object owner word decides which one this camera submitted.
pub(crate) struct ModelOrigins {
    serial: u64,
    source_limit: u32,
    bank_base: u32,
    stride: u32,
    delta: u32,
    index_capacity: u64,
    objects: u32,
    banks: Vec<(usize, u32, u64)>,
}

impl ModelOrigins {
    pub(crate) fn bytes(&self) -> u64 {
        4 * self.banks.len() as u64
    }

    pub(crate) fn report(&self, bytes: &[u8]) -> serde_json::Value {
        use serde_json::json;
        let banks = self.banks.iter().zip(bytes.chunks_exact(4)).map(|(&(bank, id, born), word)| {
            let owner = u32::from_le_bytes(word.try_into().unwrap());
            json!({"bank":bank, "object":id, "first_serial":born, "material_owner":owner})
        }).collect::<Vec<_>>();
        json!({
            "serial":self.serial, "source_limit":self.source_limit, "bank_base":self.bank_base,
            "stride":self.stride, "material_delta":self.delta, "index_capacity":self.index_capacity,
            "object_count":self.objects, "banks":banks,
        })
    }
}

#[test]
fn camera_model_origins_keep_the_owner_word_with_its_issued_bank() {
    let layout = ModelOrigins {
        serial: 51, source_limit: 1024, bank_base: 2048, stride: 4096,
        delta: 66560, index_capacity: 134144, objects: 512,
        banks: vec![(2, 417, 10), (9, 35, 18)],
    };
    let words = [0u32, 900];
    let bytes = bytemuck::cast_slice(&words);
    assert_eq!(layout.bytes(), bytes.len() as u64);
    let report = layout.report(bytes);
    assert_eq!(report["serial"], 51);
    assert_eq!(report["banks"], serde_json::json!([
        {"bank":2, "object":417, "first_serial":10, "material_owner":0},
        {"bank":9, "object":35, "first_serial":18, "material_owner":900},
    ]));
}

impl ClusterDraw {
    // Tracked clips only. start_ranges writes the face pointer at 2 + id
    // exactly when it redirects that object's actual command. A failed
    // visibility pass leaves zero and keeps the original assembly range.
    pub(crate) fn copy_model_origins(
        &self,
        enc: &mut wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        at: u64,
    ) -> Option<ModelOrigins> {
        if !self.model_pages_enabled() || self.material_visibility_active() != Some(true) {
            return None;
        }
        let arena = self.arena.as_ref()?;
        let (indices, delta) = arena.shading()?;
        let (ownership, objects) = self.coverage_ownership()?;
        let stream = self.stream.lock().unwrap();
        let serial = stream.stats.submitted_serial;
        let roster = &stream.kit;
        if stream.parked || roster.dirty || serial == 0 {
            return None;
        }
        let mut banks = Vec::new();
        for (bank, &item) in roster.active.iter().enumerate() {
            let Some(id) = item else { continue };
            if roster.candidates.get(&id)?.1.kind != ObjectKind::Model {
                continue;
            }
            if id >= objects || !roster.current(bank, serial) || roster.born[bank] == 0 {
                return None;
            }
            banks.push((bank, id, roster.born[bank]));
        }
        if banks.is_empty() {
            return None;
        }
        for (i, &(_, id, _)) in banks.iter().enumerate() {
            enc.copy_buffer_to_buffer(ownership, 4 * (2 + u64::from(id)), staging, at + 4 * i as u64, 4);
        }
        Some(ModelOrigins {
            serial, source_limit: arena.output(), bank_base: arena.kit_output(0),
            stride: arena.kit_stride(), delta, index_capacity: indices.size() / 4, objects, banks,
        })
    }

    /// Read the installed range and current material redirect for the
    /// requested scene rows only. No second pass or independent map.
    pub(crate) fn copy_plant_origins(
        &self,
        enc: &mut wgpu::CommandEncoder,
        staging: &wgpu::Buffer,
        mut at: u64,
        ids: &BTreeSet<u32>,
        index_capacity: u64,
    ) -> Option<PlantOrigins> {
        let arena = self.arena.as_ref().filter(|a| a.shared())?;
        let objects = u32::try_from(self.object_count).ok()?;
        if ids.is_empty() || ids.last().is_some_and(|&id| id >= objects)
            || self.routes.size() < self.object_count * 8 {
            return None;
        }
        let serial = {
            let stream = self.stream.lock().unwrap();
            if stream.parked || stream.stats.submitted_serial == 0 {
                return None;
            }
            stream.stats.submitted_serial
        };
        let delta = arena.shading().map(|(_, delta)| delta);
        let owner = if self.material_visibility_active() == Some(true) {
            let (buffer, count) = self.coverage_ownership()?;
            if count > objects || delta.is_none() {
                return None;
            }
            Some((buffer, count))
        } else {
            None
        };
        // A nonstreamed material table ends at the last eligible static
        // object. Never mistake the face data following it for a pointer.
        let origin = PlantOrigins {
            serial, source_limit: arena.output(), bank_base: arena.kit_output(0),
            delta, index_capacity, objects, material_objects: owner.map(|(_, count)| count),
            owner_rows: owner.map_or(0, |(_, count)| ids.range(..count).count()), rows: ids.len(),
        };
        if at.checked_add(origin.bytes())? > staging.size() {
            return None;
        }
        for &id in ids {
            let i = u64::from(id);
            enc.copy_buffer_to_buffer(&self.routes, 4 * i, staging, at, 4);
            enc.copy_buffer_to_buffer(&self.routes, 4 * (self.object_count + i), staging, at + 4, 4);
            at += 8;
            if let Some((buffer, count)) = owner && id < count {
                enc.copy_buffer_to_buffer(buffer, 4 * (2 + i), staging, at, 4);
                at += 4;
            }
        }
        Some(origin)
    }

    /// At most one entry per active camera bank. Assembly writes at
    /// kit_output(bank). Only start_ranges adds the material output delta.
    pub(crate) fn shaded_banks(&self) -> Option<Vec<ShadedBank>> {
        if !self.kit_config.as_ref()?.camera || self.material_visibility_active() != Some(true) {
            return None;
        }
        let arena = self.arena.as_ref()?;
        let (indices, delta) = arena.shading()?;
        let stream = self.stream.lock().unwrap();
        let roster = &stream.kit;
        if stream.parked || roster.dirty || !roster.catalog.enabled() {
            return None;
        }
        let serial = stream.stats.submitted_serial.checked_add(1)?;
        let mut result = Vec::with_capacity(BANKS);
        for (bank, &active) in roster.active.iter().enumerate() {
            let Some(object) = active else { continue };
            let candidate = &roster.candidates.get(&object)?.1;
            if !matches!(candidate.kind, ObjectKind::Kit | ObjectKind::Building) {
                continue;
            }
            let clusters = &candidate.mesh.clusters;
            let source_count = clusters.iter().filter(|c| c.parent == 0)
                .try_fold(0u32, |n, c| n.checked_add(c.original_count()))?;
            let shaded_first = arena.kit_output(bank).checked_add(delta)?;
            let end = shaded_first.checked_add(source_count)?;
            if !roster.current(bank, serial) || roster.born[bank] == 0
                || clusters.len() > self.bank_clusters || source_count == 0
                || source_count > arena.kit_stride() || u64::from(end) * 4 > indices.size()
            {
                return None;
            }
            let base = u32::try_from(self.static_clusters + bank * self.bank_clusters).ok()?;
            result.push(ShadedBank {
                bank, object, kind: candidate.kind as u32, born: roster.born[bank], serial,
                clusters: base..base.checked_add(u32::try_from(clusters.len()).ok()?)?,
                source_limit: arena.output(), source_count, shaded_first,
            });
        }
        Some(result)
    }

    /// Snapshot the frame and its active banks under one lock. Only visit the
    /// fixed bank slots and a small rejection sample, never the city roster.
    pub fn gameplay_coverage(&self) -> (super::ClusterStats, serde_json::Value) {
        use serde_json::json;
        let stream = self.stream.lock().unwrap();
        let s = stream.stats;
        if stream.parked {
            return (s, json!({ "parked": true }));
        }
        let r = &stream.kit;
        let mut active = Vec::new();
        let mut models = BTreeSet::new();
        let mut missing = 0;
        let mut registered = 0;
        let mut secondary = 0;
        let mut by_kind = [0usize; 4];
        for (bank, slot) in r.active.iter().enumerate() {
            let Some(id) = *slot else { continue };
            let (owner, c) = &r.candidates[&id];
            by_kind[bank_class(c.kind)] += 1;
            let asset = r.catalog.registered_asset(id, *owner);
            registered += usize::from(asset.is_some());
            let ray = if c.kind == ObjectKind::Model {
                let triangles = r.catalog.ray_triangles(*owner);
                if models.insert(*owner) && triangles.is_none() {
                    missing += 1;
                }
                triangles
            } else {
                None
            };
            secondary += r.secondary_leaves[bank];
            let first = self.static_pages + bank * self.bank_pages;
            let pages = c.mesh.pages.len();
            let resident = stream.residency.slots()[first..].iter().take(pages)
                .filter(|&&slot| slot != MISSING).count();
            active.push(json!({
                "bank": bank, "object": id, "source": format!("{:?}", c.kind),
                "owner": owner, "first_serial": r.born[bank], "registered": asset.is_some(),
                "asset": asset.map(|p| json!({
                    "object":format!("{:016x}",p.key.object), "part":p.key.part,
                    "original_material":p.original_material, "resolved_material":p.resolved_material,
                })),
                "pages": pages, "resident_pages": resident,
                "secondary_view_leaves": r.secondary_leaves[bank],
                "ray_model_triangles": ray,
            }));
        }
        let diagnostics = self.diagnostics.load(std::sync::atomic::Ordering::Relaxed);
        let rejected: Vec<_> = stream.rejected.iter().take(if diagnostics { 8 } else { 0 })
            .map(|x| json!({"cluster":x.cluster_id, "object":x.object_id, "reason":x.reason}))
            .collect();
        let frame = json!({
            "submitted_serial":s.submitted_serial, "consumed_serial":s.consumed_serial,
            "missed_copies":s.missed_copies, "visible":s.visible, "fine":s.fine, "coarse":s.coarse,
            "groups_drawn":s.groups_drawn, "groups_refined":s.groups_refined,
            "kit_visible":s.kit_visible, "kit_fine":s.kit_fine, "kit_triangles":s.kit_triangles,
            "kit_switches":s.kit_switches, "diagnostics":diagnostics,
            "rejected_count":diagnostics.then_some(stream.rejected.len()), "rejected":rejected,
        });
        (s, json!({
            "parked": false, "frame":frame, "camera":r.catalog.enabled(),
            "camera_fallback":self.camera_fallback, "model_pages_enabled":self.model_pages_enabled(),
            "resident_sources":r.catalog.len(), "bank_capacity":if self.kit_config.is_some() { BANKS } else { 0 },
            "active_banks":{"kit":by_kind[0], "model":by_kind[1], "landmark":by_kind[2], "building":by_kind[3]},
            "registered_banks":registered, "secondary_view_banks":self.secondary_views.get().is_some(),
            "secondary_view_leaves":secondary, "active_model_owners":models.len(),
            "active_models_without_ray_export":missing, "ray_models":r.catalog.ray_stats(),
            "active":active,
        }))
    }

    /// Bind dynamic GPU IDs to immutable bake records for independent
    /// replay. The bank layout is fixed even while the active counts vary.
    pub fn roster(&self) -> serde_json::Value {
        self.describe_roster(&self.stream.lock().unwrap())
    }

    /// Clips can replay banks which have no complete file on disk. Record
    /// metadata once per assignment, never the vertex or index payloads.
    pub fn clip_bank_sources(
        &self,
        seen: &mut std::collections::BTreeMap<usize, (u64, u32)>,
    ) -> Option<serde_json::Value> {
        use sha2::{Digest, Sha256};
        use std::fmt::Write;
        if !self.diagnostics.load(std::sync::atomic::Ordering::Relaxed) {
            return None;
        }
        let stream = self.stream.lock().unwrap();
        if !stream.stats.shared_geometry {
            return None;
        }
        let r = &stream.kit;
        seen.retain(|&bank, _| r.active.get(bank).is_some_and(Option::is_some));
        let mut sources = Vec::new();
        for (bank, &id) in r.active.iter().enumerate() {
            let Some(id) = id else { continue };
            let key = (r.born[bank], id);
            if seen.insert(bank, key) == Some(key) {
                continue;
            }
            let (tile, parent) = &r.candidates[&id];
            let mesh = &parent.mesh;
            let raw: &[u8] = bytemuck::cast_slice(&mesh.clusters);
            let mut table = String::with_capacity(raw.len() * 2);
            for byte in raw {
                write!(&mut table, "{byte:02x}").unwrap();
            }
            let pinned = (mesh.coarse_indices.len() * 4) as u32;
            let lengths: Vec<_> = mesh.pages.iter().map(|p| (p.len() * 4) as u32).collect();
            let mut digest = Sha256::new();
            digest.update(raw);
            digest.update(pinned.to_le_bytes());
            for bytes in &lengths {
                digest.update(bytes.to_le_bytes());
            }
            sources.push(serde_json::json!({
                "bank":bank, "first_serial":key.0, "object":id, "tile":tile,
                "source":format!("{:?}", parent.kind), "clusters_le":table,
                "pinned_bytes":pinned, "page_bytes":lengths,
                "sha256":digest.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>(),
            }));
        }
        Some(serde_json::Value::Array(sources))
    }

    pub(crate) fn coverage_roster(&self) -> (serde_json::Value, Vec<CapturedBank>) {
        let stream = self.stream.lock().unwrap();
        let r = &stream.kit;
        // Early visibility was encoded before this frame's feedback() call.
        let capture_serial = stream.stats.submitted_serial.checked_add(1);
        let mut roster = self.describe_roster(&stream);
        roster["capture_serial"] = serde_json::json!(capture_serial);
        let banks = r.active.iter().enumerate().filter_map(|(bank, id)| {
            let object = (*id)?;
            let parent = &r.candidates.get(&object)?.1;
            let mesh = &parent.mesh;
            let base = self.static_pages + bank * self.bank_pages;
            let slots = stream.residency.slots().get(base..base + mesh.pages.len())?;
            if !r.catalog.enabled() || mesh.pages.len() > self.bank_pages
                || slots.iter().any(|&s| s != MISSING && s >= stream.stats.slots)
            {
                return None;
            }
            // Only source replay has no cooked vertex range.
            let exact_replay = parent.vertex_count == 0 && mesh.pages.is_empty();
            Some(CapturedBank {
                object,
                first_serial: r.born[bank],
                serial: capture_serial?,
                cluster_base: (self.static_clusters + bank * self.bank_clusters) as u32,
                exact_replay,
                exact_order: if exact_replay { ReplayOrder::capture(&mesh.coarse_indices) } else { None },
                clusters: mesh.clusters.as_slice().into(),
                slots: slots.into(),
            })
        }).collect();
        (roster, banks)
    }

    fn describe_roster(&self, stream: &Stream) -> serde_json::Value {
        use serde_json::json;
        let r = &stream.kit;
        let active: Vec<_> = r.active.iter().enumerate().filter_map(|(bank, id)| {
            let id = (*id)?;
            let (tile, parent) = &r.candidates[&id];
            let mesh = &parent.mesh;
            Some(json!({
                "bank": bank, "source": format!("{:?}", parent.kind), "tile": tile, "object": id, "first_serial": r.born[bank],
                "clusters": mesh.clusters.len(), "pages": mesh.pages.len(), "cache": mesh.cache_id,
                "kit_cook": r.catalog.kit_cook(id, *tile, parent),
                "model_cook": r.catalog.cook_status(id, *tile, parent, ObjectKind::Model),
                "secondary_view_leaves": r.secondary_leaves[bank],
                "ray_model_triangles": (parent.kind == ObjectKind::Model).then(|| r.catalog.ray_triangles(*tile)).flatten(),
                "resident_pages": stream.residency.slots()[self.static_pages + bank * self.bank_pages..]
                    .iter().take(mesh.pages.len()).filter(|&&s| s != MISSING).count(),
            }))
        }).collect();
        json!({
            "camera": r.catalog.enabled(), "resident_sources": r.catalog.len(),
            "camera_feedback_bytes": self.camera_bytes(),
            "model_pages_enabled": self.model_pages_enabled(),
            "secondary_view_banks": self.secondary_views.get().is_some(),
            "ray_models": r.catalog.ray_stats(),
            "kit_returns": r.catalog.return_stats(),
            "camera_fallback": self.camera_fallback,
            "static_objects": self.static_objects, "static_clusters": self.static_clusters,
            "static_pages": self.static_pages, "static_cache": self.static_cache,
            "banks": if self.kit_config.is_some() { BANKS } else { 0 },
            "active": active, "sample_stride": self.sample_stride,
            "bank_clusters": self.bank_clusters, "bank_pages": self.bank_pages,
            "cluster_capacity": self.cluster_count, "page_capacity": self.page_count,
        })
    }

    #[cfg(test)]
    pub(crate) fn offer_kit(&self, tile: u32, base: u32, count: u32, candidates: Vec<Candidate>) {
        self.offer_upload(
            tile,
            base,
            count,
            Upload {
                candidates,
                ..Default::default()
            },
        );
    }

    pub(crate) fn offer_upload(&self, tile: u32, base: u32, count: u32, upload: Upload) {
        if self.kit_config.is_none() || u64::from(base) + u64::from(count) > self.object_count {
            return;
        }
        let mut stream = self.stream.lock().unwrap();
        let first = stream.stats.submitted_serial + 1;
        let r = &mut stream.kit;
        if let Some(dynamic) = self.raster.as_ref().and_then(|r| r.dynamic()) {
            let limit = self.arena.as_ref().map_or(WORDS as u32, |a| a.kit_stride());
            for (offset, source) in upload.sources {
                if offset < count && source.draw_count() <= limit && source.opaque(|m| dynamic.opaque(m)) {
                    r.catalog.register(base + offset, tile, first, Some(source));
                }
            }
        }
        for c in upload.candidates {
            if c.object >= count
                || self
                    .raster
                    .as_ref()
                    .and_then(|r| r.dynamic())
                    .is_some_and(|d| {
                        let limit = self.arena.as_ref().map_or(WORDS as u32, |a| a.kit_stride());
                        !d.accepts(&c)
                            || c.mesh.clusters.iter().filter(|c| c.parent == 0)
                                .map(Cluster::original_count).sum::<u32>() > limit
                    })
            {
                if c.object < count && c.kind == ObjectKind::Kit {
                    let limit = self.arena.as_ref().map_or(WORDS as u32, |a| a.kit_stride());
                    r.catalog.rejected(base + c.object, tile, first, &c, limit);
                }
                continue;
            }
            let id = base + c.object;
            if r.catalog.enabled() {
                r.catalog.register(id, tile, first, None);
            }
            r.offer(id, tile, c);
        }
    }

    #[cfg(test)]
    pub(crate) fn remove_kit(&self, queue: &wgpu::Queue, tile: u32) {
        if self.kit_config.is_none() {
            return;
        }
        let mut s = self.stream.lock().unwrap();
        s.kit.catalog.remove_tile(tile);
        for (bank, active) in s.kit.active.into_iter().enumerate() {
            if active.is_some_and(|id| {
                let (owner, c) = &s.kit.candidates[&id];
                *owner == tile && c.kind == ObjectKind::Kit
            }) {
                self.detach(queue, &mut s, bank);
            }
        }
        s.kit
            .candidates
            .retain(|_, (owner, c)| c.kind != ObjectKind::Kit || *owner != tile);
    }

    fn count_tiles(s: &Stream) -> u32 {
        let mut tiles = [0u32; BANKS];
        let mut n = 0;
        for id in s.kit.active.iter().flatten() {
            let (tile, c) = &s.kit.candidates[id];
            if c.kind != ObjectKind::Kit {
                continue;
            }
            let tile = *tile;
            if !tiles[..n].contains(&tile) {
                tiles[n] = tile;
                n += 1;
            }
        }
        n as u32
    }

    fn detach(&self, queue: &wgpu::Queue, s: &mut Stream, bank: usize) {
        let Some(id) = s.kit.active[bank].take() else {
            return;
        };
        s.kit.dirty = true;
        if std::mem::take(&mut s.kit.secondary_leaves[bank]) != 0
            && let Some(views) = self.secondary_views.get()
        {
            // Invalidate the old scene ID before reusing the bank's leaf span.
            queue.write_buffer(views, (u64::from(id) + 1) * 16, &[0; 16]);
        }
        let candidate = &s.kit.candidates[&id].1;
        let kit = candidate.kind == ObjectKind::Kit;
        let mesh = &candidate.mesh;
        let page = self.static_pages + bank * self.bank_pages;
        let cluster = self.static_clusters + bank * self.bank_clusters;
        // Clear metadata too: the object arena may recycle this ID before
        // another building is assigned to this particular bank.
        queue.write_buffer(&self.routes, u64::from(id) * 4, bytemuck::bytes_of(&0u32));
        queue.write_buffer(
            &self.metadata,
            (cluster * size_of::<Cluster>()) as u64,
            bytemuck::cast_slice(&[Cluster::zeroed(); CLUSTERS + GROUPS][..self.bank_clusters]),
        );
        let removed = s.residency.invalidate(page..page + self.bank_pages);
        queue.write_buffer(
            &self.slots,
            (page * 4) as u64,
            bytemuck::cast_slice(&[MISSING; PAGES + GROUPS][..self.bank_pages]),
        );
        for p in &mut s.pages[page..page + self.bank_pages] {
            p.clear();
        }
        if !mesh.packets.is_empty() {
            s.stats.pinned_vertex_bytes -=
                (mesh.packets[0].vertices.len() * size_of::<Vertex>()) as u64;
            for v in &mut s.vertices[page..page + self.bank_pages] {
                v.clear();
            }
        }
        s.stats.resident_pages -= removed;
        s.stats.evicted_pages += u64::from(removed);
        s.stats.objects -= 1;
        s.stats.kit_objects -= u32::from(kit);
        s.stats.clusters -= mesh.clusters.len() as u32;
        s.stats.pages -= mesh.pages.len() as u32;
        s.stats.kit_tiles = Self::count_tiles(s);
    }

    pub(super) fn advance_kit(&self, queue: &wgpu::Queue, cam: &Camera) {
        let mut s = self.stream.lock().unwrap();
        s.kit.view(cam);
        s.kit.rediscover();
        if let Some((bank, id)) = s.kit.next() {
            self.admit(queue, &mut s, bank, id);
        }
        self.publish_kit_routes(queue, &mut s);
    }

    fn publish_kit_routes(&self, queue: &wgpu::Queue, s: &mut Stream) {
        if std::mem::take(&mut s.kit.dirty)
            && let (Some(raster), Some(shading)) = (&self.raster, &self.shading)
        {
            let active = s.kit.active.iter().enumerate().filter_map(|(bank, id)| {
                let id = (*id)?;
                Some((bank, id, &s.kit.candidates[&id].1))
            });
            raster.publish(
                queue,
                shading,
                self.static_clusters,
                self.bank_clusters,
                active,
            );
        }
    }

    /// Diagnostic opt-in for a matched fixed-camera lab capture only.
    /// Caller must be between submitted frames, with its usual device turn.
    /// This reallocates dynamic banks through their ordinary admission path;
    /// it is deliberately not a zero-cost history reset.
    pub fn lab_cold_camera_banks(&self, queue: &wgpu::Queue) -> Option<serde_json::Value> {
        if !self.lab_cold_camera_enabled() {
            return None;
        }
        {
            let s = self.stream.lock().unwrap();
            if s.parked || s.kit.camera_feedback_serial().is_none() {
                return None;
            }
        }
        Some(self.cold_camera_banks(queue))
    }

    /// End the diagnostic camera epoch before restoring the held scene. Keep
    /// the working banks and cooked return cache, as the ordinary lab does;
    /// the first live feedback belongs only to the restored camera.
    pub fn lab_finish_cold_camera_banks(&self) -> bool {
        if !self.lab_cold_camera_enabled() {
            return false;
        }
        let mut s = self.stream.lock().unwrap();
        Self::retire_camera_feedback(&mut s);
        true
    }

    fn lab_cold_camera_enabled(&self) -> bool {
        crate::lab::enabled()
            && crate::lab::toggle_bool("shot_cold_camera_banks", false)
            && self.diagnostics.load(std::sync::atomic::Ordering::Relaxed)
            && self.kit_config.as_ref().is_some_and(|k| k.camera)
            && self.shading.is_some()
            && self.raster.as_ref().and_then(|r| r.dynamic()).is_some()
    }

    /// Consume the actual frame's camera feedback before advancing the next
    /// capture frame. A failed join is an inconclusive trial. The existing
    /// capture helper can wait or recover a staging copy; account for that in
    /// the diagnostic's wall/GPU cost, not in ordinary gameplay benchmarks.
    pub fn lab_cold_camera_feedback(&self, ctx: &crate::GpuContext, previous: u64) -> Option<serde_json::Value> {
        if !self.lab_cold_camera_enabled() {
            return None;
        }
        self.capture_feedback(ctx);
        let s = self.stream.lock().unwrap();
        let f = &s.stats;
        let catalog_serial = s.kit.camera_feedback_serial();
        let route = f.accepted_camera_route(f.submitted_serial);
        Some(serde_json::json!({
            "previous": previous, "submitted": f.submitted_serial, "consumed": f.consumed_serial,
            "catalog_serial": catalog_serial,
            "source_shading_active": route.map(|r| r.shading_active),
            "source_traversal": route.map(|r| r.traversal),
            "source_packed": route.map(|r| r.packed),
            "retired_through": f.retired_through, "missed_copies_total": f.missed_copies,
            "valid": !s.parked && previous.checked_add(1) == Some(f.submitted_serial)
                && f.consumed_serial == f.submitted_serial
                && catalog_serial == Some(f.submitted_serial)
                && route.is_some_and(|r| r.shading_active)
                && f.retired_through < f.submitted_serial,
        }))
    }

    pub(super) fn cold_camera_banks(&self, queue: &wgpu::Queue) -> serde_json::Value {
        let mut s = self.stream.lock().unwrap();
        let static_resident = s.residency.slots()[..self.static_pages].iter()
            .filter(|&&slot| slot != MISSING).count();
        let resident_before = s.stats.resident_pages;
        let detached = s.kit.active.iter().flatten().count();
        Self::retire_camera_feedback(&mut s);
        for bank in 0..BANKS {
            self.detach(queue, &mut s, bank);
        }
        let retired = s.stats.retired_through;
        let forgotten = s.kit.cold_capture_discovery(retired);
        self.publish_kit_routes(queue, &mut s);
        let static_after = s.residency.slots()[..self.static_pages].iter()
            .filter(|&&slot| slot != MISSING).count();
        // Retain the bounded worker-cooked shortlist and the kit-return cache:
        // a synthesized source replay is not necessarily the same quality.
        // Exact static camera offers can always be discovered again from the
        // scene after a new visibility vote.
        let retained: Vec<_> = s.kit.candidates.iter().map(|(&id, (owner, c))| {
            serde_json::json!({
                "id": id, "owner": owner, "kind": c.kind as u32,
                "coarse_indices": c.mesh.coarse_indices.len(), "clusters": c.mesh.clusters.len(),
                "pages": c.mesh.pages.len(),
            })
        }).collect();
        serde_json::json!({
            "schema": "nanite-camera-bank-cold-v1", "detached_banks": detached,
            "active_banks": s.kit.active.iter().flatten().count(),
            "forgotten_static_offers": forgotten, "retained_cooked_offers": retained,
            "kit_returns": s.kit.catalog.return_stats(),
            "pinned_sources": s.kit.pinned.len(), "static_objects": self.static_objects,
            "static_pages": self.static_pages, "static_resident_before": static_resident,
            "static_resident_after": static_after,
            "resident_pages_before": resident_before, "resident_pages_after": s.stats.resident_pages,
            "retired_through": retired, "consumed_serial": s.stats.consumed_serial,
            "submitted_serial": s.stats.submitted_serial,
        })
    }

    fn admit(&self, queue: &wgpu::Queue, s: &mut Stream, bank: usize, id: u32) {
        self.detach(queue, s, bank);
        s.kit.dirty = true;
        let kit = s.kit.candidates[&id].1.kind == ObjectKind::Kit;
        let mesh = s.kit.candidates[&id].1.mesh.clone();
        let cluster = self.static_clusters + bank * self.bank_clusters;
        let page = self.static_pages + bank * self.bank_pages;
        let first = self.static_indices + bank * WORDS;
        let mut data = [Cluster::zeroed(); CLUSTERS + GROUPS];
        for (i, &c) in mesh.clusters.iter().enumerate() {
            let mut patch = c;
            patch.object_id = id;
            if patch.parent == 0 {
                patch.coarse_first += first as u32;
            } else {
                patch.parent += cluster as u32;
            }
            if patch.page != MISSING {
                patch.page += page as u32;
            }
            data[i] = patch;
            let stride = self.sample_stride as usize;
            if (cluster + i) % stride == 0 {
                let sample: &mut ClusterSample = &mut s.samples[(cluster + i) / stride];
                sample.object_id = id;
                sample.min = patch.min;
                sample.max = patch.max;
            }
        }
        // Publish the route only after the entire fallback is available.
        if let Some(a) = &self.arena
            && !a.shared()
        {
            let root = &mesh.packets[0];
            for (i, src) in mesh.packets[1..].iter().enumerate() {
                s.pages[page + i].clone_from(&src.indices);
                s.vertices[page + i].clone_from(&src.vertices);
            }
            s.stats.pinned_vertex_bytes += a.upload(
                queue,
                &self.indices,
                (first * 4) as u64,
                a.bank(bank),
                &root.vertices,
                &root.indices,
            );
        } else {
            for (i, src) in mesh.pages.iter().enumerate() {
                s.pages[page + i].clone_from(src);
            }
            queue.write_buffer(
                &self.indices,
                (first * 4) as u64,
                bytemuck::cast_slice(&mesh.coarse_indices),
            );
        }
        if let Some(a) = &self.arena {
            queue.write_buffer(
                &self.routes,
                (self.object_count + u64::from(id)) * 4,
                bytemuck::bytes_of(&a.kit_output(bank)),
            );
        }
        queue.write_buffer(
            &self.metadata,
            (cluster * size_of::<Cluster>()) as u64,
            bytemuck::cast_slice(&data[..self.bank_clusters]),
        );
        if let Some(views) = self.secondary_views.get()
            && let Some(range) = s.kit.catalog.model_range(id, s.kit.candidates[&id].0)
        {
            s.kit.secondary_leaves[bank] = crate::cluster_geometry::shared::views::publish(
                queue, views, bank, id, range, &mesh,
            ).unwrap_or(0);
        }
        queue.write_buffer(&self.routes, u64::from(id) * 4, bytemuck::bytes_of(&1u32));
        let serial = s.stats.submitted_serial + 1;
        s.kit.activate(bank, id, serial);
        if kit {
            s.stats.kit_coarse_bytes += (mesh.coarse_indices.len() * 4) as u64;
            s.stats.kit_cache_hits += u64::from(mesh.cache_hit);
            s.stats.kit_switches += 1;
        }
        s.stats.objects += 1;
        s.stats.kit_objects += u32::from(kit);
        s.stats.clusters += mesh.clusters.len() as u32;
        s.stats.pages += mesh.pages.len() as u32;
        s.stats.kit_tiles = Self::count_tiles(&s);
    }
}

#[cfg(test)]
#[test]
fn camera_palette_preserves_interleaved_source_faces_and_rejects_mixed_triangles() {
    let mut vertices = Vec::new();
    let mut indices = Vec::new();
    for i in 0..600 {
        let x = (i % 20) as f32;
        let y = (i / 20) as f32;
        for pos in [[x, y, 0.], [x + 0.7, y, 0.], [x, y + 0.5, 0.]] {
            indices.push(vertices.len() as u32);
            vertices.push(Vertex {
                pos,
                color: (2 + (i % 2) * 5) << 24,
                normal: 0,
            });
        }
    }
    let object = GpuObject::new(
        ObjectKind::Kit,
        [0.; 3],
        [20., 30., 0.],
        0,
        indices.len() as u32,
        0,
    );
    let config = KitConfig {
        camera: true,
        cache_dir: None,
        storage: crate::cluster_geometry::Storage::Shared,
    };
    let mesh = cook_kit_cached(&vertices, &indices, object, &config).unwrap();
    let materials = palette_materials(&mesh, &vertices, &indices, 800).unwrap();
    assert_eq!(
        materials.iter().copied().collect::<BTreeSet<_>>(),
        BTreeSet::from([802, 807])
    );
    let mut faces = Vec::new();
    for (c, &m) in mesh.clusters.iter().zip(&materials) {
        if c.children == 0 {
            for &offset in crate::cluster_geometry::shared::faces(&mesh, c) {
                assert_eq!(m, 802 + (offset / 3 % 2) * 5);
                faces.push(offset);
            }
        }
    }
    faces.sort_unstable();
    assert_eq!(faces, (0..1800).step_by(3).collect::<Vec<_>>());
    vertices[2].color = 7 << 24;
    assert!(palette_materials(&mesh, &vertices, &indices, 800).is_none());
}

#[cfg(test)]
#[test]
fn camera_banks_retain_relative_offsets_and_never_admit_a_pinned_parent_twice() {
    let mut object = GpuObject::new(ObjectKind::Model, [0.; 3], [1.; 3], 701, 3 * 257, -48);
    object.material = 90;
    let candidate = exact(14, ObjectKind::Model, &object).unwrap();
    assert_eq!(candidate.materials, [90; 3]);
    assert_eq!(
        candidate
            .mesh
            .clusters
            .iter()
            .map(|c| (c.coarse_first, c.coarse_count))
            .collect::<Vec<_>>(),
        [(0, 384), (128, 384), (256, 3)]
    );
    assert_eq!(
        candidate.mesh.coarse_indices,
        (0..object.index_count).step_by(3).collect::<Vec<_>>()
    );
    let mut roster = Roster::new(&[14]);
    roster.offer(14, 0, candidate);
    assert_eq!(roster.next(), None);
    roster.offer(15, 0, exact(15, ObjectKind::Model, &object).unwrap());
    assert_eq!(roster.next(), Some((0, 15)));
    object.index_count = WORDS as u32 + 3;
    assert!(exact(16, ObjectKind::Model, &object).is_none());
    object.index_count = 12;
    object.kind |= crate::scene::BLEND_BIT;
    assert!(exact(16, ObjectKind::Model, &object).is_none());
}

#[cfg(test)]
#[test]
fn camera_kit_admission_follows_the_authored_lens_and_requires_a_vote() {
    let mut plain = Camera::new(Vec3::ZERO, 0., 0., 16. / 9.);
    plain.fov_y_deg = 90.;
    let shifted = Camera { jitter: [0.12, -0.08], ..plain };
    // At 80 m, each box is inside just one lens. Both fit the wider
    // count guard. The cropped box is nearer and wins if admitted.
    let centers = [
        Vec3::new(-85. * plain.aspect, 83., -80.),
        Vec3::new(77. * plain.aspect, -77., -80.),
    ];
    let mut roster = Roster::with_camera(&[], 1);
    let mut legacy = Roster::new(&[]);
    let wide = crate::camera::frustum_planes(crate::bounds::ViewKey::widened(&shifted).view_proj());
    for (i, center) in centers.into_iter().enumerate() {
        let id = i as u32;
        let min = center - Vec3::ONE;
        let max = center + Vec3::ONE;
        assert!(crate::camera::aabb_visible(&wide, min, max));
        let part = || Candidate {
            object: id, kind: ObjectKind::Kit, materials: Vec::new(),
            vertex_start: 0, vertex_count: 0, min, max, mesh: Arc::new(Cooked::default()),
        };
        roster.catalog.register(id, 7, 1, None);
        roster.offer(id, 7, part());
        legacy.offer(id, 7, part());
    }
    legacy.view(&shifted);
    assert_eq!(legacy.next(), Some((0, 1)), "non-camera priority stays centred");
    roster.view(&shifted);
    roster.feedback(1, &[0b10]);
    assert_eq!(roster.next(), None, "a vote from the old crop cannot fill the bank");
    roster.feedback(2, &[0b11]);
    for (cam, expected) in [(&plain, 1u32), (&shifted, 0), (&plain, 1)] {
        for sign in [-1., 1.] {
            let frame = crate::FrameCameras::new(cam, [sign / 1920., -sign / 1080.]);
            for (i, center) in centers.iter().enumerate() {
                let p = frame.sampled.view_proj().project_point3(*center);
                let inside = p.x.abs() < 1. && p.y.abs() < 1. && (0.0..=1.0).contains(&p.z);
                assert_eq!(inside, i as u32 == expected);
            }
            roster.view(frame.source);
            assert_eq!(roster.next(), Some((0, expected)));
        }
    }
}

#[cfg(test)]
#[test]
fn view_prioritizes_a_small_visible_frontage_and_keeps_it_stable() {
    let view = crate::view_detail::ViewCone {
        eye: Vec3::ZERO,
        yaw: 0.,
        pitch: 0.,
        left: 1.4,
        right: 1.4,
        up: 1.,
        down: 1.,
        half_h: 0.6,
        blind: false,
        t: 0.,
        hold_s: 1.,
    };
    let make = |x, z| {
        let min = Vec3::new(x, -1., z);
        Candidate {
            object: 0,
            materials: Vec::new(),
            kind: ObjectKind::Kit,
            vertex_start: 0,
            vertex_count: 0,
            min,
            max: min + Vec3::splat(2.),
            mesh: Arc::new(Cooked::default()),
        }
    };
    let near_side = make(7., -4.);
    let behind = make(0., 1.);
    let street = make(-1., -40.);
    let key = |c: &Candidate, triangles| {
        (
            priority(Some(&view), c.min, c.max),
            std::cmp::Reverse(triangles),
        )
    };
    assert!(key(&street, 300) < key(&near_side, 15000));
    assert!(key(&street, 300) < key(&behind, 15000));
    assert_eq!(
        priority(None, street.min, street.max),
        priority(None, behind.min, behind.max)
    );
    let mut r = Roster::default();
    r.planes = crate::camera::frustum_planes(Camera::new(view.eye, 0., 0., 1.).view_proj());
    for i in 0..BANKS {
        r.active[i] = Some(i as u32);
        r.candidates.insert(i as u32, (1, make(-1., -39.)));
    }
    r.candidates.insert(99, (1, street));
    assert!(
        r.next().is_none(),
        "similar distance must not churn a full roster"
    );
    r.candidates.insert(0, (1, near_side));
    assert_eq!(
        r.next(),
        Some((0, 99)),
        "offscreen bank should release first"
    );
    r.active[0] = Some(99);
    assert!(r.next().is_none());
}

#[cfg(test)]
#[test]
fn dense_blocks_keep_source_ranges_and_every_patch_boundary() {
    check_dense_blocks(false);
}

#[cfg(test)]
#[test]
fn virtual_geometry_keeps_dense_tile_boundaries_and_rebases_streamed_corners() {
    check_dense_blocks(true);
}

#[cfg(test)]
fn check_dense_blocks(virtual_geometry: bool) {
    use crate::{
        authored::MaterialTable,
        kit::{CookContext, KitSet, load_pack},
    };
    use eo_assets::kit::KitLibrary;
    use eo_kit::city::KitCity;
    use std::collections::HashSet;
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let mut excluded: HashSet<String> = eo_assets::load_blender_buildings(&paths.repo_root)
        .unwrap()
        .iter()
        .map(|b| b.record_key().to_string())
        .collect();
    for id in eo_kit::city::load_exclusions() {
        excluded.insert(id.trim_start_matches("sf-building-").to_owned());
    }
    let set = Arc::new(KitSet::prepare(
        &city,
        &elev,
        &excluded,
        0,
        &mut MaterialTable::new(),
        &KitLibrary::load().unwrap(),
    ));
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let ctx = CookContext {
        city: Arc::new(KitCity::build(
            &city,
            &tenancy,
            &eo_kit::city::load_exclusions(),
        )),
        set: set.clone(),
        cache_dir: None,
        inputs_key: String::new(),
    };
    let geo = eo_data::geo::GeoFrame::of_city(&city.meta);
    let cache = std::env::temp_dir().join(format!(
        "eo-dense-kit-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let config = KitConfig {
        camera: false,
        cache_dir: Some(cache.clone()),
        storage: if virtual_geometry {
            crate::cluster_geometry::Storage::Packets
        } else {
            crate::cluster_geometry::Storage::Indices
        },
    };
    for (name, lat, lon) in [
        ("Sacramento", 37.794584, -122.397095),
        ("Grant", 37.79296735, -122.40609),
    ] {
        let [x, z] = geo.plan_xz(lat, lon);
        let pos = Vec3::new(x as f32, 0., z as f32);
        let mut groups = 0;
        let mut tiles = (0..set.tiles.len()).collect::<Vec<_>>();
        tiles.sort_unstable_by_key(|&i| (set.tile_distance(i, pos).to_bits(), i));
        let (mut parents, mut patches, mut pages, mut before, mut after) = (0, 0, 0, 0, 0);
        for tile in tiles.into_iter().take(4) {
            let mut a = load_pack(&ctx, tile as u32, RUNG_NEAR)
                .into_upload_for_glass(Some(&set.palette_glass));
            let indices: &[u32] = bytemuck::cast_slice(&a.ibytes);
            let vertices: &[Vertex] = bytemuck::cast_slice(&a.vbytes);
            let mut sources = BTreeMap::new();
            let mut owner = 0;
            for (bi, b) in a.pack.buildings.iter().enumerate() {
                let g = a.opaque_glass_counts[bi];
                let n = b.index_count - b.tier_a_index_count - g;
                if n > 0 {
                    sources.insert(owner, (b, &indices[b.index_start as usize..][..n as usize]));
                    owner += 1;
                }
                if g > 0 {
                    owner += 1;
                }
                owner += b.clear_objects();
            }
            let cold_start = std::time::Instant::now();
            let cold = prepare(&a, &config, None);
            let cold_ms = cold_start.elapsed().as_secs_f64() * 1000.;
            let warm_start = std::time::Instant::now();
            let mut warm = prepare(&a, &config, None);
            let warm_ms = warm_start.elapsed().as_secs_f64() * 1000.;
            eprintln!(
                "{name} tile {tile} {} records, {} offered, {cold_ms:.2}ms cold {warm_ms:.2}ms warm",
                a.pack.buildings.len(),
                cold.len()
            );
            assert_eq!(cold.len(), warm.len());
            for (first, candidate) in cold.iter().zip(&warm) {
                let mesh = &candidate.mesh;
                assert!(mesh.cache_hit);
                assert_eq!(first.object, candidate.object);
                assert_eq!(first.mesh.coarse_indices, mesh.coarse_indices);
                let (b, original) = sources[&candidate.object];
                assert_eq!(b.door_count, 0);
                let verts = &vertices[b.vertex_start as usize..][..b.vertex_count as usize];
                let local = |i: u32| {
                    if i < b.vertex_count {
                        verts[i as usize]
                    } else {
                        mesh.extra_vertices[(i - b.vertex_count) as usize]
                    }
                };
                let boundary = |indices: &[u32], split: bool| {
                    let key = |i: u32| {
                        let mut v = local(i);
                        if !split && v.normal >> 24 == 0 {
                            v.normal = 0;
                        }
                        bytemuck::cast::<Vertex, [u32; 5]>(v)
                    };
                    let mut edges = BTreeMap::new();
                    for t in indices.chunks_exact(3) {
                        for k in 0..3 {
                            let a = key(t[k]);
                            let b = key(t[(k + 1) % 3]);
                            if a != b {
                                *edges.entry((a.min(b), a.max(b))).or_insert(0i32) +=
                                    if a < b { 1 } else { -1 };
                            }
                        }
                    }
                    edges.retain(|_, n| *n != 0);
                    edges
                };
                // The immutable variant must preserve even split-normal
                // boundaries. Worker variants must preserve all outer and
                // material boundaries plus the attributes of every corner.
                let parent =
                    GpuObject::new(ObjectKind::Kit, b.min, b.max, 0, original.len() as u32, 0);
                let old = crate::cluster_geometry::cook(verts, original, &[parent], &[0]).unwrap();
                for c in &old.clusters {
                    if c.page != MISSING {
                        let coarse = &old.coarse_indices[c.coarse_first as usize..]
                            [..c.coarse_count as usize];
                        let fine = &old.pages[c.page as usize][c.fine_first as usize..]
                            [..c.fine_count as usize];
                        assert_eq!(boundary(fine, true), boundary(coarse, true));
                    }
                }
                let mut restored: Vec<[u32; 3]> = Vec::new();
                for c in &mesh.clusters {
                    let base = if c.parent == 0 {
                        &mesh.coarse_indices
                    } else {
                        let parent = &mesh.clusters[c.parent as usize - 1];
                        &mesh.pages[parent.page as usize]
                    };
                    let coarse = &base[c.coarse_first as usize..][..c.coarse_count as usize];
                    let fine = if c.page == MISSING {
                        coarse
                    } else {
                        let fine = &mesh.pages[c.page as usize][c.fine_first as usize..]
                            [..c.fine_count as usize];
                        assert_eq!(boundary(fine, false), boundary(coarse, false));
                        for &index in coarse {
                            let dst = local(index);
                            assert!(fine.iter().any(|&i| {
                                let src = local(i);
                                src.color == dst.color
                                    && src.normal == dst.normal
                                    && Vec3::from(src.pos).distance(dst.pos.into()) <= c.error_m
                            }));
                        }
                        fine
                    };
                    if c.children == 0 {
                        restored.extend(fine.chunks_exact(3).map(|t| [t[0], t[1], t[2]]));
                    } else {
                        groups += 1;
                        assert!(virtual_geometry && coarse.len() < fine.len());
                    }
                }
                let mut full: Vec<_> = original
                    .chunks_exact(3)
                    .map(|t| [t[0], t[1], t[2]])
                    .collect();
                full.sort_unstable();
                restored.sort_unstable();
                assert_eq!(restored, full);
                parents += 1;
                patches += mesh.clusters.len();
                pages += mesh.pages.len();
                before += original.len() / 3;
                after += mesh.coarse_indices.len() / 3;
            }
            let mut shared = if virtual_geometry {
                let cfg = KitConfig {
                    camera: false,
                    storage: crate::cluster_geometry::Storage::Shared,
                    cache_dir: config.cache_dir.clone(),
                };
                let built = prepare(&a, &cfg, None);
                let cached = prepare(&a, &cfg, None);
                assert_eq!(built.len(), cold.len());
                assert_eq!(cached.len(), cold.len());
                assert!(cached.iter().all(|c| c.mesh.cache_hit && c.mesh.shared));
                cached
            } else {
                Vec::new()
            };
            let exact: BTreeMap<_, _> = shared
                .iter()
                .map(|c| (c.object, sources[&c.object].1.to_vec()))
                .collect();
            let old = a.vbytes.clone();
            let old_indices = a.ibytes.clone();
            pack_corners(&mut a, &mut warm);
            assert_eq!(old_indices, a.ibytes);
            assert_eq!(old, &a.vbytes[..old.len()]);
            let arena: &[Vertex] = bytemuck::cast_slice(&a.vbytes);
            assert_eq!(arena.len(), a.nv as usize);
            assert!(a.vbytes.len() - old.len() <= PER_TILE * 2048 * size_of::<Vertex>());
            for (original, live) in cold.iter().zip(&warm) {
                assert!(live.mesh.extra_vertices.is_empty());
                if !virtual_geometry {
                    assert_eq!(original.mesh.pages, live.mesh.pages);
                }
                assert_eq!(original.mesh.pages.len(), live.mesh.pages.len());
                let n = original.vertex_count;
                let base = original.vertex_start as usize;
                for (&from, &to) in original
                    .mesh
                    .coarse_indices
                    .iter()
                    .chain(original.mesh.pages.iter().flatten())
                    .zip(
                        live.mesh
                            .coarse_indices
                            .iter()
                            .chain(live.mesh.pages.iter().flatten()),
                    )
                {
                    if from < n {
                        assert_eq!(from, to);
                    } else {
                        assert!(base + to as usize >= old.len() / size_of::<Vertex>());
                        assert_eq!(
                            arena[base + to as usize],
                            original.mesh.extra_vertices[(from - n) as usize]
                        );
                    }
                }
            }
            // Upload the shared cook at a different vertex offset. Its
            // simplified vertices must match and its face offsets must not move.
            pack_corners(&mut a, &mut shared);
            assert_eq!(old_indices, a.ibytes);
            let arena: &[Vertex] = bytemuck::cast_slice(&a.vbytes);
            for (packet, live) in warm.iter().zip(&shared) {
                let source = &exact[&live.object];
                assert_eq!(packet.object, live.object);
                assert_eq!(packet.mesh.clusters.len(), live.mesh.clusters.len());
                let base = live.vertex_start as usize;
                let coarse = |mesh: &Cooked, c: &Cluster| {
                    let words = if c.parent == 0 {
                        &mesh.coarse_indices
                    } else {
                        &mesh.pages[mesh.clusters[c.parent as usize - 1].page as usize]
                    };
                    words[c.coarse_first as usize..][..c.coarse_count as usize]
                        .iter()
                        .map(|&v| arena[base + v as usize])
                        .collect::<Vec<_>>()
                };
                for (p, c) in packet.mesh.clusters.iter().zip(&live.mesh.clusters) {
                    if c.page != MISSING {
                        assert_eq!(coarse(&packet.mesh, p), coarse(&live.mesh, c));
                    }
                    if c.children == 0 {
                        let faces = crate::cluster_geometry::shared::faces(&live.mesh, c);
                        let restored: Vec<_> = faces
                            .iter()
                            .flat_map(|&i| {
                                source[i as usize..][..3]
                                    .iter()
                                    .map(|&v| arena[base + v as usize])
                            })
                            .collect();
                        let reference = if p.page == MISSING {
                            coarse(&packet.mesh, p)
                        } else {
                            packet.mesh.pages[p.page as usize][p.fine_first as usize..]
                                [..p.fine_count as usize]
                                .iter()
                                .map(|&v| arena[base + v as usize])
                                .collect()
                        };
                        assert_eq!(restored, reference);
                    }
                }
            }
        }
        eprintln!(
            "{name} {parents} buildings, {patches} patches, {pages} faultable pages, {before} -> {after} triangles"
        );
        assert!(parents >= 2 && patches > parents);
        if virtual_geometry {
            assert!(groups > 0);
        }
        assert!(
            pages > 32 && before > after,
            "each district must exercise detail pressure"
        );
    }
    std::fs::remove_dir_all(cache).unwrap();
}
