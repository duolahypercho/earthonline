//! Keep a small recipe per eligible *resident* source. The camera cull
//! returns one bit per scene slot, including the ordinary draw, so dropping
//! a cooked candidate never makes a resident building undiscoverable.
use super::*;
use crate::{
    cluster_geometry::submission::moves_in_shader,
    kit::{GROUP_KIND_CLAIMED, KitSet, PackBuilding},
    scene::{LOD_ALWAYS, LOD_FAR, LOD_KIT_BOX, LOD_LANDMARK_NEAR, LOD_NEAR},
};

/// One exact source run with one owner, palette and bounds. The upload
/// itself retains all vertex, face, UV, normal and shadow data.
struct Block {
    min: [f32; 3],
    max: [f32; 3],
    count: u32,
    material: u32,
}

pub(super) struct Source {
    kind: ObjectKind,
    min: Vec3,
    max: Vec3,
    blocks: Box<[Block]>,
    // Usually empty. Interleaved palettes can require a new triangle
    // order even when the geometry uses only two materials. Store face
    // numbers so even the widest replay fits u16.
    permutation: Box<[u16]>,
}

impl Source {
    fn read(kind: ObjectKind, material: u32, vertices: &[Vertex], indices: &[u32]) -> Option<Self> {
        if !(12..=WORDS).contains(&indices.len()) || indices.len() % 3 != 0 {
            return None;
        }
        Self::ordered(kind, material, vertices, indices, None, Box::default())
    }

    fn near(b: &PackBuilding, palette: u32, vertices: &[Vertex], indices: &[u32]) -> Option<Self> {
        if !(12..=CAMERA_WORDS).contains(&indices.len()) || indices.len() % 3 != 0 {
            return None;
        }
        let door = door(b)?;
        Self::ordered(
            ObjectKind::Kit,
            palette,
            vertices,
            indices,
            door,
            Box::default(),
        )
    }

    fn ordered(
        kind: ObjectKind,
        material: u32,
        vertices: &[Vertex],
        indices: &[u32],
        door: Option<&PackBuilding>,
        permutation: Box<[u16]>,
    ) -> Option<Self> {
        let mut blocks = Vec::<Block>::new();
        let mut min = Vec3::splat(f32::INFINITY);
        let mut max = Vec3::splat(f32::NEG_INFINITY);
        let id = |v: &Vertex| {
            if kind == ObjectKind::Kit {
                material.checked_add(v.color >> 24)
            } else {
                Some(material)
            }
        };
        // The raster splits a longer exact run into 128-face slots.
        // Group pairs only for large parents, keeping the same node pool.
        let run = if indices.len() > WORDS { 2 } else { 1 };
        let limit = (run * CLUSTER_TRIANGLES * 3) as u32;
        for tri in 0..indices.len() / 3 {
            let first = 3 * permutation.get(tri).map_or(tri, |&i| usize::from(i));
            let face = &indices[first..first + 3];
            let m = id(vertices.get(face[0] as usize)?)?;
            if blocks
                .last()
                .is_none_or(|b| b.material != m || b.count >= limit)
            {
                if blocks.len() == CLUSTERS && kind == ObjectKind::Kit && permutation.is_empty() {
                    // One bounded worker retry. The face offsets stay
                    // relative to the immutable source index range.
                    const { assert!(CAMERA_WORDS / 3 <= u16::MAX as usize) };
                    let mut order = (0..(indices.len() / 3) as u16).collect::<Vec<_>>();
                    order.sort_unstable_by_key(|&i| {
                        let v = vertices.get(indices[3 * usize::from(i)] as usize);
                        (v.map(|v| v.color >> 24), i)
                    });
                    return Self::ordered(kind, material, vertices, indices, door, order.into());
                }
                if blocks.len() >= CLUSTERS + GROUPS {
                    return None;
                }
                blocks.push(Block {
                    min: [f32::INFINITY; 3],
                    max: [f32::NEG_INFINITY; 3],
                    count: 0,
                    material: m,
                });
            }
            let block = blocks.last_mut()?;
            for &index in face {
                let v = vertices.get(index as usize)?;
                let p = Vec3::from(v.pos);
                if id(v)? != m || !p.is_finite() || moves_in_shader(kind as u32, v) {
                    return None;
                }
                block.min = p.min(block.min.into()).to_array();
                block.max = p.max(block.max.into()).to_array();
                min = p.min(min);
                max = p.max(max);
            }
            // Door motion overwrites the original vertices in place.
            // The closed pose cannot cull the swing. Keep the same bounds
            // as the authoritative city draw and no leaf cone or reduction.
            if let Some(b) = door
                && face.iter().any(|&i| moving(b, i))
            {
                block.min = b.min;
                block.max = b.max;
                min = b.min.into();
                max = b.max.into();
            }
            block.count += 3;
        }
        if blocks
            .iter()
            .map(|b| b.count.div_ceil((3 * CLUSTER_TRIANGLES) as u32))
            .sum::<u32>() as usize
            > CAMERA_WORDS / (3 * CLUSTER_TRIANGLES)
        {
            return None;
        }
        Some(Self {
            kind,
            min,
            max,
            blocks: blocks.into(),
            permutation,
        })
    }

    pub(super) fn opaque(&self, opaque: impl Fn(u32) -> bool) -> bool {
        self.blocks.iter().all(|b| opaque(b.material))
    }

    pub(super) fn draw_count(&self) -> u32 {
        self.blocks.iter().map(|b| b.count).sum()
    }

    fn append(&self, mesh: &mut Cooked, start: u32) {
        let first = mesh.coarse_indices.len() as u32;
        let mut count = 0;
        for b in &self.blocks {
            mesh.clusters.push(Cluster {
                min: b.min,
                max: b.max,
                page: MISSING,
                coarse_first: first + count / 3,
                coarse_count: b.count,
                ..Cluster::zeroed()
            });
            count += b.count;
        }
        if self.permutation.is_empty() {
            mesh.coarse_indices
                .extend((start..start + count).step_by(3));
        } else {
            mesh.coarse_indices
                .extend(self.permutation.iter().map(|&i| start + 3 * u32::from(i)));
        }
    }

    fn candidate(&self, id: u32) -> Candidate {
        let mut mesh = Cooked {
            shared: true,
            object_ids: vec![0],
            ..Default::default()
        };
        self.append(&mut mesh, 0);
        Candidate {
            object: id,
            kind: self.kind,
            min: self.min,
            max: self.max,
            vertex_start: 0,
            vertex_count: 0,
            materials: self.blocks.iter().map(|b| b.material).collect(),
            mesh: Arc::new(mesh),
        }
    }
}

fn door(b: &PackBuilding) -> Option<Option<&PackBuilding>> {
    if b.door_count == 0 {
        return Some(None);
    }
    let (lo, hi) = (Vec3::from(b.min), Vec3::from(b.max));
    (b.door_first.checked_add(b.door_count)? <= b.vertex_count
        && lo.is_finite()
        && hi.is_finite()
        && lo.cmple(hi).all())
    .then_some(Some(b))
}

fn moving(b: &PackBuilding, index: u32) -> bool {
    index.wrapping_sub(b.door_first) < b.door_count
}

/// Cook the fixed prefix, then pin every remaining triangle to the same
/// scene object. The suffix can include rooms, interleaved fixed faces and
/// multiple moving ranges. All offsets remain relative to the whole draw.
pub(super) fn cook_near(
    b: &PackBuilding,
    vertices: &[Vertex],
    indices: &[u32],
    palette: u32,
    config: &KitConfig,
) -> Option<Cooked> {
    let door = door(b)?;
    let mut n = indices.len();
    if n > WORDS {
        // A replay tail needs one pinned word per face. Leave headroom
        // for material rounding, hierarchy nodes and synthesized corners.
        n = WORDS / 4;
    }
    if door.is_some()
        && let Some(first) = indices[..n].iter().position(|&i| moving(b, i))
    {
        n = first - first % 3;
    }
    let parent = GpuObject::new(ObjectKind::Kit, b.min, b.max, 0, n as u32, 0);
    let mut mesh = cook_kit_cached(vertices, &indices[..n], parent, config).ok()?;
    if mesh.object_ids != [0] || !mesh.shared {
        return None;
    }
    if n < indices.len() {
        Source::ordered(
            ObjectKind::Kit,
            palette,
            vertices,
            &indices[n..],
            door,
            Box::default(),
        )?
        .append(&mut mesh, n as u32);
    }
    Some(mesh)
}

#[derive(Default)]
pub(crate) struct Upload {
    pub(super) candidates: Vec<Candidate>,
    pub(super) sources: Vec<(u32, Source)>,
    pub(super) original_nv: u32,
}

impl Upload {
    pub(crate) fn build(
        a: &mut PackArrival,
        config: Option<&KitConfig>,
        view: Option<&crate::view_detail::ViewCone>,
        set: &KitSet,
    ) -> Self {
        let mut upload = Self {
            original_nv: a.nv,
            ..Self::default()
        };
        let Some(config) = config else { return upload };
        let eligible = |building: u32| {
            set.building_group
                .get(building as usize)
                .and_then(|&group| group.checked_sub(set.group_base))
                .and_then(|group| set.groups.get(group as usize))
                .is_some_and(|g| g.kind != GROUP_KIND_CLAIMED)
        };
        if config.camera {
            upload.sources = Self::sources(a, set.palette_base, &eligible);
            upload.sources.retain(|(_, s)| {
                s.opaque(|m| {
                    m.checked_sub(set.palette_base).is_some_and(|i| {
                        (i as usize) < set.palette.len()
                            && set.palette_glass.get(i as usize) != Some(&true)
                    })
                })
            });
            // Reserve the worker's four cooks for validated sources.
            upload.candidates = prepare_filtered(a, config, view, set.palette_base, |_, object| {
                upload
                    .sources
                    .binary_search_by_key(&object, |(id, _)| *id)
                    .is_ok()
            });
            upload.check_palette(set.palette_base, set.palette.len());
        } else {
            upload.candidates =
                prepare_filtered(a, config, view, set.palette_base, |b, _| eligible(b));
        }
        if config.storage != crate::cluster_geometry::Storage::Packets {
            pack_corners(a, &mut upload.candidates);
        }
        upload
    }

    // A globally valid material can still lie outside this kit palette.
    // Only publish a cooked range if it also has a complete replay recipe.
    fn check_palette(&mut self, base: u32, entries: usize) {
        let inside = |id: u32| {
            id.checked_sub(base)
                .is_some_and(|offset| (offset as usize) < entries)
        };
        self.sources.retain(|(_, source)| source.opaque(inside));
        self.candidates.retain(|c| {
            c.materials.iter().copied().all(inside)
                && self
                    .sources
                    .binary_search_by_key(&c.object, |(id, _)| *id)
                    .is_ok()
        });
    }

    // Match both rungs of KitRuntime::make_job *after* the glass split.
    fn sources(
        a: &PackArrival,
        palette: u32,
        eligible: impl Fn(u32) -> bool,
    ) -> Vec<(u32, Source)> {
        let (Ok(vertices), Ok(indices)) = (
            bytemuck::try_cast_slice::<u8, Vertex>(&a.vbytes),
            bytemuck::try_cast_slice::<u8, u32>(&a.ibytes),
        ) else {
            return Vec::new();
        };
        let mut result = Vec::new();
        let mut object = 0;
        for (bi, b) in a.pack.buildings.iter().enumerate() {
            let glass = a.opaque_glass_counts.get(bi).copied().unwrap_or(0);
            let count = b
                .index_count
                .saturating_sub(b.tier_a_index_count)
                .saturating_sub(glass);
            if eligible(b.building)
                && (a.pack.rung == RUNG_NEAR || b.door_count == 0)
                && count > 0
                && let Some(v) = vertices
                    .get(b.vertex_start as usize..)
                    .and_then(|v| v.get(..b.vertex_count as usize))
                && let Some(i) = indices
                    .get(b.index_start as usize..)
                    .and_then(|i| i.get(..count as usize))
                && let Some(source) = (if a.pack.rung == RUNG_NEAR {
                    Source::near(b, palette, v, i)
                } else {
                    Source::read(ObjectKind::Kit, palette, v, i)
                })
            {
                result.push((object, source));
            }
            object +=
                u32::from(count > 0) + u32::from(glass > 0) + u32::from(b.tier_a_index_count > 0);
        }
        result
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.sources.is_empty() && self.candidates.is_empty()
    }

    pub(crate) fn discard_corners(&mut self, a: &mut PackArrival) -> bool {
        if self.original_nv >= a.nv {
            return false;
        }
        a.nv = self.original_nv;
        a.vbytes.truncate(a.nv as usize * size_of::<Vertex>());
        self.candidates.clear();
        true
    }
}

struct Resident {
    owner: u32,
    first_serial: u64,
    source: Option<Source>,
}

#[derive(Default)]
pub(super) struct Catalog {
    // Object IDs live only as long as the allocator's range. Records
    // are at most 176 x 32 bytes per source, plus at most 32,768 u16
    // face numbers for an interleaved kit palette.
    resident: BTreeMap<u32, Resident>,
    pending: BTreeMap<u32, Vec<(u32, Source)>>,
    bits: Vec<u32>,
    recent: Vec<u32>,
    cursor: usize,
    serial: u64,
}

impl Catalog {
    pub(super) fn len(&self) -> usize {
        self.resident.len()
    }

    pub(super) fn enabled(&self) -> bool {
        !self.bits.is_empty()
    }

    pub(super) fn visible(&self, id: u32) -> bool {
        !self.enabled()
            || self
                .bits
                .get(id as usize / 32)
                .is_some_and(|word| word & (1 << (id % 32)) != 0)
                && self
                    .resident
                    .get(&id)
                    .is_none_or(|s| self.serial >= s.first_serial)
    }

    pub(super) fn register(
        &mut self,
        id: u32,
        owner: u32,
        first_serial: u64,
        source: Option<Source>,
    ) {
        self.resident.entry(id).or_insert(Resident {
            owner,
            first_serial,
            source,
        });
    }

    #[cfg(test)]
    pub(super) fn remove_tile(&mut self, tile: u32) {
        self.resident.retain(|_, s| {
            s.owner != tile
                || s.source
                    .as_ref()
                    .is_some_and(|s| s.kind == ObjectKind::Model)
        });
    }
}

impl Roster {
    pub(in crate::cluster_draw) fn with_camera(pinned: &[u32], words: usize) -> Self {
        let mut r = Self::new(pinned);
        r.catalog.bits.resize(words, 0);
        r
    }

    pub(in crate::cluster_draw) fn retire_camera(&mut self) {
        self.catalog.bits.fill(0);
        self.catalog.recent.clear();
    }

    pub(in crate::cluster_draw) fn feedback(&mut self, serial: u64, bits: &[u32]) {
        let catalog = &mut self.catalog;
        if serial <= catalog.serial || !catalog.enabled() || bits.len() != catalog.bits.len() {
            return;
        }
        catalog.serial = serial;
        catalog.bits.copy_from_slice(bits);
        catalog.recent.clear();
        // Cap CPU lookups even when the entire skyline fits on screen.
        // Continue at the following word next frame under pressure.
        const MAX_HITS: usize = 8192;
        for offset in 0..bits.len() {
            let at = (offset + catalog.cursor) % bits.len();
            let mut word = bits[at];
            while word != 0 {
                catalog.recent.push(at as u32 * 32 + word.trailing_zeros());
                word &= word - 1;
            }
            if catalog.recent.len() + 32 > MAX_HITS {
                catalog.cursor = (at + 1) % bits.len();
                break;
            }
        }
    }

    pub(super) fn rediscover(&mut self) {
        if self.catalog.recent.is_empty() { return; }
        let choices = self.choices();
        let nearest = self
            .catalog
            .recent
            .iter()
            .filter_map(|&id| {
                let item = self.catalog.resident.get(&id)?;
                let source = item.source.as_ref()?;
                if self.catalog.serial < item.first_serial
                    || self.pinned.contains(&id)
                    || self.candidates.contains_key(&id)
                    || !crate::camera::aabb_visible(&self.planes, source.min, source.max)
                {
                    return None;
                }
                let d = self
                    .eye
                    .distance_squared(self.eye.clamp(source.min, source.max));
                let k = bank_class(source.kind);
                choices.destination(k, (false, (1. + d).to_bits()))?;
                Some((choices.visible[k] != 0, d.to_bits(), id))
            })
            .min();
        if let Some((_, _, id)) = nearest {
            let resident = &self.catalog.resident[&id];
            let c = resident.source.as_ref().unwrap().candidate(id);
            self.offer(id, resident.owner, c);
        }
    }
}

fn static_kind(
    id: u32,
    o: &GpuObject,
    landmarks: Option<&crate::landmarks::LandmarkStatic>,
) -> Option<ObjectKind> {
    if o.kind == ObjectKind::Building as u32
        && matches!(o.lod_role, LOD_ALWAYS | LOD_KIT_BOX | LOD_FAR)
    {
        Some(ObjectKind::Building)
    } else if o.kind == ObjectKind::Landmark as u32
        && matches!(o.lod_role, LOD_ALWAYS | LOD_LANDMARK_NEAR)
        && !crate::rigid_vegetation::grove::is_source(o)
        && landmarks.is_some_and(|table| table.rigid_row(id as usize))
    {
        Some(ObjectKind::Landmark)
    } else {
        None
    }
}

impl ClusterDraw {
    /// Immutable footprints and rigid landmark chunks need no source copies. Only inspect IDs from
    /// a completed camera cull, including the kit and authored far roles.
    pub fn discover_city(
        &self,
        objects: &[GpuObject],
        landmarks: Option<&crate::landmarks::LandmarkStatic>,
        cam: &Camera,
    ) {
        let Some(dynamic) = self.raster.as_ref().and_then(|r| r.dynamic()) else {
            return;
        };
        let mut s = self.stream.lock().unwrap();
        if s.parked {
            return;
        }
        // Feedback is an upper bound. Only publish an exact range that
        // fits this device's colour and shading copies of the actual bank.
        let limit = self.arena.as_ref().map_or(WORDS, |a| a.kit_stride() as usize);
        let r = &mut s.kit;
        if r.catalog.recent.is_empty() { return; }
        // Delayed visibility bits can describe an earlier direction. The
        // single static offer must still be in the current unjittered view.
        r.view(cam);
        let choices = r.choices();
        let nearest = r
            .catalog
            .recent
            .iter()
            .filter_map(|&id| {
                let o = objects.get(id as usize)?;
                let kind = static_kind(id, o, landmarks)?;
                if o.copy != 0
                    || !(12..=limit).contains(&(o.index_count as usize))
                    || o.index_count % 3 != 0
                    || !dynamic.opaque(o.material)
                    || r.pinned.contains(&id)
                    || r.candidates.contains_key(&id)
                {
                    return None;
                }
                let (lo, hi) = (Vec3::from(o.min), Vec3::from(o.max));
                if !lo.is_finite() || !hi.is_finite() || !lo.cmple(hi).all() {
                    return None;
                }
                if !crate::camera::aabb_visible(&r.planes, lo, hi) { return None; }
                let d = r.eye.distance_squared(r.eye.clamp(lo, hi));
                let k = bank_class(kind);
                choices.destination(k, (false, (1. + d).to_bits()))?;
                Some((choices.visible[k] != 0, d.to_bits(), id, kind))
            })
            .min_by_key(|&(present, d, id, _)| (present, d, id));
        if let Some((_, _, id, kind)) = nearest
            && let Some(c) = exact(id, kind, &objects[id as usize])
            && dynamic.accepts(&c)
        {
            r.offer(id, id, c);
        }
    }

    /// Build relative face ranges while the upload still owns the model.
    /// The IDs remain unpublished until its ready write has completed.
    pub fn queue_model(
        &self,
        base: u32,
        objects: &[GpuObject],
        vertices: &[Vertex],
        indices: &[u32],
        base_i: u32,
    ) {
        let Some(dynamic) = self.raster.as_ref().and_then(|r| r.dynamic()) else {
            return;
        };
        if u64::from(base) + objects.len() as u64 > self.object_count {
            return;
        }
        let parts = objects
            .iter()
            .enumerate()
            .filter_map(|(offset, o)| {
                if o.kind != ObjectKind::Model as u32
                    || o.lod_role != LOD_NEAR
                    || o.copy != 0
                    || !dynamic.opaque(o.material)
                {
                    return None;
                }
                let first = o.first_index.checked_sub(base_i)? as usize;
                let i = indices.get(first..)?.get(..o.index_count as usize)?;
                let source = Source::read(ObjectKind::Model, o.material, vertices, i)?;
                Some((base + offset as u32, source))
            })
            .collect::<Vec<_>>();
        if !parts.is_empty() {
            self.stream
                .lock()
                .unwrap()
                .kit
                .catalog
                .pending
                .insert(base, parts);
        }
    }

    pub fn model_resident(&self, base: u32) {
        if self.camera_bytes() == 0 {
            return;
        }
        let mut s = self.stream.lock().unwrap();
        let first = s.stats.submitted_serial + 1;
        let catalog = &mut s.kit.catalog;
        if let Some(parts) = catalog.pending.remove(&base) {
            for (id, source) in parts {
                catalog.register(id, base, first, Some(source));
            }
        }
    }

    pub fn remove_model(&self, queue: &wgpu::Queue, base: u32) {
        if self.camera_bytes() == 0 {
            return;
        }
        let mut s = self.stream.lock().unwrap();
        s.kit.catalog.pending.remove(&base);
        // Parts of an uploaded model form a single contiguous reservation.
        let last = s
            .kit
            .catalog
            .resident
            .range(base..)
            .take_while(|(_, item)| {
                item.owner == base
                    && item
                        .source
                        .as_ref()
                        .is_some_and(|s| s.kind == ObjectKind::Model)
            })
            .last()
            .map(|(&id, _)| id);
        if let Some(last) = last {
            self.retire(queue, &mut s, base, last - base + 1);
        }
    }

    pub(crate) fn remove_kit_range(&self, queue: &wgpu::Queue, base: u32, count: u32) {
        if self.kit_config.is_none() {
            return;
        }
        let mut s = self.stream.lock().unwrap();
        self.retire(queue, &mut s, base, count);
    }

    fn retire(&self, queue: &wgpu::Queue, s: &mut Stream, base: u32, count: u32) {
        let end = base.saturating_add(count);
        let range = base..end;
        for (bank, active) in s.kit.active.into_iter().enumerate() {
            if active.is_some_and(|id| range.contains(&id)) {
                self.detach(queue, s, bank);
            }
        }
        s.kit.candidates.retain(|id, _| !range.contains(id));
        let catalog = &mut s.kit.catalog;
        while let Some((&id, _)) = catalog.resident.range(range.clone()).next() {
            catalog.resident.remove(&id);
        }
    }

    #[cfg(test)]
    pub(crate) fn test_feedback(&self, serial: u64, visible: &[u32]) {
        let mut bits = vec![0; (self.camera_bytes() / 4) as usize];
        for &id in visible {
            bits[id as usize / 32] |= 1 << (id % 32);
        }
        self.stream.lock().unwrap().kit.feedback(serial, &bits);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kit::{Pack, PackBuilding, PackSource, RUNG_MID};

    fn vertices() -> Vec<Vertex> {
        [2, 7]
            .into_iter()
            .flat_map(|palette| {
                [[-1., 0., -3.], [0., 1., -3.], [1., 0., -3.]].map(|pos| Vertex {
                    pos,
                    normal: 0,
                    color: palette << 24,
                })
            })
            .collect()
    }

    #[test]
    fn camera_replay_dense_class_cannot_starve_visible_sources_or_reserve_absent_ones() {
        let mut r = Roster::with_camera(&[], 3);
        r.planes = crate::camera::frustum_planes(Camera::new(Vec3::ZERO, 0., 0., 1.).view_proj());
        r.feedback(1, &[u32::MAX, u32::MAX, 0b111]);
        let source = |kind, z| {
            let mut v = vertices();
            for p in &mut v { p.pos[2] = z; }
            Source::read(kind, 7, &v, &[0, 1, 2].repeat(4)).unwrap()
        };
        let dense = source(ObjectKind::Landmark, -4.);
        for id in 0..OFFERS as u32 {
            r.offer(id, id, dense.candidate(id));
        }
        for i in 0..BANKS { r.active[i] = Some(i as u32); }
        r.catalog.register(64, 1, 1, Some(source(ObjectKind::Kit, -80.)));
        r.catalog.register(65, 2, 1, Some(source(ObjectKind::Model, -50.)));
        r.offer(66, 66, source(ObjectKind::Building, -120.).candidate(66));
        for _ in 0..3 {
            r.rediscover();
            let (slot, id) = r.next().expect("a visible class was crowded out");
            r.active[slot] = Some(id);
        }
        for id in [64, 65, 66] { assert!(r.active.contains(&Some(id))); }
        assert_eq!(r.candidates.len(), OFFERS);
        assert_eq!(r.next(), None, "equal distances must not churn banks");
        r.feedback(2, &[u32::MAX, u32::MAX, 0b110]);
        let (slot, id) = r.next().unwrap();
        assert_eq!(r.active[slot], Some(64));
        assert!(id < 64);
        r.active[slot] = Some(id);
        assert_eq!(r.next(), None);
        r.feedback(3, &[u32::MAX, u32::MAX, 0b111]);
        r.rediscover();
        assert_eq!(r.next().unwrap().1, 64);
    }

    #[test]
    fn camera_replay_keeps_a_nearer_challenger_to_an_active_class_at_capacity() {
        let mut r = Roster::with_camera(&[], 3);
        r.planes = crate::camera::frustum_planes(Camera::new(Vec3::ZERO, 0., 0., 1.).view_proj());
        r.feedback(1, &[u32::MAX, u32::MAX, 0b111]);
        let source = |kind, z| {
            let mut v = vertices();
            for p in &mut v { p.pos[2] = z; }
            Source::read(kind, 7, &v, &[0, 1, 2].repeat(4)).unwrap()
        };
        let dense = source(ObjectKind::Landmark, -4.);
        for id in 0..(OFFERS as u32 - 1) { r.offer(id, id, dense.candidate(id)); }
        let old = OFFERS as u32 - 1;
        r.offer(old, old, source(ObjectKind::Model, -90.).candidate(old));
        for i in 0..BANKS - 1 { r.active[i] = Some(i as u32); }
        r.active[BANKS - 1] = Some(old);
        r.catalog.register(old + 1, 2, 1, Some(source(ObjectKind::Model, -50.)));
        r.rediscover();
        assert_eq!(r.candidates.len(), OFFERS);
        assert_eq!(r.next(), Some((BANKS - 1, old + 1)));
        r.active[BANKS - 1] = Some(old + 1);
        // Further away or only marginally closer must not churn the bank.
        r.catalog.register(old + 2, 3, 1, Some(source(ObjectKind::Model, -49.)));
        r.rediscover();
        assert_eq!(r.next(), None);
    }

    #[test]
    fn camera_replay_admits_only_immutable_landmark_rows() {
        let mut table = crate::landmarks::LandmarkStatic::default();
        for i in [0, 1, 2, 5, 7, 8] {
            table.note_rigid(i);
        }
        let mut row = GpuObject::new(ObjectKind::Landmark, [0.; 3], [1.; 3], 0, 12, 0);
        let accepted = |id, o: &GpuObject| static_kind(id, o, Some(&table));
        assert_eq!(accepted(2, &row), Some(ObjectKind::Landmark));
        assert_eq!(accepted(5, &row), Some(ObjectKind::Landmark));
        for i in [3, 4, 6, 9, u32::MAX] {
            assert_eq!(accepted(i, &row), None);
        }
        assert_eq!(static_kind(2, &row, None), None);
        row.kind |= crate::scene::BLEND_BIT;
        assert_eq!(accepted(2, &row), None);
        row.kind = ObjectKind::Landmark as u32;
        row.lod_role = LOD_LANDMARK_NEAR;
        assert_eq!(accepted(2, &row), Some(ObjectKind::Landmark));
        for flag in [1, 2] {
            row.far_first_index = flag;
            assert_eq!(accepted(2, &row), None);
        }
        row.lod_role = crate::scene::LOD_LANDMARK_FAR;
        assert_eq!(accepted(2, &row), None);
    }

    #[test]
    fn camera_replay_preserves_material_runs_bounds_and_rejects_motion() {
        let mut v = vertices();
        let i = [0, 1, 2, 0, 1, 2, 3, 4, 5, 3, 4, 5];
        let source = Source::read(ObjectKind::Kit, 800, &v, &i).unwrap();
        let candidate = source.candidate(3);
        assert_eq!(candidate.materials, [802, 807]);
        assert_eq!(candidate.mesh.coarse_indices, [0, 3, 6, 9]);
        assert_eq!(candidate.mesh.clusters[1].coarse_first, 2);
        assert_eq!(candidate.mesh.clusters[1].coarse_count, 6);
        assert_eq!(candidate.mesh.clusters[1].max, [1., 1., -3.]);
        assert!(!source.opaque(|id| id != 807));
        v[4].color = 2 << 24;
        assert!(Source::read(ObjectKind::Kit, 800, &v, &i).is_none());
        v[4].normal = 26 << 24;
        assert!(Source::read(ObjectKind::Model, 7, &v, &i).is_none());
        assert!(Source::read(ObjectKind::Model, 7, &v, &[0; 12]).is_some());
    }

    #[test]
    fn camera_replay_interleaved_kit_survives_shortlist_pressure_and_palette_bounds() {
        let mut r = Roster::with_camera(&[], 3);
        r.feedback(1, &[u32::MAX, u32::MAX, 0]);
        let v = vertices();
        let alternating = [0, 1, 2, 3, 4, 5].repeat(128);
        let source = Source::read(ObjectKind::Kit, 800, &v, &alternating).unwrap();
        let mut upload = Upload {
            candidates: vec![source.candidate(64)],
            sources: vec![(64, source)],
            ..Default::default()
        };
        upload.check_palette(800, 8);
        let (_, source) = upload.sources.pop().unwrap();
        for id in 0..64 {
            r.offer(id, 1, source.candidate(id));
        }
        r.offer(64, 2, upload.candidates.pop().unwrap());
        r.catalog.register(64, 2, 1, Some(source));
        assert!(!r.candidates.contains_key(&64));
        r.feedback(2, &[0, 0, 1]);
        r.rediscover();
        assert_eq!(r.next(), Some((0, 64)));
        let c = &r.candidates[&64].1;
        assert_eq!(c.materials, [802, 807]);
        assert_eq!(c.mesh.clusters.len(), 2);
        let mut offsets = c.mesh.coarse_indices.clone();
        for (block, &m) in c.mesh.clusters.iter().zip(&c.materials) {
            for &i in &offsets[block.coarse_first as usize..][..block.coarse_count as usize / 3] {
                assert_eq!(m, 800 + (v[alternating[i as usize] as usize].color >> 24));
            }
        }
        offsets.sort_unstable();
        assert_eq!(
            offsets,
            (0..alternating.len() as u32).step_by(3).collect::<Vec<_>>()
        );
        let source = Source::read(ObjectKind::Kit, 800, &v, &alternating).unwrap();
        upload.candidates.push(source.candidate(64));
        upload.sources.push((64, source));
        upload.check_palette(800, 7);
        assert!(upload.is_empty());
    }

    #[test]
    fn camera_replay_rediscovers_resident_after_shortlist_pressure_and_rejects_old_feedback() {
        let mut r = Roster::with_camera(&[], 3);
        let v = vertices();
        let make = |id| Source::read(ObjectKind::Model, id, &v, &[0, 1, 2].repeat(4)).unwrap();
        r.feedback(1, &[u32::MAX, u32::MAX, 0]);
        for id in 0..=OFFERS as u32 {
            let source = make(id);
            r.offer(id, 1, source.candidate(id));
            r.catalog.register(id, 1, 1, Some(source));
        }
        assert_eq!(r.candidates.len(), OFFERS);
        assert!(!r.candidates.contains_key(&64));
        r.feedback(2, &[0, 0, 1]);
        r.rediscover();
        assert_eq!(r.next(), Some((0, 64)));
        // Its arena slot now belongs to a different model. The last read
        // must not authorize the new model before its first camera cull.
        r.candidates.remove(&64);
        r.catalog.resident.remove(&64);
        r.catalog.register(64, 2, 5, Some(make(1000)));
        r.feedback(4, &[0, 0, 1]);
        r.rediscover();
        assert_eq!(r.next(), None);
        r.feedback(5, &[0, 0, 1]);
        r.feedback(3, &[u32::MAX, u32::MAX, 0]);
        r.rediscover();
        assert_eq!(r.next(), Some((0, 64)));
        assert_eq!(r.candidates[&64].1.materials, [1000]);
    }

    #[test]
    fn camera_replay_reentry_waits_for_new_visibility_without_losing_resident_sources() {
        let mut r = Roster::with_camera(&[], 3);
        let v = vertices();
        let source = Source::read(ObjectKind::Model, 7, &v, &[0, 1, 2].repeat(4)).unwrap();
        r.catalog.register(64, 2, 1, Some(source));
        r.feedback(1, &[0, 0, 1]);
        r.retire_camera();
        r.rediscover();
        assert!(!r.candidates.contains_key(&64));
        r.feedback(2, &[0, 0, 1]);
        r.rediscover();
        assert_eq!(r.next(), Some((0, 64)));
        r.retire_camera();
        assert_eq!(r.next(), None);
        r.feedback(3, &[0, 0, 1]);
        assert_eq!(r.next(), Some((0, 64)));
    }

    #[test]
    fn camera_kit_door_keeps_one_owner_for_pages_swing_and_exact_fallback() {
        use crate::authored::GpuLodGroup;
        use crate::cluster_geometry::{Storage, hierarchy, shared};
        let mut pack = Pack {
            rung: RUNG_NEAR,
            ..Default::default()
        };
        let mut fixed = Vec::new();
        for y in 0..=16 {
            for x in 0..=16 {
                let i = y * 17 + x;
                pack.vertices.push(Vertex {
                    pos: [x as f32 * 0.05, y as f32 * 0.05, -3.],
                    normal: i + 1,
                    color: 2 << 24,
                });
                if x < 16 && y < 16 {
                    fixed.extend([i, i + 1, i + 18, i, i + 18, i + 17]);
                }
            }
        }
        let leaf = pack.vertices.len() as u32;
        pack.vertices.extend(vertices());
        let mut b = PackBuilding {
            min: [-2., -1., -4.],
            max: [2., 2., -2.],
            vertex_count: pack.vertices.len() as u32,
            door_first: u32::MAX,
            door_count: 3,
            index_count: fixed.len() as u32,
            ..Default::default()
        };
        // Even thirty-two earlier bad leaf spans plus an authored claim
        // cannot consume the worker's bounded shortlist.
        for id in 0..=32 {
            b.building = id;
            b.index_start = pack.indices.len() as u32;
            if id == 32 {
                b.door_first = leaf;
            }
            pack.indices.extend_from_slice(&fixed);
            pack.buildings.push(b.clone());
        }
        b.building = 33;
        b.index_start = pack.indices.len() as u32;
        pack.indices.extend_from_slice(&fixed);
        let glass = [leaf + 3, leaf + 4, leaf + 5];
        let tail = [0, leaf, 1, 0, 1, 2, leaf + 1, 1, leaf + 2];
        pack.indices.extend(glass);
        pack.indices.extend(tail);
        pack.indices.extend(glass);
        let start = b.index_start + b.index_count;
        b.splits = vec![
            (b.index_start, b.index_count, 2),
            (start, 3, 7),
            (start + 3, 9, 2),
        ];
        b.index_count += 15;
        b.tier_a_index_count = 3;
        pack.buildings.push(b.clone());
        pack.buildings.push(PackBuilding {
            building: 34,
            vertex_count: leaf,
            index_start: pack.indices.len() as u32,
            index_count: 12,
            ..Default::default()
        });
        pack.indices.extend([0, 1, 2].repeat(4));
        let mut set = KitSet {
            tiles: vec![],
            tile_of_key: Default::default(),
            building_group: (0..35).collect(),
            group_base: 0,
            groups: vec![GpuLodGroup::zeroed(); 35],
            base_y: vec![],
            palette_base: 40,
            palette: vec![String::new(); 8],
            palette_index: Default::default(),
            palette_glass: vec![false; 8],
            buildings: 35,
            excluded: 0,
            streets: None,
        };
        set.palette_glass[7] = true;
        set.groups[32].kind = GROUP_KIND_CLAIMED;
        let mut a = PackArrival {
            pack,
            source: PackSource::Cooked,
            ms: 0.,
            stats: Default::default(),
            vbytes: vec![],
            ibytes: vec![],
            nv: 0,
            ni: 0,
            opaque_glass_counts: vec![],
        }
        .into_upload_for_glass(Some(&set.palette_glass));
        let original = (a.vbytes.clone(), a.ibytes.clone());
        let mut config = KitConfig {
            camera: false,
            storage: Storage::Shared,
            cache_dir: None,
        };
        assert!(Upload::build(&mut a, Some(&config), None, &set).is_empty());
        config.camera = true;
        let mut upload = Upload::build(&mut a, Some(&config), None, &set);
        assert_eq!(
            upload.sources.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
            [33, 36]
        );
        assert_eq!(upload.candidates.len(), 1);
        let c = &upload.candidates[0];
        assert_eq!(c.object, 33);
        assert!(c.materials.iter().all(|&m| m == 42));
        let mesh = &c.mesh;
        assert!(!mesh.pages.is_empty());
        assert!(hierarchy::valid(
            &mesh.clusters,
            mesh.coarse_indices.len(),
            &mesh.pages,
            true
        ));
        let mut covered = Vec::new();
        for cluster in mesh.clusters.iter().filter(|c| c.children == 0) {
            let faces = shared::faces(mesh, cluster);
            if faces.iter().any(|&i| i as usize >= fixed.len()) {
                assert_eq!(cluster.page, MISSING);
                assert_eq!((cluster.parent, cluster.source_or_cone), (0, 0));
                assert_eq!((cluster.min, cluster.max), (b.min, b.max));
            }
            covered.extend_from_slice(faces);
        }
        covered.sort_unstable();
        let expected = (0..b.index_count - 6).step_by(3).collect::<Vec<_>>();
        assert_eq!(covered, expected);
        let indices: &[u32] = bytemuck::cast_slice(&a.ibytes);
        let at = start as usize;
        assert_eq!(indices[at..at + 9], tail);
        assert_eq!(indices[at + 9..at + 15], glass.repeat(2));
        assert!(upload.discard_corners(&mut a));
        assert_eq!(
            upload.sources[0].1.candidate(33).mesh.coarse_indices,
            expected
        );
        assert_eq!((a.vbytes, a.ibytes), original);
    }

    #[test]
    fn camera_kit_large_source_preserves_each_offset_across_the_u16_word_boundary() {
        let v = vertices();
        let mut i = [0, 1, 2, 3, 4, 5].repeat(CAMERA_WORDS / 6);
        let b = PackBuilding {
            vertex_count: v.len() as u32,
            door_first: 3,
            door_count: 3,
            min: [-2., -2., -4.],
            max: [2., 2., -2.],
            ..Default::default()
        };
        let source = Source::near(&b, 40, &v, &i).unwrap();
        let exact = source.candidate(1);
        let mut seen = Vec::new();
        for (c, &m) in exact.mesh.clusters.iter().zip(&exact.materials) {
            for &at in crate::cluster_geometry::shared::faces(&exact.mesh, c) {
                assert_eq!(m, 40 + (v[i[at as usize] as usize].color >> 24));
                if m == 47 {
                    assert_eq!((c.min, c.max), (b.min, b.max));
                }
                seen.push(at);
            }
        }
        seen.sort_unstable();
        assert_eq!(
            seen,
            (0..CAMERA_WORDS as u32).step_by(3).collect::<Vec<_>>()
        );
        assert_eq!(source.draw_count() as usize, CAMERA_WORDS);
        assert!(exact.mesh.coarse_indices.len() <= WORDS);
        i.extend([0, 1, 2]);
        assert!(Source::near(&b, 40, &v, &i).is_none());
    }

    #[test]
    fn camera_replay_mid_offsets_skip_claimed_and_door_and_keep_stock_pack() {
        let mut a = PackArrival {
            pack: Pack {
                rung: RUNG_MID,
                vertices: vertices(),
                indices: [0, 1, 2].repeat(16),
                buildings: (0..3)
                    .map(|id| PackBuilding {
                        building: id,
                        index_count: if id == 0 { 18 } else { 12 },
                        tier_a_index_count: if id == 0 { 3 } else { 0 },
                        index_start: [0, 18, 30][id as usize],
                        vertex_count: 6,
                        door_count: u32::from(id == 1),
                        ..Default::default()
                    })
                    .collect(),
                ..Default::default()
            },
            source: PackSource::Cooked,
            ms: 0.,
            stats: Default::default(),
            vbytes: vec![],
            ibytes: vec![],
            nv: 0,
            ni: 0,
            opaque_glass_counts: vec![3, 0, 0],
        }
        .into_upload();
        let mut upload = Upload {
            original_nv: a.nv,
            sources: Upload::sources(&a, 40, |b| b != 0),
            ..Default::default()
        };
        assert_eq!(upload.sources.len(), 1);
        assert_eq!(upload.sources[0].0, 4);
        let (v, i) = (a.vbytes.clone(), a.ibytes.clone());
        a.vbytes.extend_from_slice(&[0; size_of::<Vertex>()]);
        a.nv += 1;
        upload.candidates.push(upload.sources[0].1.candidate(4));
        assert!(upload.discard_corners(&mut a));
        assert!(!upload.discard_corners(&mut a));
        assert!(upload.candidates.is_empty());
        assert_eq!((a.vbytes, a.ibytes), (v, i));
        assert_eq!(upload.sources[0].1.candidate(4).materials, [42]);
    }
}
