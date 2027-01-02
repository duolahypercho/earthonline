//! Keep a small recipe per eligible *resident* source. The camera cull
//! returns one bit per scene slot, including the ordinary draw, so dropping
//! a cooked candidate never makes a resident building undiscoverable.
use super::*;
use crate::{
    cluster_geometry::submission::{Primitive, moves_in_shader},
    kit::{GROUP_KIND_CLAIMED, KitSet, PackBuilding},
    rt_scene::{RtScene, nanite},
    scene::{LOD_ALWAYS, LOD_FAR, LOD_KIT_BOX, LOD_LANDMARK_NEAR, LOD_NEAR},
};

// Only the optional still probe calls this. Seal the cooked index streams while
// the sampled owners are current. Retain digests and output bounds, never pages.
impl ClusterDraw {
    pub(crate) fn slot_proof_sources(
        &self, banks: &[CapturedBank], slots: &[[u32; 4]],
    ) -> Option<(usize, BTreeMap<u32, (u32, u32, [u8; 32])>)> {
        use sha2::{Digest, Sha256};
        let arena = self.arena.as_ref()?;
        let stream = self.stream.lock().ok()?;
        let r = &stream.kit;
        if !arena.shared() || stream.parked || r.dirty || !r.catalog.enabled()
            || banks.is_empty() || banks.len() > BANKS || banks.len() != r.active.iter().flatten().count()
        {
            return None;
        }
        let first = slots.iter().position(|s| s[2] as usize >= self.static_clusters)?;
        if slots.len() - first > BANKS * CAMERA_SLOTS { return None; }
        let mut next = first;
        let mut sealed = BTreeMap::new();
        for (bank, active) in r.active.iter().enumerate() {
            let Some(id) = *active else { continue };
            let source = &r.candidates.get(&id)?.1;
            let mesh = &source.mesh;
            let b = banks.iter().find(|b| b.object == id)?;
            let page = self.static_pages + bank * self.bank_pages;
            if !mesh.shared || mesh.clusters.is_empty() || mesh.clusters.len() != source.materials.len()
                || mesh.pages.len() > self.bank_pages || mesh.coarse_indices.len() > WORDS
                || b.first_serial == 0 || b.first_serial != r.born[bank] || !r.current(bank, b.serial)
                || b.serial != stream.stats.submitted_serial.checked_add(1)?
                || b.cluster_base as usize != self.static_clusters + bank * self.bank_clusters
                || b.clusters.as_ref() != mesh.clusters.as_slice()
                || b.slots.as_ref() != stream.residency.slots().get(page..page + mesh.pages.len())?
            {
                return None;
            }
            let mut hash = Sha256::new();
            hash.update(b"camera-cooked-words-v3");
            hash.update(id.to_le_bytes());
            hash.update((mesh.pages.len() as u32).to_le_bytes());
            hash.update((mesh.clusters.len() as u32).to_le_bytes());
            for words in std::iter::once(&mesh.coarse_indices).chain(&mesh.pages) {
                if words.len() > WORDS { return None; }
                hash.update((words.len() as u32).to_le_bytes());
                #[cfg(target_endian = "little")]
                hash.update(bytemuck::cast_slice::<u32, u8>(words));
                #[cfg(target_endian = "big")]
                for word in words { hash.update(word.to_le_bytes()); }
            }
            for (i,c) in mesh.clusters.iter().enumerate() {
                if c.coarse_count == 0 || c.coarse_count % 3 != 0 || c.fine_count % 3 != 0 {
                    return None;
                }
                let coarse = if c.parent == 0 { &mesh.coarse_indices } else {
                    let parent = mesh.clusters.get(c.parent as usize - 1)?;
                    mesh.pages.get(parent.page as usize)?
                };
                let exact = c.page == MISSING;
                let n = if exact { c.coarse_count / 3 } else { c.coarse_count };
                coarse.get(c.coarse_first as usize..)?.get(..n as usize)?;
                let fine = if c.children == 0 { c.fine_count } else { 0 };
                if exact && fine != 0 { return None; }
                if fine > 0 {
                    mesh.pages.get(c.page as usize)?.get(c.fine_first as usize..)?.get(..(fine / 3) as usize)?;
                }
                for block in 0..c.coarse_count.max(fine).div_ceil(384) {
                    let slot = [id, source.materials[i], b.cluster_base.checked_add(i as u32)?, block * 128];
                    if *slots.get(next)? != slot { return None; }
                    next += 1;
                }
                hash.update(source.materials[i].to_le_bytes());
            }
            let first_index = arena.kit_output(bank);
            let limit = first_index.checked_add(arena.kit_stride())?;
            if sealed.insert(id, (first_index, limit, hash.finalize().into())).is_some() {
                return None;
            }
        }
        (next == slots.len()).then_some((first, sealed))
    }
}

/// One exact source run with one owner, palette and bounds. The upload
/// itself retains all vertex, face, UV, normal and shadow data.
struct Block {
    min: [f32; 3],
    max: [f32; 3],
    count: u32,
    material: u32,
}

pub(super) struct Source {
    pub(super) check: CookCheck,
    registration: Option<Box<imports::Binding>>,
    model_first: Option<u32>,
    vertex_count: u32,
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
    fn fits_replay(len: usize) -> bool {
        (12..=WORDS).contains(&len) && len.is_multiple_of(3)
    }

    fn read(kind: ObjectKind, material: u32, vertices: &[Vertex], indices: &[u32]) -> Option<Self> {
        if !Self::fits_replay(indices.len()) {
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
        let mut highest = 0;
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
                highest = highest.max(index);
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
            check: CookCheck::new("not_near"),
            registration: None,
            model_first: None,
            vertex_count: highest.checked_add(1)?,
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
) -> Result<Cooked, CookCheck> {
    let door = door(b).ok_or(CookCheck::new("door_bounds"))?;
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
    if n < 12 {
        return Err(CookCheck::budget("short_fixed_prefix", n, 12));
    }
    let mut mesh = cook_kit_cached(vertices, &indices[..n], parent, config)
        .map_err(|_| CookCheck::new("cook_error"))?;
    if mesh.object_ids != [0] || !mesh.shared {
        return Err(CookCheck::new("invalid_prefix"));
    }
    if n < indices.len() {
        Source::ordered(
            ObjectKind::Kit,
            palette,
            vertices,
            &indices[n..],
            door,
            Box::default(),
        )
        .ok_or(CookCheck::new("exact_tail"))?
        .append(&mut mesh, n as u32);
    }
    Ok(mesh)
}

// An exact tail can leave enough room for every leaf but not all
// optional group cuts. On worker overflow only, promote the same leaves
// to roots. Keep fine offsets and moving source faces at full precision.
pub(super) fn fit_wide_kit(mesh: &mut Cooked) -> Option<CookCheck> {
    let (nodes, _) = capacity(true);
    let slots = mesh.camera_slots();
    let check = if mesh.clusters.len() > nodes {
        CookCheck::budget("fitted_leaf_nodes", mesh.clusters.len(), nodes)
    } else if slots > CAMERA_SLOTS {
        CookCheck::budget("fitted_leaf_slots", slots, CAMERA_SLOTS)
    } else {
        return None;
    };
    if !mesh.shared || !mesh.clusters.iter().any(|c| c.children != 0) {
        return None;
    }
    let mut roots = Vec::new();
    let mut pinned = Vec::new();
    let mut fine_words = vec![0; mesh.pages.len()];
    for &leaf in mesh.clusters.iter().filter(|c| c.children == 0) {
        let src = if leaf.parent == 0 {
            &mesh.coarse_indices
        } else {
            let group = mesh.clusters.get(leaf.parent as usize - 1)?;
            mesh.pages.get(group.page as usize)?
        };
        let len = if leaf.page == MISSING {
            leaf.coarse_count / 3
        } else {
            // shared::pack lays out the exact face offsets first in
            // each page. Only the group packets after them are retired.
            let end = leaf.fine_first.checked_add(leaf.fine_count / 3)? as usize;
            let words = fine_words.get_mut(leaf.page as usize)?;
            *words = (*words).max(end);
            leaf.coarse_count
        } as usize;
        if pinned.len() + len > WORDS || roots.len() == nodes {
            return None;
        }
        let start = leaf.coarse_first as usize;
        roots.push(Cluster { parent: 0, coarse_first: pinned.len() as u32, ..leaf });
        pinned.extend_from_slice(src.get(start..start + len)?);
    }
    let pages = fine_words.iter().rposition(|&n| n != 0)? + 1;
    if fine_words[..pages].contains(&0)
        || !crate::cluster_geometry::hierarchy::valid(&roots, pinned.len(), &mesh.pages, true)
    {
        return None;
    }
    mesh.clusters = roots;
    mesh.coarse_indices = pinned;
    mesh.pages.truncate(pages);
    for (page, words) in mesh.pages.iter_mut().zip(fine_words) {
        page.truncate(words);
    }
    Some(check)
}

#[derive(Default)]
pub(crate) struct Upload {
    pub(super) candidates: Vec<Candidate>,
    pub(super) sources: Vec<(u32, Source)>,
    pub(super) original_nv: u32,
    /// (`--city-clusters`) the pack's walls by cluster, cut on this worker
    pub(crate) city: Vec<crate::city_clusters::Range>,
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
            city: if crate::city_clusters::on() { crate::city_clusters::cook(a) } else { Vec::new() },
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
            upload.candidates = prepare_filtered(
                a, config, view, set.palette_base, |_| true, Some(&mut upload.sources),
            );
            upload.check_palette(set.palette_base, set.palette.len());
        } else {
            upload.candidates =
                prepare_filtered(a, config, view, set.palette_base, eligible, None);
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
            let Ok(at) = self.sources.binary_search_by_key(&c.object, |(id, _)| *id) else {
                return false;
            };
            if !c.materials.iter().copied().all(inside) {
                self.sources[at].1.check = CookCheck::new("outside_palette");
                return false;
            }
            true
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
                && let Some(mut source) = (if a.pack.rung == RUNG_NEAR {
                    Source::near(b, palette, v, i)
                } else {
                    Source::read(ObjectKind::Kit, palette, v, i)
                })
            {
                if a.pack.rung == RUNG_NEAR {
                    source.check = if (count as usize) < MIN_COOK {
                        CookCheck::budget("below_minimum", count as usize, MIN_COOK)
                    } else {
                        CookCheck::new("outside_worker_shortlist")
                    };
                }
                result.push((object, source));
            }
            object += u32::from(count > 0) + u32::from(glass > 0) + b.clear_objects();
        }
        result
    }

    #[cfg(test)]
    pub(in crate::cluster_draw) fn test_resident(
        kind: ObjectKind,
        material: u32,
        vertices: &[Vertex],
        indices: &[u32],
        cook: impl FnOnce(Candidate) -> Option<Candidate>,
    ) -> Self {
        let source = Source::read(kind, material, vertices, indices).unwrap();
        Self {
            candidates: cook(source.candidate(0)).into_iter().collect(),
            sources: vec![(0, source)],
            ..Self::default()
        }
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
        for c in &self.candidates {
            if let Ok(at) = self.sources.binary_search_by_key(&c.object, |(id, _)| *id) {
                self.sources[at].1.check = CookCheck::new("corner_allocation_failed");
            }
        }
        self.candidates.clear();
        true
    }
}

// The ungated authored loader can finish a whole district before the
// upload queue drains. Cap its new page payloads across all workers.
// An unavailable permit always leaves the ordinary model intact.
struct Permit(Arc<std::sync::atomic::AtomicUsize>);

impl Drop for Permit {
    fn drop(&mut self) {
        self.0.fetch_sub(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[path = "replay/imports.rs"]
mod imports;

pub(crate) struct ModelPages {
    parents: Vec<PartPages>,
    exact: Vec<imports::Binding>,
}

struct PartPages {
    binding: imports::Binding,
    part: usize,
    mesh: Arc<Cooked>,
    _permit: Permit,
}

fn model_indices<'a>(o: &GpuObject, indices: &'a [u32], base: u32) -> Option<&'a [u32]> {
    if o.kind != ObjectKind::Model as u32 || o.lod_role != LOD_NEAR || o.copy != 0 {
        return None;
    }
    let first = o.first_index.checked_sub(base)? as usize;
    indices.get(first..)?.get(..o.index_count as usize)
}

// Arena relocation changes both base addresses. Only the ordered source
// faces, their referenced vertices and the material must match the cook.
fn model_signature(material: u32, vertices: &[Vertex], indices: &[u32]) -> Option<[u8; 32]> {
    use sha2::{Digest, Sha256};
    let mut hash = Sha256::new();
    hash.update(material.to_le_bytes());
    hash.update((indices.len() as u64).to_le_bytes());
    hash.update(bytemuck::cast_slice::<u32, u8>(indices));
    for &index in indices {
        hash.update(bytemuck::bytes_of(vertices.get(index as usize)?));
    }
    Some(hash.finalize().into())
}

impl crate::authored::ModelUpload {
    /// Bounded list diagnostics need the same ordered geometry digest even
    /// when this submission has no camera pages or worker registration.
    pub(crate) fn secondary_signature(&self, part: usize, base: u32) -> Option<[u8; 32]> {
        let object = self.objects.get(part)?;
        let indices = model_indices(object, &self.indices, base)?;
        model_signature(object.material, &self.vertices, indices)
    }
}

impl ModelPages {
    #[cfg(test)]
    pub(crate) fn cook(
        upload: &crate::authored::ModelUpload, base: u32,
        materials: &crate::authored::MaterialTable,
        budget: &Arc<std::sync::atomic::AtomicUsize>,
        register: impl FnMut(usize) -> Option<Primitive>,
    ) -> Option<Self> {
        Self::cook_sources(upload, base, materials, budget, register, &[])
    }

    fn cook_sources(
        upload: &crate::authored::ModelUpload, base: u32,
        materials: &crate::authored::MaterialTable,
        budget: &Arc<std::sync::atomic::AtomicUsize>,
        mut register: impl FnMut(usize) -> Option<Primitive>, posed: &[u32],
    ) -> Option<Self> {
        use crate::cluster_geometry::submission::opaque_material;
        use std::sync::atomic::Ordering::Relaxed;
        // Use the same bounded shortlist as a kit tile. Each sibling has
        // its own permit, material, source signature and residency vote.
        let mut ranked = Vec::with_capacity(PER_TILE);
        for (part, o) in upload.objects.iter().enumerate() {
            if !(MIN_COOK..=WORDS).contains(&(o.index_count as usize))
                || model_indices(o, &upload.indices, base).is_none()
                || opaque_material(&materials.gpu, o.material as usize) != Ok(true)
            {
                continue;
            }
            let key = (o.index_count, part);
            let at = ranked.partition_point(|&old| old > key);
            if at < PER_TILE {
                if ranked.len() == PER_TILE { ranked.pop(); }
                ranked.insert(at, key);
            }
        }
        let mut parents = Vec::new();
        for (_, part) in ranked {
            if budget.fetch_update(Relaxed, Relaxed, |n| (n < OFFERS).then_some(n + 1)).is_err() {
                break;
            }
            let permit = Permit(budget.clone());
            let Some(registration) = register(part) else { continue };
            let baked = posed.binary_search(&(part as u32)).is_ok();
            if let Some(p) = PartPages::cook(upload, base, materials, part, registration, permit, baked) {
                parents.push(p);
            }
        }
        (!parents.is_empty()).then_some(Self { parents, exact: Vec::new() })
    }
}

impl PartPages {
    fn cook(
        upload: &crate::authored::ModelUpload, base: u32, materials: &crate::authored::MaterialTable,
        part: usize, mut registration: Primitive, permit: Permit, baked: bool,
    ) -> Option<Self> {
        use crate::cluster_geometry::submission::cook_frame;
        let object = upload.objects.get(part)?;
        let indices = model_indices(object, &upload.indices, base)?;
        let mut local = *object;
        local.first_index = 0;
        local.base_vertex = 0;
        if registration.key.part as usize != part || registration.scene_id != 0 {
            return None;
        }
        if baked { registration.rigid = false; }
        let pose = imports::pose(&registration, &upload.vertices, baked);
        let (batch, mesh) = cook_frame(
            &upload.vertices, indices, &[local], materials, std::slice::from_ref(&registration), None, true,
            pose.as_ref().map(imports::frame),
        ).ok()?;
        if !mesh.page_report.applied || mesh.pages.is_empty() || mesh.object_ids != [0]
            || !mesh.extra_vertices.is_empty() || capacity_failure(&mesh, true, true).is_some()
            || mesh.clusters.iter().filter(|c| c.parent == 0)
                .map(Cluster::original_count).sum::<u32>() != local.index_count
        {
            return None;
        }
        Some(Self {
            binding: imports::Binding::admitted(batch.registration(0)?, object, base, &upload.vertices, indices)?,
            part,
            mesh: Arc::new(mesh),
            _permit: permit,
        })
    }
}

struct PendingModel {
    ray: Option<nanite::Model>,
    parts: Vec<(u32, Source)>,
    parents: Vec<Candidate>,
}

impl PendingModel {
    fn upload_bindings(&self) -> BTreeMap<u32, Option<(Primitive, [u8; 32], Option<u64>)>> {
        self.parts.iter().filter_map(|(id, source)| {
            let binding = source.registration.as_ref().map(|b| (b.primitive.clone(), b.signature, b.baked_pose));
            (binding.is_some() || source.check.reason == "changed_upload").then_some((*id, binding))
        }).collect()
    }

    fn prepare(
        base: u32, objects: &[GpuObject], vertices: &[Vertex], indices: &[u32], base_i: u32,
        pages: Option<ModelPages>, opaque: impl Fn(u32) -> bool,
    ) -> Self {
        let mut parents = Vec::new();
        let parts = objects.iter().enumerate().filter_map(|(offset, o)| {
            let i = model_indices(o, indices, base_i)?;
            if !opaque(o.material) { return None; }
            let mut source = Source::read(ObjectKind::Model, o.material, vertices, i)?;
            source.check = CookCheck::new("no_reduced_parent");
            source.model_first = Some(o.first_index);
            let id = base.checked_add(offset.try_into().ok()?)?;
            if let Some((binding, mesh)) = pages.as_ref().and_then(|p| p.binding(offset)) {
                if binding.matches(o, base_i, vertices, i) {
                    let mut current = binding.clone();
                    current.primitive.scene_id = id;
                    source.registration = Some(Box::new(current));
                    if let Some(mesh) = mesh {
                        parents.push(Candidate {
                            object: id, kind: ObjectKind::Model,
                            min: source.min, max: source.max, vertex_start: 0, vertex_count: 0,
                            materials: vec![o.material; mesh.clusters.len()],
                            mesh: mesh.clone(),
                        });
                        source.check = CookCheck::new("cooked_paged");
                    }
                } else {
                    source.check = CookCheck::new("changed_upload");
                }
            }
            Some((id, source))
        }).collect();
        Self { parts, parents, ray: None }
    }

    // A camera bank has a different size limit from an entire ray model.
    // Validate original spans outside the replay range without registering
    // a second camera owner. Any unsupported sibling keeps the far box.
    fn ray_model(
        &self, base: u32, objects: &[GpuObject], vertices: &[Vertex], indices: &[u32],
        base_v: u32, base_i: u32, opaque: impl Fn(u32) -> bool,
    ) -> Option<nanite::Model> {
        let mut parts = self.parts.iter().peekable();
        let mut views = Vec::new();
        let mut model = nanite::Model::checked(objects, base_v, base_i, |part, o| {
            let id = base.checked_add(part.try_into().ok()?)?;
            let faces = model_indices(o, indices, base_i)?;
            if let Some((_, source)) = parts.next_if(|(key, _)| *key == id) {
                if source.model_first != Some(o.first_index) || source.draw_count() != o.index_count
                    || !source.opaque(|m| m == o.material) || source.vertex_count as usize > vertices.len()
                {
                    return None;
                }
                // Keep geometry order, not object order. Blended siblings
                // are skipped by the BLAS and unbanked opaque ones are ray-only.
                views.push(Some((id, self.parents.iter().any(|c| c.object == id))));
                return Some(source.vertex_count);
            }
            // A missing in-range entry failed camera validation. Never
            // retry it under a less restrictive admission test.
            if Source::fits_replay(faces.len()) || !opaque(o.material) { return None; }
            views.push(None);
            nanite::Model::static_vertex_count(o.kind, vertices, faces)
        })?;
        if parts.next().is_some() { return None; }
        model.views = crate::rt_gi::lumen::scene::multiview::Source::streamed(&model.geoms, views);
        Some(model)
    }

    fn publish(self, roster: &mut Roster, base: u32, first: u64) {
        for (id, source) in self.parts {
            roster.catalog.register(id, base, first, Some(source));
        }
        for c in self.parents {
            // As for a kit arrival, ownership still needs a fresh visibility
            // vote for this serial. The ordinary route is untouched here.
            roster.offer(c.object, base, c);
        }
    }
}

struct Resident {
    owner: u32,
    first_serial: u64,
    last_owned: u64,
    source: Option<Source>,
}

// Only a paged source that already owned a bank can displace an older
// return. Never retain GPU slots or change normal admission priority.
const RETURN_ENTRIES: usize = 2 * BANKS;
const RETURN_BYTES: usize = 8 << 20;

struct SavedKit {
    id: u32,
    owner: u32,
    first_serial: u64,
    last_owned: u64,
    bytes: usize,
    candidate: Candidate,
}

// Charge reserved capacity, including unused words in each page.
// Shared worker cooks never own packet buffers or a config.
fn cook_bytes(c: &Candidate) -> Option<usize> {
    fn allocated<T>(v: &Vec<T>) -> usize {
        size_of::<T>() * v.capacity()
    }
    let m = &c.mesh;
    if !m.shared || m.pages.is_empty() || m.packets.capacity() != 0 || m.stream_kit.is_some() {
        return None;
    }
    Some(
        size_of::<Cooked>()
            + 2 * size_of::<usize>() // Arc counters
            + allocated(&c.materials)
            + allocated(&m.clusters)
            + allocated(&m.coarse_indices)
            + allocated(&m.object_ids)
            + allocated(&m.extra_vertices)
            + allocated(&m.pages)
            + m.pages.iter().map(allocated).sum::<usize>()
            + m.cache_id.as_ref().map_or(0, String::capacity),
    )
}

/// Ray ownership follows upload residency, never a camera bank. In particular,
/// dropping or replacing a fine page must not retire or rebuild the model.
#[derive(Default)]
struct RayModels {
    registered: BTreeMap<u32, u64>,
    triangles: u64,
    pending: usize,
    published: u64,
    retired: u64,
    refused: u64,
    cancelled: u64,
    disabled: u64,
}

impl RayModels {
    fn publish(&mut self, base: u32, model: nanite::Model, add: impl FnOnce(nanite::Model)) {
        if let std::collections::btree_map::Entry::Vacant(entry) = self.registered.entry(base) {
            let count = model.geoms.iter().map(|g| u64::from(g.index_count / 3)).sum();
            add(model);
            entry.insert(count);
            self.triangles += count;
            self.published += 1;
        }
    }

    fn remove(&mut self, base: u32, retire: impl FnOnce(crate::rt_scene::RtKey)) {
        if let Some(count) = self.registered.remove(&base) {
            self.triangles -= count;
            retire(crate::rt_scene::RtKey::Model(base));
            self.retired += 1;
        }
    }
}

#[derive(Default)]
pub(super) struct Catalog {
    rays: RayModels,
    // Object IDs live only as long as the allocator's range. Records
    // are at most 176 x 32 bytes per source, plus at most 32,768 u16
    // face numbers for an interleaved kit palette.
    resident: BTreeMap<u32, Resident>,
    pending: BTreeMap<u32, PendingModel>,
    bits: Vec<u32>,
    recent: Vec<u32>,
    cursor: usize,
    serial: u64,
    saved: Vec<SavedKit>,
    restored: u64,
    dropped: u64,
}

impl Catalog {
    pub(super) fn rejected(&mut self, id: u32, owner: u32, first: u64, c: &Candidate, stride: u32) {
        if let Some(r) = self.resident.get_mut(&id)
            && r.owner == owner && r.first_serial == first
            && let Some(source) = r.source.as_mut()
        {
            let slots = c.mesh.camera_slots();
            let count = c.mesh.clusters.iter().filter(|n| n.parent == 0)
                .map(Cluster::original_count).sum::<u32>();
            source.check = if slots > CAMERA_SLOTS {
                CookCheck::budget("raster_slots", slots, CAMERA_SLOTS)
            } else {
                if count > stride {
                    CookCheck::budget("arena_stride", count as usize, stride as usize)
                } else {
                    CookCheck::new("raster_material")
                }
            };
        }
    }

    // This describes the worker result separately from the current cut.
    // A paged candidate can leave the shortlist before its first draw.
    pub(super) fn model_range(&self, id: u32, owner: u32) -> Option<(u32,u32)> {
        let resident = self.resident.get(&id)?;
        let source = resident.source.as_ref()?;
        if resident.owner != owner || source.kind != ObjectKind::Model { return None; }
        Some((source.model_first?, source.draw_count()))
    }

    pub(super) fn kit_cook(&self, id: u32, owner: u32, c: &Candidate) -> Option<serde_json::Value> {
        self.cook_status(id, owner, c, ObjectKind::Kit)
    }

    pub(super) fn cook_status(
        &self, id: u32, owner: u32, c: &Candidate, kind: ObjectKind,
    ) -> Option<serde_json::Value> {
        let r = self.resident.get(&id)?;
        let source = r.source.as_ref()?;
        if r.owner != owner || source.kind != kind || c.kind != kind {
            return None;
        }
        let check = source.check;
        let path = if c.vertex_count == 0 && c.mesh.pages.is_empty() {
            "exact_replay"
        } else if c.mesh.pages.is_empty() {
            "pinned_exact"
        } else {
            "paged"
        };
        let replay_reason = (path == "exact_replay").then_some(match check.reason {
            "cooked_paged" | "cooked_exact" | "fitted_leaf_slots" | "fitted_leaf_nodes" => {
                "candidate_no_longer_retained"
            }
            reason => reason,
        });
        let asset = source.registration.as_ref().map(|binding| {
            let p = &binding.primitive;
            serde_json::json!({
                "source": p.key.source.as_ref(), "object": format!("{:016x}", p.key.object),
                "part": p.key.part, "scene_id": p.scene_id,
                "revision": p.revision.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                "original_material": p.original_material, "resolved_material": p.resolved_material,
                "baked_pose": binding.baked_pose,
                "upload_sha256": binding.signature.iter().map(|b| format!("{b:02x}")).collect::<String>(),
                "first_index": source.model_first, "index_count": source.draw_count(),
                "material_matches": c.materials.len() == c.mesh.clusters.len() && !c.materials.is_empty()
                    && c.materials.iter().all(|&m| m == p.resolved_material),
            })
        });
        Some(serde_json::json!({
            "asset": asset,
            "path": path, "worker_result": check.reason, "replay_reason": replay_reason,
            "observed": (check.limit != 0).then_some(check.observed),
            "limit": (check.limit != 0).then_some(check.limit),
            "active_slots": c.mesh.camera_slots(), "slot_capacity": CAMERA_SLOTS,
        }))
    }

    fn saved_bytes(&self) -> usize {
        self.saved.capacity() * size_of::<SavedKit>()
            + self.saved.iter().map(|item| item.bytes).sum::<usize>()
    }

    pub(super) fn registered_asset(&self, object: u32, owner: u32) -> Option<&Primitive> {
        self.resident.get(&object).filter(|r| r.owner == owner)
            .and_then(|r| r.source.as_ref()).and_then(|s| s.registration.as_deref())
            .map(|b| &b.primitive).filter(|p| p.scene_id == object)
    }

    fn queue_model(&mut self, base: u32, pending: PendingModel) {
        self.take_model(base);
        if !pending.parts.is_empty() || pending.ray.is_some() {
            self.rays.pending += usize::from(pending.ray.is_some());
            self.pending.insert(base, pending);
        }
    }

    fn take_model(&mut self, base: u32) -> Option<PendingModel> {
        let model = self.pending.remove(&base)?;
        self.rays.pending -= usize::from(model.ray.is_some());
        Some(model)
    }

    fn finish_model(
        &mut self, base: u32, publish: impl FnOnce(nanite::Model),
    ) -> Option<PendingModel> {
        let mut pending = self.take_model(base)?;
        if let Some(ray) = pending.ray.take() {
            self.rays.publish(base, ray, publish);
        }
        Some(pending)
    }

    fn cancel_or_retire_model(&mut self, base: u32, retire: impl FnOnce(crate::rt_scene::RtKey)) {
        if self.take_model(base).is_some_and(|p| p.ray.is_some()) {
            self.rays.cancelled += 1;
        }
        self.rays.remove(base, retire);
    }

    pub(super) fn ray_stats(&self) -> serde_json::Value {
        let r = &self.rays;
        serde_json::json!({
            "resident_models": r.registered.len(), "resident_triangles": r.triangles,
            "pending": r.pending,
            "published": r.published, "retired": r.retired, "cancelled": r.cancelled,
            "unsupported": r.refused, "disabled": r.disabled,
        })
    }

    pub(super) fn ray_triangles(&self, base: u32) -> Option<u64> {
        self.rays.registered.get(&base).copied()
    }

    pub(super) fn return_stats(&self) -> serde_json::Value {
        serde_json::json!({
            "entries": self.saved.len(), "bytes": self.saved_bytes(),
            "max_entries": RETURN_ENTRIES, "max_bytes": RETURN_BYTES,
            "restored": self.restored, "dropped": self.dropped,
        })
    }

    pub(super) fn keep_evicted(&mut self, id: u32, owner: u32, candidate: Candidate) {
        if !self.enabled() || !matches!(candidate.kind, ObjectKind::Kit | ObjectKind::Model) {
            return;
        }
        let Some(r) = self.resident.get(&id) else { return };
        if r.owner != owner || r.last_owned == 0 || r.last_owned < r.first_serial
            || !r.source.as_ref().is_some_and(|s| s.kind == candidate.kind)
        {
            return;
        }
        let Some(bytes) = cook_bytes(&candidate) else { return };
        if self.saved.capacity() == 0 {
            self.saved.reserve_exact(RETURN_ENTRIES);
        }
        let mut used = self.saved_bytes();
        if self.saved.len() == RETURN_ENTRIES || used + bytes > RETURN_BYTES {
            // Never evict a partial set for a cook that still cannot fit.
            let mut available = RETURN_BYTES - used;
            let mut older = false;
            for item in &self.saved {
                if (item.last_owned, item.id) < (r.last_owned, id) {
                    older = true;
                    available += item.bytes;
                }
            }
            if !older || available < bytes {
                self.dropped += 1;
                return;
            }
        }
        while self.saved.len() == RETURN_ENTRIES || used + bytes > RETURN_BYTES {
            let (oldest, _) = self.saved.iter().enumerate()
                .min_by_key(|(_, item)| (item.last_owned, item.id)).unwrap();
            self.dropped += 1;
            used -= self.saved.swap_remove(oldest).bytes;
        }
        self.saved.push(SavedKit {
            id, owner, first_serial: r.first_serial, last_owned: r.last_owned, bytes, candidate,
        });
    }

    // A source is rediscovered only after fresh cull feedback. The worker
    // already rebased its synthesized corners for this exact reservation.
    fn rediscovered(&mut self, id: u32) -> (u32, Candidate) {
        let r = &self.resident[&id];
        if let Some(at) = self.saved.iter().position(|item| item.id == id) {
            let item = self.saved.swap_remove(at);
            if item.owner == r.owner && item.first_serial == r.first_serial
                && item.last_owned == r.last_owned
            {
                // Reuse the opaque bounds used by discovery. The original
                // worker also saw glass and other independently drawn parts.
                let source = r.source.as_ref().unwrap();
                let mut candidate = item.candidate;
                candidate.min = source.min;
                candidate.max = source.max;
                self.restored += 1;
                return (r.owner, candidate);
            }
            self.dropped += 1;
        }
        (r.owner, r.source.as_ref().unwrap().candidate(id))
    }

    fn remove_range(&mut self, range: std::ops::Range<u32>) {
        self.saved.retain(|item| !range.contains(&item.id));
        while let Some((&id, _)) = self.resident.range(range.clone()).next() {
            self.resident.remove(&id);
        }
    }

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
            last_owned: 0,
            source,
        });
    }

    #[cfg(test)]
    pub(super) fn remove_tile(&mut self, tile: u32) {
        self.saved.retain(|item| item.owner != tile || item.candidate.kind == ObjectKind::Model);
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

    pub(super) fn activate(&mut self, bank: usize, id: u32, serial: u64) {
        self.active[bank] = Some(id);
        self.born[bank] = serial;
        if let Some(r) = self.catalog.resident.get_mut(&id) {
            r.last_owned = serial;
        }
    }

    pub(in crate::cluster_draw) fn retire_camera(&mut self) {
        self.catalog.bits.fill(0);
        self.catalog.recent.clear();
    }

    pub(super) fn camera_feedback_serial(&self) -> Option<u64> {
        self.catalog.enabled().then_some(self.catalog.serial)
    }

    pub(super) fn cold_capture_discovery(&mut self, retired: u64) -> usize {
        debug_assert!(self.active.iter().all(Option::is_none));
        self.retire_camera();
        // The old feedback can no longer be accepted. Start the bounded
        // feedback scan at one deterministic word rather than its old cursor.
        self.catalog.serial = self.catalog.serial.max(retired);
        self.catalog.cursor = 0;
        self.born.fill(0);
        let before = self.candidates.len();
        self.candidates.retain(|_, (_, c)| {
            !matches!(c.kind, ObjectKind::Building | ObjectKind::Landmark)
        });
        before - self.candidates.len()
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
            let (owner, c) = self.catalog.rediscovered(id);
            self.offer(id, owner, c);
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

    pub fn model_pages_enabled(&self) -> bool {
        self.camera_bytes() != 0
            && self.arena.as_ref().is_some_and(|a| a.shared())
            && self.raster.as_ref().and_then(|r| r.dynamic()).is_some()
    }

    pub fn queue_model_upload(&self, base: u32, up: &mut crate::authored::ModelUpload, base_i: u32) {
        self.queue_model_for_scene(base, up, 0, base_i, None);
    }

    pub fn queue_model_for_scene(
        &self, base: u32, up: &mut crate::authored::ModelUpload, base_v: u32, base_i: u32,
        scene: Option<&RtScene>,
    ) {
        let pages = up.camera_pages.take();
        self.queue_model_parts(base, &up.objects, &up.vertices, &up.indices, base_i, pages, scene.map(|s| (s, base_v)));
    }

    /// Existing callers without a worker cook keep exact face replay.
    pub fn queue_model(
        &self,
        base: u32,
        objects: &[GpuObject],
        vertices: &[Vertex],
        indices: &[u32],
        base_i: u32,
    ) {
        self.queue_model_parts(base, objects, vertices, indices, base_i, None, None);
    }

    fn queue_model_parts(
        &self, base: u32, objects: &[GpuObject], vertices: &[Vertex],
        indices: &[u32], base_i: u32, pages: Option<ModelPages>, scene: Option<(&RtScene, u32)>,
    ) {
        let Some(dynamic) = self.raster.as_ref().and_then(|r| r.dynamic()) else {
            return;
        };
        if u64::from(base) + objects.len() as u64 > self.object_count {
            return;
        }
        let mut pending = PendingModel::prepare(
            base, objects, vertices, indices, base_i, pages, |m| dynamic.opaque(m),
        );
        let limit = self.arena.as_ref().map_or(WORDS as u32, |a| a.kit_stride());
        pending.parts.retain(|(_, s)| s.draw_count() <= limit);
        let enabled = self.model_pages_enabled();
        pending.parents.retain(|c| enabled && dynamic.accepts(c)
            && pending.parts.binary_search_by_key(&c.object, |(id, _)| *id).is_ok());
        // The CPU arrays are transferred to the upload job immediately
        // after this call. Keep only the exact ranges and optional card plan.
        let rays = scene.filter(|_| self.model_pages_enabled());
        if let Some((scene, vertex_at)) = rays {
            pending.ray = pending.ray_model(
                base, objects, vertices, indices, vertex_at, base_i, |m| dynamic.opaque(m),
            ).and_then(|model| model.stage(scene, base, crate::rt_gi::lumen::scene::source::Source {
                vertices, indices, vertex_at, index_at: base_i,
            }));
        }
        let mut stream = self.stream.lock().unwrap();
        let catalog = &mut stream.kit.catalog;
        if rays.is_none() {
            catalog.rays.disabled += 1;
        } else if pending.ray.is_none() {
            catalog.rays.refused += 1;
        }
        catalog.queue_model(base, pending);
    }

    /// Only the clip upload observer reads these. Copy the signatures which
    /// prepare() has already checked against the final relocated buffers.
    /// A rejected worker binding must never appear as an ordinary sibling.
    pub(crate) fn pending_model_bindings(&self, base: u32) -> BTreeMap<u32, Option<(Primitive, [u8; 32], Option<u64>)>> {
        let stream = self.stream.lock().unwrap();
        stream.kit.catalog.pending.get(&base).map(PendingModel::upload_bindings).unwrap_or_default()
    }

    pub fn model_resident(&self, base: u32) {
        self.model_resident_in_scene(base, None);
    }

    pub fn model_resident_in_scene(&self, base: u32, scene: Option<&RtScene>) {
        if self.camera_bytes() == 0 {
            return;
        }
        let mut s = self.stream.lock().unwrap();
        let first = s.stats.submitted_serial + 1;
        let ready = if let Some(scene) = scene {
            s.kit.catalog.finish_model(base, |ray| ray.publish(scene, base))
        } else {
            s.kit.catalog.take_model(base)
        };
        if let Some(pending) = ready {
            pending.publish(&mut s.kit, base, first);
        }
    }

    pub fn remove_model(&self, queue: &wgpu::Queue, base: u32) {
        self.remove_model_from_scene(queue, base, None);
    }

    pub fn remove_model_from_scene(&self, queue: &wgpu::Queue, base: u32, scene: Option<&RtScene>) {
        if self.camera_bytes() == 0 {
            return;
        }
        let mut s = self.stream.lock().unwrap();
        if let Some(scene) = scene {
            s.kit.catalog.cancel_or_retire_model(base, |key| scene.remove(key));
        } else {
            s.kit.catalog.take_model(base);
        }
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
        s.kit.catalog.remove_range(range);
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

    fn register_model(part: usize) -> Option<Primitive> {
        crate::authored::model_primitive("mesh.glb", "placed-42", &"5a".repeat(32), part, 8, 0)
    }

    fn streamed_model() -> crate::authored::ModelUpload {
        streamed_grid(32)
    }

    fn streamed_grid(n: u32) -> crate::authored::ModelUpload {
        let mut vertices = Vec::new();
        let mut indices = vec![u32::MAX; 3];
        for y in 0..=n {
            for x in 0..=n {
                vertices.push(Vertex {
                    pos: [x as f32 - 16., y as f32 - 16., -40.],
                    normal: 0,
                    color: u32::MAX,
                });
                if x < n && y < n {
                    let i = y * (n + 1) + x;
                    let j = i + n + 1;
                    indices.extend([i, i + 1, j + 1, i, j + 1, j]);
                }
            }
        }
        let mut near = GpuObject::new(
            ObjectKind::Model, [-16., -16., -40.], [n as f32 - 16., n as f32 - 16., -40.],
            903, indices.len() as u32 - 3, 515,
        );
        near.lod_role = LOD_NEAR;
        near.lod_group = 7;
        near.material = 0;
        let mut far = near;
        far.lod_role = LOD_FAR;
        crate::authored::ModelUpload {
            camera_pages: None, building: 9, vertices, indices, objects: vec![far, near],
            source: eo_assets::LoadSource::Cache, load_ms: 0., triangles: 2 * u64::from(n).pow(2),
        }
    }

    #[test]
    fn camera_model_ray_export_survives_page_swaps_and_retires_before_reuse() {
        use crate::cluster_geometry::Residency;
        use crate::rt_scene::{RtKey, model_geoms};
        let mut up = streamed_model();
        up.objects.remove(0); // the footprint lives outside the queued upload
        let prepare = |up: &crate::authored::ModelUpload, v, i| {
            let mut pending = PendingModel::prepare(
                10, &up.objects, &up.vertices, &up.indices, i, None, |_| true,
            );
            pending.ray = pending.ray_model(10, &up.objects, &up.vertices, &up.indices, v, i, |_| true);
            assert!(pending.ray.is_some());
            pending
        };
        let mut roster = Roster::with_camera(&[], 1);
        roster.catalog.queue_model(10, prepare(&up, 515, 900));
        assert_eq!(roster.catalog.ray_stats()["pending"], 1);
        roster.catalog.cancel_or_retire_model(10, |_| panic!("cancel published a key"));
        assert!(roster.catalog.finish_model(10, |_| panic!("stale completion")).is_none());
        assert_eq!(roster.catalog.ray_stats()["cancelled"], 1);
        let mut pages = Residency::new(2, 1);
        for (serial, v, i) in [(5, 515, 900), (10, 43, 100)] {
            up.objects[0].base_vertex = v as i32;
            up.objects[0].first_index = i + 3;
            up.objects[0].material = serial as u32;
            let expected = model_geoms(&up.objects, i, &up.indices).0;
            roster.catalog.queue_model(10, prepare(&up, v, i));
            let mut exported = None;
            let ready = roster.catalog.finish_model(10, |ray| exported = Some(ray.geoms)).unwrap();
            ready.publish(&mut roster, 10, serial);
            let exported = exported.unwrap();
            assert_eq!(exported, expected);
            assert_eq!(roster.catalog.ray_triangles(10), Some(up.triangles));
            assert_eq!(roster.catalog.ray_stats()["resident_models"], 1);
            assert_eq!(roster.catalog.ray_stats()["resident_triangles"], up.triangles);
            assert_eq!(roster.catalog.ray_stats()["pending"], 0);
            let published = roster.catalog.rays.published;
            for page in [0, 1, 0, 1] {
                assert_eq!(pages.update(&[page], 1).len(), 1);
                assert!(roster.catalog.finish_model(10, |_| panic!("repeated BLAS")).is_none());
                assert_eq!(roster.catalog.rays.published, published);
                let g = exported[0];
                // Intersect the exact uploaded mesh at a non-edge sample.
                let start = (g.first_index - i) as usize;
                let hits: Vec<_> = up.indices[start..][..g.index_count as usize]
                    .chunks_exact(3).enumerate().filter_map(|(face, tri)| {
                        let [a, b, c] = [0, 1, 2].map(|k| {
                            Vec3::from(up.vertices[(g.base_vertex + tri[k] - v) as usize].pos)
                        });
                        let eye = glam::vec3(14.75, 14.25, 0.);
                        let dir = -Vec3::Z;
                        let p = dir.cross(c - a);
                        let det = (b - a).dot(p);
                        let u = (eye - a).dot(p) / det;
                        let q = (eye - a).cross(b - a);
                        let w = dir.dot(q) / det;
                        let t = (c - a).dot(q) / det;
                        (u >= 0. && w >= 0. && u + w <= 1. && t > 0.).then_some((face, g.material, t))
                    }).collect();
                assert_eq!(hits, [(2 * (30 * 32 + 30), serial as u32, 40.)]);
            }
            let mut removed = Vec::new();
            for _ in 0..2 { roster.catalog.cancel_or_retire_model(10, |key| removed.push(key)); }
            assert_eq!(removed, [RtKey::Model(10)]);
            roster.catalog.remove_range(10..11);
            assert_eq!(roster.catalog.ray_triangles(10), None);
            assert_eq!(roster.catalog.ray_stats()["resident_triangles"], 0);
        }
        assert_eq!((roster.catalog.rays.published, roster.catalog.rays.retired), (2, 2));
    }

    #[test]
    fn camera_model_ray_export_keeps_unbanked_spans_until_eviction() {
        use crate::rt_scene::{RtKey, model_geoms};
        let prepare = |up: &crate::authored::ModelUpload| {
            let objects = &up.objects[1..]; // the footprint lives outside the queued upload
            let mut pending = PendingModel::prepare(10, objects, &up.vertices, &up.indices, 900, None, |_| true);
            pending.ray = pending.ray_model(10, objects, &up.vertices, &up.indices, 515, 900, |_| true);
            pending
        };
        let mut roster = Roster::with_camera(&[], 1);
        // Two triangles, then 16,928. Both fit the ray scene, neither
        // fits the camera replay range. Only the upload can publish them.
        for n in [1, 92] {
            let up = streamed_grid(n);
            let expected = model_geoms(&up.objects[1..], 900, &up.indices).0;
            roster.catalog.queue_model(10, prepare(&up));
            assert_eq!(roster.catalog.rays.pending, 1);
            assert_eq!(roster.catalog.ray_triangles(10), None);
            roster.catalog.cancel_or_retire_model(10, |_| panic!("unpublished"));
            assert!(roster.catalog.finish_model(10, |_| panic!("cancelled")).is_none());
            roster.catalog.queue_model(10, prepare(&up));
            let pending = roster.catalog.finish_model(10, |model| {
                assert_eq!(model.geoms, expected);
                assert!(model.views.is_none());
            }).unwrap();
            assert_eq!(roster.catalog.rays.pending, 0);
            assert_eq!(roster.catalog.ray_triangles(10), Some(up.triangles));
            assert!(roster.catalog.finish_model(10, |_| panic!("double publication")).is_none());
            pending.publish(&mut roster, 10, 1);
            assert!(roster.catalog.resident.is_empty() && roster.candidates.is_empty());
            let mut retired = vec![];
            roster.catalog.cancel_or_retire_model(10, |k| retired.push(k));
            assert_eq!(retired, [RtKey::Model(10)]);
            assert_eq!(roster.catalog.ray_triangles(10), None);
        }

        // One oversized opaque sibling must not steal the other part's
        // camera view or let an invalid ray cut suppress the footprint.
        let mut up = streamed_grid(92);
        let mut sibling = up.objects[1];
        let large = WORDS as u32 + 3;
        up.objects[1].index_count = large;
        sibling.first_index += large;
        sibling.index_count -= large;
        up.objects.push(sibling);
        let pending = prepare(&up);
        assert_eq!(pending.parts.len(), 1);
        assert_eq!(pending.parts[0].0, 11);
        let ray = pending.ray.unwrap();
        assert_eq!(ray.geoms, model_geoms(&up.objects[1..], 900, &up.indices).0);
        let views = ray.views.unwrap();
        assert!(!views.complete);
        assert_eq!(views.ranges, [(1, sibling.index_count)]);
        up.vertices[0].normal = 26 << 24;
        assert!(prepare(&up).ray.is_none(), "animated large part");
        up.vertices[0].normal = 0;
        up.indices[3] = u32::MAX;
        assert!(prepare(&up).ray.is_none(), "missing large part vertex");
        assert!(prepare(&streamed_grid(301)).ray.is_none(), "over the ray triangle limit");
    }

    #[test]
    fn camera_model_ray_export_never_replaces_a_box_with_partial_opaque_geometry() {
        let mut up = streamed_model();
        let mut tiny = up.objects[1];
        tiny.index_count = 3;
        tiny.material = 1;
        tiny.first_index = 900;
        up.objects[0] = tiny;
        up.indices[..3].copy_from_slice(&[1, 2, 4]);
        let pending = PendingModel::prepare(
            10, &up.objects, &up.vertices, &up.indices, 900, None, |_| true,
        );
        assert_eq!(pending.parts.len(), 1);
        let export = |up: &crate::authored::ModelUpload, allow_tiny| {
            pending.ray_model(10, &up.objects, &up.vertices, &up.indices, 515, 900, |m| m == 0 || allow_tiny)
        };
        let exact = export(&up, true).unwrap();
        assert_eq!(exact.geoms, crate::rt_scene::model_geoms(&up.objects, 900, &up.indices).0);
        assert_eq!(exact.geoms[0].vertex_count, 5);
        let partial = exact.views.as_ref().unwrap();
        assert!(!partial.complete);
        assert_eq!(partial.ranges, [(1, exact.geoms[1].index_count)]);
        assert!(export(&up, false).is_none());
        up.objects[0].kind |= crate::scene::BLEND_BIT;
        let opaque = export(&up, false).unwrap();
        assert_eq!(opaque.geoms, exact.geoms[1..]);
        let views = opaque.views.unwrap();
        assert!(views.complete);
        assert_eq!(views.ranges, [(0, exact.geoms[1].index_count)]);
        up.objects[0] = tiny;
        up.objects[0].first_index = 903;
        assert!(export(&up, true).is_none(), "overlap");
        up.objects[0] = tiny;
        up.objects[1].base_vertex += 1;
        assert!(export(&up, true).is_none(), "stale arena location");
        up.objects[1].base_vertex -= 1;
        up.indices[0] = u32::MAX;
        assert!(export(&up, true).is_none(), "missing sibling vertex");
        up.indices[0] = 0;
        up.vertices[0].normal = 26 << 24;
        assert!(export(&up, true).is_none(), "animated sibling");
    }

    #[test]
    fn secondary_upload_matches_the_camera_binding_and_rejects_different_geometry() {
        let mut up = streamed_model();
        let budget = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pages = ModelPages::cook(&up, 900, &Default::default(), &budget, register_model).unwrap();
        let digest = pages.binding(1).unwrap().0.signature;
        // The control moves the addresses but has no page cook of its own.
        up.objects[1].first_index = 103;
        up.objects[1].base_vertex = 43;
        assert_eq!(up.secondary_signature(1, 100), Some(digest));
        up.indices.swap(3, 4);
        assert_ne!(up.secondary_signature(1, 100), Some(digest));
        up.indices.swap(3, 4);
        up.vertices[0].color ^= 1;
        assert_ne!(up.secondary_signature(1, 100), Some(digest));
        up.vertices[0].color ^= 1;
        up.objects[1].material += 1;
        assert_ne!(up.secondary_signature(1, 100), Some(digest));
        up.indices[3] = u32::MAX;
        assert_eq!(up.secondary_signature(1, 100), None);
    }

    #[test]
    fn camera_model_pages_wait_for_residency_and_fresh_near_vote_after_relocation() {
        let mut up = streamed_model();
        let budget = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let pages = ModelPages::cook(&up, 900, &Default::default(), &budget, register_model).unwrap();
        assert_eq!(pages.parents.len(), 1);
        assert_eq!(pages.parents[0].part, 1);
        // Both offsets can change after the worker finishes.
        up.objects[1].first_index = 103;
        up.objects[1].base_vertex = 43;
        let pending = PendingModel::prepare(
            10, &up.objects, &up.vertices, &up.indices, 100, Some(pages), |_| true,
        );
        assert_eq!(budget.load(std::sync::atomic::Ordering::Relaxed), 0);
        let mut roster = Roster::with_camera(&[], 1);
        roster.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));
        roster.catalog.pending.insert(10, pending);
        roster.feedback(4, &[u32::MAX]);
        roster.rediscover();
        assert_eq!(roster.next(), None);
        let ready = roster.catalog.pending.remove(&10).unwrap();
        ready.publish(&mut roster, 10, 5);
        assert_eq!(roster.catalog.len(), 1);
        assert_eq!(roster.next(), None);
        roster.feedback(5, &[1 << 10]); // HLOD still owns the far draw
        assert_eq!(roster.next(), None);
        roster.feedback(6, &[1 << 11]);
        assert_eq!(roster.next(), Some((0, 11)));
        let (owner, c) = &roster.candidates[&11];
        let status = roster.catalog.cook_status(11, *owner, c, ObjectKind::Model).unwrap();
        assert_eq!(status["path"], "paged");
        assert_eq!(status["worker_result"], "cooked_paged");
        assert_eq!(status["asset"]["part"], 1);
        assert_eq!(status["asset"]["scene_id"], 11);
        assert_eq!(status["asset"]["revision"], "5a".repeat(32));
        assert_eq!(status["asset"]["original_material"], 8);
        assert_eq!(status["asset"]["resolved_material"], 0);
        let m = &c.mesh;
        let pinned: u32 = m.clusters.iter().filter(|c| c.parent == 0).map(|c| c.coarse_count).sum();
        assert!(pinned > 0 && pinned < up.objects[1].index_count);
        let mut offsets: Vec<_> = m.clusters.iter().filter(|c| c.children == 0)
            .flat_map(|c| crate::cluster_geometry::shared::faces(m, c).iter().copied()).collect();
        offsets.sort_unstable();
        assert_eq!(offsets, (0..up.objects[1].index_count).step_by(3).collect::<Vec<_>>());
        // The camera may turn away and free the bank before returning.
        roster.activate(0, 11, 7);
        roster.active[0] = None;
        let (owner, c) = roster.candidates.remove(&11).unwrap();
        roster.catalog.keep_evicted(11, owner, c);
        assert_eq!(roster.catalog.saved.len(), 1);
        roster.catalog.remove_range(10..12);
        assert!(roster.catalog.saved.is_empty());
        assert_eq!(roster.catalog.len(), 0);
    }

    #[test]
    fn camera_model_pages_preserve_multipart_materials_votes_and_stale_siblings() {
        use crate::authored::{GpuMaterial, MaterialTable, model_primitive};
        use std::sync::atomic::Ordering::Relaxed;
        let mut up = streamed_model();
        let mut sibling = up.objects[1];
        sibling.material = 1;
        sibling.first_index = 900 + up.indices.len() as u32;
        up.indices.extend_from_within(3..);
        up.objects.push(sibling);
        let mut glass = sibling;
        glass.kind |= crate::scene::BLEND_BIT;
        up.objects.push(glass);
        let mut materials = MaterialTable::default();
        materials.gpu.push(GpuMaterial::vertex_colour());
        let budget = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let register = |part: usize| {
            assert!(matches!(part, 1 | 2));
            model_primitive("mesh.glb", "placed-42", &"5a".repeat(32), part, 7 + part as u32, part as u32 - 1)
        };
        let cook = |up: &crate::authored::ModelUpload| ModelPages::cook(up, 900, &materials, &budget, register).unwrap();
        let pages = cook(&up);
        assert_eq!(pages.parents.len(), 2);
        assert_eq!(budget.load(Relaxed), 2);
        let prepared = PendingModel::prepare(
            10, &up.objects, &up.vertices, &up.indices, 900, Some(pages), |_| true,
        );
        assert_eq!(budget.load(Relaxed), 0);
        assert_eq!(prepared.parents.len(), 2);
        let verified = prepared.upload_bindings();
        assert_eq!(verified.len(), 2);
        for part in [1usize, 2] {
            let id = 10 + part as u32;
            let (primitive, signature, baked) = verified[&id].as_ref().unwrap();
            assert!(baked.is_none());
            assert_eq!(primitive.scene_id, id);
            assert_eq!(Some(*signature), up.secondary_signature(part, 900));
        }
        let mut roster = Roster::with_camera(&[], 1);
        roster.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));
        prepared.publish(&mut roster, 10, 5);
        assert_eq!(roster.catalog.len(), 2);
        for id in [11,12] {
            let (owner, candidate) = &roster.candidates[&id];
            assert_eq!(*owner, 10);
            let asset = roster.catalog.registered_asset(id, *owner).unwrap();
            assert_eq!(asset.key.part, id - 10);
            assert_eq!((asset.scene_id,asset.original_material,asset.resolved_material), (id,id-3,id-11));
            assert!(candidate.materials.iter().all(|&m| m == id-11));
            assert!(!candidate.mesh.pages.is_empty());
            let o = up.objects[id as usize - 10];
            assert_eq!(roster.catalog.model_range(id, 10), Some((o.first_index,o.index_count)));
        }
        assert_eq!(roster.next(), None);
        roster.feedback(5, &[1 << 12]);
        assert_eq!(roster.next(), Some((0,12)));
        roster.activate(0,12,6);
        assert_eq!(roster.next(), None);
        roster.feedback(6, &[(1 << 11) | (1 << 12)]);
        assert_eq!(roster.next(), Some((1,11)));

        // A late material change invalidates only that part. Keep a complete
        // exact recipe for the stale slot and the surviving sibling's pages.
        let pages = cook(&up);
        up.objects[2].material = 0;
        let changed = PendingModel::prepare(
            80, &up.objects, &up.vertices, &up.indices, 900, Some(pages), |_| true,
        );
        assert_eq!(changed.parents.len(), 1);
        assert_eq!(changed.parents[0].object, 81);
        assert_eq!(changed.parts[1].1.check.reason, "changed_upload");
        assert!(changed.parts[1].1.registration.is_none());
        let verified = changed.upload_bindings();
        assert!(verified[&81].is_some());
        assert!(verified[&82].is_none());
        assert_eq!(changed.parts[1].1.draw_count(), sibling.index_count);
        up.objects[2].material = 1;

        budget.store(OFFERS - 1, Relaxed);
        let limited = cook(&up);
        assert_eq!(limited.parents.len(), 1);
        assert_eq!(budget.load(Relaxed), OFFERS);
        drop(limited);
        assert_eq!(budget.load(Relaxed), OFFERS - 1);
    }

    #[test]
    fn camera_model_pages_require_the_placed_asset_and_direct_uv_contract() {
        use crate::authored::{F_UV0_MAPS, MaterialTable, model_primitive};
        let mut up = streamed_model();
        let mut materials = MaterialTable::default();
        let budget = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let revision = "5a".repeat(32);
        let first = register_model(1).unwrap();
        let other = model_primitive("mesh.glb", "placed-43", &revision, 1, 8, 0).unwrap();
        assert_eq!(first.revision, other.revision);
        assert_ne!(first.key, other.key);
        assert!(model_primitive("mesh.glb", "placed-42", "bad", 1, 8, 0).is_none());
        assert!(ModelPages::cook(&up, 900, &materials, &budget, |i| {
            model_primitive("mesh.glb", "placed-42", &revision, i, 8, 1)
        }).is_none(), "material rebinding requires a fresh registration");
        up.objects[1].min[0] += 1.;
        assert!(ModelPages::cook(&up, 900, &materials, &budget, register_model).is_none());
        up.objects[1].min[0] -= 1.;
        materials.gpu[0].flags |= F_UV0_MAPS;
        // A non-finite half denotes a pair of UV sets, never an inline UV.
        up.vertices[0].color = 0x7c00_0001;
        assert!(ModelPages::cook(&up, 900, &materials, &budget, register_model).is_none());
        let exact = PendingModel::prepare(10, &up.objects, &up.vertices, &up.indices, 900, None, |_| true);
        assert_eq!(exact.parts.len(), 1);
        assert_eq!(exact.parts[0].1.draw_count(), up.objects[1].index_count);
        assert_eq!(budget.load(std::sync::atomic::Ordering::Relaxed), 0);
    }

    #[test]
    fn camera_model_pages_reject_changed_uploads_and_preserve_exact_fallback() {
        let mut up = streamed_model();
        let mut materials = crate::authored::MaterialTable::default();
        let budget = Arc::new(std::sync::atomic::AtomicUsize::new(OFFERS));
        assert!(ModelPages::cook(&up, 900, &materials, &budget, register_model).is_none());
        budget.store(0, std::sync::atomic::Ordering::Relaxed);
        materials.gpu[0].flags |= crate::authored::F_GLASS;
        assert!(ModelPages::cook(&up, 900, &materials, &budget, register_model).is_none());
        materials.gpu[0].flags &= !crate::authored::F_GLASS;
        let pages = ModelPages::cook(&up, 900, &materials, &budget, register_model).unwrap();
        up.vertices[0].pos[0] -= 1.;
        let pending = PendingModel::prepare(
            10, &up.objects, &up.vertices, &up.indices, 900, Some(pages), |_| true,
        );
        assert!(pending.parents.is_empty());
        let mut r = Roster::with_camera(&[], 1);
        pending.publish(&mut r, 10, 1);
        let (owner, c) = r.catalog.rediscovered(11);
        let status = r.catalog.cook_status(11, owner, &c, ObjectKind::Model).unwrap();
        assert_eq!(status["path"], "exact_replay");
        assert_eq!(status["replay_reason"], "changed_upload");
        let baseline = PendingModel::prepare(10, &up.objects, &up.vertices, &up.indices, 900, None, |_| true);
        let exact = baseline.parts[0].1.candidate(11);
        assert_eq!(c.mesh.coarse_indices, exact.mesh.coarse_indices);
        assert_eq!(c.mesh.coarse_indices.len() * 3, up.objects[1].index_count as usize);
        assert!(PendingModel::prepare(10, &up.objects, &up.vertices, &up.indices, 900, None, |_| false)
            .parts.is_empty());
    }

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

    // Same four source faces and one coarse triangle as the GPU cull test.
    fn paged_kit() -> (Source, Candidate) {
        let source = Source::read(ObjectKind::Kit, 40, &vertices(), &[0, 1, 2].repeat(4)).unwrap();
        let mut c = source.candidate(0);
        c.vertex_count = 3;
        let mesh = Arc::get_mut(&mut c.mesh).unwrap();
        mesh.pages.push(std::mem::replace(&mut mesh.coarse_indices, vec![0, 1, 2]));
        mesh.clusters[0].coarse_count = 3;
        mesh.clusters[0].fine_count = 12;
        mesh.clusters[0].page = 0;
        mesh.clusters[0].error_m = 0.16;
        (source, c)
    }

    fn turn_away() -> Roster {
        let mut r = Roster::with_camera(&[], 3);
        let (source, c) = paged_kit();
        r.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));
        r.catalog.register(64, 7, 1, Some(source));
        r.offer(64, 7, c);
        r.feedback(1, &[0, 0, 1]);
        assert_eq!(r.next(), Some((0, 64)));
        r.activate(0, 64, 2);

        r.view(&Camera::new(Vec3::ZERO, std::f32::consts::PI, 0., 1.));
        let mut v = vertices();
        for p in &mut v { p.pos[2] = 3.; }
        let other = Source::read(ObjectKind::Model, 4, &v, &[0, 1, 2].repeat(4)).unwrap();
        r.feedback(2, &[u32::MAX, u32::MAX, 0]);
        for id in 0..OFFERS as u32 {
            r.offer(id, id, other.candidate(id));
            if id < BANKS as u32 {
                let (bank, next) = r.next().unwrap();
                r.activate(bank, next, 3 + u64::from(id));
            }
        }
        assert!(!r.active.contains(&Some(64)));
        assert!(!r.candidates.contains_key(&64));
        assert_eq!(r.catalog.saved.len(), 1);
        r
    }

    #[test]
    fn camera_kit_cook_reason_tracks_slot_pressure_and_retires_with_owner() {
        let (source, mut candidate) = paged_kit();
        let exact = source.candidate(42);
        let mut catalog = Catalog::default();
        catalog.register(42, 7, 10, Some(source));
        let mesh = Arc::get_mut(&mut candidate.mesh).unwrap();
        // The four paged faces need one slot. Each 255-face exact run
        // needs two. Together these fit the node and face limits but
        // require one raster slot more than a camera bank contains.
        for _ in 0..CAMERA_SLOTS / 2 {
            mesh.clusters.push(Cluster {
                coarse_first: mesh.coarse_indices.len() as u32,
                coarse_count: 255 * 3,
                page: MISSING,
                ..Cluster::zeroed()
            });
            let start = 12 + 3 * (mesh.coarse_indices.len() as u32 - 3);
            mesh.coarse_indices.extend((start..start + 255 * 3).step_by(3));
        }
        assert!(mesh.clusters.len() <= capacity(true).0);
        assert!(mesh.coarse_indices.len() <= WORDS);
        assert_eq!(mesh.camera_slots(), CAMERA_SLOTS + 1);
        catalog.rejected(42, 7, 10, &candidate, CAMERA_WORDS as u32);
        let report = catalog.kit_cook(42, 7, &exact).unwrap();
        assert_eq!(report["path"], "exact_replay");
        assert_eq!(report["worker_result"], "raster_slots");
        assert_eq!(report["observed"], CAMERA_SLOTS + 1);
        assert_eq!(report["limit"], CAMERA_SLOTS);
        assert_eq!(report["active_slots"], 1);
        assert!(catalog.kit_cook(42, 8, &exact).is_none());
        catalog.remove_range(42..43);
        assert!(catalog.kit_cook(42, 7, &exact).is_none());
        catalog.register(42, 7, 12, Some(paged_kit().0));
        catalog.rejected(42, 7, 10, &candidate, CAMERA_WORDS as u32);
        assert_ne!(catalog.kit_cook(42, 7, &exact).unwrap()["worker_result"], "raster_slots");
    }

    #[test]
    fn camera_replay_kit_return_restores_pages_after_a_full_turn_and_park() {
        let mut r = turn_away();
        r.retire_camera();
        r.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));
        r.rediscover();
        assert_eq!(r.next(), None);
        r.feedback(20, &[0, 0, 1]);
        r.rediscover();
        assert_eq!(r.next().unwrap().1, 64);
        let (owner, c) = &r.candidates[&64];
        assert_eq!((*owner, c.object, c.vertex_count), (7, 0, 3));
        assert_eq!(c.materials, [42]);
        assert_eq!(c.mesh.pages[0], [0, 3, 6, 9]);
        assert_eq!(c.mesh.clusters[0].fine_count, 12);
        assert!(c.mesh.clusters[0].error_m > 0.);
        assert!(r.catalog.saved.is_empty());
        assert_eq!(r.catalog.restored, 1);
    }

    #[test]
    fn camera_replay_kit_return_uses_the_same_opaque_distance_as_a_cold_source() {
        let mut r = turn_away();
        r.retire_camera();
        r.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));
        // The full building reaches the camera. Only its opaque wall
        // should compete against the closer building at two metres.
        r.catalog.saved[0].candidate.max.z = 0.;
        r.feedback(20, &[0, 0, 3]);
        r.rediscover();
        let (mut source, mut closer) = paged_kit();
        source.min.z = -2.;
        source.max.z = -2.;
        closer.min = source.min;
        closer.max = source.max;
        r.catalog.register(65, 8, 1, Some(source));
        r.offer(65, 8, closer);
        assert_eq!(r.next().unwrap().1, 65);
        let (_, saved) = &r.candidates[&64];
        let cold = r.catalog.resident[&64].source.as_ref().unwrap().candidate(64);
        assert_eq!(saved.score(&r), cold.score(&r));
        assert_eq!(saved.mesh.pages.len(), 1);
    }

    #[test]
    fn camera_replay_kit_return_retires_reused_ranges_and_rejects_old_feedback() {
        for tile in [7, 8] {
            let mut r = turn_away();
            r.catalog.remove_range(64..65);
            assert!(r.catalog.saved.is_empty());
            let replacement = Source::read(ObjectKind::Kit, 70, &vertices(), &[0, 1, 2].repeat(4)).unwrap();
            r.catalog.register(64, tile, 21, Some(replacement));
            r.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));
            r.feedback(20, &[0, 0, 1]);
            r.rediscover();
            assert_eq!(r.next(), None);
            r.feedback(21, &[0, 0, 1]);
            r.rediscover();
            assert_eq!(r.next().unwrap().1, 64);
            let (owner, c) = &r.candidates[&64];
            assert_eq!(*owner, tile);
            assert!(c.mesh.pages.is_empty());
            assert_eq!(c.materials, [72]);
            assert_eq!(r.catalog.restored, 0);
        }
    }

    #[test]
    fn camera_replay_kit_return_bounds_count_and_spare_capacity() {
        let mut r = Roster::with_camera(&[], 2);
        for id in 0..=RETURN_ENTRIES as u32 {
            let (source, c) = paged_kit();
            r.catalog.register(id, 7, 1, Some(source));
            r.activate(0, id, u64::from(id) + 1);
            r.active[0] = None;
            r.catalog.keep_evicted(id, 7, c);
        }
        assert_eq!(r.catalog.saved.len(), RETURN_ENTRIES);
        assert_eq!(r.catalog.dropped, 1);
        assert!(r.catalog.rediscovered(0).1.mesh.pages.is_empty());
        assert!(!r.catalog.rediscovered(1).1.mesh.pages.is_empty());
        r.catalog.remove_tile(7);
        assert!(r.catalog.saved.is_empty());

        for id in 0..4 {
            let (source, mut c) = paged_kit();
            r.catalog.register(id, 9, 40, Some(source));
            if id > 0 {
                r.activate(0, id, 40 + u64::from(id));
                r.active[0] = None;
            }
            // Maintain the same logical face count but charge all spare capacity.
            let page = &mut Arc::get_mut(&mut c.mesh).unwrap().pages[0];
            page.reserve_exact(if id == 3 { RETURN_BYTES / 4 } else { RETURN_BYTES / 8 });
            r.catalog.keep_evicted(id, 9, c);
            assert!(r.catalog.saved_bytes() <= RETURN_BYTES);
            if id == 0 { assert!(r.catalog.saved.is_empty()); }
        }
        assert_eq!(r.catalog.saved.len(), 1);
        assert_eq!(r.catalog.saved[0].id, 2);
        assert_eq!(r.catalog.dropped, 3);
    }

    #[test]
    fn camera_replay_rotates_dense_feedback_to_sparse_near_challenger() {
        let mut r = Roster::with_camera(&[], 260);
        r.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));

        // 8,194 hits. The conservative full-word budget stops after
        // 8,161 here, before a sparse high ID near the end of the bitmap.
        let mut bits = vec![0u32; 260];
        bits[..255].fill(u32::MAX);
        bits[255] = 1 << 31;
        bits[256] = u32::MAX;
        bits[259] = 1 << 31;
        let challenger = 259 * 32 + 31;
        assert_eq!(bits.iter().map(|w| w.count_ones()).sum::<u32>(), 8194);
        r.feedback(1, &bits);

        // Fill every bank with actual admitted farther models before the
        // challenger becomes discoverable. No thousands of candidate cooks.
        let mut distant = vertices();
        for v in &mut distant { v.pos[2] = -50.; }
        let far = Source::read(ObjectKind::Model, 40, &distant, &[0, 1, 2].repeat(4)).unwrap();
        for id in 0..BANKS as u32 {
            r.catalog.register(id, 1, 1, Some(Source::read(ObjectKind::Model, 40, &distant, &[0, 1, 2].repeat(4)).unwrap()));
            r.offer(id, 1, far.candidate(id));
            let (bank, selected) = r.next().unwrap();
            assert_eq!(selected, id);
            r.activate(bank, selected, 1);
        }
        assert!(r.active.iter().all(Option::is_some));
        let near = Source::read(ObjectKind::Model, 70, &vertices(), &[0, 1, 2].repeat(4)).unwrap();
        r.catalog.register(challenger, 99, 1, Some(near));
        assert!(r.catalog.visible(challenger));
        assert!(r.catalog.recent.len() <= 8192);
        assert!(!r.catalog.recent.contains(&challenger));
        r.rediscover();
        assert!(!r.candidates.contains_key(&challenger));
        assert_eq!(r.next(), None);

        // A reread of the consumed serial, or an old map callback after
        // retirement, must neither admit the challenger nor consume a turn.
        r.feedback(1, &bits);
        r.rediscover();
        assert_eq!(r.next(), None);
        r.retire_camera();
        r.feedback(1, &bits);
        r.rediscover();
        assert!(!r.catalog.visible(challenger));
        assert_eq!(r.next(), None);

        r.feedback(2, &bits);
        assert!(r.catalog.recent.len() <= 8192);
        assert!(r.catalog.recent.contains(&challenger));
        r.rediscover();
        let (bank, selected) = r.next().unwrap();
        assert_eq!(selected, challenger);
        assert!(r.active[bank].is_some_and(|id| id < BANKS as u32));
        let (owner, candidate) = &r.candidates[&selected];
        assert_eq!(*owner, 99);
        assert_eq!(candidate.materials, [70]);
        r.activate(bank, selected, 2);
        assert!(r.current(bank, 2));
        assert!(!r.current(bank, 1));
    }

    #[test]
    fn camera_replay_return_cap_evicts_oldest_actually_admitted_kit() {
        // Models fill the shortlist and its banks; each kit enters a bank,
        // becomes absent, is replaced by a model, and finally leaves the
        // shortlist through normal offer pressure.
        let first_kit = (OFFERS + RETURN_ENTRIES + 1).next_multiple_of(32) as u32;
        let words = (first_kit as usize + RETURN_ENTRIES + 1).div_ceil(32);
        let mut r = Roster::with_camera(&[], words);
        r.view(&Camera::new(Vec3::ZERO, 0., 0., 1.));
        let mut model_bits = vec![0u32; words];
        for id in 0..OFFERS + RETURN_ENTRIES + 1 {
            model_bits[id / 32] |= 1 << (id % 32);
        }
        let mut serial = 1u64;
        r.feedback(serial, &model_bits);
        let mut distant = vertices();
        for v in &mut distant { v.pos[2] = -30.; }
        let model = Source::read(ObjectKind::Model, 7, &distant, &[0, 1, 2].repeat(4)).unwrap();
        for id in 0..OFFERS as u32 {
            r.offer(id, id, model.candidate(id));
        }
        for _ in 0..BANKS {
            let (bank, id) = r.next().unwrap();
            r.activate(bank, id, serial);
        }
        assert_eq!(r.next(), None);
        assert_eq!(r.candidates.len(), OFFERS);

        for offset in 0..=RETURN_ENTRIES as u32 {
            let id = first_kit + offset;
            let owner = 1000 + id;
            serial += 1;
            let mut bits = model_bits.clone();
            bits[id as usize / 32] |= 1 << (id % 32);
            r.feedback(serial, &bits);
            let (source, cooked) = paged_kit();
            r.catalog.register(id, owner, serial, Some(source));
            r.offer(id, owner, cooked);
            let (bank, selected) = r.next().unwrap();
            assert_eq!(selected, id);
            r.activate(bank, selected, serial);

            serial += 1;
            r.feedback(serial, &model_bits);
            let (replacement_bank, replacement) = r.next().unwrap();
            assert_eq!(replacement_bank, bank);
            assert!(replacement < first_kit);
            r.activate(replacement_bank, replacement, serial);
            let fresh_model = OFFERS as u32 + offset;
            r.offer(fresh_model, fresh_model, model.candidate(fresh_model));
            assert_eq!(r.candidates.len(), OFFERS);
            assert!(!r.candidates.contains_key(&id));
            assert!(r.catalog.saved.iter().any(|entry| entry.id == id && entry.owner == owner));
            assert!(r.catalog.saved.len() <= RETURN_ENTRIES && r.catalog.saved_bytes() <= RETURN_BYTES);
        }
        assert_eq!(r.catalog.saved.len(), RETURN_ENTRIES);
        assert_eq!(r.catalog.dropped, 1);
        assert!(!r.catalog.saved.iter().any(|entry| entry.id == first_kit));

        // The oldest remains a valid resident source, but its return must
        // now be exact cold replay. The next-oldest can restore the pages.
        serial += 1;
        let mut bits = vec![0u32; words];
        bits[first_kit as usize / 32] |= 1 << (first_kit % 32);
        r.feedback(serial, &bits);
        r.rediscover();
        let (bank, id) = r.next().unwrap();
        assert_eq!(id, first_kit);
        assert!(r.candidates[&id].1.mesh.pages.is_empty());
        assert_eq!(r.catalog.restored, 0);
        r.activate(bank, id, serial);

        serial += 1;
        let retained = first_kit + 1;
        bits.fill(0);
        bits[retained as usize / 32] |= 1 << (retained % 32);
        r.feedback(serial, &bits);
        r.rediscover();
        let (bank, id) = r.next().unwrap();
        assert_eq!(id, retained);
        let (owner, candidate) = &r.candidates[&id];
        assert_eq!(*owner, 1000 + retained);
        assert_eq!(candidate.mesh.pages[0], [0, 3, 6, 9]);
        assert_eq!(r.catalog.restored, 1);
        r.activate(bank, id, serial);

        // Dropping another cached owner's range removes its cook. Neither
        // stale nor fresh feedback carrying its former address can restore it.
        let retired = first_kit + RETURN_ENTRIES as u32;
        r.catalog.remove_tile(1000 + retired);
        assert!(!r.catalog.resident.contains_key(&retired));
        assert!(!r.catalog.saved.iter().any(|entry| entry.id == retired));
        r.retire_camera();
        bits.fill(0);
        bits[retired as usize / 32] |= 1 << (retired % 32);
        r.feedback(serial, &bits);
        r.rediscover();
        assert!(!r.candidates.contains_key(&retired));
        r.feedback(serial + 1, &bits);
        r.rediscover();
        assert!(!r.candidates.contains_key(&retired));
        assert_eq!(r.catalog.restored, 1);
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
        assert_eq!(upload.sources[0].1.check.reason, "cooked_paged");
        assert_eq!(upload.sources[1].1.check.reason, "below_minimum");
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
        assert_eq!(upload.sources[0].1.check.reason, "corner_allocation_failed");
        assert_eq!(upload.sources[1].1.check.reason, "below_minimum");
        assert_eq!(
            upload.sources[0].1.candidate(33).mesh.coarse_indices,
            expected
        );
        assert_eq!((a.vbytes, a.ibytes), original);
    }

    fn wide_door() -> (PackBuilding, Vec<Vertex>, Vec<u32>) {
        let mut v = Vec::new();
        let mut indices = Vec::new();
        for y in 0..=32 {
            for x in 0..=64 {
                let i = y * 65 + x;
                v.push(Vertex {
                    pos: [x as f32 * 0.05, y as f32 * 0.05, -3.],
                    normal: i + 1,
                    color: 2 << 24,
                });
                if x < 64 && y < 32 {
                    indices.extend([i, i + 1, i + 66, i, i + 66, i + 65]);
                }
            }
        }
        assert_eq!(indices.len(), WORDS / 4);
        let door = v.len() as u32;
        v.extend(vertices().into_iter().take(3));
        indices.extend([door, door + 1, door + 2].repeat((CAMERA_WORDS - indices.len()) / 3));
        let b = PackBuilding {
            min: [-2., -1., -4.],
            max: [4., 2., -2.],
            vertex_count: v.len() as u32,
            index_count: CAMERA_WORDS as u32,
            door_first: door,
            door_count: 3,
            ..Default::default()
        };
        (b, v, indices)
    }

    #[test]
    fn camera_kit_rejects_split_palette_overflow_before_packing_corners() {
        use crate::cluster_geometry::Storage;
        let (mut b, mut v, mut indices) = wide_door();
        b.door_count = 0;
        let next = v.len() as u32;
        v.extend(vertices().into_iter().skip(3).take(3));
        b.vertex_count = v.len() as u32;
        // The exact sort can place all 4,096 A faces together. The
        // worker must store 4,095 A + 1 B in the fixed prefix and
        // 1 A + 28,671 B in the tail, costing two more raster slots.
        let boundary = WORDS / 4;
        let face = [next, next + 1, next + 2];
        indices[boundary - 3..boundary].copy_from_slice(&face);
        for tri in indices[boundary + 3..].chunks_exact_mut(3) {
            tri.copy_from_slice(&face);
        }
        let exact = Source::near(&b, 40, &v, &indices).unwrap().candidate(0);
        assert_eq!(exact.mesh.camera_slots(), CAMERA_SLOTS);
        let config = KitConfig { camera: true, storage: Storage::Shared, cache_dir: None };
        let mut mesh = cook_near(&b, &v, &indices, 40, &config).unwrap();
        fit_wide_kit(&mut mesh);
        let failure = capacity_failure(&mesh, true, true).unwrap();
        assert_eq!(failure.reason, "raster_slots");
        assert_eq!(failure.observed as usize, CAMERA_SLOTS + 2);
        assert_eq!(failure.limit as usize, CAMERA_SLOTS);
        // A malformed worker result over the node budget must also fail
        // even when no material change would require a second block.
        let leaf = mesh.clusters[0];
        mesh.clusters.resize(capacity(true).0 + 1, leaf);
        assert_eq!(capacity_failure(&mesh, true, true).unwrap().reason, "nodes");
    }

    #[test]
    fn camera_kit_wide_page_fit_preserves_all_leaf_faces_and_live_door() {
        use crate::cluster_geometry::{Storage, hierarchy, shared};
        let (b, v, indices) = wide_door();
        let tail = (WORDS / 4) as u32;
        let dir = std::env::temp_dir().join(format!(
            "eo-wide-kit-{}-{}", std::process::id(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()
        ));
        let config = KitConfig { camera: true, storage: Storage::Shared, cache_dir: Some(dir.clone()) };
        let mut mesh = cook_near(&b, &v, &indices, 40, &config).unwrap();
        let mut warm = cook_near(&b, &v, &indices, 40, &config).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!mesh.cache_hit && warm.cache_hit);
        assert!(!mesh.extra_vertices.is_empty());
        assert!(mesh.camera_slots() > CAMERA_SLOTS);
        let before: Vec<_> = mesh.clusters.iter().filter(|c| c.children == 0)
            .map(|c| {
                let words = if c.parent == 0 {
                    &mesh.coarse_indices
                } else {
                    &mesh.pages[mesh.clusters[c.parent as usize - 1].page as usize]
                };
                let start = c.coarse_first as usize;
                let len = if c.page == MISSING { c.coarse_count / 3 } else { c.coarse_count };
                (shared::faces(&mesh, c).to_vec(), words[start..start + len as usize].to_vec())
            }).collect();
        assert!(fit_wide_kit(&mut mesh).is_some());
        assert!(fit_wide_kit(&mut warm).is_some());
        assert_eq!(mesh.coarse_indices, warm.coarse_indices);
        assert_eq!(mesh.pages, warm.pages);
        assert!(capacity_failure(&mesh, true, true).is_none());
        assert_eq!(mesh.camera_slots(), CAMERA_SLOTS);
        assert!(!mesh.pages.is_empty());
        assert!(hierarchy::valid(&mesh.clusters, mesh.coarse_indices.len(), &mesh.pages, true));
        assert!(mesh.coarse_indices.len() <= WORDS);
        assert!(palette_materials(&mesh, &v, &indices, 40).unwrap().iter().all(|&m| m == 42));
        assert_eq!(mesh.clusters.len(), before.len());
        let mut seen = Vec::new();
        for (leaf, (original, coarse)) in mesh.clusters.iter().zip(before) {
            assert_eq!(leaf.parent, 0);
            let start = leaf.coarse_first as usize;
            assert_eq!(mesh.coarse_indices[start..start + coarse.len()], coarse);
            let offsets = shared::faces(&mesh, leaf);
            assert_eq!(offsets, original);
            if offsets.iter().any(|&offset| offset >= tail) {
                assert_eq!(leaf.page, MISSING);
                assert_eq!((leaf.min, leaf.max), (b.min, b.max));
            }
            seen.extend_from_slice(offsets);
        }
        seen.sort_unstable();
        assert_eq!(seen, (0..CAMERA_WORDS as u32).step_by(3).collect::<Vec<_>>());
        assert!(fit_wide_kit(&mut mesh).is_none());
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
        // a plan's panes are one clear object more
        let clear = (a.pack.buildings[0].tier_a_index_count, a.pack.buildings[0].plan_pane_index_count);
        (a.pack.buildings[0].tier_a_index_count, a.pack.buildings[0].plan_pane_index_count) = (6, 3);
        assert_eq!(Upload::sources(&a, 40, |b| b != 0)[0].0, 5);
        (a.pack.buildings[0].tier_a_index_count, a.pack.buildings[0].plan_pane_index_count) = clear;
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

#[cfg(test)]
#[test]
fn lab_cold_discovery_retires_old_votes_but_keeps_cooked_and_pinned_sources() {
    let mut r = Roster::new(&[1]);
    r.catalog.bits = vec![0; 2];
    let object = GpuObject::new(ObjectKind::Building, [0.;3], [1.;3], 701, 3 * 257, -48);
    let model = GpuObject::new(ObjectKind::Model, [0.;3], [1.;3], 702, 3 * 257, -48);
    r.offer(2, 2, exact(2, ObjectKind::Building, &object).unwrap());
    r.offer(3, 7, exact(3, ObjectKind::Model, &model).unwrap());
    r.catalog.register(3, 7, 1, None);
    r.feedback(11, &[1 << 3, 0]);
    assert!(r.catalog.visible(3));
    assert!(r.next().is_some());
    r.catalog.cursor = 1;
    assert_eq!(r.cold_capture_discovery(12), 1);
    assert_eq!(r.candidates.keys().copied().collect::<Vec<_>>(), [3]);
    assert!(r.pinned.contains(&1) && r.catalog.resident.contains_key(&3));
    assert_eq!(r.catalog.cursor, 0);
    assert!(r.next().is_none());
    r.feedback(12, &[1 << 3, 0]);
    assert!(r.next().is_none());
    r.feedback(13, &[1 << 3, 0]);
    assert_eq!(r.camera_feedback_serial(), Some(13));
    assert!(r.next().is_some());
}
