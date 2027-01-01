//! Bounded triangle clusters for opaque scene objects.
//!
//! Roots have a pinned index range. A refinement page holds original
//! triangles or complete sibling groups. A kit worker can append corner
//! copies to preserve attributes at coarse levels. Leaves retain the source.
//! A missing page therefore changes accuracy, never coverage. The caller keeps
//! the source material, base vertex and ordinary object/LOD visibility tests.
//! Cook only the selected objects of a resident tile or upload batch.

use crate::scene::{BLEND_BIT, GpuObject, Vertex};
use anyhow::{Result, ensure};
use bytemuck::{Pod, Zeroable};
use glam::DVec3;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::path::Path;

mod boundary;
pub mod brick;
mod disk_pages;
pub(crate) mod fine_reads;
pub(crate) mod stream_cache;
pub(crate) mod hierarchy;
pub(crate) mod nanite_pages;
pub(crate) mod packed_pages;
mod page_assignment;
pub use page_assignment::PageReport;
pub(crate) mod shared;
pub mod submission;
mod vertices;
use vertices::Packet;

pub const PAGE_INDICES: usize = 4096; // 16 KiB per GPU slot, no cluster straddles a page.
pub const CLUSTER_TRIANGLES: usize = 128;
pub const MISSING: u32 = u32::MAX;

/// GPU layout. `fine_first` is relative to the beginning of its page.
/// `page == MISSING` means the coarse range is already the original mesh.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct Cluster {
    pub min: [f32; 3],
    pub object_id: u32,
    pub max: [f32; 3],
    pub error_m: f32,
    pub coarse_first: u32,
    pub coarse_count: u32,
    pub fine_first: u32,
    pub fine_count: u32,
    pub page: u32,
    /// One-based index, or zero for a pinned root. A child's coarse_first
    /// is relative to its parent's refinement page.
    pub parent: u32,
    /// A nonzero value replaces the entire group on a page hit.
    pub children: u32,
    /// Groups store the original index count. Leaves derive that count
    /// from their ranges and store a packed normal cone here (zero if absent).
    pub source_or_cone: u32,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Storage {
    #[default]
    Indices,
    Packets,
    Shared,
}

/// Runtime configuration kept out of the serialized mesh. Its cache key
/// never contains temporary object identities or arena offsets.
#[derive(Clone, Debug)]
pub struct KitConfig {
    pub cache_dir: Option<std::path::PathBuf>,
    pub storage: Storage,
    /// Split streamed opaque leaves at palette boundaries for the visibility pass.
    pub camera: bool,
}

/// Statistics for the hierarchy actually handed to the renderer. Build
/// timings describe this launch only and are never serialized with pages.
#[derive(Default, Debug, Clone, Copy)]
pub(crate) struct GraphCook {
    boundaries: Option<boundary::Summary>,
    build: Option<std::time::Duration>,
    partition: Option<std::time::Duration>,
    parents: u32,
    roots: u32,
    original_triangles: u64,
    root_triangles: u64,
    max_error_m: f32,
}

impl GraphCook {
    fn observe(&mut self, clusters: &[Cluster]) {
        for c in clusters {
            self.parents += u32::from(c.children != 0);
            if c.parent == 0 {
                self.roots += 1;
                self.original_triangles += u64::from(c.original_count() / 3);
                self.root_triangles += u64::from(c.coarse_count / 3);
                self.max_error_m = self.max_error_m.max(c.error_m);
            }
        }
    }

    pub(crate) fn json(&self, pages: PageReport) -> serde_json::Value {
        let state = if let Some(reason) = pages.fallback {
            reason
        } else if !pages.nanite_groups {
            "disabled"
        } else if self.parents == 0 {
            "no_merged_groups"
        } else {
            "active"
        };
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1000.;
        serde_json::json!({
            "state": state, "parents": self.parents, "roots": self.roots,
            "boundary_audit": self.boundaries.map(boundary::Summary::json),
            "source_triangles": self.original_triangles, "root_triangles": self.root_triangles,
            "max_root_error_bound_m": self.max_error_m,
            "build_ms": self.build.map(ms), "partition_ms": self.partition.map(ms),
        })
    }
}

#[derive(Default, Debug)]
pub struct Cooked {
    pub(crate) graph: GraphCook,
    pub displacement: crate::authored::DisplacementStats,
    // Reattach only from the current material registry. A disk record alone
    // cannot opt an ordinary mesh into adaptive camera subdivision.
    pub(crate) height_objects: Vec<u32>,
    /// Layout metadata. The shader choice is set at launch, outside the cache.
    pub page_report: PageReport,
    /// Pinned roots followed by the detail packets. Empty for index-only draws.
    pub(crate) packets: Vec<Packet>,
    pub(crate) shared: bool,
    pub stream_kit: Option<KitConfig>,
    /// Only kit workers can append hard-edge corners at a new position.
    pub extra_vertices: Vec<Vertex>,
    pub clusters: Vec<Cluster>,
    pub coarse_indices: Vec<u32>,
    pub pages: Vec<Vec<u32>>,
    /// Only these object IDs can be replaced in the original camera pass.
    pub object_ids: Vec<u32>,
    pub cache_hit: bool,
    pub cache_id: Option<String>,
    pub(crate) fine_index: fine_reads::Index,
    /// The camera cache has already validated and packed its addresses.
    /// The page vector then holds ownership slots, not decoded payloads.
    pub(crate) runtime: Option<stream_cache::Runtime>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Upload {
    pub page: u32,
    pub slot: u32,
}

/// CPU mirror of the GPU page table. Retain resident pages outside the
/// current view until a higher priority request needs their space.
pub struct Residency {
    slots: Vec<u32>,
    owners: Vec<u32>,
    touched: Vec<u64>,
    seen: Vec<u64>,
    frame: u64,
}

impl Residency {
    pub fn new(page_count: usize, slots: usize) -> Self {
        let n = slots.min(page_count);
        Self {
            slots: vec![MISSING; page_count],
            owners: vec![MISSING; n],
            touched: vec![0; n],
            seen: vec![0; page_count],
            frame: 0,
        }
    }

    pub fn slots(&self) -> &[u32] {
        &self.slots
    }

    /// Remove both directions of an arena slot before recycling its logical pages.
    pub(crate) fn invalidate(&mut self, range: std::ops::Range<usize>) -> u32 {
        let mut n = 0;
        for page in range {
            let slot = std::mem::replace(&mut self.slots[page], MISSING);
            if slot != MISSING {
                self.owners[slot as usize] = MISSING;
                self.touched[slot as usize] = 0;
                n += 1;
            }
        }
        n
    }

    /// Requests are page IDs in descending priority. Protect the whole
    /// working set before evicting: a late hit must never evict an early
    /// miss or vice versa. Submit the returned copies before this table.
    pub fn update(&mut self, requests: &[u32], max_uploads: usize) -> Vec<Upload> {
        self.frame += 1;
        let mut missing = Vec::new();
        let mut wanted = 0;
        for &page in requests {
            if wanted == self.owners.len() {
                break;
            }
            let Some(seen) = self.seen.get_mut(page as usize) else {
                continue;
            };
            if *seen == self.frame {
                continue;
            }
            *seen = self.frame;
            wanted += 1;
            let slot = self.slots[page as usize];
            if slot != MISSING {
                self.touched[slot as usize] = self.frame;
            } else if missing.len() < max_uploads {
                missing.push(page);
            }
        }
        if missing.is_empty() {
            return Vec::new();
        }
        let mut victims: Vec<usize> = (0..self.owners.len())
            .filter(|&s| self.touched[s] != self.frame)
            .collect();
        victims.sort_unstable_by_key(|&s| (self.touched[s], s));
        missing
            .into_iter()
            .zip(victims)
            .map(|(page, slot)| {
                let old = self.owners[slot];
                if old != MISSING {
                    self.slots[old as usize] = MISSING;
                }
                self.owners[slot] = page;
                self.slots[page as usize] = slot as u32;
                self.touched[slot] = self.frame;
                Upload {
                    page,
                    slot: slot as u32,
                }
            })
            .collect()
    }
}

struct Part<'a> {
    packed_uv0: bool,
    direct_faces: bool,
    id: u32,
    object: &'a GpuObject,
    vertices: &'a [Vertex],
    indices: &'a [u32],
}

impl Part<'_> {
    fn vertex(&self, i: u32) -> Vertex {
        self.vertices[i.checked_add_signed(self.object.base_vertex).unwrap() as usize]
    }
}

/// Validate the whole object before emitting its first cluster. Invalid or
/// empty source ranges never end up on the replacement list.
fn select<'a>(
    vertices: &'a [Vertex],
    indices: &'a [u32],
    objects: &'a [GpuObject],
    ids: &[u32],
) -> Vec<Part<'a>> {
    select_with_masks(vertices, indices, objects, ids, &[])
}

fn select_with_masks<'a>(
    vertices: &'a [Vertex], indices: &'a [u32], objects: &'a [GpuObject],
    ids: &[u32], cutouts: &[u32],
) -> Vec<Part<'a>> {
    let mut seen = HashSet::new();
    ids.iter().copied().filter(|&id| seen.insert(id))
        .filter_map(|id| {
            let object = objects.get(id as usize)?;
            let masked = object.index_count == 6 && cutouts.contains(&id);
            checked_part(vertices, indices, object, id, masked)
        })
        .collect()
}

fn checked_part<'a>(
    vertices: &'a [Vertex], indices: &'a [u32], object: &'a GpuObject, id: u32,
    masked_quad: bool,
) -> Option<Part<'a>> {
    if object.kind & BLEND_BIT != 0 || object.index_count % 3 != 0
        || (object.index_count < 12 && !(masked_quad && object.index_count == 6))
    {
        return None;
    }
    let end = object.first_index.checked_add(object.index_count)?;
    let indices = indices.get(object.first_index as usize..end as usize)?;
    for &index in indices {
        let v = vertices.get(index.checked_add_signed(object.base_vertex)? as usize)?;
        if !v.pos.iter().all(|x| x.is_finite()) {
            return None;
        }
    }
    Some(Part { packed_uv0: masked_quad, direct_faces: false, id, object, vertices, indices })
}

fn stationary(part: &Part<'_>, moving: &[std::ops::Range<u32>]) -> bool {
    // checked_part has validated every signed address. Gather the bounds in
    // the existing shader motion check so static meshes need no extra pass.
    let address = |i: u32| i.checked_add_signed(part.object.base_vertex).unwrap();
    let (mut lo, mut hi) = (u32::MAX, 0);
    for &index in part.indices {
        let at = address(index);
        if submission::moves_in_shader(part.object.object_kind(), &part.vertices[at as usize]) {
            return false;
        }
        lo = lo.min(at);
        hi = hi.max(at);
    }
    // Several draws can share a base. Check actual references only for
    // intersecting spans, including sparse parts on either side of a joint.
    !moving.iter().any(|r| !r.is_empty() && r.start <= hi && lo < r.end
        && part.indices.iter().any(|&i| r.contains(&address(i))))
}

fn rigid_parent(part: &Part<'_>) -> bool {
    stationary(part, &[])
}

/// A host edit updates the shared vertices but cannot move immutable leaf
/// bounds. Omit the entire object from every static replacement if it overlaps.
pub fn rigid_source_excluding(
    vertices: &[Vertex], indices: &[u32], object: &GpuObject, moving: &[std::ops::Range<u32>],
) -> bool {
    checked_part(vertices, indices, object, 0, false).is_some_and(|part| stationary(&part, moving))
}

/// Small masked panes are eligible only for camera visibility. The ordinary
/// static cook and every unmapped or blended surface keep the usual minimum.
pub fn rigid_cutout_quad(
    vertices: &[Vertex], indices: &[u32], object: &GpuObject, rows: &[crate::authored::GpuMaterial],
    moving: &[std::ops::Range<u32>],
) -> bool {
    if object.index_count != 6 || !submission::camera_cutout(object, rows)
        || !submission::exact_cutout_source(object, vertices, indices)
    {
        return false;
    }
    let Some(part) = checked_part(vertices, indices, object, 0, true) else { return false };
    let (a, b) = part.indices.split_at(3);
    // Two triangles with four distinct corners and one reversed shared edge.
    let edge = (0..3).any(|i| (0..3).any(|j| {
        a[i] == b[(j + 1) % 3] && a[(i + 1) % 3] == b[j]
    }));
    edge && part.indices.iter().collect::<HashSet<_>>().len() == 4 && stationary(&part, moving)
}

/// Validate one candidate before it takes a slot in the static group cook.
/// Material overrides and loader-owned animation still belong to the caller.
pub fn rigid_source_supported(vertices: &[Vertex], indices: &[u32], object: &GpuObject) -> bool {
    rigid_source_excluding(vertices, indices, object, &[])
}

// Interleave ten bits per axis. Sorting by centroid gives neighbouring
// triangles similar keys even on exports whose material order is spatially
// incoherent. The original triangle offset breaks ties deterministically.
fn spread(mut n: u32) -> u32 {
    n = (n | (n << 16)) & 0x0300_00ff;
    n = (n | (n << 8)) & 0x0300_f00f;
    n = (n | (n << 4)) & 0x030c_30c3;
    (n | (n << 2)) & 0x0924_9249
}

fn partition(part: &Part<'_>) -> Vec<(u32, usize)> {
    let n = part.indices.len() / 3;
    if n <= CLUSTER_TRIANGLES {
        return (0..n).map(|i| (0, i * 3)).collect();
    }
    let lo = DVec3::from(part.object.min.map(f64::from));
    let hi = DVec3::from(part.object.max.map(f64::from));
    let scale = DVec3::splat(1023.0) / (hi - lo).max(DVec3::splat(f64::EPSILON));
    let mut order: Vec<_> = part
        .indices
        .chunks_exact(3)
        .enumerate()
        .map(|(i, t)| {
            let p = |j: usize| DVec3::from(part.vertex(t[j]).pos.map(f64::from));
            let q = ((p(0) + p(1) + p(2)) / 3.0 - lo) * scale;
            let [x, y, z] = q.to_array().map(|v| spread(v.clamp(0.0, 1023.0) as u32));
            (x | (y << 1) | (z << 2), i * 3)
        })
        .collect();
    order.sort_unstable();
    order
}

#[derive(Default)]
struct Site {
    key: [u32; 5],
    index: u32,
    pos: DVec3,
    // (next site, previous site) around this vertex in each incident face
    arcs: std::ops::Range<usize>,
}

/// A geometric or material boundary, disconnected fan or non-manifold
/// junction never qualifies. The oriented link must be one simple cycle.
fn ring(arcs: &[(usize, usize)], ordered: &mut Vec<usize>) -> bool {
    ordered.clear();
    if !(3..=32).contains(&arcs.len()) {
        return false;
    }
    let mut next = arcs[0].0;
    for _ in 0..arcs.len() {
        if ordered.contains(&next) {
            return false;
        }
        ordered.push(next);
        let Some((_, b)) = arcs.iter().find(|&&(a, _)| a == next) else {
            return false;
        };
        next = *b;
    }
    next == ordered[0]
}

// When an importer omits normals, equal position and material can weld
// both sides of a hard edge. Treat a turn of at least 45 degrees between
// neighboring faces as a boundary. The oriented ring closes at link[0].
fn sharp_fold(sites: &[Site], center: DVec3, link: &[usize]) -> bool {
    let edge = |i: usize| sites[i].pos - center;
    let mut a = edge(link[0]);
    let mut previous = edge(link[link.len() - 1]).cross(a);
    for &i in link[1..].iter().chain(&link[..1]) {
        let b = edge(i);
        let next = a.cross(b);
        let dot = previous.dot(next);
        if dot <= 0. || 2. * dot * dot <= previous.length_squared() * next.length_squared() {
            return true;
        }
        previous = next;
        a = b;
    }
    false
}

fn uv_lanes(word: u32) -> [f32; 2] {
    [word as u16, (word >> 16) as u16].map(|bits| eo_farshore::half::f16::from_bits(bits).to_f32())
}

// A texture gradient is not a colour boundary. The site key still includes
// both UV lanes, so a split at a seam opens the fan and locks that vertex.
// Keep every surviving triangle in its original UV orientation. The second
// UV set's indirection uses a non-finite half and must remain pinned.
fn uv_collapse(sites: &[Site], fan: &[(usize, usize)], center: usize, dest: usize) -> bool {
    let uv = |i: usize| glam::DVec2::from(uv_lanes(sites[i].key[4]).map(f64::from));
    let from = uv(center);
    let to = uv(dest);
    let normal = |i: usize| unpack_snorm8_normal(sites[i].key[3]).map(DVec3::from);
    let target_normal = normal(dest);
    let mut winding = 0.;
    for &(a, b) in fan {
        let u = uv(a);
        let v = uv(b);
        let before = (u - from).perp_dot(v - from);
        if !before.is_finite() || before == 0. || before * winding < 0. {
            return false;
        }
        winding = before;
        if a != dest && b != dest {
            // A valid UV winding alone permits a thin strip to balloon
            // across a bend. A contraction can combine two faces; reject
            // larger area growth on any surviving face, at every mip.
            let edge = sites[b].pos - sites[a].pos;
            let area2 = |i: usize| edge.cross(sites[i].pos - sites[a].pos).length_squared();
            if area2(dest) > 4. * area2(center) {
                return false;
            }
            // The old and new face may have the same winding while the
            // interpolated normal swings through the back of the surface.
            // Preserve the shading hemisphere on both replacement edges.
            let face = edge.cross(sites[dest].pos - sites[a].pos);
            if target_normal.is_some_and(|n| n.dot(face) <= 0.) {
                return false;
            }
            for n in [normal(a), normal(b)].into_iter().flatten() {
                if n.dot(face) <= 0. || target_normal.is_some_and(|t| t.dot(n) <= 0.) {
                    return false;
                }
            }
            let after = (u - to).perp_dot(v - to);
            if !after.is_finite() || after * before <= 0. {
                return false;
            }
        }
    }
    true
}

fn acceptable(
    sites: &[Site],
    arcs: &[(usize, usize)],
    center: usize,
    dest: usize,
    link: &[usize],
) -> bool {
    let from = sites[center].pos;
    let to = sites[dest].pos;
    // Opposite sides of the contracted edge must be its only common
    // neighbours. Otherwise this would pinch a handle or double a face.
    let mut common = 0;
    for &i in link {
        if arcs[sites[dest].arcs.clone()]
            .iter()
            .any(|&(a, b)| a == i || b == i)
        {
            common += 1;
        }
    }
    if common != 2 {
        return false;
    }
    for &(a, b) in &arcs[sites[center].arcs.clone()] {
        if a == dest || b == dest {
            continue;
        }
        if arcs[sites[dest].arcs.clone()]
            .iter()
            .any(|&(x, y)| (a == x && b == y) || (a == y && b == x))
        {
            return false;
        }
        let (u, v) = (sites[a].pos, sites[b].pos);
        let before = (u - from).cross(v - from);
        let after = (u - to).cross(v - to);
        if before.dot(after) <= 0.0 {
            return false;
        }
    }
    true
}

/// Contract independent interior stars to existing corners. A simplex
/// follows its vertices by barycentric interpolation, so its displacement
/// is bounded by the largest moved vertex. Each of the two disappearing
/// triangles maps to a surviving edge of the ring. No vertex moves twice.
fn reduce<const SLOTS: usize>(
    part: &Part<'_>,
    fine: &[u32],
    order: &[usize],
    coarse: &mut Vec<u32>,
    extras: Option<&mut Vec<Vertex>>,
) -> f32 {
    reduce_to::<SLOTS>(part, fine, order, coarse, extras, 0, &HashSet::new())
}

// A caller merging sibling packets can lock positions that still meet
// another group. A zero target retains the original independent-star pass.
fn reduce_to<const SLOTS: usize>(
    part: &Part<'_>,
    fine: &[u32],
    order: &[usize],
    coarse: &mut Vec<u32>,
    mut extras: Option<&mut Vec<Vertex>>,
    target: usize,
    locked: &HashSet<[u32; 3]>,
) -> f32 {
    // Exact packed equality decides identity even on hash collisions.
    assert!(fine.len() < SLOTS && SLOTS.is_power_of_two());
    // A merged kit patch can already refer to copies made at finer levels.
    let vertex = |index: u32| match (
        extras.as_ref(),
        (index as usize).checked_sub(part.vertices.len()),
    ) {
        (Some(extra), Some(i)) => extra[i],
        _ => part.vertex(index),
    };
    let mut map = [0u16; SLOTS];
    let mut sites = Vec::<Site>::with_capacity(fine.len());
    // Static meshes can only reference existing corners. The kit worker
    // can append per-face copies, so its geometric link may cross a split
    // normal. Never weld a material or packed metadata discontinuity.
    let ids: Vec<_> = fine
        .iter()
        .map(|&index| {
            let mut v = vertex(index);
            if extras.is_some() && v.normal >> 24 == 0 {
                v.normal = 0;
            }
            let key: [u32; 5] = bytemuck::cast(v);
            let mut h = 0u32;
            for word in key {
                h = (h.rotate_left(5) ^ word).wrapping_mul(0x9e37_79b9);
            }
            let mut slot = (h >> (u32::BITS - SLOTS.trailing_zeros())) as usize;
            loop {
                let entry = map[slot];
                if entry == 0 {
                    let id = sites.len();
                    sites.push(Site {
                        key,
                        index,
                        pos: DVec3::from(v.pos.map(f64::from)),
                        arcs: 0..0,
                    });
                    map[slot] = id as u16 + 1;
                    break id;
                }
                let id = usize::from(entry - 1);
                if sites[id].key == key {
                    break id;
                }
                slot = (slot + 1) & (SLOTS - 1);
            }
        })
        .collect();
    // One flat adjacency buffer, in original face order. First count
    // incident arcs per site, then give each site its disjoint span.
    let mut arcs = vec![(0usize, 0usize); ids.len()];
    for &i in &ids {
        sites[i].arcs.end += 1;
    }
    let mut start = 0;
    for site in &mut sites {
        let count = site.arcs.end;
        site.arcs = start..start;
        start += count;
    }
    for t in ids.chunks_exact(3) {
        for j in 0..3 {
            let span = &mut sites[t[j]].arcs;
            arcs[span.end] = (t[(j + 1) % 3], t[(j + 2) % 3]);
            span.end += 1;
        }
    }
    // Use appearance error only to rank legal endpoints in mapped rigid
    // parent cuts. LOD bounds still use actual displacement in metres.
    let metric = if target > 0 && part.packed_uv0 {
        nanite_pages::endpoint::Metric::new(
            sites.iter().map(|s| nanite_pages::endpoint::Corner {
                position: s.pos.as_vec3().to_array(),
                normal: unpack_snorm8_normal(s.key[3]).unwrap_or([0.; 3]).map(|x| x as f32),
                uv: uv_lanes(s.key[4]),
            }),
            &ids,
        )
    } else {
        None
    };
    let mut taken = vec![false; sites.len()];
    let mut replacement = vec![None; sites.len()];
    let mut link = Vec::new();
    let mut max_move = 0.0_f64;
    let mut remaining = fine.len() / 3;
    for (i, site) in sites.iter().enumerate() {
        if remaining <= target {
            break;
        }
        if taken[i]
            || (!locked.is_empty() && locked.contains(&site.key[..3]))
            || !ring(&arcs[site.arcs.clone()], &mut link)
            // New parent cuts can share unmoved neighbors. The center is
            // never adjacent to an earlier center, so no face moves twice.
            || link.iter().any(|&j| i == j || (target == 0 && taken[j]))
            || (extras.is_none()
                && site.key[3] & 0x00ff_ffff == 0
                && sharp_fold(&sites, site.pos, &link))
        {
            continue;
        }
        let v = vertex(site.index);
        // Keep one large feature from dominating a whole kit patch.
        let limit = if extras.is_some() {
            0.12
        } else if part.packed_uv0 {
            // A narrow tube can have metre-long edges running along it.
            // Bound movement by its local width even if every short edge
            // is locked. This applies to mapped leaves and their parents.
            2. * link
                .iter()
                .map(|&j| site.pos.distance(sites[j].pos))
                .fold(f64::INFINITY, f64::min)
        } else {
            f64::INFINITY
        };
        let fan = metric.as_ref().and_then(|m| m.fan(i, &arcs[site.arcs.clone()]));
        let mut dst = None;
        let mut best = (f64::INFINITY, f64::INFINITY);
        for &j in &link {
            let target = vertex(sites[j].index);
            if (target.normal ^ v.normal) & 0xff00_0000 != 0
                || (!part.packed_uv0 && target.color != v.color)
            {
                continue;
            }
            let d = site.pos.distance(sites[j].pos);
            if d > 0.0
                && d < limit
                && (fan.is_some() || d < best.1)
                && acceptable(&sites, &arcs, i, j, &link)
                && (!part.packed_uv0 || uv_collapse(&sites, &arcs[site.arcs.clone()], i, j))
            {
                let score = fan.as_ref().and_then(|q| q.score(j)).map_or(d, f64::from);
                if (score, d) < best {
                    best = (score, d);
                    dst = Some(j);
                }
            }
        }
        if let Some(j) = dst {
            // Exactly the two incident faces of this closed edge vanish.
            remaining -= 2;
            replacement[i] = Some(j);
            max_move = max_move.max(best.1);
            taken[i] = true;
            for &k in &link {
                taken[k] = true;
            }
        }
    }
    if max_move == 0.0 || max_move >= f32::MAX as f64 {
        for &i in order {
            coarse.extend_from_slice(&fine[3 * i..3 * i + 3]);
        }
        return 0.0;
    }
    // Stage copies separately so all input indices address the same snapshot.
    let mut copies = Vec::new();
    let mut moved = HashMap::<[u32; 5], u32>::new();
    for &i in order {
        let t = &fine[3 * i..3 * i + 3];
        let s = &ids[3 * i..3 * i + 3];
        let mut tri = [t[0], t[1], t[2]];
        let mut vanished = false;
        for k in 0..3 {
            if let Some(j) = replacement[s[k]] {
                vanished = s.contains(&j);
                tri[k] = sites[j].index;
                if !vanished && let Some(extra) = extras.as_ref() {
                    let dst = vertex(tri[k]);
                    let v = Vertex {
                        pos: dst.pos,
                        ..vertex(t[k])
                    };
                    if v != dst {
                        tri[k] = *moved.entry(bytemuck::cast(v)).or_insert_with(|| {
                            let index = part.vertices.len() + extra.len() + copies.len();
                            copies.push(v);
                            index as u32
                        });
                    }
                }
                break;
            }
        }
        if !vanished {
            coarse.extend_from_slice(&tri);
        }
    }
    if let Some(extra) = extras.as_mut() {
        extra.extend(copies);
    }
    // Round up when converting the geometric bound to the GPU representation.
    (max_move as f32).next_up()
}

fn unpack_snorm8_normal(packed: u32) -> Option<[f64; 3]> {
    if packed & 0x00ff_ffff == 0 {
        return None;
    }
    let nx = (packed & 0xff) as u8 as i8 as f64 / 127.0;
    let ny = ((packed >> 8) & 0xff) as u8 as i8 as f64 / 127.0;
    let nz = ((packed >> 16) & 0xff) as u8 as i8 as f64 / 127.0;
    let len = (nx * nx + ny * ny + nz * nz).sqrt();
    if len < 0.25 {
        return None;
    }
    Some([nx / len, ny / len, nz / len])
}

/// Pack the exterior normal axis and cone cutoff as four signed normalized bytes.
/// The shader computes the bounding radius from the same AABB for groups and leaves.
fn pack_cluster_cone(part: &Part<'_>, fine: &[u32], min: [f32; 3], max: [f32; 3]) -> u32 {
    // Never backface-cull thin sheets, fences, signs or canopies.
    let o_dx = part.object.max[0] - part.object.min[0];
    let o_dy = part.object.max[1] - part.object.min[1];
    let o_dz = part.object.max[2] - part.object.min[2];
    if o_dx.min(o_dy).min(o_dz) < 1.5 {
        return 0;
    }

    let mut min_n = [f64::INFINITY; 3];
    let mut max_n = [f64::NEG_INFINITY; 3];
    let mut normals = Vec::with_capacity(fine.len());
    for tri in fine.chunks_exact(3) {
        let Some(n0) = unpack_snorm8_normal(part.vertex(tri[0]).normal) else {
            return 0;
        };
        let Some(n1) = unpack_snorm8_normal(part.vertex(tri[1]).normal) else {
            return 0;
        };
        let Some(n2) = unpack_snorm8_normal(part.vertex(tri[2]).normal) else {
            return 0;
        };
        for n in [n0, n1, n2] {
            for a in 0..3 {
                min_n[a] = min_n[a].min(n[a]);
                max_n[a] = max_n[a].max(n[a]);
            }
            normals.push(n);
        }
    }
    if normals.is_empty() {
        return 0;
    }
    let ax = [
        0.5 * (min_n[0] + max_n[0]),
        0.5 * (min_n[1] + max_n[1]),
        0.5 * (min_n[2] + max_n[2]),
    ];
    let ax_len = (ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2]).sqrt();
    if ax_len < 1e-4 {
        return 0;
    }
    let axis = [ax[0] / ax_len, ax[1] / ax_len, ax[2] / ax_len];
    let mut min_dp = 1.0_f64;
    for n in &normals {
        min_dp = min_dp.min(n[0] * axis[0] + n[1] * axis[1] + n[2] * axis[2]);
    }
    // Require a reasonably tight cone (half-angle < ~69°) and outward shell orientation.
    if min_dp <= 0.35 {
        return 0;
    }
    let c_mid = [
        0.5 * (min[0] + max[0]) as f64,
        0.5 * (min[1] + max[1]) as f64,
        0.5 * (min[2] + max[2]) as f64,
    ];
    let o_mid = [
        0.5 * (part.object.min[0] + part.object.max[0]) as f64,
        0.5 * (part.object.min[1] + part.object.max[1]) as f64,
        0.5 * (part.object.min[2] + part.object.max[2]) as f64,
    ];
    let outward = (c_mid[0] - o_mid[0]) * axis[0]
        + (c_mid[1] - o_mid[1]) * axis[1]
        + (c_mid[2] - o_mid[2]) * axis[2];
    if outward <= 0.15 {
        return 0;
    }
    let sin_half = (1.0 - min_dp * min_dp).max(0.0).sqrt();
    let cutoff = (sin_half + 0.04).min(1.0);
    if cutoff >= 0.96 {
        return 0;
    }
    let q = |v: f64| -> u8 { (v * 127.0).round().clamp(-127.0, 127.0) as i8 as u8 };
    u32::from_le_bytes([q(axis[0]), q(axis[1]), q(axis[2]), q(cutoff)])
}

/// Unpack a cluster's bounding normal cone `(axis, cutoff, radius)` when valid.
pub fn unpack_cluster_cone(c: &Cluster) -> Option<([f32; 3], f32, f32)> {
    if c.children != 0 || c.source_or_cone == 0 {
        return None;
    }
    let b = c.source_or_cone.to_le_bytes();
    let axis = [
        b[0] as i8 as f32 / 127.0,
        b[1] as i8 as f32 / 127.0,
        b[2] as i8 as f32 / 127.0,
    ];
    let cutoff = b[3] as i8 as f32 / 127.0;
    let radius = (glam::Vec3::from(c.max) - glam::Vec3::from(c.min)).length() * 0.5;
    Some((axis, cutoff, radius))
}

fn build(parts: &[Part<'_>], kit: bool, palette: bool, mut source: Option<&mut Vec<u32>>) -> Result<Cooked> {
    let mut out = Cooked::default();
    let mut fine = Vec::with_capacity(3 * CLUSTER_TRIANGLES);
    for p in parts {
        // The last dicing step emits four consecutive children per patch.
        // A UV0 mask needs the original interpolation and silhouette at every
        // distance. Both use the source offsets without edge contractions.
        let mut ordered = if p.direct_faces {
            (0..p.indices.len()).step_by(3).map(|i| (0, i)).collect()
        } else {
            partition(p)
        };
        // Keep the spatial sort inside each material. The source offsets
        // remain relative to the original (unmodified) object.
        let material = |&(_, first): &(u32, usize)| {
            if palette { p.vertex(p.indices[first]).color >> 24 } else { 0 }
        };
        if palette {
            ordered.sort_by_key(material);
        }
        for block in ordered.chunk_by(|a, b| material(a) == material(b))
            .flat_map(|run| run.chunks(CLUSTER_TRIANGLES))
        {
            fine.clear();
            let mut min = [f32::INFINITY; 3];
            let mut max = [f32::NEG_INFINITY; 3];
            for &(_, offset) in block {
                for &i in &p.indices[offset..offset + 3] {
                    let xyz = p.vertex(i).pos;
                    for a in 0..3 {
                        min[a] = min[a].min(xyz[a]);
                        max[a] = max[a].max(xyz[a]);
                    }
                    fine.push(i);
                }
            }
            let coarse_first = u32::try_from(out.coarse_indices.len())?;
            // Spatial order decides membership and contraction only. At
            // snapped shared edges equal depth is first-wins, so both
            // index ranges must replay surviving faces in source order.
            let mut order = std::array::from_fn::<_, CLUSTER_TRIANGLES, _>(|i| i);
            let order = &mut order[..block.len()];
            order.sort_unstable_by_key(|&i| block[i].1);
            if let Some(offsets) = &mut source {
                offsets.extend(order.iter().map(|&i| block[i].1 as u32));
            }
            let mut error_m = if p.direct_faces {
                out.coarse_indices.extend_from_slice(&fine);
                0.
            } else {
                reduce::<1024>(
                    p, &fine, order, &mut out.coarse_indices,
                    kit.then_some(&mut out.extra_vertices),
                )
            };
            // A single mapped leaf has no siblings to group. If its new
            // pinned triples cost more words than the draw would save, keep
            // the exact source offsets and avoid a cold material change.
            let root_words = out.coarse_indices.len() - coarse_first as usize;
            if p.packed_uv0 && p.indices.len() == fine.len() && root_words * 2 > fine.len() {
                out.coarse_indices.truncate(coarse_first as usize);
                out.coarse_indices.extend_from_slice(p.indices);
                error_m = 0.;
            }
            let coarse_count = u32::try_from(out.coarse_indices.len())? - coarse_first;
            ensure!(
                coarse_count > 0 && coarse_count % 3 == 0,
                "empty cluster fallback"
            );
            let mut cluster = Cluster {
                min,
                max,
                object_id: p.id,
                error_m,
                coarse_first,
                coarse_count,
                fine_first: 0,
                fine_count: 0,
                page: MISSING,
                parent: 0,
                children: 0,
                source_or_cone: if p.direct_faces { 0 } else { pack_cluster_cone(p, &fine, min, max) },
            };
            if error_m > 0.0 {
                if out
                    .pages
                    .last()
                    .is_none_or(|page| page.len() + fine.len() > PAGE_INDICES)
                {
                    out.pages.push(Vec::with_capacity(PAGE_INDICES));
                }
                cluster.page = u32::try_from(out.pages.len() - 1)?;
                let page = out.pages.last_mut().unwrap();
                cluster.fine_first = page.len() as u32;
                cluster.fine_count = fine.len() as u32;
                for &i in order.iter() {
                    page.extend_from_slice(&fine[3 * i..3 * i + 3]);
                }
            }
            out.clusters.push(cluster);
        }
        out.object_ids.push(p.id);
    }
    Ok(out)
}

pub fn cook(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
) -> Result<Cooked> {
    build(&select(vertices, indices, objects, object_ids), false, false, None)
}

fn key(parts: &[Part<'_>]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(include_bytes!("cluster_geometry.rs"));
    h.update(if cfg!(target_endian = "little") {
        b"LE"
    } else {
        b"BE"
    });
    for p in parts {
        h.update(p.id.to_le_bytes());
        h.update([u8::from(p.packed_uv0) | (u8::from(p.direct_faces) << 1)]);
        h.update(bytemuck::bytes_of(p.object));
        h.update(bytemuck::cast_slice::<u32, u8>(p.indices));
        // Keep identical content order while hashing full blocks
        // instead of one 20-byte record per compression call.
        let mut batch = [Vertex::zeroed(); 256];
        for chunk in p.indices.chunks(batch.len()) {
            for (v, &i) in batch.iter_mut().zip(chunk) {
                *v = p.vertex(i);
            }
            h.update(bytemuck::cast_slice::<_, u8>(&batch[..chunk.len()]));
        }
    }
    h.finalize().into()
}

#[cfg(test)]
fn encode(cooked: &Cooked, key: &[u8; 32]) -> Vec<u8> {
    encode_indexed(cooked, key, &mut fine_reads::Index::default())
}

fn encode_indexed(cooked: &Cooked, key: &[u8; 32], index: &mut fine_reads::Index) -> Vec<u8> {
    let mut bytes = key.to_vec();
    fn write<T: Pod>(buf: &mut Vec<u8>, data: &[T]) {
        buf.extend_from_slice(&(data.len() as u64).to_le_bytes());
        buf.extend_from_slice(bytemuck::cast_slice(data));
    }
    let disk = cooked.shared && cooked.page_report.applied;
    if disk {
        bytes.extend_from_slice(disk_pages::TAG);
    }
    let write_indices = |out: &mut Vec<u8>, words: &[u32]| {
        if disk {
            disk_pages::write(out, words);
        } else {
            write(out, words);
        }
    };
    write(&mut bytes, &cooked.object_ids);
    write(&mut bytes, &cooked.clusters);
    write_indices(&mut bytes, &cooked.coarse_indices);
    if !cooked.extra_vertices.is_empty() {
        // Cannot be a page length. Static records stay byte compatible.
        bytes.extend_from_slice(&u64::MAX.to_le_bytes());
        write(&mut bytes, &cooked.extra_vertices);
    }
    if cooked.shared {
        bytes.extend_from_slice(&(u64::MAX - 2).to_le_bytes());
    }
    if cooked.page_report.applied {
        bytes.extend_from_slice(&(u64::MAX - 3).to_le_bytes());
        bytes.extend_from_slice(&(cooked.page_report.original_pages as u64).to_le_bytes());
    }
    if !cooked.packets.is_empty() {
        bytes.extend_from_slice(&(u64::MAX - 1).to_le_bytes());
        for packet in &cooked.packets {
            write(&mut bytes, &packet.indices);
            write(&mut bytes, &packet.vertices);
        }
    }
    for page in &cooked.pages {
        let first = bytes.len();
        write_indices(&mut bytes, page);
        if disk {
            index.ranges.push(first..bytes.len());
        }
    }
    let digest = Sha256::digest(&bytes);
    bytes.extend_from_slice(&digest);
    bytes
}

fn decode(bytes: &[u8], key: &[u8; 32]) -> Option<Cooked> {
    let (body, digest) = bytes.split_at_checked(bytes.len().checked_sub(32)?)?;
    if Sha256::digest(body).as_slice() != digest {
        return None;
    }
    let mut buf = body.strip_prefix(key)?;
    fn read<T: Pod>(buf: &mut &[u8]) -> Option<Vec<T>> {
        let n = usize::try_from(u64::from_le_bytes(buf.split_off(..8)?.try_into().ok()?)).ok()?;
        let raw = buf.split_off(..n.checked_mul(size_of::<T>())?)?;
        Some(bytemuck::pod_collect_to_vec(raw))
    }
    let disk = buf.starts_with(disk_pages::TAG);
    if disk {
        buf = &buf[disk_pages::TAG.len()..];
    }
    let object_ids = read(&mut buf)?;
    let clusters: Vec<Cluster> = read(&mut buf)?;
    let coarse_indices = if disk {
        let pinned = clusters.iter().filter(|c| c.parent == 0).try_fold(0usize, |n, c| {
            let words = if c.page == MISSING { c.coarse_count / 3 } else { c.coarse_count };
            n.checked_add(words as usize)
        })?;
        let words = disk_pages::read(&mut buf, pinned)?;
        if words.len() != pinned {
            return None;
        }
        words
    } else {
        read(&mut buf)?
    };
    let extra_vertices = if let Some(rest) = buf.strip_prefix(&u64::MAX.to_le_bytes()) {
        buf = rest;
        read(&mut buf)?
    } else {
        Vec::new()
    };
    let shared = buf.starts_with(&(u64::MAX - 2).to_le_bytes());
    if shared {
        buf = &buf[8..];
    }
    let packed = buf.starts_with(&(u64::MAX - 4).to_le_bytes());
    let marker = if packed { u64::MAX - 4 } else { u64::MAX - 3 };
    let original_pages = if let Some(rest) = buf.strip_prefix(&marker.to_le_bytes()) {
        buf = rest;
        Some(usize::try_from(u64::from_le_bytes(buf.split_off(..8)?.try_into().ok()?)).ok()?)
    } else {
        None
    };
    let mut packets = Vec::new();
    if let Some(rest) = buf.strip_prefix(&(u64::MAX - 1).to_le_bytes()) {
        buf = rest;
        let count = clusters
            .iter()
            .filter(|c| c.page != MISSING)
            .map(|c| c.page as usize + 1)
            .max()
            .unwrap_or(0);
        if count > clusters.len() {
            return None;
        }
        for _ in 0..=count {
            packets.push(Packet {
                indices: read(&mut buf)?,
                vertices: read(&mut buf)?,
            });
        }
    }
    if disk && (!shared || packed || original_pages.is_none() || !packets.is_empty() || !extra_vertices.is_empty()) {
        return None;
    }
    let mut pages = Vec::new();
    let mut fine_index = fine_reads::Index::default();
    while !buf.is_empty() {
        let page: Vec<u32> = if disk {
            if pages.len() >= clusters.len() {
                return None;
            }
            let start = body.len() - buf.len();
            let words = disk_pages::read(&mut buf, PAGE_INDICES)?;
            fine_index.ranges.push(start..body.len() - buf.len());
            words
        } else {
            read(&mut buf)?
        };
        if page.is_empty() || page.len() > PAGE_INDICES {
            return None;
        }
        pages.push(page);
    }
    let (clusters, coarse_indices, pages) = if packed {
        if !shared || !packets.is_empty() || !extra_vertices.is_empty() {
            return None;
        }
        // Expand before the normal hierarchy, source-offset and cache-key checks.
        let raw = packed_pages::Payload::expand(&clusters, &coarse_indices, &pages)?;
        (raw.clusters, raw.pinned, raw.pages)
    } else {
        (clusters, coarse_indices, pages)
    };
    for c in &clusters {
        if c.page == MISSING {
            if c.error_m != 0.0 || c.fine_count != 0 {
                return None;
            }
        } else if c.error_m <= 0.0 || !c.error_m.is_finite() {
            return None;
        }
    }
    if !hierarchy::valid(&clusters, coarse_indices.len(), &pages, shared) {
        return None;
    }
    if !packets.is_empty()
        && (packets.len() != 1 + pages.len()
            || !packets
                .iter()
                .zip(std::iter::once(&coarse_indices).chain(&pages))
                .all(|(p, src)| p.valid(src.len())))
    {
        return None;
    }
    let mut cooked = Cooked {
        graph: GraphCook::default(),
        displacement: Default::default(),
        height_objects: Vec::new(),
        page_report: PageReport::default(),
        shared,
        packets,
        clusters,
        coarse_indices,
        pages,
        object_ids,
        cache_hit: true,
        fine_index,
        runtime: None,
        cache_id: Some(key.iter().map(|b| format!("{b:02x}")).collect()),
        stream_kit: None,
        extra_vertices,
    };
    if let Some(count) = original_pages {
        if !shared || cooked.clusters.is_empty() || count < cooked.pages.len()
            || (cooked.pages.is_empty() && count != 0)
        {
            return None;
        }
        cooked.page_report = PageReport::applied(&cooked, count);
    }
    Some(cooked)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CookTarget<'a> {
    Static,
    Shared {
        uv0_objects: &'a [u32],
        cutouts: &'a [u32],
        height_objects: &'a [u32],
        nanite_pages: bool,
        nanite_groups: bool,
        stream: bool,
    },
    Kit,
    KitPalette,
}

/// Optional per-batch content cache. An unreadable, incomplete or stale file
/// is a miss. A read-only cache directory does not prevent rendering.
pub fn cook_cached(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
) -> Result<Cooked> {
    cook_cached_inner(
        vertices,
        indices,
        objects,
        object_ids,
        cache_dir,
        CookTarget::Static,
        Storage::Indices,
    )
}

/// Build up to two additional group levels above the ordinary clusters.
pub fn cook_virtual_cached(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
) -> Result<Cooked> {
    cook_cached_inner(
        vertices,
        indices,
        objects,
        object_ids,
        cache_dir,
        CookTarget::Static,
        Storage::Packets,
    )
}

/// Hierarchical cuts over the exact same source buffers as shadows and reflections.
pub fn cook_shared_cached(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
) -> Result<Cooked> {
    cook_mapped_static_cached(
        vertices,
        indices,
        objects,
        object_ids,
        cache_dir,
        &[],
        false,
    )
}

/// Cache the verified layout separately so a warm launch skips placement
/// and a launch with the feature off never reads a repacked mesh.
pub fn cook_static_pages_cached(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
) -> Result<Cooked> {
    cook_mapped_static_cached(vertices, indices, objects, object_ids, cache_dir, &[], true)
}

/// A rigid batch with explicitly identified texture coordinates. Only list
/// objects whose vertex colour word carries the two packed UV0 half floats.
/// The same input can be compared under both physical layouts.
pub fn cook_mapped_static_cached(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
    uv0_objects: &[u32],
    nanite_pages: bool,
) -> Result<Cooked> {
    cook_rigid(vertices, indices, objects, object_ids, cache_dir, uv0_objects, nanite_pages, false, false, &[], &[])
}

/// Rigid Nanite cook. The layout-only entry above remains available for
/// controls that need identical Earth groups and an isolated page test.
pub fn cook_nanite_cached(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
    uv0_objects: &[u32],
) -> Result<Cooked> {
    let rigid: Vec<_> = select(vertices, indices, objects, object_ids)
        .into_iter()
        .filter(rigid_parent)
        .map(|part| part.id)
        .collect();
    cook_rigid(vertices, indices, objects, &rigid, cache_dir, uv0_objects, true, true, false, &[], &[])
}

/// Gameplay static pages. The legacy cook remains available to callers
/// needing all source offsets, and when cache storage is unavailable.
pub fn cook_camera_pages(
    vertices: &[Vertex], indices: &[u32], objects: &[GpuObject], object_ids: &[u32],
    cache_dir: Option<&Path>, uv0_objects: &[u32], nanite_lod: bool,
) -> Result<Cooked> {
    cook_camera_material_pages(vertices, indices, objects, object_ids, cache_dir, uv0_objects, nanite_lod, &[])
}

/// A material table allows the gameplay camera to prove a six-index mask.
/// UV0 mapping alone is insufficient to relax the normal parent threshold.
#[allow(clippy::too_many_arguments)]
pub fn cook_camera_material_pages(
    vertices: &[Vertex], indices: &[u32], objects: &[GpuObject], object_ids: &[u32],
    cache_dir: Option<&Path>, uv0_objects: &[u32], nanite_lod: bool, rows: &[crate::authored::GpuMaterial],
) -> Result<Cooked> {
    cook_camera_surface_pages(vertices, indices, objects, object_ids, cache_dir, uv0_objects, nanite_lod, rows, &[])
}

/// Static camera inputs from the authored material table. In particular,
/// only rows generated by the height-chart cook can own patch topology.
#[allow(clippy::too_many_arguments)]
pub fn cook_camera_scene(
    vertices: &[Vertex], indices: &[u32], objects: &[GpuObject], object_ids: &[u32],
    cache_dir: Option<&Path>, uv0_objects: &[u32], nanite_lod: bool,
    materials: &crate::authored::MaterialTable, city: bool,
) -> Result<Cooked> {
    if !city || !nanite_lod {
        return cook_camera_pages(vertices, indices, objects, object_ids, cache_dir, uv0_objects, nanite_lod);
    }
    let heights: Vec<_> = object_ids.iter().copied().filter(|&id| {
        objects.get(id as usize).is_some_and(|o| {
            materials.is_height_chart(o.material)
                && (uv0_objects.contains(&id)
                    || submission::displacement::projected::owns(&materials.gpu[o.material as usize]))
        })
    }).collect();
    cook_camera_surface_pages(vertices, indices, objects, object_ids, cache_dir, uv0_objects,
        nanite_lod, &materials.gpu, &heights)
}

#[allow(clippy::too_many_arguments)]
fn cook_camera_surface_pages(
    vertices: &[Vertex], indices: &[u32], objects: &[GpuObject], object_ids: &[u32],
    cache_dir: Option<&Path>, uv0_objects: &[u32], nanite_lod: bool, rows: &[crate::authored::GpuMaterial],
    height_objects: &[u32],
) -> Result<Cooked> {
    // A missing layer, invalid source or unsupported mask must never route
    // through ordinary opaque reduction, even if the caller named the row.
    let mut cutouts = Vec::new();
    let admitted: Vec<_> = object_ids.iter().copied().filter(|&id| {
        let Some(o) = objects.get(id as usize) else { return false };
        if !rows.get(o.material as usize).is_some_and(|m| m.flags & crate::authored::F_ALPHA_MASK != 0) {
            return true;
        }
        if !nanite_lod || !uv0_objects.contains(&id) || !submission::camera_cutout(o, rows) {
            return false;
        }
        let valid = if o.index_count == 6 {
            rigid_cutout_quad(vertices, indices, o, rows, &[])
        } else {
            o.index_count >= 12 && submission::exact_cutout_source(o, vertices, indices)
        };
        if valid { cutouts.push(id); }
        valid
    }).collect();
    let mut cooked = cook_rigid(vertices, indices, objects, &admitted, cache_dir, uv0_objects,
        true, nanite_lod, true, &cutouts, height_objects)?;
    if cooked.page_report.nanite_lod {
        cooked.height_objects = cooked.object_ids.iter().copied().filter(|id| height_objects.contains(id)).collect();
    }
    Ok(cooked)
}

#[allow(clippy::too_many_arguments)]
fn cook_rigid(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
    uv0_objects: &[u32],
    nanite_pages: bool,
    nanite_groups: bool,
    stream: bool,
    cutouts: &[u32],
    height_objects: &[u32],
) -> Result<Cooked> {
    let mut candidate = cook_cached_inner(
        vertices,
        indices,
        objects,
        object_ids,
        cache_dir,
        CookTarget::Shared {
            uv0_objects,
            cutouts,
            height_objects,
            nanite_pages,
            nanite_groups,
            stream,
        },
        Storage::Shared,
    )?;
    // A failed page layout must also restore the original reduction policy.
    if nanite_pages
        && (nanite_groups || !uv0_objects.is_empty())
        && let Some(reason) = candidate.page_report.fallback
    {
        let ids = if stream { &candidate.object_ids[..] } else { object_ids };
        // The fallback reducer cannot preserve a masked object's coverage.
        // Leave the original city draw in charge of these complete objects.
        let fallback: Vec<_> = ids.iter().copied().filter(|id| !cutouts.contains(id)).collect();
        let mut base = cook_shared_cached(vertices, indices, objects, &fallback, cache_dir)?;
        base.page_report = PageReport::skipped(&base, reason);
        return Ok(base);
    }
    candidate.page_report.nanite_lod = nanite_groups && candidate.page_report.applied;
    candidate.page_report.nanite_groups = candidate.page_report.nanite_lod;
    if candidate.page_report.applied {
        candidate.graph.observe(&candidate.clusters);
    }
    Ok(candidate)
}

pub(crate) fn cook_kit_cached(
    vertices: &[Vertex],
    indices: &[u32],
    object: GpuObject,
    config: &KitConfig,
) -> Result<Cooked> {
    ensure!(
        object.base_vertex == 0
            && object.first_index == 0
            && vertices.len() <= u32::MAX as usize / 2,
        "kit cluster input must be a local building"
    );
    cook_cached_inner(
        vertices,
        indices,
        &[object],
        &[0],
        config.cache_dir.as_deref(),
        if config.camera { CookTarget::KitPalette } else { CookTarget::Kit },
        config.storage,
    )
}

fn cook_cached_inner(
    vertices: &[Vertex],
    indices: &[u32],
    objects: &[GpuObject],
    object_ids: &[u32],
    cache_dir: Option<&Path>,
    target: CookTarget<'_>,
    storage: Storage,
) -> Result<Cooked> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static SERIAL: AtomicU64 = AtomicU64::new(0);
    let palette = target == CookTarget::KitPalette;
    let kit = palette || target == CookTarget::Kit;
    let cutouts = match target {
        CookTarget::Shared { cutouts, stream: true, .. } => cutouts,
        _ => &[],
    };
    let mut parts = select_with_masks(vertices, indices, objects, object_ids, cutouts);
    let stream = matches!(target, CookTarget::Shared { stream:true, .. });
    if stream { parts.retain(rigid_parent); }
    let (nanite, nanite_groups) = if let CookTarget::Shared {
        uv0_objects,
        height_objects,
        nanite_pages,
        nanite_groups,
        ..
    } = target
    {
        let mapped: HashSet<_> = uv0_objects.iter().copied().collect();
        for part in &mut parts {
            part.packed_uv0 = mapped.contains(&part.id);
            part.direct_faces = height_objects.contains(&part.id) || cutouts.contains(&part.id);
        }
        (nanite_pages, nanite_groups)
    } else {
        (false, false)
    };
    let cook = || -> Result<Cooked> {
        let start = nanite.then(std::time::Instant::now);
        let mut offsets = Vec::new();
        let mut out = build(
            &parts,
            kit,
            palette,
            (storage == Storage::Shared).then_some(&mut offsets),
        )?;
        if storage != Storage::Indices {
            if nanite_groups {
                hierarchy::build_nanite_groups(&parts, &mut out)?;
            } else {
                hierarchy::build_groups(&parts, kit, palette, &mut out)?;
            }
            if storage == Storage::Shared {
                shared::pack(&mut out, &offsets)?;
                if nanite {
                    page_assignment::apply(&mut out, &parts);
                    out.graph.build = start.map(|t| t.elapsed());
                }
            } else {
                out.packets = vertices::pack(&parts, &out)?;
            }
        }
        Ok(out)
    };
    let Some(dir) = cache_dir else {
        return cook();
    };
    if parts.is_empty() {
        return cook();
    }
    let mut key = key(&parts);
    if storage != Storage::Indices {
        let mut hash = Sha256::new();
        hash.update(include_bytes!("cluster_geometry/hierarchy.rs"));
        if storage == Storage::Shared {
            hash.update(include_bytes!("cluster_geometry/shared.rs"));
            if nanite {
                hash.update(include_bytes!("cluster_geometry/page_assignment.rs"));
                hash.update(include_bytes!("cluster_geometry/nanite_pages/mod.rs"));
                hash.update(include_bytes!("cluster_geometry/disk_pages.rs"));
                if nanite_groups {
                    hash.update(include_bytes!("cluster_geometry/rigid_groups.rs"));
                    hash.update(include_bytes!("cluster_geometry/nanite_pages/reduction.rs"));
                    hash.update(include_bytes!("cluster_geometry/nanite_pages/endpoint.rs"));
                    hash.update(include_bytes!("cluster_geometry/nanite_pages/bvh.rs"));
                }
            }
        } else {
            hash.update(include_bytes!("cluster_geometry/vertices.rs"));
        }
        hash.update(key);
        key = hash.finalize().into();
    }
    if kit {
        let mut h = Sha256::new();
        h.update(b"kit-local");
        if palette { h.update(b"palette-clusters"); }
        h.update((vertices.len() as u64).to_le_bytes());
        h.update(key);
        key = h.finalize().into();
    }
    let hex: String = key.iter().map(|b| format!("{b:02x}")).collect();
    let path = dir.join(format!("clusters-{hex}.bin"));
    // The stream version includes every packing rule. An old or malformed
    // directory can still use the checked eager cook, or rebuild from source.
    let stream_key: Option<[u8;32]> = stream.then(|| Sha256::new()
        .chain_update(key)
        .chain_update(include_bytes!("cluster_geometry/stream_cache.rs"))
        .chain_update(include_bytes!("cluster_geometry/packed_pages.rs"))
        .chain_update(include_bytes!("cluster_geometry/packed_pages/placement.rs"))
        .chain_update(include_bytes!("cluster_geometry/nanite_pages/triangles.rs"))
        .finalize().into());
    let camera = path.with_extension("pages");
    if let Some(k) = &stream_key && let Some(mesh) = stream_cache::open(&camera,k,&parts) {
        return Ok(mesh);
    }
    let publish = |mesh: &Cooked| {
        let k = stream_key.as_ref()?;
        let tmp=camera.with_extension(format!("{}.{}.stage",std::process::id(),SERIAL.fetch_add(1,Ordering::Relaxed)));
        let mut prepared = stream_cache::publish(&camera,&tmp,k,mesh,&parts)?;
        prepared.graph = mesh.graph;
        Some(prepared)
    };
    let cached = if nanite {
        let faces = parts.iter().map(|p| p.indices.len() / 3).sum::<usize>();
        disk_pages::load(&path, faces)
    } else {
        std::fs::read(&path).ok()
    };
    if let Some(bytes) = cached
        && let Some(mut cooked) = decode(&bytes, &key)
        && cooked.page_report.applied == nanite
        && (storage == Storage::Shared) == cooked.shared
        && (kit || cooked.extra_vertices.is_empty())
        && (!cooked.shared || shared::valid_sources(&cooked, &parts))
        && (storage == Storage::Packets) == !cooked.packets.is_empty()
        && cooked
            .object_ids
            .iter()
            .copied()
            .eq(parts.iter().map(|part| part.id))
    {
        if let Some(mesh) = publish(&cooked) { return Ok(mesh); }
        if nanite && !cooked.fine_index.ranges.is_empty() {
            cooked.fine_index.path = Some(path);
        }
        return Ok(cooked);
    }
    let mut cooked = cook()?;
    if nanite && !cooked.page_report.applied {
        return Ok(cooked);
    }
    cooked.cache_id = Some(hex);
    if std::fs::create_dir_all(dir).is_ok() {
        if let Some(mesh) = publish(&cooked) { return Ok(mesh); }
        let tmp = path.with_extension(format!(
            "{}.{}.tmp",
            std::process::id(),
            SERIAL.fetch_add(1, Ordering::Relaxed)
        ));
        let mut index = fine_reads::Index::default();
        if std::fs::write(&tmp, encode_indexed(&cooked, &key, &mut index))
            .and_then(|_| std::fs::rename(&tmp, &path))
            .is_err()
        {
            let _ = std::fs::remove_file(&tmp);
        } else if nanite {
            index.path = Some(path);
            cooked.fine_index = index;
        }
    }
    Ok(cooked)
}

#[cfg(test)]
pub(crate) use tests::grid as test_grid;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::ObjectKind;
    use std::collections::BTreeMap;

    pub(crate) fn grid(n: u32) -> (Vec<Vertex>, Vec<u32>, GpuObject) {
        // A slight ridge along the centre; indices local to a non-zero base.
        let mut vs = vec![Vertex::zeroed()];
        let mut ix = vec![u32::MAX; 3];
        for y in 0..=n {
            for x in 0..=n {
                let z = if x == n / 2 { 0.25 } else { 0.0 };
                vs.push(Vertex {
                    pos: [x as f32, y as f32, z],
                    normal: 0,
                    color: 0x12,
                });
                if x < n && y < n {
                    let i = y * (n + 1) + x;
                    let j = i + n + 1;
                    ix.extend([i, i + 1, j + 1, i, j + 1, j]);
                }
            }
        }
        let obj = GpuObject::new(
            ObjectKind::Model,
            [0.0; 3],
            [n as f32, n as f32, 0.25],
            3,
            ix.len() as u32 - 3,
            1,
        );
        (vs, ix, obj)
    }

    fn pinned<'a>(data: &'a Cooked, cluster: &Cluster) -> &'a [u32] {
        &data.coarse_indices
            [cluster.coarse_first as usize..(cluster.coarse_first + cluster.coarse_count) as usize]
    }

    fn detail<'a>(data: &'a Cooked, cluster: &Cluster) -> &'a [u32] {
        if cluster.page == MISSING {
            return pinned(data, cluster);
        }
        &data.pages[cluster.page as usize]
            [cluster.fine_first as usize..(cluster.fine_first + cluster.fine_count) as usize]
    }

    fn outline(ix: &[u32]) -> BTreeMap<(u32, u32), i32> {
        let mut edges = BTreeMap::new();
        for tri in ix.chunks_exact(3) {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                *edges.entry((a.min(b), a.max(b))).or_insert(0) += if a < b { 1 } else { -1 };
            }
        }
        edges.retain(|_, count| *count != 0);
        edges
    }

    #[test]
    fn nanite_shared_grid_measures_cold_sparse_and_dense_payloads() {
        fn cold(mesh: &Cooked, ids: &[u32]) -> (usize, usize) {
            let mut table = Residency::new(mesh.pages.len(), crate::cluster_draw::arena::SLOTS);
            assert!(ids.len() <= crate::cluster_draw::arena::SLOTS);
            let mut uploads = Vec::new();
            for _ in 0..ids.len().div_ceil(4) {
                uploads.extend(table.update(ids, 4));
            }
            assert!(table.update(ids, 4).is_empty());
            assert!(ids.iter().all(|&id| table.slots()[id as usize] != MISSING));
            let bytes = uploads
                .iter()
                .map(|u| mesh.pages[u.page as usize].len() * 4)
                .sum();
            (uploads.len(), bytes)
        }
        let (vs, ix, object) = grid(80);
        let old = cook_shared_cached(&vs, &ix, &[object], &[0], None).unwrap();
        let new = cook_static_pages_cached(&vs, &ix, &[object], &[0], None).unwrap();
        assert!(new.page_report.applied, "{:?}", new.page_report);
        let leaf = old
            .clusters
            .iter()
            .position(|c| c.children == 0 && c.page != MISSING)
            .unwrap();
        let measure = |mesh: &Cooked| {
            let mut sparse = Vec::new();
            let mut id = leaf;
            loop {
                let c = &mesh.clusters[id];
                if !sparse.contains(&c.page) {
                    sparse.push(c.page);
                }
                if c.parent == 0 {
                    break;
                }
                id = c.parent as usize - 1;
            }
            sparse.reverse();
            let dense: Vec<u32> = (0..mesh.pages.len() as u32).collect();
            (cold(mesh, &sparse), cold(mesh, &dense))
        };
        let before = measure(&old);
        let after = measure(&new);
        eprintln!(
            "shared grid 12800 triangles, cold (page uploads, payload bytes), sparse {:?} -> {:?}, dense {:?} -> {:?}",
            before.0, after.0, before.1, after.1
        );
        assert!(before.0.0 > 0 && after.0.0 > 0);
        assert_eq!(before.1.1, after.1.1);
        assert_eq!(after.1.1, new.page_report.payload_bytes);
        assert_eq!(after.1.0, new.pages.len());
    }

    #[test]
    fn nanite_page_layout_preserves_two_static_objects_on_cold_and_warm_loads() {
        let (vs, ix, mut first) = grid(40);
        first.base_vertex = -1;
        first.material = 41;
        let mut source = ix.clone();
        for i in &mut source[3..] {
            *i += 2;
        }
        let second = GpuObject {
            first_index: source.len() as u32,
            base_vertex: 1,
            material: 73,
            ..first
        };
        source.extend_from_slice(&ix[3..]);
        let objects = [first, second];
        let dir = std::env::temp_dir().join(format!(
            "eo-pages-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let load =
            || cook_static_pages_cached(&vs, &source, &objects, &[0, 1], Some(&dir)).unwrap();
        let original = cook_shared_cached(&vs, &source, &objects, &[0, 1], Some(&dir)).unwrap();
        let cold = load();
        let warm = load();
        let off = cook_shared_cached(&vs, &source, &objects, &[0, 1], Some(&dir)).unwrap();
        let _ = std::fs::remove_dir_all(dir);
        assert!(!cold.cache_hit && warm.cache_hit && off.cache_hit);
        assert!(cold.page_report.applied, "{:?}", cold.page_report);
        assert_eq!(cold.page_report, warm.page_report);
        assert_eq!(cold.clusters, warm.clusters);
        assert_eq!(cold.pages, warm.pages);
        assert!(!off.page_report.requested);
        assert!(!original.cache_hit);
        assert_eq!(original.cache_id, off.cache_id);
        assert_eq!(original.pages, off.pages);
        assert_eq!(original.clusters, off.clusters);
        assert_ne!(off.cache_id, warm.cache_id);
        assert_eq!(cold.cache_id, warm.cache_id);
        assert_eq!(off.coarse_indices, warm.coarse_indices);
        assert_eq!(off.object_ids, warm.object_ids);
        assert_eq!(off.pages.len(), warm.page_report.original_pages);
        assert!(warm.pages.len() <= off.pages.len());
        assert!(warm.pages.iter().all(|p| p.len() <= PAGE_INDICES));
        for (a, b) in off.clusters.iter().zip(&warm.clusters) {
            let mut expected = *a;
            expected.page = b.page;
            expected.fine_first = b.fine_first;
            if a.parent != 0 {
                expected.coarse_first = b.coarse_first;
            }
            assert_eq!(&expected, b);
        }
        for object in 0..2 {
            let mut offsets: Vec<u32> = warm
                .clusters
                .iter()
                .filter(|c| c.object_id == object && c.children == 0)
                .flat_map(|c| shared::faces(&warm, c).iter().copied())
                .collect();
            offsets.sort_unstable();
            assert_eq!(
                offsets,
                (0..first.index_count).step_by(3).collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn nanite_cutout_indexed_sheets_keep_the_full_source_and_reject_invalid_layers() {
        use crate::authored::{F_ALPHA_MASK, F_UV0_MAPS, GpuMaterial, pack_uv0_f16};
        let (mut vertices, indices, mut object) = grid(17);
        object.material = 0;
        let mut mask = GpuMaterial::vertex_colour();
        mask.flags = F_UV0_MAPS | F_ALPHA_MASK;
        mask.base[3] = 0.5;
        mask.layer = 3;
        for vertex in &mut vertices[1..] {
            vertex.color = pack_uv0_f16([vertex.pos[0] / 17., vertex.pos[1] / 17.]);
        }
        let prepare = |vs: &[Vertex], row, mapped: &[u32]| {
            cook_camera_material_pages(vs, &indices, &[object], &[0], None, mapped, true, &[row]).unwrap()
        };
        let mesh = prepare(&vertices, mask, &[0]);
        assert_eq!(mesh.object_ids, [0]);
        assert!(mesh.page_report.nanite_lod && mesh.pages.is_empty());
        assert!(mesh.clusters.len() > 1);
        assert!(mesh.clusters.iter().all(|c| c.page == MISSING && c.parent == 0
            && c.children == 0 && c.error_m == 0. && c.source_or_cone == 0));
        let offsets = mesh.clusters.iter().flat_map(|c| shared::faces(&mesh, c).iter().copied());
        assert!(offsets.eq((0..object.index_count).step_by(3)));
        assert!(prepare(&vertices, mask, &[]).object_ids.is_empty());
        assert!(prepare(&vertices, GpuMaterial { layer: -1, ..mask }, &[0]).object_ids.is_empty());
        vertices[1].color = 0x7c00;
        assert!(prepare(&vertices, mask, &[0]).object_ids.is_empty());
    }

    #[test]
    fn nanite_exact_root_is_resident_without_refinement_slots() {
        let (mut vs, ix, obj) = grid(5);
        for (i, v) in vs.iter_mut().enumerate() {
            v.color = i as u32;
        }
        let root = cook_static_pages_cached(&vs, &ix, &[obj], &[0], None).unwrap();
        assert!(root.page_report.applied && root.page_report.fallback.is_none());
        assert_eq!(root.page_report.original_pages, 0);
        assert_eq!(root.pages.len(), 0);
        assert_eq!(root.coarse_indices.len() * 3, obj.index_count as usize);
        assert!(root.clusters.iter().all(|c| c.page == MISSING && c.parent == 0));
        let cached = decode(&encode(&root, &[9; 32]), &[9; 32]).unwrap();
        assert_eq!(cached.page_report, root.page_report);
        assert_eq!(cached.clusters, root.clusters);
        assert_eq!(cached.coarse_indices, root.coarse_indices);
        let empty = cook_static_pages_cached(&vs, &ix, &[obj], &[], None).unwrap();
        assert!(!empty.page_report.applied);
    }

    #[test]
    fn nanite_compressed_cache_reconstructs_every_sibling_packet() {
        use packed_pages::Payload;
        let (vs, ix, obj) = grid(40);
        let mesh = cook_static_pages_cached(&vs, &ix, &[obj], &[0], None).unwrap();
        let mut p = Payload::compress(&mesh).unwrap();
        assert!(p.encoded > 0 && p.pinned.len() < mesh.coarse_indices.len());
        assert!(p.pages.iter().zip(&mesh.pages).any(|(a, b)| a.len() < b.len()));
        let raw = Payload::expand(&p.clusters, &p.pinned, &p.pages).unwrap();
        assert_eq!(raw.clusters, mesh.clusters);
        assert_eq!(raw.pages, mesh.pages);
        assert_eq!(raw.pinned, mesh.coarse_indices);
        let c = p.clusters.iter().find(|c| c.coarse_first >> 31 != 0 && c.parent != 0).unwrap();
        let page = p.clusters[c.parent as usize - 1].page as usize;
        let first = (c.coarse_first & 0x7fff_ffff) as usize;
        p.pages[page][first + 1] ^= 1;
        assert!(Payload::expand(&p.clusters, &p.pinned, &p.pages).is_none());
        p.pages[page][first + 1] ^= 1;
        p.pages[page].push(123);
        assert!(Payload::expand(&p.clusters, &p.pinned, &p.pages).is_none());
        p.pages[page].pop();
        p.pinned.pop();
        assert!(Payload::expand(&p.clusters, &p.pinned, &p.pages).is_none());
    }

    #[test]
    fn nanite_page_rejection_keeps_the_original_draw_addresses() {
        let (vertices, indices, obj) = grid(18);
        let objects = [obj];
        let parts = select(&vertices, &indices, &objects, &[0]);
        let mut mesh = cook_virtual_cached(&vertices, &indices, &objects, &[0], None).unwrap();
        let (pages, clusters) = (mesh.pages.clone(), mesh.clusters.clone());
        page_assignment::apply(&mut mesh, &parts);
        assert!(mesh.page_report.requested && !mesh.page_report.applied);
        assert!(mesh.page_report.fallback.is_some());
        assert_eq!((mesh.pages, mesh.clusters), (pages, clusters));
    }

    #[test]
    fn shared_geometry_reconstructs_every_cut_from_the_original_faces() {
        for n in [5, 40] {
            let (vs, ix, mut obj) = grid(n);
            let mut source = ix.clone();
            // Nonzero first index and signed base. Two objects share pages.
            obj.base_vertex = -1;
            for i in &mut source[3..] {
                *i += 2;
            }
            let other = GpuObject {
                first_index: source.len() as u32,
                base_vertex: 1,
                ..obj
            };
            source.extend_from_slice(&ix[3..]);
            let objects = [obj, other];
            let regular = cook_virtual_cached(&vs, &source, &objects, &[0, 1], None).unwrap();
            let shared = cook_shared_cached(&vs, &source, &objects, &[0, 1], None).unwrap();
            assert!(shared.shared && shared.packets.is_empty());
            let warm = decode(&encode(&shared, &[1; 32]), &[1; 32]).unwrap();
            assert!(warm.shared && warm.cache_hit);
            assert_eq!(regular.clusters.len(), warm.clusters.len());
            let mut faces = 0;
            for (a, b) in regular.clusters.iter().zip(&warm.clusters) {
                let original = &source[objects[b.object_id as usize].first_index as usize..]
                    [..obj.index_count as usize];
                let expand = |words: &[u32]| {
                    words
                        .iter()
                        .flat_map(|&i| &original[i as usize..][..3])
                        .copied()
                        .collect::<Vec<_>>()
                };
                let coarse = |m: &Cooked, c: &Cluster, shared: bool| {
                    let data = if c.parent == 0 {
                        &m.coarse_indices
                    } else {
                        &m.pages[m.clusters[c.parent as usize - 1].page as usize]
                    };
                    let start = c.coarse_first as usize;
                    let count = c.coarse_count as usize;
                    if shared && c.page == MISSING {
                        expand(&data[start..start + count / 3])
                    } else {
                        data[start..start + count].to_vec()
                    }
                };
                assert_eq!(coarse(&regular, a, false), coarse(&warm, b, true));
                if b.children == 0 {
                    faces += b.original_count() as usize / 3;
                    if b.page != MISSING {
                        let start = b.fine_first as usize;
                        assert_eq!(
                            detail(&regular, a),
                            expand(
                                &warm.pages[b.page as usize]
                                    [start..start + b.fine_count as usize / 3]
                            )
                        );
                    }
                }
            }
            let words =
                |m: &Cooked| m.coarse_indices.len() + m.pages.iter().map(Vec::len).sum::<usize>();
            assert_eq!(words(&regular) - words(&warm), faces * 2);
            assert_eq!(faces * 3, 2 * obj.index_count as usize);
            let parts = select(&vs, &source, &objects, &[0, 1]);
            assert!(shared::valid_sources(&warm, &parts));
            let mut corrupted = warm;
            let c = corrupted.clusters[0];
            if c.page != MISSING {
                corrupted.pages[c.page as usize][c.fine_first as usize] = obj.index_count;
            } else if c.parent == 0 {
                corrupted.coarse_indices[c.coarse_first as usize] = obj.index_count;
            } else {
                let page = corrupted.clusters[c.parent as usize - 1].page;
                corrupted.pages[page as usize][c.coarse_first as usize] = obj.index_count;
            }
            assert!(!shared::valid_sources(&corrupted, &parts));
        }
    }

    #[test]
    fn virtual_geometry_keeps_every_cut_closed_and_reloads_the_same_tree() {
        let (vs, ix, obj) = grid(40);
        let dir = std::env::temp_dir().join(format!(
            "eo-vg-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let flat = cook_cached(&vs, &ix, &[obj], &[0], Some(&dir)).unwrap();
        let run = || cook_virtual_cached(&vs, &ix, &[obj], &[0], Some(&dir)).unwrap();
        let data = run();
        let warm = run();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(!data.cache_hit && warm.cache_hit);
        assert_ne!(data.cache_id, flat.cache_id);
        assert_eq!(data.clusters, warm.clusters);
        assert_eq!(data.pages, warm.pages);
        assert_eq!(data.coarse_indices, warm.coarse_indices);
        for mesh in [&data, &warm] {
            assert_eq!(mesh.packets.len(), mesh.pages.len() + 1);
            for (packet, src) in mesh
                .packets
                .iter()
                .zip(std::iter::once(&mesh.coarse_indices).chain(&mesh.pages))
            {
                assert!(packet.valid(src.len()));
                for (&local, &global) in packet.indices.iter().zip(src) {
                    assert_eq!(
                        bytemuck::bytes_of(&packet.vertices[local as usize]),
                        bytemuck::bytes_of(&vs[global as usize + 1])
                    );
                }
            }
        }
        assert!(data.coarse_indices.len() < flat.coarse_indices.len());
        assert!(data.clusters.iter().any(|c| c.children > 0 && c.parent > 0));
        assert!(data.pages.iter().all(|p| p.len() <= PAGE_INDICES));
        let mut restored = Vec::new();
        for c in &data.clusters {
            let coarse = if c.parent == 0 {
                pinned(&data, c)
            } else {
                let p = &data.clusters[c.parent as usize - 1];
                assert!(p.error_m > c.error_m);
                &data.pages[p.page as usize][c.coarse_first as usize..][..c.coarse_count as usize]
            };
            let fine = if c.page == MISSING {
                coarse
            } else {
                detail(&data, c)
            };
            // Every possible substitution preserves the entire oriented boundary.
            assert_eq!(outline(coarse), outline(fine));
            if c.children == 0 {
                restored.extend_from_slice(fine);
            }
        }
        assert_eq!(outline(&data.coarse_indices), outline(&ix[3..]));
        let sorted = |v: &[u32]| {
            let mut tris: Vec<_> = v.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
            tris.sort_unstable();
            tris
        };
        assert_eq!(sorted(&restored), sorted(&ix[3..]));
        let mut broken = data;
        let id = broken.clusters.iter().position(|c| c.parent > 0).unwrap();
        broken.clusters[id].parent = id as u32 + 1;
        assert!(decode(&encode(&broken, &[1; 32]), &[1; 32]).is_none());
    }

    #[test]
    fn cluster_geometry_mixed_pages_preserve_patch_boundaries_and_exact_detail() {
        let (vs, ix, obj) = grid(40);
        let data = cook(&vs, &ix, &[obj], &[0, 0]).unwrap();
        assert_eq!(data.object_ids, [0]);
        assert_eq!(size_of::<Cluster>(), 64);
        assert!(data.pages.len() > 1);
        assert!(data.pages.iter().all(|p| p.len() <= PAGE_INDICES));
        assert!(data.coarse_indices.len() < obj.index_count as usize);
        let mut mixed = Vec::new();
        let mut fine = Vec::new();
        for (i, c) in data.clusters.iter().enumerate() {
            let (a, b) = (pinned(&data, c), detail(&data, c));
            assert_eq!(outline(a), outline(b));
            assert_eq!(c.error_m > 0.0, a.len() < b.len());
            assert!(b.len() <= CLUSTER_TRIANGLES * 3);
            for &index in b {
                let v = vs[index as usize + 1];
                assert!((0..3).all(|j| (c.min[j]..=c.max[j]).contains(&v.pos[j])));
            }
            mixed.extend_from_slice(if i % 2 == 0 { a } else { b });
            fine.extend_from_slice(b);
        }
        let sorted = |v: &[u32]| {
            let mut tris: Vec<_> = v.chunks_exact(3).map(|t| [t[0], t[1], t[2]]).collect();
            tris.sort_unstable();
            tris
        };
        assert_eq!(sorted(&fine), sorted(&ix[3..]));
        assert_eq!(outline(&mixed), outline(&ix[3..]));
    }

    #[test]
    fn cluster_geometry_bounds_displacement_and_rejects_open_fans() {
        let vs = [
            [0., 0., 0.25],
            [1., 0., 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
            [0., -1., 0.],
        ]
        .map(|pos| Vertex {
            pos,
            normal: 0,
            color: 0x12,
        });
        let ix = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1];
        let obj = GpuObject::new(ObjectKind::Kit, [-1., -1., 0.], [1., 1., 0.25], 0, 12, 0);
        let data = cook(&vs, &ix, &[obj], &[0]).unwrap();
        let c = data.clusters[0];
        assert_eq!(c.coarse_count, 6);
        let displacement = 1.0625_f64.sqrt();
        assert!((c.error_m as f64) >= displacement && (c.error_m as f64) < displacement + 1e-6);
        assert_eq!(outline(pinned(&data, &c)), outline(&ix));
        // The same centre, split at a material seam, must stay pinned.
        let mut split = vs.to_vec();
        split.push(Vertex {
            color: 0x13,
            ..vs[0]
        });
        let mut open = ix;
        open[0] = 5;
        let data = cook(&split, &open, &[obj], &[0]).unwrap();
        assert!(data.pages.is_empty());
        assert_eq!(data.coarse_indices, open);
        assert_eq!(data.clusters[0].page, MISSING);
    }

    #[test]
    fn nanite_disk_cache_keeps_uv_seams_tangents_and_face_materials() {
        let (mut vertices, indices, mut left) = grid(8);
        left.material = 17;
        let mut right = left;
        right.base_vertex = vertices.len() as i32;
        right.material = 29;
        // Every position is shared across islands. The second island has
        // a distinct UV seam, opposite handedness and a different material.
        for v in &mut vertices[1..] {
            v.normal = 0x007f_0000;
            v.color = crate::authored::pack_uv0_f16([v.pos[0], v.pos[1]]);
        }
        vertices.extend_from_within(1..);
        for v in &mut vertices[right.base_vertex as usize..] {
            v.color = crate::authored::pack_uv0_f16([16. - v.pos[0], v.pos[1]]);
        }
        let objects = [left, right];
        let dir = std::env::temp_dir().join(format!(
            "eo-disk-pages-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let cook = |objects: &[GpuObject]| {
            cook_mapped_static_cached(
                &vertices,
                &indices,
                objects,
                &[0, 1],
                Some(&dir),
                &[0, 1],
                true,
            )
            .unwrap()
        };
        let cold = cook(&objects);
        assert!(cold.page_report.applied && !cold.cache_hit);
        let path = dir.join(format!("clusters-{}.bin", cold.cache_id.as_ref().unwrap()));
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes[32..].starts_with(disk_pages::TAG));
        let start = std::time::Instant::now();
        let warm = cook(&objects);
        eprintln!(
            "{} disk bytes, checked cold decode {:?}",
            bytes.len(),
            start.elapsed()
        );
        assert!(warm.cache_hit);
        assert_eq!(cold.clusters, warm.clusters);
        assert_eq!(cold.coarse_indices, warm.coarse_indices);
        assert_eq!(cold.pages, warm.pages);
        // Full detail references the shared city vertices. Derive the
        // tangent from the actual geometry and UV gradient used for shading.
        let mut faces = BTreeMap::new();
        for c in warm.clusters.iter().filter(|c| c.children == 0) {
            let object = objects[c.object_id as usize];
            for &offset in shared::faces(&warm, c) {
                let tri = [0, 1, 2].map(|k| {
                    let local = indices[(object.first_index + offset + k) as usize];
                    vertices[local.checked_add_signed(object.base_vertex).unwrap() as usize]
                });
                let [a, b, c] = tri.map(|v| glam::Vec3::from(v.pos));
                let [u, v, w] = tri.map(|v| glam::Vec2::from(uv_lanes(v.color)));
                let det = (v - u).perp_dot(w - u);
                let tangent = ((b - a) * (w - u).y - (c - a) * (v - u).y) / det;
                assert_eq!(tangent.x, if object.material == 17 { 1. } else { -1. });
                assert!(
                    faces
                        .insert((object.material, offset), det.signum())
                        .is_none()
                );
            }
        }
        for offset in (0..left.index_count).step_by(3) {
            assert_eq!(faces[&(17, offset)], 1.);
            assert_eq!(faces[&(29, offset)], -1.);
        }
        let mut changed = objects;
        changed[1].material += 1;
        assert!(!cook(&changed).cache_hit);
        std::fs::write(&path, &bytes[..bytes.len() - 1]).unwrap();
        let recovered = cook(&objects);
        assert!(!recovered.cache_hit);
        assert_eq!(recovered.pages, cold.pages);
        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn nanite_mapped_cook_preserves_uv_seams_and_winding() {
        let mut vs = [
            [0., 0., 0.25],
            [1., 0., 0.],
            [0., 1., 0.],
            [-1., 0., 0.],
            [0., -1., 0.],
            [0., 0., 0.25],
        ]
        .map(|pos| Vertex {
            pos,
            normal: 0,
            color: crate::authored::pack_uv0_f16([pos[0], pos[1]]),
        });
        let mut ix = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1];
        let obj = GpuObject::new(ObjectKind::Model, [-1., -1., 0.], [1., 1., 0.25], 0, 12, 0);
        let cook = |vertices: &[Vertex], indices: &[u32], mapped: &[u32]| {
            cook_mapped_static_cached(vertices, indices, &[obj], &[0], None, mapped, true).unwrap()
        };
        assert!(cook(&vs, &ix, &[]).pages.is_empty(), "colour gradient");
        let mesh = cook(&vs, &ix, &[0]);
        assert!(mesh.page_report.applied);
        assert_eq!(mesh.clusters[0].coarse_count, 6);
        assert_eq!(shared::faces(&mesh, &mesh.clusters[0]), &[0, 3, 6, 9]);
        // The same reducible fan plus two open triangles. A 6 -> 4
        // simplification saves six indices but requires twelve pinned words.
        let small = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1, 6, 7, 8, 6, 8, 9];
        let mut extra = vs.to_vec();
        extra.extend(vs[1..5].iter().map(|v| Vertex {
            pos: [v.pos[0], v.pos[1], 1.],
            ..*v
        }));
        let model = GpuObject::new(ObjectKind::Model, [-1., -1., 0.], [1., 1., 1.], 0, 18, 0);
        let root = cook_mapped_static_cached(&extra, &small, &[model], &[0], None, &[0], false).unwrap();
        assert_eq!(root.clusters[0].error_m, 0.);
        assert_eq!(shared::faces(&root, &root.clusters[0]), &[0, 3, 6, 9, 12, 15]);

        // A smooth rounded patch. Either diagonal would interpolate
        // across opposing normals, even though the UV winding is valid.
        let mut rounded = vs;
        for (v, n) in rounded.iter_mut().zip([
            [0i8, 0, 127, 0], [118, 0, 47, 0], [0, 118, 47, 0],
            [-118, 0, 47, 0], [0, -118, 47, 0],
        ]) {
            v.normal = u32::from_le_bytes(n.map(|x| x as u8));
        }
        assert!(cook(&rounded, &ix, &[0]).pages.is_empty(), "opposed shading normals");
        vs[5].color = crate::authored::pack_uv0_f16([0.1, 0.1]);
        ix[0] = 5;
        assert!(cook(&vs, &ix, &[0]).pages.is_empty(), "split UV seam");
        ix[0] = 0;
        vs[0].color = crate::authored::pack_uv0_f16([2., 2.]);
        assert!(cook(&vs, &ix, &[0]).pages.is_empty(), "folded UVs");
        vs[0].color = 0x7c00_0000;
        assert!(cook(&vs, &ix, &[0]).pages.is_empty(), "UV pair indirection");
    }

    #[test]
    fn nanite_mapped_thin_fans_do_not_collapse_along_their_length() {
        // Both short edges are locked. Contracting to either end still
        // preserves winding but moves a vertex 100 times the local width.
        let ix = [0, 1, 2, 0, 2, 3, 0, 3, 4, 0, 4, 1];
        for scale in [0.01, 1., 100.] {
            let mut vs = [[0., 0.], [1., 0.], [0., 0.01], [-1., 0.], [0., -0.01]]
                .map(|uv| Vertex {
                    pos: [uv[0] * scale, uv[1] * scale, 0.],
                    normal: 0,
                    color: crate::authored::pack_uv0_f16(uv),
                });
            let obj = GpuObject::new(ObjectKind::Model, [-scale; 3], [scale; 3], 0, 12, 0);
            let cook = |vs: &[Vertex]| {
                cook_mapped_static_cached(vs, &ix, &[obj], &[0], None, &[0], false).unwrap()
            };
            assert!(cook(&vs).clusters[0].error_m < 0.02 * scale);
            vs[2].normal = 1 << 24;
            vs[4].normal = 1 << 24;
            let pinned = cook(&vs);
            assert_eq!(pinned.clusters[0].error_m, 0.);
            assert_eq!(shared::faces(&pinned, &pinned.clusters[0]), &[0, 3, 6, 9]);
        }
    }

    #[test]
    fn cluster_geometry_emits_original_face_order_on_both_lods() {
        // More than one spatial patch. A reversed raster scan makes
        // source order different from the spatial order even on a plane.
        let (vs, mut ix, obj) = grid(18);
        let scan: Vec<_> = ix[3..].chunks_exact(3).rev().flatten().copied().collect();
        ix[3..].copy_from_slice(&scan);
        let data = cook(&vs, &ix, &[obj], &[0]).unwrap();
        let parts = select(&vs, &ix, std::slice::from_ref(&obj), &[0]);
        let partitioned = partition(&parts[0]);
        assert!(partitioned.windows(2).any(|w| w[0].1 > w[1].1));
        assert!(!data.pages.is_empty());
        for (patch, c) in partitioned.chunks(CLUSTER_TRIANGLES).zip(&data.clusters) {
            let mut offsets: Vec<_> = patch.iter().map(|p| p.1).collect();
            offsets.sort_unstable();
            let expected: Vec<_> = offsets
                .iter()
                .flat_map(|&i| &scan[i..i + 3])
                .copied()
                .collect();
            assert_eq!(detail(&data, c), expected);
            // At most one corner of a surviving triangle moves. Its two
            // unchanged corners identify it in the original face stream.
            let mut original = expected.chunks_exact(3);
            for face in pinned(&data, c).chunks_exact(3) {
                assert!(
                    original.any(|t| { t.iter().zip(face).filter(|(a, b)| a == b).count() >= 2 }),
                    "coarse faces are not a source-ordered subsequence"
                );
            }
        }
    }

    #[test]
    fn cluster_geometry_starvation_and_recovery_keep_pinned_fallback() {
        let (vs, ix, obj) = grid(50);
        let data = cook(&vs, &ix, &[obj], &[0]).unwrap();
        let mut resident = Residency::new(data.pages.len(), 2);
        let requests = [0, 0, MISSING, 1, 2];
        assert!(resident.update(&requests, 0).is_empty());
        assert!(resident.slots().iter().all(|&slot| slot == MISSING));
        assert_eq!(resident.update(&requests, 1), [Upload { page: 0, slot: 0 }]);
        assert_eq!(resident.update(&requests, 1), [Upload { page: 1, slot: 1 }]);
        assert!(resident.update(&requests, 2).is_empty());
        assert_eq!(resident.update(&[2, 0], 1), [Upload { page: 2, slot: 1 }]);
        assert_eq!(resident.slots()[1], MISSING);
        assert_eq!(resident.update(&[1, 2], 2), [Upload { page: 1, slot: 0 }]);
        let mut selected = Vec::new();
        for c in &data.clusters {
            let fine = c.page != MISSING && resident.slots()[c.page as usize] != MISSING;
            selected.extend_from_slice(if fine {
                detail(&data, c)
            } else {
                pinned(&data, c)
            });
        }
        assert_eq!(outline(&selected), outline(&ix[3..]));
        assert!(Residency::new(3, 0).update(&[0], 1).is_empty());
    }

    #[test]
    fn cluster_geometry_passes_through_malformed_blend_and_unselected_objects() {
        let (vs, ix, obj) = grid(4);
        let mut objects = [obj; 6];
        objects[1].kind |= BLEND_BIT;
        objects[2].index_count -= 1;
        objects[3].first_index = u32::MAX;
        objects[4].base_vertex = -1;
        objects[5].index_count = 3;
        let data = cook(&vs, &ix, &objects, &[1, 2, 3, 4, 5, 999]).unwrap();
        assert!(data.object_ids.is_empty() && data.clusters.is_empty());
        let mut corrupt = vs;
        corrupt[1].pos[0] = f32::NAN;
        assert!(
            cook(&corrupt, &ix, &objects, &[0])
                .unwrap()
                .object_ids
                .is_empty()
        );
    }

    #[test]
    fn cluster_geometry_cache_is_local_and_corruption_is_a_miss() {
        let (mut vs, ix, obj) = grid(12);
        let objects = [obj];
        let k = key(&select(&vs, &ix, &objects, &[0]));
        let built = cook(&vs, &ix, &objects, &[0]).unwrap();
        let mut bytes = encode(&built, &k);
        let read = decode(&bytes, &k).unwrap();
        assert!(read.cache_hit);
        assert_eq!(read.clusters, built.clusters);
        assert_eq!(read.pages, built.pages);
        assert_eq!(read.coarse_indices, built.coarse_indices);
        vs[0].color ^= 1; // outside the selected range
        assert_eq!(key(&select(&vs, &ix, &objects, &[0])), k);
        vs[1].normal ^= 1;
        let changed = key(&select(&vs, &ix, &objects, &[0]));
        assert_ne!(changed, k);
        assert!(decode(&bytes, &changed).is_none());
        assert!(decode(&bytes[..20], &k).is_none());
        bytes[50] ^= 1;
        assert!(decode(&bytes, &k).is_none());
    }

    #[test]
    fn cluster_normal_cone_packs_and_culls_backface_wall() {
        let pack_n = |x: i8, y: i8, z: i8| u32::from_le_bytes([x as u8, y as u8, z as u8, 0]);
        // +X exterior face on a 10x10x10 building shell.
        let n_pos_x = pack_n(127, 0, 0);
        let vs = [
            [10.0, 0.0, 0.0],
            [10.0, 10.0, 0.0],
            [10.0, 10.0, 10.0],
            [10.0, 0.0, 10.0],
        ]
        .map(|pos| Vertex { pos, normal: n_pos_x, color: 0xffff_ffff });
        let ix = [0, 1, 2, 0, 2, 3, 0, 1, 2, 0, 2, 3];
        let obj = GpuObject::new(ObjectKind::Model, [0.0; 3], [10.0; 3], 0, 12, 0);
        let cooked = cook(&vs, &ix, &[obj], &[0]).unwrap();
        assert_eq!(cooked.clusters.len(), 1);
        let c = cooked.clusters[0];
        let (axis, cutoff, radius) = unpack_cluster_cone(&c).expect("exterior wall gets valid cone");
        assert!(axis[0] > 0.98 && cutoff < 0.10 && radius > 7.0);
        assert_eq!(c.original_count(), obj.index_count);
        let group = Cluster { children: 2, source_or_cone: 24, ..c };
        assert_eq!(group.original_count(), 24);
        assert!(unpack_cluster_cone(&group).is_none());
        let center = [10.0_f32, 5.0, 5.0];
        let back_eye = [-25.0_f32, 5.0, 5.0];
        let to_back = [center[0] - back_eye[0], center[1] - back_eye[1], center[2] - back_eye[2]];
        let d_back = (to_back[0] * to_back[0] + to_back[1] * to_back[1] + to_back[2] * to_back[2]).sqrt();
        let dp_back = to_back[0] * axis[0] + to_back[1] * axis[1] + to_back[2] * axis[2];
        assert!(dp_back >= cutoff * d_back + radius, "back eye must cull +X wall");
        let front_eye = [35.0_f32, 5.0, 5.0];
        let to_front = [center[0] - front_eye[0], center[1] - front_eye[1], center[2] - front_eye[2]];
        let d_front = (to_front[0] * to_front[0] + to_front[1] * to_front[1] + to_front[2] * to_front[2]).sqrt();
        let dp_front = to_front[0] * axis[0] + to_front[1] * axis[1] + to_front[2] * axis[2];
        assert!(dp_front < cutoff * d_front + radius, "front eye must keep +X wall");
    }

    #[test]
    fn cluster_normal_cone_disables_for_thin_sheet_or_missing_normals() {
        let pack_n = |x: i8, y: i8, z: i8| u32::from_le_bytes([x as u8, y as u8, z as u8, 0]);
        let vs = [
            [0.0, 0.0, 0.0],
            [0.0, 4.0, 0.0],
            [0.0, 4.0, 4.0],
            [0.0, 0.0, 4.0],
        ]
        .map(|pos| Vertex { pos, normal: pack_n(127, 0, 0), color: 0xffff_ffff });
        let ix = [0, 1, 2, 0, 2, 3, 0, 1, 2, 0, 2, 3];
        let thin = GpuObject::new(ObjectKind::Model, [0.0, 0.0, 0.0], [0.1, 4.0, 4.0], 0, 12, 0);
        let cooked = cook(&vs, &ix, &[thin], &[0]).unwrap();
        assert!(unpack_cluster_cone(&cooked.clusters[0]).is_none());
    }
}
