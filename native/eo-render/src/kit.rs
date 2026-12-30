//! Kit (archetype) buildings in the GPU-driven renderer (slice 3).
//!
//! Every non-authored building is one LOD group. Its footprint box (slice 1's
//! extrusion) is the far level; its kit geometry comes in two rungs, cooked
//! per 128 m tile on worker threads (eo-kit: the JS planner ported), cached
//! under `cache/kit-tiles/`, and written into arenas of the shared vertex,
//! index and object buffers through the budgeted upload queue:
//!
//!   near pack  rung 0 (the full plan) of every kit building of a tile
//!   mid pack   rung 2 (joinery and per-opening trim dropped, wall bands merged)
//!
//! The LOD pass (cull.wgsl `lod`) picks one level per building each frame
//! from its distance (near <= 65 m, mid <= 470 m, with hysteresis) and what is
//! resident; the cull pass draws the rung objects or the box of that level
//! only, so a building is never drawn twice and never missing. The render
//! thread does per-TILE bookkeeping (which packs to request or evict), never
//! per-building work per frame.
//!
//! Object granularity: one object per building per rung (material per vertex
//! from the kit palette), or with `split_materials` one per building, rung and
//! material (same buffers, more objects) - kept for the measurement.

use crate::authored::{GpuLodGroup, MaterialTable};
use crate::scene::{GpuObject, LOD_KIT_MID, LOD_KIT_NEAR, NO_GROUP, ObjectKind, Vertex};
use crate::upload::{Data, Job, Target, UploadQueue, Write};
use eo_kit::city::KitCity;
use glam::Vec3;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::Receiver;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Near enter, near exit, mid enter, mid exit (metres from the camera to the
/// building's bounds): the JS ladder's 65 m and 470 m with 8 % hysteresis.
pub const DEFAULT_KIT_RADII: [f32; 4] = [65.0, 70.2, 470.0, 507.6];
pub const GROUP_KIND_KIT: u32 = 1;
/// a kit building a landmark claims (landmark-registry.js
/// `claims`): its group never picks a level (`level` stays `LEVEL_NONE`), so
/// neither rung nor box draws; its packs still stream as the cache holds them.
pub const GROUP_KIND_CLAIMED: u32 = 4;
pub const LEVEL_NONE: u32 = 3;
pub const KIT_TILE_M: f64 = 128.0;
/// facade-test (off by default; `--facade-test box|shader`): 0 off; 1 the near
/// pack cooks the envelope box (rung 3) in place of rung 0; 2 the same box with
/// wall coordinates in two normal bytes for the shader-only facade (draw.wgsl
/// `ft_facade`): the w byte counts bays along the wall, the y byte storeys up it.
pub static FACADE_TEST: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

static ENTERABLE_HOUSES: AtomicBool = AtomicBool::new(false);

/// `--enterable-houses`: the near pack draws each kit building's front door
/// (eo-kit `doors::front_door`: its leaf and the close detail on it) as the
/// building's last vertices and records their range (`PackBuilding::door_*`),
/// so the game can swing the leaf (`KitRuntime::door_span`). Off: the packs and
/// their key as before.
pub fn set_enterable_houses(on: bool) {
    ENTERABLE_HOUSES.store(on, Ordering::Relaxed);
    eo_kit::archetypes::stucco_row::set_open_bay_windows(on && crate::enterable::house_interior_detail());
}

/// Whether `--enterable-houses` is on.
pub fn enterable_houses() -> bool {
    ENTERABLE_HOUSES.load(Ordering::Relaxed)
}
/// `PAINTED_FENESTRATION_BAY_M`: the bay the shader facade divides a wall by.
const FACADE_TEST_BAY_M: f64 = 2.8;

/// mark the envelope's wall quads of one sink (already pushed to
/// `verts`, in order) with their bay and storey counts. Returns the walls' top.
fn facade_test_mark(sink: &eo_kit::mesh::Sink, verts: &mut [Vertex], base_y: f64, roof_top: f64, storeys: usize) -> Option<f32> {
    let mut top: Option<f32> = None;
    let storeys = storeys.clamp(1, 100) as u32;
    for q in sink.indices.chunks_exact(6) {
        let b = q[0] as usize;
        if q != [q[0], q[0] + 1, q[0] + 2, q[0], q[0] + 2, q[0] + 3] || b + 3 >= sink.positions.len() {
            continue;
        }
        let n = sink.normals[b];
        if n[1].abs() > 0.3 {
            continue;
        }
        let t = [-(n[2] as f64), n[0] as f64];
        let p = &sink.positions[b..b + 4];
        let s: Vec<f64> = p.iter().map(|p| p[0] * t[0] + p[2] * t[1]).collect();
        let (s0, s1) = (s.iter().cloned().fold(f64::MAX, f64::min), s.iter().cloned().fold(f64::MIN, f64::max));
        let (y0, y1) = (p.iter().map(|p| p[1]).fold(f64::MAX, f64::min), p.iter().map(|p| p[1]).fold(f64::MIN, f64::max));
        // Only the envelope's own walls: floor to roof.
        if (y0 - base_y).abs() > 0.2 || (y1 - y0) < roof_top - 0.2 {
            continue;
        }
        let len = s1 - s0;
        let bays = if len < 1.9 { 0 } else { ((len / FACADE_TEST_BAY_M).round() as u32).clamp(1, 120) };
        for k in 0..4 {
            let u = if s[k] - s0 > len * 0.5 { bays } else { 0 };
            let v = if p[k][1] - y0 > (y1 - y0) * 0.5 { storeys } else { 0 };
            let nrm = &mut verts[b + k].normal;
            *nrm = (*nrm & 0x00ff_00ff) | (v << 8) | (u << 24);
        }
        top = Some(top.map_or(y1 as f32, |t| t.max(y1 as f32)));
    }
    top
}

pub const RUNG_NEAR: u8 = 0;
pub const RUNG_MID: u8 = 2;
pub const CACHE_MAGIC: &[u8; 4] = b"EOKT";
pub const CACHE_VERSION: u32 = 3; // + the packed appearance per building; + the glass window frames
/// Bytes of a frame's upload budget kept for the kit's own small writes
/// (LOD-group readiness, emptied object entries on eviction).
pub const KIT_FRAME_RESERVE_BYTES: u64 = 256 << 10;
/// Packs evicted per frame at most (bounds the eviction writes).
pub const EVICTIONS_PER_FRAME: usize = 4;

/// Streaming radii (camera to the tile's footprint rectangle, metres).
#[derive(Clone, Copy, Debug)]
pub struct KitRadii {
    pub near_load: f32,
    pub near_drop: f32,
    pub mid_load: f32,
    pub mid_drop: f32,
}

impl Default for KitRadii {
    fn default() -> Self {
        // A tile is loaded before any of its buildings can enter the band
        // (buildings stand inside their tile's rectangle) and dropped once
        // the camera is a clear margin past it.
        Self { near_load: 110.0, near_drop: 170.0, mid_load: 520.0, mid_drop: 600.0 }
    }
}

pub struct KitTile {
    pub key: (i32, i32),
    /// City building indices, in group order.
    pub buildings: Vec<u32>,
    /// First group of this tile (relative to the kit groups).
    pub group_first: u32,
    pub min: [f32; 2],
    pub max: [f32; 2],
}

/// Everything about the kit buildings known before any is planned.
pub struct KitSet {
    pub tiles: Vec<KitTile>,
    pub tile_of_key: HashMap<(i32, i32), u32>,
    /// Per city building: its LOD group (absolute), or NO_GROUP.
    pub building_group: Vec<u32>,
    /// Absolute index of the first kit group (after the Blender groups).
    pub group_base: u32,
    pub groups: Vec<GpuLodGroup>,
    /// Per city building: the footprint box's base (lowest ground under its ring).
    pub base_y: Vec<f32>,
    pub palette_base: u32,
    pub palette: Vec<String>,
    pub palette_index: HashMap<String, u8>,
    /// Whether each palette slot carries `F_GLASS` in the GPU material table.
    pub palette_glass: Vec<bool>,
    pub buildings: usize,
    pub excluded: usize,
    /// Slice 4: the street world every floor stands on (None: slice 3's lowest-ground base, no skirt).
    pub streets: Option<Arc<eo_street::StreetWorld>>,
}

fn tile_key(x: f64, z: f64) -> (i32, i32) {
    ((x / KIT_TILE_M).floor() as i32, (z / KIT_TILE_M).floor() as i32)
}

impl KitSet {
    /// `excluded`: building ids drawn by something else (Blender models, the
    /// authored registry). `group_base`: the number of groups before these.
    pub fn prepare(
        city: &eo_data::City,
        elevation: &eo_data::ElevationGrid,
        excluded: &HashSet<String>,
        group_base: u32,
        materials: &mut MaterialTable,
        kit: &eo_assets::kit::KitLibrary,
    ) -> Self {
        let (palette_base, palette) = materials.register_kit_palette(kit);
        let palette_index = palette.iter().enumerate().map(|(i, n)| (n.clone(), i as u8)).collect();
        let palette_glass: Vec<bool> = (0..palette.len())
            .map(|i| (materials.gpu[palette_base as usize + i].flags & crate::authored::F_GLASS) != 0)
            .collect();
        let mut base_y = vec![0f32; city.buildings.len()];
        let mut by_tile: BTreeMap<(i32, i32), Vec<u32>> = BTreeMap::new();
        let mut n_excluded = 0;
        let mut boxes: Vec<([f32; 3], [f32; 3])> = vec![([0.0; 3], [0.0; 3]); city.buildings.len()];
        for (i, b) in city.buildings.iter().enumerate() {
            let base = b.ring.iter().map(|p| elevation.ground(p[0] as f64, p[1] as f64)).fold(f64::MAX, f64::min) as f32;
            base_y[i] = base;
            if excluded.contains(&b.id) {
                n_excluded += 1;
                continue;
            }
            let (mut mn, mut mx) = ([f32::MAX, base, f32::MAX], [f32::MIN, base + b.height, f32::MIN]);
            for p in &b.ring {
                mn[0] = mn[0].min(p[0]);
                mn[2] = mn[2].min(p[1]);
                mx[0] = mx[0].max(p[0]);
                mx[2] = mx[2].max(p[1]);
            }
            boxes[i] = (mn, mx);
            let (cx, cz) = b.ring.iter().fold((0.0f64, 0.0f64), |a, p| (a.0 + p[0] as f64, a.1 + p[1] as f64));
            let n = b.ring.len() as f64;
            by_tile.entry(tile_key(cx / n, cz / n)).or_default().push(i as u32);
        }
        let mut building_group = vec![NO_GROUP; city.buildings.len()];
        let mut groups = vec![];
        let mut tiles = vec![];
        let mut tile_of_key = HashMap::new();
        for (key, list) in by_tile {
            let group_first = groups.len() as u32;
            let (mut tmn, mut tmx) = ([f32::MAX; 2], [f32::MIN; 2]);
            for &b in &list {
                let (mn, mx) = boxes[b as usize];
                tmn = [tmn[0].min(mn[0]), tmn[1].min(mn[2])];
                tmx = [tmx[0].max(mx[0]), tmx[1].max(mx[2])];
                let c = [(mn[0] + mx[0]) * 0.5, (mn[1] + mx[1]) * 0.5, (mn[2] + mx[2]) * 0.5];
                let r = 0.5 * Vec3::from(mx).distance(Vec3::from(mn));
                building_group[b as usize] = group_base + groups.len() as u32;
                // Start in the far zone with the box drawn.
                groups.push(GpuLodGroup { center: c, radius: r, ready: 0, detailed: 2, kind: GROUP_KIND_KIT, level: 2 });
            }
            tile_of_key.insert(key, tiles.len() as u32);
            tiles.push(KitTile { key, buildings: list, group_first, min: tmn, max: tmx });
        }
        let buildings = groups.len();
        Self { tiles, tile_of_key, building_group, group_base, groups, base_y, palette_base, palette, palette_index, palette_glass, buildings, excluded: n_excluded, streets: None }
    }

    /// A landmark draws building `b` in the kit's place: its plot stays in the tiles (cached
    /// packs keep their groups), but nothing of the kit's stands there.
    pub fn a_landmark_draws(&self, b: u32) -> bool {
        self.building_group
            .get(b as usize)
            .filter(|&&g| g != NO_GROUP)
            .and_then(|g| self.groups.get((g - self.group_base) as usize))
            .is_some_and(|g| g.kind == GROUP_KIND_CLAIMED)
    }

    /// The houses the kit draws in the tiles `keys`: what doors open and rooms are planned for.
    pub fn houses_in(&self, keys: impl Iterator<Item = (i32, i32)>) -> Vec<u32> {
        keys.filter_map(|key| self.tile_of_key.get(&key))
            .flat_map(|&t| self.tiles[t as usize].buildings.iter().copied())
            .filter(|&b| !self.a_landmark_draws(b))
            .collect()
    }

    /// Camera to the tile's footprint rectangle, in the ground plane.
    pub fn tile_distance(&self, t: usize, cam: Vec3) -> f32 {
        let tile = &self.tiles[t];
        let dx = (tile.min[0] - cam.x).max(0.0).max(cam.x - tile.max[0]);
        let dz = (tile.min[1] - cam.z).max(0.0).max(cam.z - tile.max[1]);
        (dx * dx + dz * dz).sqrt()
    }

    fn pack_rank(
        &self,
        (tile, rung): (u32, u8),
        cam: Vec3,
        cone: Option<&crate::view_detail::ViewCone>,
        heights: &[[f32; 2]],
    ) -> f32 {
        let (mn, mx) = self.tile_box(tile as usize, heights);
        let d = self.tile_distance(tile as usize, cam);
        crate::view_detail::rank(cone, mn, mx, d) + if rung == RUNG_NEAR { 0.0 } else { 40.0 }
    }

    /// every tile's height range (its buildings' bounding spheres).
    pub fn tile_heights(&self) -> Vec<[f32; 2]> {
        self.tiles
            .iter()
            .map(|t| {
                let gs = &self.groups[t.group_first as usize..t.group_first as usize + t.buildings.len()];
                let lo = gs.iter().map(|g| g.center[1] - g.radius).fold(f32::MAX, f32::min);
                let hi = gs.iter().map(|g| g.center[1] + g.radius).fold(f32::MIN, f32::max);
                if lo > hi { [0.0, 0.0] } else { [lo, hi] }
            })
            .collect()
    }

    /// the tile's box (footprint rectangle x `heights`).
    pub fn tile_box(&self, t: usize, heights: &[[f32; 2]]) -> (Vec3, Vec3) {
        let (tile, y) = (&self.tiles[t], heights.get(t).copied().unwrap_or([0.0, 0.0]));
        (Vec3::new(tile.min[0], y[0], tile.min[1]), Vec3::new(tile.max[0], y[1], tile.max[1]))
    }
}

// ---------------------------------------------------------------------------
// Packs: one tile, one rung, cooked.
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, PartialEq)]
pub struct PackBuilding {
    /// City building index.
    pub building: u32,
    pub vertex_start: u32,
    pub vertex_count: u32,
    pub index_start: u32,
    pub index_count: u32,
    pub min: [f32; 3],
    pub max: [f32; 3],
    /// Index sub-ranges (relative to the pack) per palette entry.
    pub splits: Vec<(u32, u32, u8)>,
    /// the packed appearance (eo-kit appearance.rs, the JS `archetypeAge`).
    pub age: [f32; 4],
    /// (`--hybrid-rooms`, RUNG_NEAR only) Contiguous Tier A glass indices packed at the end
    /// of `[index_start .. index_start + index_count)`, drawn as `ObjectKind::Kit | BLEND_BIT`.
    /// Opaque geometry is `[index_start .. index_start + index_count - tier_a_index_count)`.
    pub tier_a_index_count: u32,
    pub tier_a_min: [f32; 3],
    pub tier_a_max: [f32; 3],
    /// How many of those, the last ones, are panes of a `fixed` plan: a real room is behind them.
    pub plan_pane_index_count: u32,
    /// Slice `[room_start .. room_start + room_count)` inside `Pack::rooms` owned by this building.
    pub room_start: u32,
    pub room_count: u32,
    /// (`--enterable-houses`, RUNG_NEAR only) the front door leaf's vertices,
    /// `[vertex_start + door_first ..][..door_count]` (0: none).
    pub door_first: u32,
    pub door_count: u32,
}

impl PackBuilding {
    /// How many clear-glass objects `KitRuntime::make_job` makes of it: its plan's panes stand apart.
    /// Whoever numbers a pack's objects counts by this.
    pub fn clear_objects(&self) -> u32 {
        u32::from(self.tier_a_index_count > self.plan_pane_index_count) + u32::from(self.plan_pane_index_count > 0)
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Pack {
    pub tile: u32,
    pub rung: u8,
    pub vertices: Vec<Vertex>,
    /// Indices local to each building's first vertex.
    pub indices: Vec<u32>,
    pub buildings: Vec<PackBuilding>,
    /// (`--hybrid-rooms`, RUNG_NEAR only) Qualified Tier A 3D interior rooms for this tile.
    pub rooms: Vec<eo_kit::interiors::PlannedRoom>,
}

const PACK_HYBRID_MAGIC: &[u8; 4] = b"HR02";
const PACK_PLAN_PANE_MAGIC: &[u8; 4] = b"PP01";
const PACK_DOOR_MAGIC: &[u8; 4] = b"DR01";

impl Pack {
    // A cook may skip unplanned buildings, but preserves tile order. Refuse
    // duplicate or foreign IDs before they can claim another tile's live door.
    fn matches_tile(&self, tile: &KitTile) -> bool {
        let mut ids = tile.buildings.iter();
        self.buildings.iter().all(|b| ids.any(|&id| id == b.building))
    }

    // Door offsets are local to a single building. A valid digest alone cannot
    // prove ownership, and a later cluster cook may append vertices to the pack.
    fn check_doors(&self, source_vertices: u32) -> Result<(), String> {
        if !self.buildings.iter().any(|b| b.door_count != 0) {
            return Ok(());
        }
        if self.rung != RUNG_NEAR {
            return Err("door outside the near rung".into());
        }
        let mut end = 0;
        for b in &self.buildings {
            let owner = b.vertex_start.checked_add(b.vertex_count);
            if b.vertex_start < end || owner.is_none_or(|v| v > source_vertices)
                || (b.door_count > 0 && b.door_first.checked_add(b.door_count).is_none_or(|v| v > b.vertex_count))
            {
                return Err(format!("invalid door or vertex range for building {}", b.building));
            }
            end = b.vertex_start + b.vertex_count;
        }
        Ok(())
    }

    pub fn bytes(&self) -> usize {
        self.vertices.len() * std::mem::size_of::<Vertex>() + self.indices.len() * 4
    }
    pub fn triangles(&self) -> usize {
        self.indices.len() / 3
    }

    pub fn encode(&self) -> Vec<u8> {
        let has_hybrid = !self.rooms.is_empty() || self.buildings.iter().any(|pb| pb.tier_a_index_count > 0);
        let extra = if has_hybrid { 8 + self.buildings.len() * 28 + self.rooms.len() * 88 } else { 0 };
        let mut b = Vec::with_capacity(self.bytes() + self.buildings.len() * 64 + extra + 64);
        let u32le = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());
        let f32le = |b: &mut Vec<u8>, v: f32| b.extend_from_slice(&v.to_le_bytes());
        b.extend_from_slice(CACHE_MAGIC);
        u32le(&mut b, CACHE_VERSION);
        u32le(&mut b, self.tile);
        u32le(&mut b, self.rung as u32);
        u32le(&mut b, self.vertices.len() as u32);
        u32le(&mut b, self.indices.len() as u32);
        u32le(&mut b, self.buildings.len() as u32);
        b.extend_from_slice(bytemuck::cast_slice(&self.vertices));
        b.extend_from_slice(bytemuck::cast_slice(&self.indices));
        for pb in &self.buildings {
            for v in [pb.building, pb.vertex_start, pb.vertex_count, pb.index_start, pb.index_count] {
                u32le(&mut b, v);
            }
            for v in pb.min.iter().chain(&pb.max).chain(&pb.age) {
                f32le(&mut b, *v);
            }
            u32le(&mut b, pb.splits.len() as u32);
            for (s, c, m) in &pb.splits {
                u32le(&mut b, *s);
                u32le(&mut b, *c);
                u32le(&mut b, *m as u32);
            }
        }
        // Only append the optional hybrid-rooms section when populated so default v3
        // `.eokt` packs remain byte-identical to before.
        if has_hybrid {
            b.extend_from_slice(PACK_HYBRID_MAGIC);
            for pb in &self.buildings {
                u32le(&mut b, pb.tier_a_index_count);
                u32le(&mut b, pb.room_start);
                u32le(&mut b, pb.room_count);
                for v in pb.tier_a_min.iter().chain(&pb.tier_a_max) {
                    f32le(&mut b, *v);
                }
            }
            u32le(&mut b, self.rooms.len() as u32);
            for r in &self.rooms {
                for v in r.origin.iter().chain(&r.right).chain(&r.into).chain(&r.up) {
                    f32le(&mut b, *v);
                }
                for v in [r.rw, r.rh, r.d_safe, r.kelvin] {
                    f32le(&mut b, v);
                }
                for v in r.wall_rgb.iter().chain(&r.floor_rgb) {
                    f32le(&mut b, *v);
                }
                u32le(&mut b, r.seed);
                let packed_meta = (r.archetype as u32)
                    | ((r.tier_b_room as u32) << 8)
                    | ((u32::from(r.flip_x)) << 16)
                    | ((r.storey as u32) << 20)
                    | ((r.kind as u32) << 24);
                u32le(&mut b, packed_meta);
            }
        }
        // (`--enterable-houses`) the door ranges, only when a building has one (the packs as before otherwise).
        if self.buildings.iter().any(|pb| pb.door_count > 0) {
            b.extend_from_slice(PACK_DOOR_MAGIC);
            for pb in &self.buildings {
                u32le(&mut b, pb.door_first);
                u32le(&mut b, pb.door_count);
            }
        }
        // the panes of `fixed` plans, only when a building has some.
        if self.buildings.iter().any(|pb| pb.plan_pane_index_count > 0) {
            b.extend_from_slice(PACK_PLAN_PANE_MAGIC);
            for pb in &self.buildings {
                u32le(&mut b, pb.plan_pane_index_count);
            }
        }
        let digest = Sha256::digest(&b);
        b.extend_from_slice(&digest);
        b
    }

    pub fn decode(b: &[u8]) -> Result<Self, String> {
        if b.len() < 60 || &b[0..4] != CACHE_MAGIC {
            return Err("not a kit tile".into());
        }
        let (body, digest) = b.split_at(b.len() - 32);
        if Sha256::digest(body).as_slice() != digest {
            return Err("payload digest mismatch".into());
        }
        let mut at = 4;
        let mut u = || {
            let v = u32::from_le_bytes(body[at..at + 4].try_into().unwrap());
            at += 4;
            v
        };
        if u() != CACHE_VERSION {
            return Err("cache version".into());
        }
        let tile = u();
        let rung = u8::try_from(u()).map_err(|_| "invalid kit rung")?;
        let nv = u() as usize;
        let ni = u() as usize;
        let nb = u() as usize;
        let mut at = 28;
        let vb = nv * std::mem::size_of::<Vertex>();
        if body.len() < at + vb + ni * 4 {
            return Err("truncated".into());
        }
        let vertices: Vec<Vertex> = bytemuck::pod_collect_to_vec(&body[at..at + vb]);
        at += vb;
        let indices: Vec<u32> = bytemuck::pod_collect_to_vec(&body[at..at + ni * 4]);
        at += ni * 4;
        let rd = |at: &mut usize| -> Result<u32, String> {
            let s = body.get(*at..*at + 4).ok_or("truncated")?;
            *at += 4;
            Ok(u32::from_le_bytes(s.try_into().unwrap()))
        };
        let rdf = |at: &mut usize| -> Result<f32, String> { Ok(f32::from_bits(rd(at)?)) };
        let mut buildings = Vec::with_capacity(nb);
        for _ in 0..nb {
            let mut pb = PackBuilding {
                building: rd(&mut at)?,
                vertex_start: rd(&mut at)?,
                vertex_count: rd(&mut at)?,
                index_start: rd(&mut at)?,
                index_count: rd(&mut at)?,
                ..Default::default()
            };
            for k in 0..10 {
                let v = rdf(&mut at)?;
                if k < 3 {
                    pb.min[k] = v;
                } else if k < 6 {
                    pb.max[k - 3] = v;
                } else {
                    pb.age[k - 6] = v; // facade
                }
            }
            let ns = rd(&mut at)?;
            for _ in 0..ns {
                pb.splits.push((rd(&mut at)?, rd(&mut at)?, rd(&mut at)? as u8));
            }
            buildings.push(pb);
        }
        let mut rooms = Vec::new();
        if body.get(at..at + 4) == Some(PACK_HYBRID_MAGIC.as_slice()) {
            at += 4;
            for pb in &mut buildings {
                pb.tier_a_index_count = rd(&mut at)?;
                pb.room_start = rd(&mut at)?;
                pb.room_count = rd(&mut at)?;
                for k in 0..3 {
                    pb.tier_a_min[k] = rdf(&mut at)?;
                }
                for k in 0..3 {
                    pb.tier_a_max[k] = rdf(&mut at)?;
                }
            }
            let nr = rd(&mut at)? as usize;
            rooms.reserve(nr);
            for _ in 0..nr {
                let origin = [rdf(&mut at)?, rdf(&mut at)?, rdf(&mut at)?];
                let right = [rdf(&mut at)?, rdf(&mut at)?, rdf(&mut at)?];
                let into = [rdf(&mut at)?, rdf(&mut at)?, rdf(&mut at)?];
                let up = [rdf(&mut at)?, rdf(&mut at)?, rdf(&mut at)?];
                let rw = rdf(&mut at)?;
                let rh = rdf(&mut at)?;
                let d_safe = rdf(&mut at)?;
                let kelvin = rdf(&mut at)?;
                let wall_rgb = [rdf(&mut at)?, rdf(&mut at)?, rdf(&mut at)?];
                let floor_rgb = [rdf(&mut at)?, rdf(&mut at)?, rdf(&mut at)?];
                let seed = rd(&mut at)?;
                let meta = rd(&mut at)?;
                rooms.push(eo_kit::interiors::PlannedRoom {
                    origin,
                    right,
                    into,
                    up,
                    rw,
                    rh,
                    d_safe,
                    archetype: (meta & 0xff) as u8,
                    tier_b_room: ((meta >> 8) & 0xff) as u8,
                    seed,
                    flip_x: ((meta >> 16) & 1) != 0,
                    kelvin,
                    wall_rgb,
                    floor_rgb,
                    storey: ((meta >> 20) & 0x0f) as u8,
                    kind: ((meta >> 24) & 0xff) as u8,
                });
            }
        }
        if body.get(at..at + 4) == Some(PACK_DOOR_MAGIC.as_slice()) {
            at += 4;
            for pb in &mut buildings {
                pb.door_first = rd(&mut at)?;
                pb.door_count = rd(&mut at)?;
            }
        }
        if body.get(at..at + 4) == Some(PACK_PLAN_PANE_MAGIC.as_slice()) {
            at += 4;
            for pb in &mut buildings {
                pb.plan_pane_index_count = rd(&mut at)?;
                if pb.plan_pane_index_count > pb.tier_a_index_count {
                    return Err("more plan panes than clear glass".into());
                }
            }
        }
        if at != body.len() {
            return Err("trailing bytes".into());
        }
        let pack = Pack { tile, rung, vertices, indices, buildings, rooms };
        pack.check_doors(nv as u32)?;
        Ok(pack)
    }
}

/// What a cook needs: the planner's city, the set, and where to cache.
pub struct CookContext {
    pub city: Arc<KitCity>,
    pub set: Arc<KitSet>,
    pub cache_dir: Option<PathBuf>,
    /// Digest of the inputs (planner build, data files, palette): names the cache folder.
    pub inputs_key: String,
}

/// Where a kit building's floor stands and how far its skirt goes down
/// (eo-street grounding: the street-front floor and the archetype foundation).
pub fn kit_floor(kc: &KitCity, streets: &eo_street::StreetWorld, b: u32) -> (eo_street::grounding::Floor, eo_street::grounding::Foundation, Option<eo_street::grounding::FrontEdge>) {
    let ring: Vec<[f64; 2]> = kc.records[b as usize].polygon.iter().map(|p| [p.x, p.z]).collect();
    let front = kit_front(kc, b);
    let floor = streets.street_front_floor(&ring, front.as_ref());
    let foundation = streets.foundation(&ring, floor.y, streets.o.archetype_foundation_skirt_m);
    (floor, foundation, front)
}

/// The edge of a kit building that faces its street; None: it has none.
pub fn kit_front(kc: &KitCity, b: u32) -> Option<eo_street::grounding::FrontEdge> {
    let rec = &kc.records[b as usize];
    eo_kit::pipeline::classify_loaded(rec)
        .and_then(|c| eo_kit::pipeline::resolve_frame(rec, &c, &kc.world, b))
        .and_then(|(frame, front, _)| {
            if front.source != "street" && front.source != "service" {
                return None;
            }
            // (`--row-front-floor`) the frame's own front: a stucco row's frame is rebuilt by
            // `row_house_front` with an edge numbering of its own, where the chooser's index
            // (`front.index`, the source outline's) names a side or rear wall, or no edge.
            let fi = eo_kit::pipeline::front_edge_index(&frame, &front);
            frame.edges.iter().find(|e| e.index == fi).map(|e| eo_street::grounding::FrontEdge {
                start: [e.start.x, e.start.z],
                u: [e.u.x, e.u.z],
                n: [e.n.x, e.n.z],
                length: e.length,
            })
        })
}

/// The smallest slab drawn (m²).
const SLAB_MIN_AREA_M2: f64 = 0.1;
/// How far the slab's top lies under the floor (m): under the street's paving,
/// which with `--front-walk-floor` runs on into the outline at the floor's
/// level and draws its visible part in the walk's own concrete; the slab shows
/// only where the paving does not reach (deeper inside the house).
const SLAB_BELOW_FLOOR_M: f64 = 0.03;

/// (`--front-walk-floor`) A kit building's foundation slab: its whole outline,
/// floored at the floor. The street pass paves up to the outline and no further,
/// and the walls the kit draws stand inside it where it straightens a stepped or
/// notched outline (a bay or garage projecting past the archetype front edge, a
/// notch in a back wall) or cuts a recess (an entry, a stair porch, a garage):
/// without the slab those strips stood over the lowered ground inside the
/// outline (dark pits at a wall's foot). Inside closed walls it is hidden. The
/// outline without its closing point, or None for a sliver.
pub fn footprint_slab(ring: &[[f64; 2]]) -> Option<Vec<[f64; 2]>> {
    let r = eo_street::grounding::open_ring(ring);
    let area = (0..r.len()).map(|k| {
        let (a, b) = (r[k], r[(k + 1) % r.len()]);
        a[0] * b[1] - b[0] * a[1]
    });
    (r.len() >= 3 && area.sum::<f64>().abs() / 2.0 >= SLAB_MIN_AREA_M2).then_some(r)
}

/// (`--enterable-houses`) the floors' and stairs' tint over the kit's board texture
/// (`wood-siding`): a finished oak floor's colour, sRGB 0xRRGGBB.
const INTERIOR_FLOOR_TINT: u32 = 0x9c7048;
/// (`--enterable-houses`) how thick an upper floor is drawn (m): its underside is the ceiling below.
const INTERIOR_FLOOR_THICKNESS_M: f64 = 0.2;
/// (`--house-plans`) the rooms' door leaves: a warm white enamel (sRGB).
const INTERIOR_DOOR_TINT: u32 = 0xf4eee2;

/// Emit a smooth octagonal flush-mount ceiling fixture: brushed-brass bezel collar + warm glowing frosted-glass diffuser.
fn emit_ceiling_fixture(
    fx: crate::enterable::CeilingFixture,
    pal_brass: u8,
    pal_lamp: u8,
    verts: &mut Vec<Vertex>,
    by_pal: &mut std::collections::BTreeMap<u8, Vec<u32>>,
) {
    let [cx, cy, cz] = [fx.pos[0] as f32, fx.pos[1] as f32, fx.pos[2] as f32];
    let r = fx.radius as f32;
    let bezel_h = 0.024f32;
    let dome_h = 0.055f32;
    let brass_rgb: u32 = if fx.kind == 2 { 0x8e9296 } else { 0xc9a356 };
    let lamp_rgb: u32 = match fx.kind {
        1 => 0xfff6e5,
        2 => 0xf4f7ff,
        3 => 0xffe4b0,
        _ => 0xffefd0,
    };
    let brass_col = pack_palette_color(brass_rgb, pal_brass);
    let lamp_col = pack_palette_color(lamp_rgb, pal_lamp);
    let glow_bits = (crate::garage_lights::GLOW_CODE as u32) << 24;
    let n_seg = 12usize;
    let ring = |rad: f32, y: f32| -> Vec<[f32; 3]> {
        (0..n_seg)
            .map(|k| {
                let a = (k as f32) * std::f32::consts::TAU / (n_seg as f32);
                [cx + rad * a.cos(), y, cz + rad * a.sin()]
            })
            .collect()
    };
    let top_b = ring(r, cy - 0.002);
    let bot_b = ring(r * 0.96, cy - bezel_h);
    let brass_idx = by_pal.entry(pal_brass).or_default();
    for k in 0..n_seg {
        let kn = (k + 1) % n_seg;
        let a = (k as f32 + 0.5) * std::f32::consts::TAU / (n_seg as f32);
        let n = eo_assets::glb::pack_normal(Vec3::new(a.cos(), -0.15, a.sin()).normalize());
        let o = verts.len() as u32;
        verts.push(Vertex { pos: top_b[k], normal: n, color: brass_col });
        verts.push(Vertex { pos: bot_b[k], normal: n, color: brass_col });
        verts.push(Vertex { pos: bot_b[kn], normal: n, color: brass_col });
        verts.push(Vertex { pos: top_b[kn], normal: n, color: brass_col });
        brass_idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
    }
    let rim_g = ring(r * 0.86, cy - bezel_h);
    let mid_g = ring(r * 0.52, cy - bezel_h - dome_h * 0.72);
    let apex = [cx, cy - bezel_h - dome_h, cz];
    let lamp_idx = by_pal.entry(pal_lamp).or_default();
    let down_n = eo_assets::glb::pack_normal(-Vec3::Y) | glow_bits;
    for k in 0..n_seg {
        let kn = (k + 1) % n_seg;
        let a = (k as f32 + 0.5) * std::f32::consts::TAU / (n_seg as f32);
        let n = eo_assets::glb::pack_normal(Vec3::new(a.cos() * 0.55, -0.83, a.sin() * 0.55).normalize()) | glow_bits;
        let o = verts.len() as u32;
        verts.push(Vertex { pos: rim_g[k], normal: n, color: lamp_col });
        verts.push(Vertex { pos: mid_g[k], normal: n, color: lamp_col });
        verts.push(Vertex { pos: mid_g[kn], normal: n, color: lamp_col });
        verts.push(Vertex { pos: rim_g[kn], normal: n, color: lamp_col });
        lamp_idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
    }
    let center_v = verts.len() as u32;
    verts.push(Vertex { pos: apex, normal: down_n, color: lamp_col });
    let ring_base = verts.len() as u32;
    for p in &mid_g {
        verts.push(Vertex { pos: *p, normal: down_n, color: lamp_col });
    }
    for k in 0..n_seg {
        let kn = (k + 1) % n_seg;
        lamp_idx.extend_from_slice(&[center_v, ring_base + k as u32, ring_base + kn as u32]);
    }
}

/// A flat polygon at `y`, facing up or down (an upper floor's top or underside).
fn flat_face(poly: &[[f64; 2]], y: f32, up: bool, color: u32, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>) {
    let mut tri: Vec<u32> = vec![];
    earcut::Earcut::<f64>::new().earcut(poly.iter().copied(), &[] as &[u32], &mut tri);
    let o = verts.len() as u32;
    let normal = eo_assets::glb::pack_normal(if up { Vec3::Y } else { -Vec3::Y });
    for p in poly {
        verts.push(Vertex { pos: [p[0] as f32, y, p[1] as f32], normal, color });
    }
    for t in tri.chunks_exact(3) {
        idx.extend_from_slice(&[o + t[0], o + t[1], o + t[2]]);
    }
}

/// A box over the quad `q` (four plan corners in order) from `y0` to `y1`: its six faces, each with its own normal.
fn box_faces(q: [[f64; 2]; 4], y0: f32, y1: f32, color: u32, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>) {
    let p = |c: [f64; 2], y: f32| [c[0] as f32, y, c[1] as f32];
    let centre = Vec3::new(((q[0][0] + q[2][0]) / 2.0) as f32, (y0 + y1) / 2.0, ((q[0][1] + q[2][1]) / 2.0) as f32);
    let mut face = |corners: [[f32; 3]; 4]| {
        let (a, b, c) = (Vec3::from(corners[0]), Vec3::from(corners[1]), Vec3::from(corners[2]));
        let mid = corners.iter().fold(Vec3::ZERO, |m, k| m + Vec3::from(*k)) / 4.0;
        // outward, whichever way the corners run
        let mut n = (b - a).cross(c - a).normalize_or(Vec3::Y);
        if n.dot(mid - centre) < 0.0 {
            n = -n;
        }
        let normal = eo_assets::glb::pack_normal(n);
        let o = verts.len() as u32;
        for k in corners {
            verts.push(Vertex { pos: k, normal, color });
        }
        idx.extend_from_slice(&[o, o + 1, o + 2, o, o + 2, o + 3]);
    };
    face([p(q[0], y1), p(q[3], y1), p(q[2], y1), p(q[1], y1)]);
    face([p(q[0], y0), p(q[1], y0), p(q[2], y0), p(q[3], y0)]);
    for e in 0..4 {
        let (a, b) = (q[e], q[(e + 1) % 4]);
        face([p(a, y0), p(a, y1), p(b, y1), p(b, y0)]);
    }
}

/// A flat polygon at `y` as triangles facing both ways (a foundation slab), its
/// normal straight up (a kit vertex's packed normal: 0 does not decode to up,
/// and the paving drew black).
fn apron_triangles(poly: &[[f64; 2]], y: f32, color: u32, verts: &mut Vec<Vertex>, idx: &mut Vec<u32>) {
    let mut tri: Vec<u32> = vec![];
    earcut::Earcut::<f64>::new().earcut(poly.iter().copied(), &[] as &[u32], &mut tri);
    let o = verts.len() as u32;
    let up = eo_assets::glb::pack_normal(Vec3::Y);
    for p in poly {
        verts.push(Vertex { pos: [p[0] as f32, y, p[1] as f32], normal: up, color });
    }
    for t in tri.chunks_exact(3) {
        idx.extend_from_slice(&[o + t[0], o + t[1], o + t[2], o + t[0], o + t[2], o + t[1]]);
    }
}

/// How far out of a garage portal the street's paving is looked for (a sidewalk's width and
/// the frontage the ground plan's scale can leave between it and a facade), and the step.
const DRIVEWAY_REACH_M: f64 = 6.0;
const DRIVEWAY_STEP_M: f64 = 0.1;

/// A kit building planned as its tiles draw it: `pipeline::plan_building` at `base_y`, and a
/// garage (`--garage-structures`, archetype `parking-structure`) fitted to its streets (eo-kit
/// `parking_structure`): at three stations across each portal, the street's paving where it
/// begins out of the facade; the ground deck's floor and the deck each portal opens on that
/// let the most portals in (`choose_decks`: a hill garage's upper streets meet upper decks;
/// the floor moves a storey at most); the open bays walled up to the ground where a hill
/// rises against the garage (the ground outside each bay, `walls_bay`); then the plan again
/// with that site (`garages::with_site`) and its aprons and driveways (`add_aprons`, the ground
/// deck's on fill to the foundation). The floor drawn is the plan's `base_y`. The drawn mesh,
/// the decks' collision and the cars parked on them all plan here.
pub fn plan_kit_building(kc: &KitCity, streets: Option<&eo_street::StreetWorld>, b: u32, base_y: f64) -> Option<eo_kit::pipeline::Planned> {
    use eo_kit::archetypes::parking_structure as ps;
    let rec = kc.records.get(b as usize)?;
    let mut planned = eo_kit::pipeline::plan_building(rec, &kc.world, b, base_y)?;
    let (Some(sw), Some(reg)) = (streets.filter(|_| planned.classified.archetype == eo_kit::classify::PARKING_STRUCTURE), eo_kit::garages::registry()) else {
        return Some(planned);
    };
    let edge = |i: usize| planned.frame.edges.iter().find(|e| e.index == i);
    let portals = ps::portals(&planned.plan);
    let mut levels: Vec<ps::PortalLevel> = portals
        .iter()
        .filter_map(|p| {
            let e = edge(p.edge)?;
            // out from the facade to where the street's paving begins (`DRIVEWAY_REACH_M` at
            // most; the drawn surface `walk_probe_m` out where none is found)
            let stations: Vec<(f64, f64)> = [0.25, 0.5, 0.75]
                .iter()
                .map(|t| {
                    let s = p.s0 + (p.s1 - p.s0) * t;
                    let mut d = DRIVEWAY_STEP_M;
                    while d <= DRIVEWAY_REACH_M {
                        let (x, z) = e.basis.at(s, d);
                        if let Some(y) = sw.paved_at(x, z) {
                            return (d - DRIVEWAY_STEP_M, y);
                        }
                        d += DRIVEWAY_STEP_M;
                    }
                    let (x, z) = e.basis.at(s, sw.o.walk_probe_m);
                    (0.0, sw.surface_at(x, z, Some(e.basis.n)))
                })
                .collect();
            let reach = stations.iter().map(|q| q.0).fold(0.0, f64::max);
            let outside_y = stations.iter().map(|q| q.1).sum::<f64>() / stations.len() as f64;
            Some(ps::PortalLevel { edge: p.edge, s0: p.s0, s1: p.s1, outside_y, reach, deck: 0 })
        })
        .collect();
    let choice = ps::choose_decks(&planned.plan, &planned.frame, &levels, reg.portal_clearance, reg.floor_to_floor);
    let floor0 = planned.plan.storeys.first().map(|s| s.y0).unwrap_or(0.0);
    let mut site = eo_kit::garages::Site::default();
    for ((lv, p), d) in levels.iter_mut().zip(&portals).zip(&choice.decks) {
        lv.deck = d.unwrap_or(0);
        if lv.deck > 0 {
            site.portal_decks.insert((p.edge, p.bay), (lv.deck, ps::throat_sill(&planned.plan, lv.outside_y, choice.base_y, lv.deck)));
        }
    }
    // the ground outside each bay, over the ground deck's floor (the highest of three stations)
    for er in &planned.plan.edges {
        let Some(e) = edge(er.index) else { continue };
        for bay in &er.bays {
            let g = [0.1, 0.5, 0.9]
                .iter()
                .map(|t| {
                    let (x, z) = e.basis.at(bay.s0 + (bay.s1 - bay.s0) * t, sw.o.walk_probe_m);
                    sw.surface_at(x, z, Some(e.basis.n))
                })
                .fold(f64::MIN, f64::max)
                - (choice.base_y + floor0);
            if ps::walls_bay(g) {
                site.bay_grade.insert((er.index, bay.index), g);
            }
        }
    }
    if !site.is_empty() || (choice.base_y - base_y).abs() > 1e-9 {
        planned = eo_kit::garages::with_site(&rec.key, site, || eo_kit::pipeline::plan_building(rec, &kc.world, b, choice.base_y))?;
    }
    // the ground deck and its aprons on fill down to the foundation's bottom
    let fill = kit_floor(kc, sw, b).1.bottom_y;
    ps::add_aprons(&mut planned.plan, &planned.frame, &levels, Some(fill));
    // (`--garage-deck-finish`) the stalls' lines on every deck
    crate::garage_stalls::place_pillars(&mut planned, rec); // (`--garage-pillars`) the columns where the stalls put them
    crate::garage_ceiling::build(&mut planned, rec); // (`--garage-ceiling`) the beams over them, the services, the conduit
    crate::garage_stalls::letter_signs(&mut planned); // (`--garage-cores`) the lift lobbies' signs' words
    crate::garage_stalls::paint(&mut planned, rec, sw.o.marking_lift);
    crate::garage_clutter::build(&mut planned, rec); // (`--garage-grime`) wind-trap urban litter & gritty utility hardware
    Some(planned)
}

/// A footprint (a simple polygon) as convex pieces of at most four corners: its triangulation,
/// each triangle joined with a neighbour across a shared side where the quad is convex (a
/// triangle repeats its last corner).
pub fn convex_pieces(ring: &[[f64; 2]]) -> Vec<[[f64; 2]; 4]> {
    let mut ear = earcut::Earcut::<f64>::new();
    let mut idx: Vec<u32> = vec![];
    ear.earcut(ring.iter().copied(), &[] as &[u32], &mut idx);
    let tris: Vec<[usize; 3]> = idx.chunks_exact(3).map(|t| [t[0] as usize, t[1] as usize, t[2] as usize]).collect();
    let convex = |q: [[f64; 2]; 4]| {
        let turn = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        let t: Vec<f64> = (0..4).map(|i| turn(q[i], q[(i + 1) % 4], q[(i + 2) % 4])).collect();
        t.iter().all(|v| *v > 1e-9) || t.iter().all(|v| *v < -1e-9)
    };
    let mut used = vec![false; tris.len()];
    let mut out = vec![];
    for i in 0..tris.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let t = tris[i];
        let mut piece = None;
        'join: for j in (i + 1)..tris.len() {
            if used[j] {
                continue;
            }
            for k in 0..3 {
                // t's side (a, b) shared with j, and the corners opposite it
                let (a, b, c) = (t[k], t[(k + 1) % 3], t[(k + 2) % 3]);
                let u = tris[j];
                if u.contains(&a) && u.contains(&b) {
                    let d = *u.iter().find(|&&v| v != a && v != b).unwrap();
                    let q = [ring[c], ring[a], ring[d], ring[b]];
                    if convex(q) {
                        used[j] = true;
                        piece = Some(q);
                        break 'join;
                    }
                }
            }
        }
        out.push(piece.unwrap_or([ring[t[0]], ring[t[1]], ring[t[2]], ring[t[2]]]));
    }
    out
}

/// The parking garages' excavations (`--garage-structures`): a garage the kit draws as a
/// parking structure stands on its own ground deck and walls, so the terrain inside its
/// footprint is cut out exactly, as a tunnel portal's canopy is (eo-structures `TerrainCut`,
/// `canopy`: the renderer's terrain and the collision heightfield leave out what is inside and
/// keep the ground outside up to the footprint's edge), and a hillside stands against its
/// walled bays. Each footprint is cut as its convex pieces (`convex_pieces`). A cut's floor (a
/// query's fallback inside the hole) is a storey under the lowest drawn ground round the
/// footprint, as low as the garage's ground deck can stand. `skip(key)`: the records the kit
/// does not draw (authored, claimed, excluded). None without the rule, or with
/// `--no-garage-excavation`.
pub fn garage_terrain_cuts(city: &eo_data::City, sw: &eo_street::StreetWorld, skip: &dyn Fn(&str) -> bool) -> Vec<eo_structures::TerrainCut> {
    let Some(reg) = eo_kit::garages::registry().filter(|_| eo_kit::garages::enabled() && GARAGE_EXCAVATION.load(Ordering::Relaxed)) else { return vec![] };
    let mut out = vec![];
    for b in &city.buildings {
        let key = b.id.trim_start_matches("sf-building-");
        if !reg.garages.contains_key(key) || skip(key) {
            continue;
        }
        let mut ring: Vec<[f64; 2]> = b.points.chunks_exact(2).map(|p| [p[0], p[1]]).collect();
        if ring.len() > 1 && ring.first() == ring.last() {
            ring.pop();
        }
        if ring.len() < 3 {
            continue;
        }
        let floor = sw.street_front_floor(&ring, None).y - reg.floor_to_floor;
        for (i, q) in convex_pieces(&ring).into_iter().enumerate() {
            let min = [0, 1].map(|k| q.iter().map(|p| p[k]).fold(f64::INFINITY, f64::min));
            let max = [0, 1].map(|k| q.iter().map(|p| p[k]).fold(f64::NEG_INFINITY, f64::max));
            out.push(eo_structures::TerrainCut { chain: GARAGE_CUT_CHAIN, s0: i as f64, s1: i as f64, ring: q.to_vec(), floor, min, max, canopy: true, buried_roof: None });
        }
    }
    out
}

static GARAGE_EXCAVATION: AtomicBool = AtomicBool::new(true);

/// (`--no-garage-excavation`) Leave the terrain inside the garages' footprints (as before the
/// excavation): `garage_terrain_cuts` gives none.
pub fn set_garage_excavation(on: bool) {
    GARAGE_EXCAVATION.store(on, Ordering::Relaxed);
}

/// The chain the garages' cuts name: none of the structures' (a tunnel's open cut only joins the
/// canopies of its own chain).
pub const GARAGE_CUT_CHAIN: u32 = u32::MAX;

/// The spans of a garage's facade where its foundation skirt stops under an apron that runs
/// down to a street below the ground deck: (facade points at the portal's ends, the skirt's top
/// there: the apron's underside at the facade, so its mouth shows). None for every other building.
pub fn apron_skirt_cuts(planned: &eo_kit::pipeline::Planned) -> Vec<([f32; 2], [f32; 2], f32)> {
    let Some(aprons) = planned.plan.extra.get("archetype").and_then(|a| a.get("aprons")).and_then(|v| v.as_array()) else { return vec![] };
    aprons
        .iter()
        .filter_map(|ap| {
            let edge = ap.get("edge")?.as_u64()? as usize;
            let (s0, s1) = (ap.get("s")?.get(0)?.as_f64()?, ap.get("s")?.get(1)?.as_f64()?);
            let (out, deck, under) = (ap.get("outsideY")?.as_f64()?, ap.get("deckY")?.as_f64()?, ap.get("underY")?.as_f64()?);
            // (the ground deck's: an upper deck's apron stands over the skirt)
            if out >= deck || ap.get("deck").and_then(|d| d.as_u64()).unwrap_or(0) != 0 {
                return None;
            }
            let e = planned.frame.edges.iter().find(|e| e.index == edge)?;
            let (a, b) = (e.basis.at(s0, 0.0), e.basis.at(s1, 0.0));
            Some(([a.0 as f32, a.1 as f32], [b.0 as f32, b.1 as f32], under as f32))
        })
        .collect()
}

/// a cheap estimate of a kit building's street-front floor for its
/// far box (no plan, no street mesh: the analytic street corridors only).
/// From the middle of each footprint edge, step outward until a street's paved
/// corridor holds the point; the longest such edge is taken as the street face
/// and its corridor's walk level (terrain at the run's centreline +
/// footwayLift, `walk_level_beside`) as the floor. Without a street face: the
/// lowest ground under the ring (the box's old base). Measured against the
/// real floor by `examples/far_floor_probe.rs`.
pub fn far_floor_estimate(sw: &eo_street::StreetWorld, ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    let lowest = ring.iter().map(|p| sw.ground(p[0], p[1])).fold(f64::MAX, f64::min);
    if n < 3 {
        return lowest;
    }
    let c = ring.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0], a[1] + p[1]]);
    let c = [c[0] / n as f64, c[1] / n as f64];
    let mut best: Option<(f64, f64)> = None;
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        let (dx, dz) = (b[0] - a[0], b[1] - a[1]);
        let len = (dx * dx + dz * dz).sqrt();
        if len < 2.0 {
            continue;
        }
        let m = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
        let mut nrm = [dz / len, -dx / len];
        if (m[0] - c[0]) * nrm[0] + (m[1] - c[1]) * nrm[1] < 0.0 {
            nrm = [-nrm[0], -nrm[1]];
        }
        let mut d = 0.3;
        while d <= 6.0 {
            if let Some(y) = sw.walk_level_beside(m[0] + nrm[0] * d, m[1] + nrm[1] * d, None) {
                if best.is_none_or(|bb| len > bb.0) {
                    best = Some((len, y));
                }
                break;
            }
            d += 0.5;
        }
    }
    best.map(|b| b.1).unwrap_or(lowest)
}

/// (`--facade-weather`, `facade::weather_from_args`) Where the rain runs
/// down a kit wall from a window: every wall piece in a window's column (the
/// band below a window, from the floor up to its sill, and the band above the
/// one below, up to the floor; merged into one piece on the mid rung) marks
/// its front face's vertices with its place across the window and its depth
/// under the sill above it. Both are linear over the face, so they
/// interpolate exactly (draw.wgsl, facade_age.wgsl `fw_apply`). Packed per
/// vertex as the normal's y byte (the depth, `WEATHER_DEPTH_STEP_M` a step,
/// 0-127) in bits 0..8 and its w byte (1 + 61 u, u 0 at the piece's start and
/// 1 at its end along the edge) in bits 8..16; 0 is a vertex with no mark. The
/// w byte stays under the facade clutter's glow codes (63 and up) and above
/// the lettered faces' (negative), and no glass, sign or glowing face is
/// marked. The parts are walked as eo-kit's `build_rung_with` emits them (a
/// part the clutter draws in its place is not in the sink); a group whose
/// vertices do not line up with the walk keeps no marks.
pub fn weather_marks(planned: &eo_kit::pipeline::Planned, rung: u32, mesh: &eo_kit::pipeline::RungMesh) -> Vec<Vec<u16>> {
    let mut marks: Vec<Vec<u16>> = mesh.groups.iter().map(|g| vec![0u16; g.2.positions.len()]).collect();
    let drawn = eo_kit::pipeline::drawn_materials(planned, rung);
    let parts = eo_kit::pipeline::rung_parts(planned, rung);
    let wall = drawn.materials.get("wall").cloned().unwrap_or_else(|| "brick-running-bond".into());
    let mut at = vec![0usize; mesh.groups.len()];
    let mut broken = vec![false; mesh.groups.len()];
    let mut clamp = eo_kit::mesh::Clamp::new(&planned.plan, &planned.frame);
    let mut scratch = eo_kit::mesh::Sink::default();
    for part in &parts {
        let name = drawn.materials.get(&part.slot).cloned().filter(|s| !s.is_empty()).unwrap_or_else(|| wall.clone());
        let Some(k) = mesh.groups.iter().position(|g| g.0 == name) else {
            continue;
        };
        scratch.positions.clear();
        scratch.normals.clear();
        scratch.indices.clear();
        eo_kit::mesh::emit_part(&mut scratch, part, &mut clamp);
        let n = scratch.positions.len();
        if n == 0 || broken[k] {
            continue;
        }
        let sink = &mesh.groups[k].2;
        let o = at[k];
        if o + n > sink.positions.len() || sink.positions[o] != scratch.positions[0] || sink.positions[o + n - 1] != scratch.positions[n - 1] {
            if part.kind.starts_with("fire-escape") {
                continue; // drawn by the clutter in its place
            }
            broken[k] = true;
            continue;
        }
        at[k] = o + n;
        if let Some(m) = column_marks(&planned.plan, part, &scratch) {
            marks[k][o..o + 4].copy_from_slice(&m);
        }
    }
    for (k, b) in broken.iter().enumerate() {
        if *b {
            marks[k].iter_mut().for_each(|v| *v = 0);
        }
    }
    marks
}

/// The depth under the sill a step of the normal's y byte stands for (127 steps: 6.35 m).
pub const WEATHER_DEPTH_STEP_M: f64 = 0.05;

/// (`--window-depth`) The meta flag on a floor band's piece under one opening of a split ribbon.
pub const WD_BAY_META: &str = "wdBay";
/// (`--window-depth`) A step of a pane's packed reveal depth (4 bits an axis: 0-0.45 m).
pub const WD_DEPTH_STEP_M: f64 = 0.03;

/// (`--window-depth`, `facade::window_depth_from_args`) A near-rung plan
/// whose ribbon glass behind piers and floor bands (a downtown tower's
/// punched grid, a curtain wall's bays: eo-kit downtown_tower.rs `detail`)
/// is cut into the openings those leave, so each opening is a window of its
/// own (its own frame, rooms.rs `bake`, and its own reveal). The glass
/// hidden behind a pier or a band is left out, and each pier and band is
/// carried back to the glass's back so no slot opens behind it; each band
/// is cut at the piers into one piece an opening (`WD_BAY_META`), which the
/// weather marks take as the spandrel under that window (`column_marks`).
/// None when the plan has no such ribbon. Drawn (and so cooked) on the near
/// rung only: the mid rung keeps its ribbons, and the arenas their size.
pub fn split_ribbons(plan: &eo_kit::elevation::Plan) -> Option<eo_kit::elevation::Plan> {
    use eo_kit::elevation::Part;
    fn minus(span: (f64, f64), cuts: &[(f64, f64)]) -> Vec<(f64, f64)> {
        let mut out = vec![];
        let mut at = span.0;
        let mut c: Vec<(f64, f64)> = cuts.iter().copied().filter(|c| c.1 > span.0 && c.0 < span.1).collect();
        c.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
        for (c0, c1) in c {
            if c0 > at {
                out.push((at, c0.min(span.1)));
            }
            at = at.max(c1);
        }
        if span.1 > at {
            out.push((at, span.1));
        }
        out.into_iter().filter(|(a, b)| b - a > 0.05).collect()
    }
    let is = |p: &Part, kind: &str| p.is_box() && p.kind == kind && p.edge.is_some();
    let mut edges: Vec<usize> = plan.parts.iter().filter(|p| is(p, "glass")).filter_map(|p| p.edge).collect();
    edges.sort_unstable();
    edges.dedup();
    let mut out = plan.clone();
    let mut changed = false;
    for e in edges {
        let glass: Vec<&Part> = plan.parts.iter().filter(|p| is(p, "glass") && p.edge == Some(e)).collect();
        let back = glass.iter().map(|g| g.w0).fold(f64::INFINITY, f64::min);
        let front = glass.iter().map(|g| g.w1).fold(f64::NEG_INFINITY, f64::max);
        let piers: Vec<&Part> = plan.parts.iter().filter(|p| is(p, "pier") && p.edge == Some(e) && p.w1 > front).collect();
        let bands: Vec<&Part> = plan.parts.iter().filter(|p| is(p, "floor-band") && p.edge == Some(e) && p.w1 > front).collect();
        if piers.is_empty() && bands.is_empty() {
            continue;
        }
        let mut pieces: Vec<Part> = vec![];
        let mut cut_any = false;
        for g in &glass {
            let s_cuts: Vec<(f64, f64)> = piers.iter().filter(|p| p.y1 > g.y0 && p.y0 < g.y1).map(|p| (p.s0, p.s1)).collect();
            let y_cuts: Vec<(f64, f64)> = bands.iter().filter(|b| b.s1 > g.s0 && b.s0 < g.s1).map(|b| (b.y0, b.y1)).collect();
            let xs = minus((g.s0, g.s1), &s_cuts);
            let ys = minus((g.y0, g.y1), &y_cuts);
            if xs.len() * ys.len() <= 1 && xs.first().is_some_and(|x| (x.0 - g.s0).abs() < 1e-6 && (x.1 - g.s1).abs() < 1e-6) {
                continue;
            }
            cut_any = true;
            for (i, x) in xs.iter().enumerate() {
                for (j, y) in ys.iter().enumerate() {
                    let mut q = (*g).clone();
                    q.id = format!("{}-o{i}-{j}", g.id);
                    (q.s0, q.s1, q.y0, q.y1) = (x.0, x.1, y.0, y.1);
                    pieces.push(q);
                }
            }
        }
        if !cut_any {
            continue;
        }
        changed = true;
        let pier_spans: Vec<(f64, f64, f64, f64)> = piers.iter().map(|p| (p.s0, p.s1, p.y0, p.y1)).collect();
        let mut next: Vec<Part> = Vec::with_capacity(out.parts.len() + pieces.len());
        for p in out.parts.drain(..) {
            if p.edge != Some(e) || !p.is_box() {
                next.push(p);
                continue;
            }
            if p.kind == "glass" && glass.iter().any(|g| g.id == p.id) {
                continue; // in its openings below
            }
            if p.kind == "pier" && p.w1 > front {
                let mut q = p;
                q.w0 = q.w0.min(back);
                next.push(q);
                continue;
            }
            if p.kind == "floor-band" && p.w1 > front {
                let cuts: Vec<(f64, f64)> = pier_spans.iter().filter(|c| c.3 > p.y0 && c.2 < p.y1).map(|c| (c.0, c.1)).collect();
                for (i, x) in minus((p.s0, p.s1), &cuts).into_iter().enumerate() {
                    let mut q = p.clone();
                    q.id = format!("{}-b{i}", p.id);
                    (q.s0, q.s1) = x;
                    q.w0 = q.w0.min(back);
                    if let Some(m) = q.meta.as_object_mut() {
                        m.insert(WD_BAY_META.into(), serde_json::Value::Bool(true));
                    } else {
                        q.meta = serde_json::json!({ WD_BAY_META: true });
                    }
                    next.push(q);
                }
                continue;
            }
            next.push(p);
        }
        next.extend(pieces);
        out.parts = next;
    }
    changed.then_some(out)
}

/// (`--window-depth`) What stands proud of the glass round a split
/// ribbon's openings (`split_ribbons`), by edge: (edge, s0, s1, y0, y1, front
/// w, a pier (else a floor band)).
pub fn reveal_occluders(plan: &eo_kit::elevation::Plan) -> Vec<(usize, f64, f64, f64, f64, f64, bool)> {
    plan.parts
        .iter()
        .filter(|p| p.is_box() && (p.kind == "pier" || p.kind == "floor-band"))
        .filter_map(|p| p.edge.map(|e| (e, p.s0, p.s1, p.y0, p.y1, p.w1, p.kind == "pier")))
        .collect()
}

/// (`--window-depth`, `facade::window_depth_from_args`) How deep each pane
/// of a kit window stands in its reveal, across (to its jambs' face) and up
/// (to its head's and sill's). The outward face of an upright glass vertex
/// with a window frame (`rooms::bake`, width over 0) is set in its building's
/// frame edge whose outward normal it shares (within 5 degrees) and along
/// whose length it lies: its depth behind that edge's line is both, unless a
/// pier (across) or a floor band (up) stands at its opening's side (a split
/// ribbon's opening, `split_ribbons`), whose front it is then behind. Each
/// face takes the deepest of its vertices (so the bytes are one value over
/// it), packed in `WD_DEPTH_STEP_M` steps as the normal's y byte, across in
/// bits 0..4 and up in bits 4..8 (an upright face's own y is 0; draw.wgsl
/// clears it before the normal is used; 0x80, which snorm8 reads as 0x81, is
/// never written). A pane in no edge's plane (a bay's slanted side, a storey
/// set back past 1.27 m) or flush with it packs 0 and draws no reveal
/// (rooms.wgsl `wd_pane`).
pub fn glass_depths(
    frame: &eo_kit::frame::Frame,
    occluders: &[(usize, f64, f64, f64, f64, f64, bool)],
    positions: &[[f64; 3]],
    normals: &[[f32; 3]],
    indices: &[u32],
    frames: &[([u8; 3], u8)],
) -> Vec<u8> {
    const TOUCH: f64 = 0.02;
    let mut depth = vec![(0.0f64, 0.0f64); positions.len()];
    for (k, (p, n)) in positions.iter().zip(normals).enumerate() {
        if frames.get(k).is_none_or(|f| f.0[2] & 127 == 0) || n[1].abs() > 0.5 {
            continue;
        }
        let len = (n[0] as f64).hypot(n[2] as f64);
        if len < 1e-6 {
            continue;
        }
        let (nx, nz) = (n[0] as f64 / len, n[2] as f64 / len);
        let mut best: Option<(usize, f64, f64)> = None;
        for e in &frame.edges {
            let b = &e.basis;
            if b.n[0] * nx + b.n[1] * nz < 0.996 {
                continue;
            }
            let (dx, dz) = (p[0] - b.origin[0], p[2] - b.origin[1]);
            let s = dx * b.u[0] + dz * b.u[1];
            let w = dx * b.n[0] + dz * b.n[1];
            if s < -0.05 || s > e.length + 0.05 || !(-1.27..=0.02).contains(&w) {
                continue;
            }
            if best.is_none_or(|bb| w > bb.2) {
                best = Some((e.index, s, w));
            }
        }
        let Some((e, s, w)) = best else { continue };
        let (mut across, mut up) = (-w, -w);
        for &(oe, s0, s1, y0, y1, front, pier) in occluders {
            if oe != e {
                continue;
            }
            let y = p[1];
            if pier && ((s - s0).abs() < TOUCH || (s - s1).abs() < TOUCH) && y > y0 - TOUCH && y < y1 + TOUCH {
                across = across.max(front - w);
            }
            if !pier && ((y - y0).abs() < TOUCH || (y - y1).abs() < TOUCH) && s > s0 - TOUCH && s < s1 + TOUCH {
                up = up.max(front - w);
            }
        }
        depth[k] = (across, up);
    }
    // one value a face: its triangles' vertices joined
    let mut parent: Vec<usize> = (0..positions.len()).collect();
    fn find(p: &mut [usize], mut x: usize) -> usize {
        while p[x] != x {
            p[x] = p[p[x]];
            x = p[x];
        }
        x
    }
    for t in indices.chunks_exact(3) {
        let a = find(&mut parent, t[0] as usize);
        for &v in &t[1..] {
            let r = find(&mut parent, v as usize);
            parent[r] = a;
        }
    }
    let mut face: HashMap<usize, (f64, f64)> = HashMap::new();
    for (k, d) in depth.iter().enumerate() {
        let r = find(&mut parent, k);
        let e = face.entry(r).or_insert((0.0, 0.0));
        *e = (e.0.max(d.0), e.1.max(d.1));
    }
    let q = |d: f64| (d / WD_DEPTH_STEP_M).round().clamp(0.0, 15.0) as u8;
    (0..positions.len())
        .map(|k| {
            let (a, u) = face[&find(&mut parent, k)];
            let (qa, qu) = (q(a), q(u));
            if qa == 0 && qu == 0 {
                return 0;
            }
            let b = qa | (qu << 4);
            if b == 0x80 { 0x81 } else { b }
        })
        .collect()
}

/// A wall piece's front-face marks (`weather_marks`), if it stands in a
/// window's column with a window's sill above it within the y byte's reach.
fn column_marks(plan: &eo_kit::elevation::Plan, part: &eo_kit::elevation::Part, sink: &eo_kit::mesh::Sink) -> Option<[u16; 4]> {
    // (`--window-depth`) a floor band's piece under one opening of a split ribbon (`split_ribbons`): its top is that window's sill
    let band = part.is_box() && part.kind == "floor-band" && part.meta_flag(WD_BAY_META);
    if !part.is_box() || !(band || matches!(part.kind.as_str(), "wall" | "spandrel" | "bulkhead")) || sink.positions.len() < 4 {
        return None;
    }
    let e = part.edge?;
    let rec = plan.edges.iter().find(|r| r.index == e)?;
    const EPS: f64 = 2e-3;
    // the lowest window bottom at or over the piece's top, in its column (a piece never spans a window)
    let sill = if band {
        part.y1
    } else {
        rec.openings
            .iter()
            .filter(|o| (o.s0 - part.s0).abs() < EPS && (o.s1 - part.s1).abs() < EPS && o.y0 >= part.y1 - EPS)
            .map(|o| o.y0)
            .fold(f64::INFINITY, f64::min)
    };
    let reach = 127.0 * WEATHER_DEPTH_STEP_M;
    if !sill.is_finite() || sill - part.y0 > reach || part.s1 - part.s0 < 0.2 {
        return None;
    }
    let [ux, uz] = part.basis.u;
    let origin = part.basis.origin;
    let mut out = [0u16; 4];
    // the front face is the box's first quad (eo-kit mesh.rs `emit_box`)
    for (i, p) in sink.positions.iter().take(4).enumerate() {
        let along = (p[0] - origin[0]) * ux + (p[2] - origin[1]) * uz;
        let u = ((along - part.s0) / (part.s1 - part.s0)).clamp(0.0, 1.0);
        let depth = ((sill - p[1]) / WEATHER_DEPTH_STEP_M).round().clamp(0.0, 127.0) as u16;
        let w = (1.0 + 61.0 * u).round() as u16;
        out[i] = depth | (w << 8);
    }
    Some(out)
}

#[derive(Clone, Debug, Default)]
pub struct CookStats {
    pub buildings: usize,
    pub unplanned: usize,
    pub unknown_materials: BTreeMap<String, usize>,
    /// (`--front-fittings`, near rung) the items appended to the pack, and their lamps.
    pub fits: Vec<crate::fittings::PackFit>,
    pub lights: Vec<crate::shop_lights::GpuShopLight>,
    /// (window_identity.rs, near rung) the windows of each of the pack's rooms.
    pub glass: Vec<Vec<crate::hybrid_rooms::HrInstance>>,
    /// (`--one-foot-dirt`, near rung) the pavement line of each of the pack's buildings (foot_dirt.rs), 0: none.
    pub foot: Vec<u32>,
}

/// Extend solid concrete/stone retaining plinths down to the drawn hillside
/// sidewalk under any outward-projecting ground-level stoop (`stoop`,
/// `stoop-step`, `entry-step`) whose underside hovers over a sloped street.
fn append_stoop_plinths(
    plan: &eo_kit::elevation::Plan,
    sw: &eo_street::StreetWorld,
    base_y: f64,
    foundation_bottom: f64,
    color: u32,
    verts: &mut Vec<Vertex>,
    idx: &mut Vec<u32>,
) {
    let embed = sw.o.foundation_embed_m.max(0.12);
    for part in plan.parts.iter().chain(plan.stoop_parts.iter()) {
        let is_stoop = part.kind == "stoop"
            || part.kind == "stoop-step"
            || (part.kind == "canopy"
                && part.meta.get("part").and_then(|v| v.as_str()) == Some("entry-step"));
        if !is_stoop || !(part.s1 > part.s0 + 1e-3) {
            continue;
        }
        let (w0, w1, y0) = match &part.shape {
            eo_kit::elevation::Shape::Box => (part.w0, part.w1, part.y0),
            eo_kit::elevation::Shape::Profile(pts) if !pts.is_empty() => {
                let mut w_lo = f64::INFINITY;
                let mut w_hi = f64::NEG_INFINITY;
                let mut y_lo = f64::INFINITY;
                for p in pts {
                    w_lo = w_lo.min(p[0]);
                    w_hi = w_hi.max(p[0]);
                    y_lo = y_lo.min(p[1]);
                }
                (w_lo, w_hi, y_lo)
            }
            _ => continue,
        };
        if !(w1 > 0.05 && y0 <= base_y + 0.08) {
            continue;
        }
        let w_in = w0.max(-0.04).min(0.0);
        let b = &part.basis;
        let corners = [
            b.at(part.s0, w_in),
            b.at(part.s1, w_in),
            b.at(part.s1, w1),
            b.at(part.s0, w1),
        ];
        let mid_front = b.at(0.5 * (part.s0 + part.s1), w1);
        let mut lo_ground = f64::INFINITY;
        for (x, z) in corners.into_iter().chain(std::iter::once(mid_front)) {
            lo_ground = lo_ground.min(sw.surface_at(x, z, Some(b.n)));
        }
        if !lo_ground.is_finite() || y0 <= lo_ground + 0.02 {
            continue;
        }
        let mut ring: [[f32; 2]; 4] = corners.map(|(x, z)| [x as f32, z as f32]);
        // `skirt_quads` emits outward normals for rings with negative x-z shoelace area.
        let mut area2 = 0.0f64;
        for k in 0..4 {
            let a = corners[k];
            let c = corners[(k + 1) % 4];
            area2 += a.0 * c.1 - c.0 * a.1;
        }
        if area2 > 0.0 {
            ring.reverse();
        }
        let top = (y0 + 0.02) as f32;
        let bot = (lo_ground - embed).min(foundation_bottom) as f32;
        crate::scene::skirt_quads(&ring, top, bot, color, verts, idx);
    }
}

/// Strip oak's face width, 2 1/4 in, and a fir floor's.
const OAK_STRIP_M: f64 = 0.057;
const FIR_STRIP_M: f64 = 0.080;

/// A building near a pane: its index, footprint and top.
type Hood = (u32, Vec<[f64; 2]>, f64);
/// How near a neighbour's wall (or the bay that stands out from it) makes a pane a lot-line one.
const LOT_LINE_M: f64 = 0.45;

/// (`--interior-light`) Whether the glazing at `center` facing `normal` looks into a neighbour
/// right beside it: no window stands there, on a lot line or behind the next house's bay. Kept
/// as glass it showed, from the room, the other house's painted window at a hand's width: a
/// mosaic of squares. Only a neighbour ahead of the pane counts, not one beside it (a front
/// window at the corner of its own house looks past its neighbour's front).
fn abuts(center: [f64; 3], normal: [f32; 3], own: u32, hoods: &[Hood]) -> bool {
    let (nx, nz) = (f64::from(normal[0]), f64::from(normal[2]));
    let len = nx.hypot(nz);
    if len < 0.8 {
        return false;
    }
    let (nx, nz) = (nx / len, nz / len);
    let c = [center[0], center[2]];
    [0.2, 0.5, 0.8].iter().any(|d| {
        let p = [c[0] + nx * d, c[1] + nz * d];
        hoods.iter().any(|(b, ring, top)| {
            if *b == own || center[1] > *top {
                return false;
            }
            let (mut near, mut at, mut inside) = (f64::MAX, p, false);
            for (i, a) in ring.iter().enumerate() {
                let e = ring[(i + 1) % ring.len()];
                let (dx, dz) = (e[0] - a[0], e[1] - a[1]);
                let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dz) / (dx * dx + dz * dz).max(1e-12)).clamp(0.0, 1.0);
                let q = [a[0] + t * dx, a[1] + t * dz];
                let far = (p[0] - q[0]).hypot(p[1] - q[1]);
                if far < near {
                    (near, at) = (far, q);
                }
                if (a[1] > p[1]) != (e[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) / dz * dx {
                    inside = !inside;
                }
            }
            let to = [at[0] - c[0], at[1] - c[1]];
            inside || near <= LOT_LINE_M && to[0] * nx + to[1] * nz > 0.5 * to[0].hypot(to[1])
        })
    })
}

/// (`--interior-light`) A strip floor over `[s0, s1, w0, w1]`, the boards along `w` (from the
/// street to the back, as these houses lay them): 2 1/4 inch strip oak, the city's common floor,
/// or fir at 80 mm, in boards of 0.4 to 1.8 m with joints under a millimetre and no gap. Each
/// piece `[s0, s1, w0, w1]` with its tint; they cover the floor once.
fn strip_floor([s0, s1, w0, w1]: [f64; 4], width: f64, tint: u32) -> Vec<([f64; 4], u32)> {
    const JOINT_M: f64 = 0.0008;
    let shade = |k: f64| {
        let c = |shift: u32| ((f64::from((tint >> shift) & 255) * k).round() as u32).min(255) << shift;
        c(16) | c(8) | c(0)
    };
    let hash = |a: u64, b: u64| {
        let mut x = a.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ b.wrapping_mul(0xc2b2_ae3d_27d4_eb4f);
        x ^= x >> 29;
        x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
        ((x >> 11) & 0xffff) as f64 / 65536.0
    };
    let joint = shade(0.55);
    let mut out = Vec::new();
    let strips = ((s1 - s0) / width).ceil().max(1.0) as u64;
    for i in 0..strips {
        let a = s0 + i as f64 * width;
        let b = (a + width).min(s1);
        let edge = (a + JOINT_M).min(b);
        out.push(([a, edge, w0, w1], joint));
        let (mut at, mut board) = (w0, 0u64);
        // the first board starts where the strip's last one was cut
        let mut long = 0.4 + 1.4 * hash(i, 0);
        while at < w1 - 1e-9 {
            let end = (at + long).min(w1);
            let seam = (end - JOINT_M).max(at);
            out.push(([edge, b, at, seam], shade(0.9 + 0.18 * hash(i, board + 1))));
            out.push(([edge, b, seam, end], joint));
            (at, board) = (end, board + 1);
            long = 0.4 + 1.4 * hash(i, board + 101);
        }
    }
    out
}

/// A glass triangle against a `fixed` plan's lined panes (boxes on the door's basis): `None`
/// outside them all, else whether it is the pane's face turned away from the plan's `middle` (s, w).
fn lined_glass(panes: &[crate::enterable::BasisBox], middle: [f64; 2], center: [f64; 3], normal: [f32; 3]) -> Option<bool> {
    const PAD: f64 = 0.02;
    panes.iter().find_map(|p| {
        let b = p.basis;
        let (dx, dz) = (center[0] - b.origin[0], center[2] - b.origin[1]);
        let (s, w) = (dx * b.u[0] + dz * b.u[1], dx * b.n[0] + dz * b.n[1]);
        let inside = |v: f64, lo: f64, hi: f64| v >= lo - PAD && v <= hi + PAD;
        if !(inside(s, p.s0, p.s1) && inside(center[1], p.y0, p.y1) && inside(w, p.w0, p.w1)) {
            return None;
        }
        // the pane's thin axis, turned outward
        let (axis, out) = if p.s1 - p.s0 >= p.w1 - p.w0 {
            (b.n, (p.w0 + p.w1) / 2.0 - middle[1])
        } else {
            (b.u, (p.s0 + p.s1) / 2.0 - middle[0])
        };
        Some((f64::from(normal[0]) * axis[0] + f64::from(normal[2]) * axis[1]) * out.signum() > 0.9)
    })
}

/// Cook one tile: plan every kit building, mesh rungs 0 and 2.
pub fn cook_tile(ctx: &CookContext, tile: u32) -> ([Pack; 2], CookStats) {
    let set = &ctx.set;
    let kc = &ctx.city;
    let t = &set.tiles[tile as usize];
    let mut packs = [Pack { tile, rung: RUNG_NEAR, ..Default::default() }, Pack { tile, rung: RUNG_MID, ..Default::default() }];
    let mut st = CookStats::default();
    let fallback = *set.palette_index.get("painted-stucco").unwrap_or(&0);
    let skirt_pal = *set.palette_index.get("concrete-precast").unwrap_or(&fallback);
    // (`--interior-light`) the tile's footprints, for the lot-line panes
    let hoods: Vec<Hood> = if crate::room_base::asked() {
        t.buildings.iter().map(|&b| {
            let r = &kc.records[b as usize];
            (b, r.polygon.iter().map(|p| [p.x, p.z]).collect(), f64::from(set.base_y[b as usize]) + r.height)
        }).collect()
    } else {
        vec![]
    };
    for &b in &t.buildings {
        let i = b as usize;
        let (base_y, skirt, apron) = match &set.streets {
            Some(sw) => {
                let (floor, f, _) = kit_floor(kc, sw, b);
                // (`--front-walk-floor`) the foundation slab: the outline floored at the floor
                let apron = if eo_street::grounding::front_walk_floor() {
                    let ring: Vec<[f64; 2]> = kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect();
                    // (`--ground-level`) the street's paving stops at the outline: the slab floors the
                    // recesses at the floor (a centimetre under the paving tucked under it)
                    let below = if crate::ground_level::on() { crate::ground_level::SLAB_BELOW_FLOOR_M } else { SLAB_BELOW_FLOOR_M };
                    footprint_slab(&ring).map(|p| (p, (floor.y - below) as f32))
                } else {
                    None
                };
                (floor.y, Some(f.bottom_y), apron)
            }
            None => (set.base_y[i] as f64, None, None),
        };
        let planned = plan_kit_building(kc, set.streets.as_deref(), b, base_y);
        let Some(planned) = planned else {
            st.unplanned += 1;
            continue;
        };
        // (a garage's decks may stand over the street-front floor: `plan_kit_building`)
        let base_y = if planned.plan.base_y.is_nan() { base_y } else { planned.plan.base_y };
        // (`--enterable-houses`) a house that takes a `fixed` plan has that plan's back windows
        let planned = if enterable_houses() && set.streets.is_some() { crate::enterable_plans::with_back_windows(kc, b, base_y, planned) } else { planned };
        // (`--fit-front-to-slope`) the steps its stairs need down to a walk that slopes away
        let planned = match &set.streets {
            Some(sw) => crate::front_fit::with_foot_steps(planned, sw, b, base_y),
            None => planned,
        };
        st.buildings += 1;
        // (`--front-yards`) the front yard's driveways, paths, beds and lawn (none without it)
        let yard = set.streets.as_ref().and_then(|sw| crate::front_yard::plan(&planned, sw, b));
        // the building's appearance, packed as the JS tile stream packs it.
        let age = eo_kit::appearance::planned_appearance(&kc.records[i], &planned, base_y);
        let ft = FACADE_TEST.load(Ordering::Relaxed);
        let wd = crate::facade::window_depth_from_args();
        let g = set.building_group[i];
        // Never plan or emit Tier A rooms for landmark-claimed buildings (skyline towers,
        // 21 Beaver St., Bay Market, etc. marked `GROUP_KIND_CLAIMED`): `cull.wgsl` never
        // draws their kit mesh, so emitting kit rooms would float boxes through the landmark.
        let is_claimed = set.a_landmark_draws(b);
        let hybrid = crate::hybrid_rooms::enabled() && !is_claimed;
        let mut planned = planned;
        // (`--walk-in-shops`) the sign over a walk-in shop's door says what is inside
        crate::shopfront_door::letter_sign(&mut planned);
        // (`--enterable-houses`) the front door the near pack draws apart
        let mut door = if enterable_houses() && set.streets.is_some() { crate::shopfront_door::street_door(&planned) } else { None };
        let entry_gate = if enterable_houses() && set.streets.is_some() { eo_kit::doors::entry_gate(&planned.plan) } else { None };
        // (a `fixed` plan's exits) cut through both rungs' walls, so near and mid agree; its
        // lined panes are the near rung's clear glass
        let mut exit_inner: Option<crate::enterable::Interior> = None;
        if let Some(d) = &door
            && let Some(streets) = &set.streets
            && !crate::enterable_plans::fixed_plans().is_empty()
            && crate::enterable::furnished_building() != Some(b)
        {
            let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
            let mut inner = crate::enterable::interior_of(&planned, d, base_y, &ring, b);
            crate::enterable_plans::add_exits(&mut inner, &planned.plan, &ring, &|x, z| streets.ground(x, z));
            if !inner.exits.is_empty() {
                crate::enterable_plans::cut_exit_parts(&mut planned.plan, &inner.exits);
            }
            if inner.plan_pose.is_some() {
                exit_inner = Some(inner);
            }
        }
        if let Some(d) = &door
            && exit_inner.as_ref().and_then(|i| i.plan_pose.as_ref()).is_some_and(|p| p.mirror)
        {
            eo_kit::doors::hang_from_other_side(&mut planned.plan, d, |p| crate::shopfront_door::swings_with(d, p));
            door = crate::shopfront_door::street_door(&planned);
        }
        for (k, rung) in [if ft != 0 { 3u32 } else { 0 }, 2].into_iter().enumerate() {
            // (`--window-depth`) the near rung's ribbons behind piers and floor bands drawn as the openings they leave
            let split = if wd && rung == 0 { split_ribbons(&planned.plan) } else { None };
            let whole = split.map(|p| std::mem::replace(&mut planned.plan, p));
            // (`--doelger-blueprint`, RUNG_NEAR) Cut open-sky roof openings (Center Patio,
            // Entry Stair Lightwell, Hall/Bath Skylights) before `build_rung_split` so the
            // roof mesh genuinely opens to the sky; reuse `inner` below for non-furnished houses.
            let mut precomputed_inner: Option<crate::enterable::Interior> = exit_inner.clone();
            let mut saved_roof_parts: Option<Vec<eo_kit::elevation::Part>> = None;
            if k == 0 && eo_kit::house_plans::doelger_active() && exit_inner.is_none() {
                if let (Some(d), Some(_)) = (&door, &set.streets) {
                    let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
                    let inner = crate::enterable::interior_of(&planned, d, base_y, &ring, b);
                    if !inner.sky_cutouts.is_empty() {
                        if whole.is_none() {
                            saved_roof_parts = Some(planned.plan.parts.clone());
                        }
                        let sky_rects: Vec<[f64; 4]> = inner.sky_cutouts.iter().map(|c| c.rect).collect();
                        eo_kit::elevation::cut_roof_slab_openings(&mut planned.plan, &d.basis, &sky_rects);
                    }
                    precomputed_inner = Some(inner);
                }
            }
            // (a `fixed` plan, near rung) the shell's walls stand clear of its rooms
            if k == 0 && let Some(inner) = &exit_inner {
                if whole.is_none() && saved_roof_parts.is_none() {
                    saved_roof_parts = Some(planned.plan.parts.clone());
                }
                crate::enterable_plans::clear_rooms(&mut planned.plan, inner);
            }
            // (`--front-fittings`) the near rung goes without the boxes the items stand in for
            let unfitted = (k == 0 && crate::enterable::furnished_building() != Some(b))
                .then(|| crate::fittings::set().and_then(|f| f.strip(&mut planned)))
                .flatten();
            let mut mesh = match (&door, k == 0) {
                (Some(d), true) => {
                    let open_garage = crate::enterable::furnished_building() == Some(b) && crate::enterable::house_interior_detail();
                    if open_garage {
                        let saved_parts = std::mem::take(&mut planned.plan.parts);
                        let garage_bounds: Vec<(f64, f64, f64, f64)> = saved_parts
                            .iter()
                            .filter(|p| p.kind == "roller-door")
                            .map(|p| (p.s0 - 0.05, p.s1 + 0.05, p.y0 - 0.05, p.y1 + 0.05))
                            .collect();
                        let in_garage_opening = |p: &eo_kit::elevation::Part| {
                            p.storey == Some(0)
                                && matches!(p.kind.as_str(), "frame" | "glass")
                                && garage_bounds.iter().any(|&(s0, s1, y0, y1)| p.s0 >= s0 && p.s1 <= s1 && p.y0 >= y0 && p.y1 <= y1)
                        };
                        let is_hero_gate = |p: &eo_kit::elevation::Part| entry_gate.as_ref().is_some_and(|g| g.is_gate_part(p));
                        // Remove closed ground-floor garage roller curtain, close-detail slats/panels/lites/handle,
                        // static entry gate parts (driven interactively via `house_furnishings.rs` + `house_interact.rs`),
                        // and low-hanging `--kit-detail` porch-mouth lanterns that obstruct stair headroom.
                        planned.plan.parts = saved_parts
                            .iter()
                            .filter(|p| {
                                crate::shopfront_door::swings_with(d, p)
                                    || (!is_hero_gate(p)
                                        && !matches!(
                                            p.kind.as_str(),
                                            "roller-door"
                                                | "roller-slat"
                                                | "roller-bar"
                                                | "door-rib"
                                                | "door-panel"
                                                | "roller-hardware"
                                                | "porch-lantern"
                                                | "vestibule-door"
                                                | "vestibule-door-frame"
                                                | "vestibule-door-knob"
                                        ) && !matches!(
                                            p.meta.get("part").and_then(|v| v.as_str()),
                                            Some("door-panel" | "door-rib" | "door-lite" | "garage-handle")
                                        ) && p.meta.get("porchLantern").is_none()
                                        && !(p.kind == "door-lite" && p.storey == Some(0))
                                        && !in_garage_opening(p))
                            })
                            .cloned()
                            .collect();
                        let (mut m, leaf) = eo_kit::pipeline::build_rung_split(&planned, rung, eo_kit::clutter::level(), &|p| crate::shopfront_door::swings_with(d, p));
                        planned.plan.parts = saved_parts;
                        let first = m.groups.len();
                        m.groups.extend(leaf.groups);
                        (m, first)
                    } else {
                        let (mut m, leaf) = eo_kit::pipeline::build_rung_split(&planned, rung, eo_kit::clutter::level(), &|p| crate::shopfront_door::swings_with(d, p) || p.kind == "exit-leaf");
                        let first = m.groups.len();
                        m.groups.extend(leaf.groups);
                        (m, first)
                    }
                }
                _ => (eo_kit::pipeline::build_rung(&planned, rung), usize::MAX),
            };
            if let Some(parts) = unfitted {
                planned.plan.parts = parts;
                planned.stripped.clear();
            }
            // the door's groups, last (none: usize::MAX)
            let door_group = mesh.1;
            let mesh = std::mem::take(&mut mesh.0);
            let mut door_first: Option<u32> = None;
            // (`--hybrid-rooms`, RUNG_NEAR only) Plan Tier A 3D interior rooms & glass opening rects.
            let interior_plan = (hybrid && k == 0).then(|| eo_kit::interiors::plan_building_rooms(&planned));
            // (`--facade-weather`) the wall pieces under the windows (none without it: the packs as before).
            let weather = (crate::facade::weather_from_args() && (rung == 0 || rung == 2)).then(|| weather_marks(&planned, rung, &mesh));
            // (`--window-depth`) what stands in front of the glass round its openings
            let occluders = if wd { reveal_occluders(&planned.plan) } else { vec![] };
            if let Some(p) = whole {
                planned.plan = p;
            } else if let Some(parts) = saved_roof_parts {
                planned.plan.parts = parts;
            }
            let pack = &mut packs[k];
            let mut ft_top: Option<f32> = None; // the envelope walls' top
            let vertex_start = pack.vertices.len() as u32;
            let index_start = pack.indices.len() as u32;
            let (mut mn, mut mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            let mut splits = vec![];
            let tier_a_openings: &[eo_kit::interiors::TierAOpeningRect] = interior_plan.as_ref().map(|p| p.openings.as_slice()).unwrap_or(&[]);
            let mut matched_rooms = vec![false; interior_plan.as_ref().map_or(0, |p| p.rooms.len())];
            let mut tier_a_indices: Vec<u32> = Vec::new();
            let mut plan_pane_indices: Vec<u32> = Vec::new();
            // (`--interior-light`) the panes against a neighbour, drawn as this building's wall
            let mut blind: Vec<u32> = Vec::new();
            let wall = planned.plan.material("wall").map(str::to_owned);
            let wall_pal = wall.as_deref().and_then(|w| set.palette_index.get(eo_kit::pipeline::base_material_name(w))).copied().unwrap_or(skirt_pal);
            let wall_rgb = wall.as_deref().and_then(eo_kit::pipeline::material_tint).unwrap_or(0xd8d2c4);
            // (a `fixed` plan, near rung) the panes with a lined hole, and the plan's middle (s, w).
            // Without `--hybrid-rooms` there is no clear kit glass, and they stay as they are.
            let lined = exit_inner.as_ref().filter(|_| hybrid && k == 0).and_then(|inner| {
                let pose = inner.plan_pose.as_ref()?;
                let hp = eo_kit::house_plans::all().iter().find(|p| Some(p.id.as_str()) == inner.template)?;
                Some((inner.panes.as_slice(), [pose.shift + pose.width / 2.0, -hp.depth_m / 2.0]))
            });
            let (mut ta_mn, mut ta_mx) = ([f32::MAX; 3], [f32::MIN; 3]);
            for (gi, (name, tint, sink)) in mesh.groups.iter().enumerate() {
                if gi == door_group {
                    door_first = Some(pack.vertices.len() as u32 - vertex_start);
                }
                // a lit sign face's glow code (eo-kit clutter.rs; none without `--facade-clutter`);
                // (`--garage-lights`) a garage luminaire's lens: its own code (garage_lights.rs)
                let lens = planned.classified.archetype == eo_kit::classify::PARKING_STRUCTURE && eo_kit::pipeline::base_material_name(name) == "lamp-lens";
                let glow = if lens { crate::garage_lights::GLOW_CODE as u32 } else { mesh.glow.get(gi).copied().unwrap_or(0) as u32 };
                // (stage S1) a lettered sign's vertex bytes (rgb, the normal's y and w; draw.wgsl `sgn_decode`).
                let letters = mesh.letters.get(gi).filter(|l| !l.is_empty() && l.len() == sink.positions.len());
                let base = eo_kit::pipeline::base_material_name(name);
                // (`--enterable-houses` + `--house-interior-detail`) Omit opaque kit glazing for the
                // furnished enterable house so real sunlight & exterior views pass cleanly through the
                // transparent thin-glass panes in `house_furnishings.rs` (keeping frames/mullions intact).
                if k == 0
                    && crate::enterable::furnished_building() == Some(b)
                    && crate::enterable::house_interior_detail()
                    && (base.starts_with("glass-") || crate::rooms::kit_glass_room(base) != 0)
                {
                    continue;
                }
                // (`--enterable-houses` + `--house-interior-detail` / `--doelger-blueprint`) Route
                // maintained Sunset exterior window frames (`painted-white`) to crisp
                // `scanned-painted-plaster` (`0xf7f5ef`) so `facade_age.wgsl`'s heavy sash paint
                // peeling does not put brown blotches onto white barrel/canted bay frames or
                // garage top-lite muntins across the 37th Ave Sunset block.
                let is_furnished_near = k == 0
                    && crate::enterable::furnished_building() == Some(b)
                    && crate::enterable::house_interior_detail();
                let is_doelger_near = k == 0
                    && eo_kit::house_plans::doelger_active()
                    && planned.spec["archetype"].get("doelgerVariant").is_some();
                let clean_white_trim = (is_furnished_near || is_doelger_near) && base == "painted-white";
                let base_resolved = if clean_white_trim {
                    if crate::enterable::house_cycles_pbr() && set.palette_index.contains_key("interior-smooth-plaster") {
                        "interior-smooth-plaster"
                    } else {
                        "scanned-painted-plaster"
                    }
                } else {
                    base
                };
                let pal = match set.palette_index.get(base_resolved) {
                    Some(p) => *p,
                    None => {
                        *st.unknown_materials.entry(base.to_string()).or_default() += 1;
                        fallback
                    }
                };
                // (a material painted after its `@`: the garages' marks, columns and bays)
                let rgb = if clean_white_trim {
                    eo_kit::pipeline::material_tint(name).unwrap_or(0xf7f5ef)
                } else {
                    tint.or_else(|| eo_kit::pipeline::material_tint(name)).unwrap_or(0xffffff)
                };
                let color = pack_palette_color(rgb, pal);
                let first_vertex = pack.vertices.len() as u32 - vertex_start;
                let split_start = pack.indices.len() as u32;
                // glass that draws a room carries its window frame in the
                // bytes it does not use (rooms.rs; bakeNightWindowUv).
                let frames = (crate::rooms::kit_glass_room(base) != 0).then(|| {
                    let r = &kc.records[i];
                    crate::rooms::bake(&sink.positions, &sink.normals, &sink.indices, Some(base_y), crate::rooms::night_use(&r.amenity, r.program, r.usage))
                });
                // (`--window-depth`) how far each pane stands behind its wall's face (none without it: the packs as before).
                let depths = frames.as_ref().filter(|_| wd).map(|f| glass_depths(&planned.frame, &occluders, &sink.positions, &sink.normals, &sink.indices, f));
                for (k, (p, n)) in sink.positions.iter().zip(&sink.normals).enumerate() {
                    let pos = [p[0] as f32, p[1] as f32, p[2] as f32];
                    for a in 0..3 {
                        mn[a] = mn[a].min(pos[a]);
                        mx[a] = mx[a].max(pos[a]);
                    }
                    let mut normal = eo_assets::glb::pack_normal(Vec3::from(*n));
                    let mut c = color;
                    if let Some(f) = &frames {
                        let (rgb, nw) = f[k];
                        c = rgb[0] as u32 | ((rgb[1] as u32) << 8) | ((rgb[2] as u32) << 16) | ((pal as u32) << 24);
                        normal |= (nw as u32) << 24;
                        if let Some(d) = depths.as_ref().map(|d| d[k]).filter(|d| *d != 0) {
                            normal = (normal & !0x0000_ff00) | ((d as u32) << 8); // (`--window-depth`) the y byte of an upright pane
                        }
                    } else if let Some(l) = letters {
                        let b = l[k];
                        c = b[0] as u32 | ((b[1] as u32) << 8) | ((b[2] as u32) << 16) | ((pal as u32) << 24);
                        normal = (normal & 0x00ff_00ff) | ((b[3] as u32) << 8) | ((b[4] as u32) << 24);
                    } else if glow != 0 {
                        normal |= glow << 24; // draw.wgsl `fc_glow` (the w byte is free on every other kit surface)
                    } else if let Some(mk) = weather.as_ref().map(|w| w[gi][k]).filter(|v| *v != 0) {
                        // (`--facade-weather`) the depth under the sill in the y byte (the face is upright), the place across in the w byte.
                        normal = (normal & 0x00ff_00ff) | (((mk & 255) as u32) << 8) | (((mk >> 8) as u32) << 24);
                    }
                    pack.vertices.push(Vertex { pos, normal, color: c });
                }
                if ft == 2 && k == 0 {
                    // bay and storey counts on the envelope's walls.
                    let at = (vertex_start + first_vertex) as usize;
                    let plan = &planned.plan;
                    if let Some(t) = facade_test_mark(sink, &mut pack.vertices[at..], base_y, plan.envelope.roof_top, plan.storeys.len()) {
                        ft_top = Some(ft_top.map_or(t, |a| a.max(t)));
                    }
                }
                // (`--interior-light`) no glazing against a neighbour: those faces become wall
                let glazed = crate::rooms::kit_glass_room(base) != 0 || base.starts_with("glass-");
                let mut indices = std::borrow::Cow::Borrowed(&sink.indices);
                if glazed && !hoods.is_empty() {
                    let mut kept = Vec::with_capacity(sink.indices.len());
                    for tri in sink.indices.chunks_exact(3) {
                        let at = [0, 1, 2].map(|k| sink.positions[tri[k] as usize]);
                        let center: [f64; 3] = std::array::from_fn(|a| (at[0][a] + at[1][a] + at[2][a]) / 3.0);
                        if !abuts(center, sink.normals[tri[0] as usize], b, &hoods) {
                            kept.extend_from_slice(tri);
                            continue;
                        }
                        for &ix in tri {
                            let mut v = pack.vertices[(vertex_start + first_vertex + ix) as usize];
                            v.color = pack_palette_color(wall_rgb, wall_pal);
                            v.normal &= 0x00ff_ffff;
                            blind.push(pack.vertices.len() as u32 - vertex_start);
                            pack.vertices.push(v);
                        }
                    }
                    indices = std::borrow::Cow::Owned(kept);
                }
                let is_tier_a_glass = !tier_a_openings.is_empty() && (crate::rooms::kit_glass_room(base) != 0 || base.starts_with("glass-"));
                let is_lined_glass = lined.is_some() && (crate::rooms::kit_glass_room(base) != 0 || base.starts_with("glass-"));
                if !is_tier_a_glass && !is_lined_glass {
                    pack.indices.extend(indices.iter().map(|ix| ix + first_vertex));
                } else {
                    for tri in indices.chunks_exact(3) {
                        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                        let (p0, p1, p2) = (sink.positions[i0], sink.positions[i1], sink.positions[i2]);
                        let center = [
                            (p0[0] + p1[0] + p2[0]) / 3.0,
                            (p0[1] + p1[1] + p2[1]) / 3.0,
                            (p0[2] + p1[2] + p2[2]) / 3.0,
                        ];
                        let (n0, n1, n2) = (sink.normals[i0], sink.normals[i1], sink.normals[i2]);
                        let mut avg_n = [n0[0] + n1[0] + n2[0], n0[1] + n1[1] + n2[1], n0[2] + n1[2] + n2[2]];
                        let nlen = (avg_n[0] * avg_n[0] + avg_n[1] * avg_n[1] + avg_n[2] * avg_n[2]).sqrt();
                        if nlen > 1e-5 {
                            avg_n = [avg_n[0] / nlen, avg_n[1] / nlen, avg_n[2] / nlen];
                        } else {
                            avg_n = n0;
                        }
                        let pane = lined.filter(|_| is_lined_glass).and_then(|(panes, middle)| lined_glass(panes, middle, center, avg_n));
                        if pane == Some(true) {
                            plan_pane_indices.extend(tri.iter().map(|ix| ix + first_vertex));
                            for p in [p0, p1, p2] {
                                for a in 0..3 {
                                    let v = p[a] as f32;
                                    ta_mn[a] = ta_mn[a].min(v);
                                    ta_mx[a] = ta_mx[a].max(v);
                                }
                            }
                        } else if pane == Some(false) {
                            // the pane box's other faces: clear glass is one face
                        } else if let Some(op) = tier_a_openings.iter().find(|op| op.contains_point(center, avg_n)) {
                            // Keep only the outward-facing glass quad (+op.n) in `tier_a_glass_obj`
                            // and omit the redundant inward back-face (-op.n) of the 2 cm glass box
                            // so `opaque_pipeline`/`look_shadow` (`cull_mode: None`) let real sun
                            // shadows stream in and `blend_pipeline` never double-blends or double-RT-traces.
                            if op.is_outward(avg_n) {
                                if let Some(slot) = matched_rooms.get_mut(op.room_index as usize) {
                                    *slot = true;
                                }
                                tier_a_indices.extend_from_slice(&[
                                    tri[0] + first_vertex,
                                    tri[1] + first_vertex,
                                    tri[2] + first_vertex,
                                ]);
                                for p in [p0, p1, p2] {
                                    for a in 0..3 {
                                        let v = p[a] as f32;
                                        ta_mn[a] = ta_mn[a].min(v);
                                        ta_mx[a] = ta_mx[a].max(v);
                                    }
                                }
                            }
                        } else {
                            pack.indices.extend_from_slice(&[
                                tri[0] + first_vertex,
                                tri[1] + first_vertex,
                                tri[2] + first_vertex,
                            ]);
                        }
                    }
                }
                let count = pack.indices.len() as u32 - split_start;
                if count > 0 {
                    splits.push((split_start, count, pal));
                }
                if !blind.is_empty() {
                    splits.push((pack.indices.len() as u32, blind.len() as u32, wall_pal));
                    pack.indices.append(&mut blind);
                }
            }
            // (`--enterable-houses`) the door's groups end right after `mesh.groups`, BEFORE
            // any interior geometry is appended — otherwise swinging the front door rotates the
            // entire house interior out onto the porch.
            let door_vertex_end = pack.vertices.len() as u32 - vertex_start;
            // (`--enterable-houses`, the near pack) the house's floors, ceilings, stairs, partitions and trim
            // (skipped for a building whose full interior finish shell is rendered via `house_furnishings.rs`).
            if k == 0 && crate::enterable::furnished_building() != Some(b) {
                if let (Some(d), Some(_)) = (&door, &set.streets) {
                    let inner = precomputed_inner.take().unwrap_or_else(|| {
                        let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&kc.records[i].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
                        crate::enterable::interior_of(&planned, d, base_y, &ring, b)
                    });
                    let detail = crate::enterable::house_interior_detail();
                    let pal_oak = *set.palette_index.get("wood-siding").unwrap_or(&skirt_pal);
                    // Use `interior-smooth-plaster` under `--house-cycles-pbr` (silky matte Venetian
                    // plaster with zero exterior stucco grain or vertical seams), falling back to
                    // `scanned-painted-plaster` (never `painted-white`, which triggers exterior sash peeling).
                    let plaster_candidates: &[&str] = if crate::enterable::house_cycles_pbr() {
                        &["interior-smooth-plaster", "scanned-painted-plaster", "painted-stucco"]
                    } else {
                        &["scanned-painted-plaster", "painted-stucco"]
                    };
                    let pal_plaster = plaster_candidates.iter().find_map(|n| set.palette_index.get(*n)).copied().unwrap_or(skirt_pal);
                    let pal_tile = ["cast-stone-trim", "cast-stone", "scanned-painted-plaster"].iter().find_map(|n| set.palette_index.get(*n)).copied().unwrap_or(pal_plaster);
                    let pal_concrete = ["cast-stone", "deck-concrete", "concrete-precast"].iter().find_map(|n| set.palette_index.get(*n)).copied().unwrap_or(skirt_pal);
                    let pal_brass = ["anodized-aluminium", "painted-steel"].iter().find_map(|n| set.palette_index.get(*n)).copied().unwrap_or(skirt_pal);
                    let pal_lamp = set.palette_index.get("lamp-lens").copied().unwrap_or(pal_plaster);
                    let (mut iv, mut by_pal) = (vec![], std::collections::BTreeMap::<u8, Vec<u32>>::new());
                    let emit_box = |bx: &crate::enterable::BasisBox, rgb: u32, pal: u8, iv: &mut Vec<Vertex>, by_pal: &mut std::collections::BTreeMap<u8, Vec<u32>>| {
                        let c = |s: f64, w: f64| {
                            let (x, z) = bx.basis.at(s, w);
                            [x, z]
                        };
                        let col = pack_palette_color(rgb, pal);
                        box_faces([c(bx.s0, bx.w0), c(bx.s1, bx.w0), c(bx.s1, bx.w1), c(bx.s0, bx.w1)], bx.y0 as f32, bx.y1 as f32, col, iv, by_pal.entry(pal).or_default());
                    };
                    if detail {
                        // Structural subfloor top on upper storeys (covered by per-room finishes where rooms sit).
                        // (`--interior-light`) no siding's boards on a floor
                        let pal_sub = if crate::room_base::asked() { pal_plaster } else { pal_oak };
                        let subfloor_col = pack_palette_color(0xcfa87e, pal_sub);
                        for (fk, (y, polys)) in inner.floors.iter().enumerate() {
                            if fk == 0 {
                                continue;
                            }
                            let idx = by_pal.entry(pal_sub).or_default();
                            for poly in polys {
                                flat_face(poly, *y as f32, true, subfloor_col, &mut iv, idx);
                            }
                        }
                        // Per-room finished floors from `house-plans.json` (hardwood oak/fir, bath/kitchen/quarry tile, sealed concrete).
                        let bs = d.basis;
                        for r in &inner.rooms {
                            if r.kind == "stair" {
                                continue;
                            }
                            let [s0, s1, w0, w1] = r.rect;
                            if s1 - s0 < 0.1 || w1 - w0 < 0.1 {
                                continue;
                            }
                            let c = |s: f64, w: f64| {
                                let (x, z) = bs.at(s, w);
                                [x, z]
                            };
                            let quad = [c(s0, w0), c(s1, w0), c(s1, w1), c(s0, w1)];
                            let (pal, rgb) = match r.floor_mat {
                                crate::enterable::FloorMaterial::OakHardwood => (pal_oak, 0xd4ae82),
                                crate::enterable::FloorMaterial::FirHardwood => (pal_oak, 0xc9a074),
                                crate::enterable::FloorMaterial::CeramicTile => (pal_tile, 0xe4e0d4),
                                crate::enterable::FloorMaterial::KitchenTile => (pal_tile, 0xddd5c5),
                                crate::enterable::FloorMaterial::QuarryTile => (pal_tile, 0xb87e60),
                                crate::enterable::FloorMaterial::SealedConcrete => (pal_concrete, 0xbcb8b0),
                            };
                            let lift = if r.storey == 0 { 0.004 } else { 0.003 };
                            // (`--interior-light`) wood floors are laid in strips: the wall's
                            // siding, which they borrowed, is a deck of wide boards with gaps
                            let width = match r.floor_mat {
                                crate::enterable::FloorMaterial::OakHardwood => Some(OAK_STRIP_M),
                                crate::enterable::FloorMaterial::FirHardwood => Some(FIR_STRIP_M),
                                _ => None,
                            };
                            if let Some(width) = width.filter(|_| crate::room_base::asked()) {
                                for ([a, b, e, f], tint) in strip_floor(r.rect, width, rgb) {
                                    let quad = [c(a, e), c(b, e), c(b, f), c(a, f)];
                                    flat_face(&quad, (r.floor_y + lift) as f32, true, pack_palette_color(tint, pal_plaster), &mut iv, by_pal.entry(pal_plaster).or_default());
                                }
                                continue;
                            }
                            let col = pack_palette_color(rgb, pal);
                            flat_face(&quad, (r.floor_y + lift) as f32, true, col, &mut iv, by_pal.entry(pal).or_default());
                        }
                        // Smooth painted plaster ceilings for every storey including the top storey.
                        if !inner.ceilings.is_empty() {
                            let idx = by_pal.entry(pal_plaster).or_default();
                            for (cy, crgb, polys) in &inner.ceilings {
                                let col = pack_palette_color(*crgb, pal_plaster);
                                for poly in polys {
                                    flat_face(poly, *cy as f32, false, col, &mut iv, idx);
                                }
                            }
                        } else {
                            let idx = by_pal.entry(pal_plaster).or_default();
                            let col = pack_palette_color(0xfaf4e8, pal_plaster);
                            for (fk, (y, polys)) in inner.floors.iter().enumerate() {
                                if fk == 0 {
                                    continue;
                                }
                                for poly in polys {
                                    flat_face(poly, (*y - INTERIOR_FLOOR_THICKNESS_M) as f32, false, col, &mut iv, idx);
                                }
                            }
                        }
                        // Crafted stair treads (oak) and crisp painted risers (or fallback steps if open-plan).
                        if !inner.stair_treads.is_empty() {
                            for st in &inner.stair_risers {
                                emit_box(&st.bx, st.rgb, pal_plaster, &mut iv, &mut by_pal);
                            }
                            for st in &inner.stair_treads {
                                emit_box(&st.bx, st.rgb, pal_oak, &mut iv, &mut by_pal);
                            }
                        } else {
                            for st in &inner.steps {
                                emit_box(st, 0xd0a77a, pal_oak, &mut iv, &mut by_pal);
                            }
                        }
                        for bx in &inner.walls {
                            emit_box(bx, inner.wall_rgb, pal_plaster, &mut iv, &mut by_pal);
                        }
                        for bx in &inner.leaves {
                            // a `fixed` plan's rooms are walked at arm's length: a door there has panels
                            let parts = if inner.plan_pose.is_some() { crate::enterable_plans::panel_door(bx) } else { vec![*bx] };
                            for p in &parts {
                                emit_box(p, INTERIOR_DOOR_TINT, pal_plaster, &mut iv, &mut by_pal);
                            }
                        }
                        for tb in &inner.trim_boxes {
                            emit_box(&tb.bx, tb.rgb, pal_plaster, &mut iv, &mut by_pal);
                        }
                        for wb in &inner.wood_trim {
                            emit_box(&wb.bx, wb.rgb, pal_oak, &mut iv, &mut by_pal);
                        }
                        for bb in &inner.brass_boxes {
                            emit_box(&bb.bx, bb.rgb, pal_brass, &mut iv, &mut by_pal);
                        }
                        for fx in &inner.fixtures {
                            emit_ceiling_fixture(*fx, pal_brass, pal_lamp, &mut iv, &mut by_pal);
                        }
                    } else {
                        let color = pack_palette_color(INTERIOR_FLOOR_TINT, pal_oak);
                        let (wall_color, leaf_color) = (pack_palette_color(inner.wall_rgb, pal_plaster), pack_palette_color(INTERIOR_DOOR_TINT, pal_plaster));
                        let idx = by_pal.entry(pal_oak).or_default();
                        for (fk, (y, polys)) in inner.floors.iter().enumerate() {
                            if fk == 0 {
                                continue; // the ground storey stands on the foundation slab
                            }
                            for poly in polys {
                                flat_face(poly, *y as f32, true, color, &mut iv, idx);
                                flat_face(poly, (*y - INTERIOR_FLOOR_THICKNESS_M) as f32, false, color, &mut iv, idx);
                            }
                        }
                        for st in &inner.steps {
                            let c = |s: f64, w: f64| {
                                let (x, z) = st.basis.at(s, w);
                                [x, z]
                            };
                            box_faces([c(st.s0, st.w0), c(st.s1, st.w0), c(st.s1, st.w1), c(st.s0, st.w1)], st.y0 as f32, st.y1 as f32, color, &mut iv, idx);
                        }
                        for (boxes, tone) in [(&inner.walls, wall_color), (&inner.leaves, leaf_color)] {
                            for bx in boxes {
                                let c = |s: f64, w: f64| {
                                    let (x, z) = bx.basis.at(s, w);
                                    [x, z]
                                };
                                box_faces([c(bx.s0, bx.w0), c(bx.s1, bx.w0), c(bx.s1, bx.w1), c(bx.s0, bx.w1)], bx.y0 as f32, bx.y1 as f32, tone, &mut iv, idx);
                            }
                        }
                    }
                    if !iv.is_empty() {
                        let first_vertex = pack.vertices.len() as u32 - vertex_start;
                        for v in &iv {
                            for a in 0..3 {
                                mn[a] = mn[a].min(v.pos[a]);
                                mx[a] = mx[a].max(v.pos[a]);
                            }
                        }
                        pack.vertices.extend(iv);
                        for (pal, ii) in by_pal {
                            if ii.is_empty() {
                                continue;
                            }
                            let split_start = pack.indices.len() as u32;
                            pack.indices.extend(ii.iter().map(|ix| ix + first_vertex));
                            splits.push((split_start, pack.indices.len() as u32 - split_start, pal));
                        }
                    }
                }
            }
            // The foundation skirt: the outline walled from the floor down to
            // below the lowest ground round it (planBuildingFoundation), plus
            // solid retaining plinths under outward-projecting stoops on sloped
            // hillsides so steps never hover over downhill sidewalks.
            if let Some(bottom) = skirt {
                let ring: Vec<[f32; 2]> = kc.records[i].polygon.iter().map(|p| [p.x as f32, p.z as f32]).collect();
                let color = 0xd8d8d8 | ((skirt_pal as u32) << 24);
                let mut sv = vec![];
                let mut si = vec![];
                // (a garage's aprons down to a street below its deck: the skirt stops at the street there)
                crate::scene::skirt_quads_cut(&ring, base_y as f32, bottom as f32, &apron_skirt_cuts(&planned), color, &mut sv, &mut si);
                if eo_street::grounding::hillside_grounding_enabled()
                    && let Some(sw) = &set.streets
                {
                    append_stoop_plinths(&planned.plan, sw, base_y, bottom, color, &mut sv, &mut si);
                }
                if !si.is_empty() {
                    let first_vertex = pack.vertices.len() as u32 - vertex_start;
                    let split_start = pack.indices.len() as u32;
                    for v in &sv {
                        for a in 0..3 {
                            mn[a] = mn[a].min(v.pos[a]);
                            mx[a] = mx[a].max(v.pos[a]);
                        }
                    }
                    pack.vertices.extend(sv);
                    pack.indices.extend(si.iter().map(|ix| ix + first_vertex));
                    splits.push((split_start, pack.indices.len() as u32 - split_start, skirt_pal));
                }
            }
            // (`--front-walk-floor`) the foundation slab at the floor, as the skirt's concrete
            // (none without it: the packs as before).
            if let Some((poly, y)) = &apron {
                // (`--ground-level`) in smooth cast stone, not the skirt's board-formed concrete
                let skirt_pal = if crate::ground_level::on() { *set.palette_index.get("cast-stone").unwrap_or(&skirt_pal) } else { skirt_pal };
                let color = 0xffffff | ((skirt_pal as u32) << 24);
                let (mut av, mut ai) = (vec![], vec![]);
                apron_triangles(poly, *y, color, &mut av, &mut ai);
                if !ai.is_empty() {
                    let first_vertex = pack.vertices.len() as u32 - vertex_start;
                    let split_start = pack.indices.len() as u32;
                    for v in &av {
                        for a in 0..3 {
                            mn[a] = mn[a].min(v.pos[a]);
                            mx[a] = mx[a].max(v.pos[a]);
                        }
                    }
                    pack.vertices.extend(av);
                    pack.indices.extend(ai.iter().map(|ix| ix + first_vertex));
                    splits.push((split_start, pack.indices.len() as u32 - split_start, skirt_pal));
                }
            }
            // (`--front-yards`) the front yard's dressing, on the near rung (the packs as before without it)
            if let Some(y) = yard.as_ref().filter(|_| k == 0) {
                crate::front_yard::emit(y, &set.palette_index, vertex_start, &mut pack.vertices, &mut pack.indices, &mut splits, &mut mn, &mut mx);
            }
            // Pack Tier A glass indices contiguously at the tail of this building's index slice so
            // `rt_pending` keeps the building's full index range solid for opposing-window RT reflections.
            // Only emit a `PlannedRoom` when outward Tier A glass triangles were actually cut for THAT room.
            let plan_pane_index_count = plan_pane_indices.len() as u32;
            tier_a_indices.append(&mut plan_pane_indices);
            let tier_a_index_count = tier_a_indices.len() as u32;
            let room_start = pack.rooms.len() as u32;
            if tier_a_index_count > 0 {
                pack.indices.extend_from_slice(&tier_a_indices);
                // Keep transparent Tier A glazing on enterable detailed houses so daylight pours
                // in and windows look straight out onto the street, without fake parallax boxes
                // intersecting the real interior rooms.
                let skip_fake_rooms = k == 0 && door.is_some() && crate::enterable::house_interior_detail();
                if !skip_fake_rooms
                    && let Some(plan) = interior_plan
                {
                    for (ri, room) in plan.rooms.into_iter().enumerate() {
                        if matched_rooms.get(ri).copied().unwrap_or(false) {
                            pack.rooms.push(room);
                        }
                    }
                }
            }
            let room_count = pack.rooms.len() as u32 - room_start;
            let index_count = pack.indices.len() as u32 - index_start;
            if index_count == 0 {
                continue;
            }
            if let Some(t) = ft_top {
                // the shader reads the wall top from the object's box (a roof bulkhead above it is left out).
                mx[1] = t;
            }
            pack.buildings.push(PackBuilding {
                building: b,
                vertex_start,
                vertex_count: pack.vertices.len() as u32 - vertex_start,
                index_start,
                index_count,
                min: mn,
                max: mx,
                splits,
                age,
                tier_a_index_count,
                tier_a_min: if tier_a_index_count > 0 { ta_mn } else { [0.0; 3] },
                tier_a_max: if tier_a_index_count > 0 { ta_mx } else { [0.0; 3] },
                plan_pane_index_count,
                room_start,
                room_count,
                door_first: door_first.unwrap_or(0),
                door_count: door_first.map_or(0, |f| door_vertex_end.saturating_sub(f)),
            });
        }
    }
    if crate::kit_weld::enabled() {
        packs.iter_mut().for_each(crate::kit_weld::weld);
    }
    (packs, st)
}

pub fn cache_path(dir: &Path, inputs_key: &str, tile: &KitTile, rung: u8) -> PathBuf {
    dir.join("kit-tiles").join(inputs_key).join(format!("{}_{}_r{}.eokt", tile.key.0, tile.key.1, rung))
}

/// The cache folder name: planner build, input data and palette.
pub fn inputs_key(repo_root: &Path, palette: &[String], streets: bool) -> String {
    inputs_key_with(repo_root, palette, streets, "")
}

/// `inputs_key` over a street world whose options carry `street_tag`
/// (`eo_street::StreetOptions::structures_tag`: the structures' joins, which
/// change the street surface near structure ends that floors and skirts
/// stand on). An empty tag (no joins) is `inputs_key`'s key.
pub fn inputs_key_with(repo_root: &Path, palette: &[String], streets: bool, street_tag: &str) -> String {
    let mut h = Sha256::new();
    h.update(eo_kit::KIT_PORT_VERSION.as_bytes());
    h.update(eo_kit::KIT_SOURCE_HASH.as_bytes());
    h.update(CACHE_VERSION.to_le_bytes()); // a pack format change cooks into a new folder
    match FACADE_TEST.load(Ordering::Relaxed) {
        // its packs cook into their own folders (off: the key is unchanged).
        1 => h.update(b"facade-test-box-v1"),
        2 => h.update(b"facade-test-shader-v1"),
        _ => {}
    }
    // (`--enterable-houses`) the near packs carry each front door's own vertex range (off: unchanged).
    if enterable_houses() {
        h.update(b"enterable-houses-v6"); // v6: floors and ceilings stop at the drawn front wall
        if crate::enterable::house_plans() {
            // the rooms from the templates: the fitter (bump with any change to enterable_plans.rs
            // that moves drawn geometry) and the data it reads
            // v2: walls stop under the slab above; v3: no open leaf parts a hall; v4: a fixed plan's own back windows
            h.update(b"house-plans-v4");
            if crate::enterable_plans::exit_plans() {
                h.update(b"house-exits-v3"); // v2: panelled leaves with a knob, in smooth paint; the stairs' own paint. v3: a cap over a landing's guard
            }
            if let Some(id) = eo_kit::house_plans::asked_plan() {
                h.update(b"house-plan-asked-v1");
                h.update(id.as_bytes());
            }
            if !crate::enterable_plans::fixed_plans().is_empty() {
                h.update(b"house-lined-glass-v1");
                h.update(b"fixed-plan-own-lamps-v2");
                // v3: no ledge of the front over a bay's board. v4: walls where the rooms end, not on a 4 cm grid. v5: that board reaches the panes
                h.update(b"fixed-plan-clear-shell-v5");
                h.update(b"fixed-plan-panel-doors-v2"); // v2: an exit's leaf has sloped mouldings
            }
            // a walk-in shop's own door and sign, by its trade (bump with `shopfront_door`'s rule)
            for t in crate::enterable_plans::fixed_plans().iter().filter_map(|p| crate::shopfront_door::trade(&p.id)) {
                h.update(format!("walk-in-trade-v1 {t:?}").as_bytes());
            }
            // a walk-in shop's own door and sign, by its trade (bump with `shopfront_door`'s rule)
            for t in crate::enterable_plans::fixed_plans().iter().filter_map(|p| crate::shopfront_door::trade(&p.id)) {
                h.update(format!("walk-in-trade-v1 {t:?}").as_bytes());
            }
            // (`--true-sources`) the car parks' lamps at their design light
            if crate::true_sources::on() {
                h.update(b"garage-design-lux-75");
            }
            // (`--interior-light`) strip floors, and no glazing against a neighbour
            if crate::room_base::asked() {
                h.update(b"rooms-strip-floor-lot-glass-v1");
            }
            if crate::enterable::house_interior_detail() {
                h.update(b"house-interior-detail-v13");
                if let Some(fb) = crate::enterable::furnished_building() {
                    h.update(&fb.to_le_bytes());
                }
            }
            for path in eo_kit::house_plans::files() {
                h.update(&std::fs::read(path).unwrap_or_default());
            }
        }
    }
    if eo_kit::house_plans::doelger_active() {
        h.update(b"doelger-blueprint-v5");
    }
    if crate::enterable::house_cycles_pbr() && (enterable_houses() || eo_kit::house_plans::doelger_active()) {
        h.update(b"house-cycles-pbr-plaster-v1");
    }
    if streets {
        // Slice 4: floors and skirts stand on the street surface.
        h.update(eo_street::STREET_PORT_VERSION.as_bytes());
        h.update(eo_street::STREET_SOURCE_HASH.as_bytes());
        // (`--front-walk-floor`) floors raised to the walk and foundation slabs (off: the key is unchanged)
        let walk = eo_street::grounding::cache_tag();
        if !walk.is_empty() {
            h.update(walk.as_bytes());
        }
        if !street_tag.is_empty() {
            h.update(street_tag.as_bytes()); // the structures' joins (none: the key is unchanged)
        }
    }
    if !eo_street::grounding::hillside_grounding_enabled() {
        h.update(b"no-hillside-grounding-v1");
    }
    h.update(KIT_TILE_M.to_le_bytes());
    // a scaled ground plan cooks into its own folder (scale and plan
    // version; at scale 1 the key is unchanged).
    let tag = eo_data::groundscale::cache_tag();
    if !tag.is_empty() {
        h.update(tag.as_bytes());
    }
    // measured roof colours cook into their own folder (no table: the key is unchanged).
    let roofs = eo_data::roof_colours::cache_tag();
    if !roofs.is_empty() {
        h.update(roofs.as_bytes());
    }
    // the wall paint cooks into its own folder (off: the key is unchanged).
    let paint = eo_kit::wall_paint::cache_tag();
    if !paint.is_empty() {
        h.update(paint.as_bytes());
    }
    // the kit's facade typology and roof rules (eo_kit::rules_cache_tag; all off: the key is unchanged).
    let rules = eo_kit::rules_cache_tag();
    if !rules.is_empty() {
        h.update(rules.as_bytes());
    }
    for p in palette {
        h.update(p.as_bytes());
        h.update([0u8]);
    }
    for f in [
        "public/data/sf/sf-city.json.gz",
        "public/data/sf/sf-footprints.json.gz",
        "public/data/sf/sf-footprint-supplement.json",
        "public/data/sf/sf-elevation.bin.gz",
        "native/eo-kit/data/district-era-prior.data.js",
        "public/data/sf/building-metadata/v1/index.json",
        "public/data/sf/building-metadata/v1-pack/index.json",
    ] {
        h.update(f.as_bytes());
        h.update(std::fs::read(repo_root.join(f)).unwrap_or_default());
    }
    // (`--garage-structures` or Stockton corridor's Sutter-Stockton Garage)
    if eo_kit::garages::any_enabled() {
        for f in ["public/data/sf/sf-garages.json.gz", "public/data/sf/sf-lot-survey.json.gz"] {
            h.update(f.as_bytes());
            h.update(std::fs::read(repo_root.join(f)).unwrap_or_default());
        }
    }
    let d = h.finalize();
    d.iter().take(8).map(|b| format!("{b:02x}")).collect()
}

/// What `--facade-weather` adds to the kit tile cache key (`weather_marks`; off: the key is unchanged).
pub const WEATHER_CACHE_TAG: &str = "|facade-weather-v1";
/// What `--window-depth` adds to the kit tile cache key (`glass_depths`; off: the key is unchanged).
pub const WINDOW_DEPTH_CACHE_TAG: &str = "|window-depth-v2";
/// What `--hybrid-rooms` adds to the kit tile cache key (Tier A glass split + planned rooms; off: unchanged).
pub const HYBRID_ROOMS_CACHE_TAG: &str = "|hybrid-rooms-v2";
/// What `--skirt-normals` adds to the kit tile cache key (the skirts' outward normals,
/// scene.rs `skirt_quads_cut`; off: unchanged). The far layer reads only the skirts' positions.
pub const SKIRT_NORMALS_CACHE_TAG: &str = "|skirt-normals-v1";

/// The kit tile cache folder for the planner's inputs key: the key itself,
/// or with the facade clutter on (`eo_kit::clutter::cache_tag`, `--facade-clutter`)
/// a key over it and the tag. Not in `inputs_key`, which the far layer's
/// bake key also reads: the far cells do not draw the clutter.
pub fn tile_cache_key(inputs_key: &str) -> String {
    let mut tag = eo_kit::clutter::cache_tag();
    if crate::facade::weather_from_args() {
        tag.push_str(WEATHER_CACHE_TAG); // (`--facade-weather`) the marked wall pieces cook into their own folder
    }
    if crate::facade::window_depth_from_args() {
        tag.push_str(WINDOW_DEPTH_CACHE_TAG); // (`--window-depth`) the panes' depths cook into their own folder
    }
    if crate::hybrid_rooms::enabled() {
        tag.push_str(HYBRID_ROOMS_CACHE_TAG); // (`--hybrid-rooms`) Tier A rooms & split glass cook into their own folder
    }
    if crate::scene::skirt_normals() {
        tag.push_str(SKIRT_NORMALS_CACHE_TAG); // (`--skirt-normals`) the skirts' normals cook into their own folder
    }
    if crate::front_yard::frontage_paths() {
        tag.push_str(":frontage-paths-v3"); // (`--frontage-paths`) 4K entry paths, vestibules & between-building passages
        if crate::front_yard::plain_paths() {
            tag.push_str(":plain-front-paths-v3"); // (`--plain-front-paths`) the houses' paths and driveways in poured concrete
        }
    }
    if crate::front_fit::on() {
        tag.push_str(":fit-front-to-slope-v1"); // (`--fit-front-to-slope`) foot steps and warped driveways
    }
    if let Some(fittings) = crate::fittings::set() {
        tag.push_str(&fittings.cache_tag); // (`--front-fittings`) near packs without the replaced boxes
    }
    if crate::kit_weld::enabled() {
        tag.push_str(crate::kit_weld::CACHE_TAG);
    }
    if tag.is_empty() {
        return inputs_key.to_string();
    }
    let mut h = Sha256::new();
    h.update(inputs_key.as_bytes());
    h.update(tag.as_bytes());
    h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackSource {
    Cache,
    Cooked,
}

pub struct PackArrival {
    pub pack: Pack,
    pub source: PackSource,
    pub ms: f64,
    pub stats: CookStats,
    /// The pack's vertices and indices as upload bytes, made on the worker
    /// (`into_upload`) so the render thread copies nothing.
    pub vbytes: Vec<u8>,
    pub ibytes: Vec<u8>,
    pub nv: u32,
    pub ni: u32,
    /// When `CITY_GLASS` splitting is active (`into_upload_for_glass`), per-building
    /// count of opaque glass indices packed contiguously at the tail of each building's
    /// opaque range `[index_start .. index_start + opaque_count)`. Empty when unsplit.
    pub opaque_glass_counts: Vec<u32>,
}

impl PackArrival {
    // Stage every leaf before publishing any. The GPU range and the source
    // bytes must describe the same pack, including on a corner-free retry.
    fn door_spans(&self, source_vertices: u32, arena: KitArena, alloc: Alloc) -> Result<Vec<(u32, DoorSpan)>, String> {
        self.pack.check_doors(source_vertices)?;
        let size = std::mem::size_of::<Vertex>();
        if source_vertices > self.nv || self.nv != alloc.vertices
            || (self.nv as usize).checked_mul(size) != Some(self.vbytes.len())
            || alloc.vertex.checked_add(self.nv).is_none_or(|v| v > arena.vertex_capacity || arena.vertex_base.checked_add(v).is_none())
        {
            return Err("invalid kit vertex allocation or upload length".into());
        }
        let run = |offset: u32, count: u32| -> Result<(u64, Vec<Vertex>), String> {
            let end = offset.checked_add(count).ok_or("door outside upload bytes")?;
            let bytes = self.vbytes.get(offset as usize * size..end as usize * size).ok_or("door outside upload bytes")?;
            Ok((u64::from(arena.vertex_base + alloc.vertex + offset), bytemuck::pod_collect_to_vec(bytes)))
        };
        let mut spans = Vec::new();
        for b in &self.pack.buildings {
            let items = self.stats.fits.iter().filter(|f| f.swings && f.building == b.building).map(|f| run(f.vertex_start, f.vertex_count)).collect::<Result<Vec<_>, _>>()?;
            if b.door_count > 0 || !items.is_empty() {
                let (first, closed) = run(b.vertex_start + b.door_first, b.door_count)?;
                spans.push((b.building, DoorSpan { first, closed, items }));
            }
        }
        Ok(spans)
    }

    /// Partition each building's opaque indices into `[non-glass | glass]` on the
    /// worker thread when `CITY_GLASS` is active (`palette_glass.is_some()`), then
    /// move geometry into upload bytes. Disk cache `.eokt` files stay untouched and
    /// each building's full index range keeps the exact same triangles for `rt_scene`.
    pub fn into_upload_for_glass(mut self, palette_glass: Option<&[bool]>) -> Self {
        if let Some(pg) = palette_glass {
            let mut glass_counts = vec![0u32; self.pack.buildings.len()];
            let mut non_glass = Vec::new();
            let mut glass = Vec::new();
            for (bi, b) in self.pack.buildings.iter().enumerate() {
                let opaque_count = b.index_count.saturating_sub(b.tier_a_index_count);
                if opaque_count == 0 {
                    continue;
                }
                let split_sum: u32 = b.splits.iter().map(|&(_, c, _)| c).sum();
                if split_sum != opaque_count {
                    continue;
                }
                let mut g_total = 0u32;
                for &(_, c, pal) in &b.splits {
                    if pg.get(pal as usize).copied().unwrap_or(false) {
                        g_total += c;
                    }
                }
                if g_total == 0 {
                    continue;
                }
                if g_total == opaque_count {
                    glass_counts[bi] = opaque_count;
                    continue;
                }
                non_glass.clear();
                glass.clear();
                for &(s, c, pal) in &b.splits {
                    let slice = &self.pack.indices[s as usize..(s + c) as usize];
                    if pg.get(pal as usize).copied().unwrap_or(false) {
                        glass.extend_from_slice(slice);
                    } else {
                        non_glass.extend_from_slice(slice);
                    }
                }
                let dst = &mut self.pack.indices[b.index_start as usize..(b.index_start + opaque_count) as usize];
                let ng = non_glass.len();
                dst[..ng].copy_from_slice(&non_glass);
                dst[ng..].copy_from_slice(&glass);
                glass_counts[bi] = glass.len() as u32;
            }
            self.opaque_glass_counts = glass_counts;
        }
        self.into_upload()
    }

    /// Move the geometry into upload bytes (worker thread).
    pub fn into_upload(mut self) -> Self {
        self.nv = self.pack.vertices.len() as u32;
        self.ni = self.pack.indices.len() as u32;
        self.vbytes = bytemuck::cast_slice(&self.pack.vertices).to_vec();
        self.ibytes = bytemuck::cast_slice(&self.pack.indices).to_vec();
        self.pack.vertices = vec![];
        self.pack.indices = vec![];
        self
    }
}

/// Kit vertex color uses sRGB paint and a byte offset into the active palette.
pub(crate) fn pack_palette_color(rgb: u32, pal: u8) -> u32 {
    u32::from_le_bytes([(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, pal])
}

/// A kit building's opaque glass, split from its walls (`CITY_GLASS`,
/// `PackArrival::into_upload_for_glass`), is an object of its own marked by this in
/// `far_index_count`, which the kit roles' LOD never reads (`cull.wgsl::city_class`
/// routes it to `CITY_GLASS`).
pub const GLASS_PART_MARK: u32 = 1;

/// Whether `o` is a kit building's opaque-glass part (`GLASS_PART_MARK`): its walls
/// are another object of the same group and rung.
pub fn is_glass_part(o: &GpuObject) -> bool {
    o.object_kind() == ObjectKind::Kit as u32 && o.far_index_count == GLASS_PART_MARK
}

/// The panes of a `fixed` plan are a clear-glass object of their own. Its `far_index_count` holds
/// `PLAN_PANE_MARK` in the low byte and, in the next, how much of the real room is there: at 0 the
/// pane shows its painted room at every distance, at 255 only what is behind it.
pub const PLAN_PANE_MARK: u32 = 2;

pub fn plan_pane_word(share: u8) -> u32 {
    PLAN_PANE_MARK | u32::from(share) << 8
}

/// A resident building's plan panes: their object in the renderer's table, and the share it holds.
#[derive(Clone, Copy, Debug, PartialEq)]
struct PlanPanes {
    building: u32,
    object: u32,
    share: u8,
}

/// Hangs `door` from its other side where building `b` holds a `fixed` home that lies mirrored in
/// it, as the cook does: for the fitted leaf, which is posed anew on each arrival.
pub(crate) fn hang_as_the_home_wants(ctx: &CookContext, b: u32, base_y: f64, door: &eo_kit::doors::FrontDoor, planned: &mut eo_kit::pipeline::Planned) {
    let archetype = planned.classified.archetype;
    if !enterable_houses() || ctx.set.streets.is_none() || crate::enterable::furnished_building() == Some(b) || !crate::enterable_plans::fixed_plans().iter().any(|p| p.archetype == archetype) {
        return;
    }
    let ring: Vec<[f64; 2]> = eo_street::grounding::open_ring(&ctx.city.records[b as usize].polygon.iter().map(|p| [p.x, p.z]).collect::<Vec<_>>());
    if crate::enterable::interior_of(planned, door, base_y, &ring, b).plan_pose.is_some_and(|p| p.mirror) {
        eo_kit::doors::hang_from_other_side(&mut planned.plan, door, |p| crate::shopfront_door::swings_with(door, p));
    }
}

/// Load a pack from the cache, or cook its tile (both rungs) and cache both.
pub fn load_pack(ctx: &CookContext, tile: u32, rung: u8) -> PackArrival {
    let mut arrival = load_boxes(ctx, tile, rung);
    if rung == RUNG_NEAR && let Some(f) = crate::fittings::set() {
        (arrival.stats.fits, arrival.stats.lights) = f.append(ctx, &mut arrival.pack);
    }
    if rung == RUNG_NEAR && crate::foot_dirt::lines_wanted() {
        arrival.stats.foot = crate::foot_dirt::words(ctx, &arrival.pack);
    }
    arrival
}

/// The pack as cooked or cached.
fn load_boxes(ctx: &CookContext, tile: u32, rung: u8) -> PackArrival {
    let t0 = Instant::now();
    let t = &ctx.set.tiles[tile as usize];
    if let Some(dir) = &ctx.cache_dir {
        if let Ok(bytes) = std::fs::read(cache_path(dir, &ctx.inputs_key, t, rung)) {
            match Pack::decode(&bytes) {
                Ok(pack) if pack.tile == tile && pack.rung == rung && pack.matches_tile(t) => {
                    return PackArrival { pack, source: PackSource::Cache, ms: t0.elapsed().as_secs_f64() * 1e3, stats: CookStats::default(), vbytes: vec![], ibytes: vec![], nv: 0, ni: 0, opaque_glass_counts: vec![] };
                }
                Ok(_) => eprintln!("kit {tile}/{rung}: wrong cached tile, rung or building order, recooking"),
                Err(e) => eprintln!("kit {tile}/{rung}: invalid cache ({e}), recooking"),
            }
        }
    }
    let (packs, stats) = cook_tile(ctx, tile);
    if let Some(dir) = &ctx.cache_dir {
        for p in &packs {
            let path = cache_path(dir, &ctx.inputs_key, t, p.rung);
            if let Some(parent) = path.parent() {
                let _ = std::fs::create_dir_all(parent);
            }
            let tmp = path.with_extension("tmp");
            if std::fs::write(&tmp, p.encode()).is_ok() {
                let _ = std::fs::rename(&tmp, &path);
            }
        }
    }
    let [near, mid] = packs;
    let pack = if rung == RUNG_NEAR { near } else { mid };
    PackArrival { pack, source: PackSource::Cooked, ms: t0.elapsed().as_secs_f64() * 1e3, stats, vbytes: vec![], ibytes: vec![], nv: 0, ni: 0, opaque_glass_counts: vec![] }
}

// ---------------------------------------------------------------------------
// Arena allocation.
// ---------------------------------------------------------------------------

/// First-fit range allocator with coalescing free list.
#[derive(Clone, Debug)]
pub struct RangeAlloc {
    free: BTreeMap<u32, u32>,
    pub capacity: u32,
    pub used: u32,
    pub peak: u32,
}

impl RangeAlloc {
    pub fn new(capacity: u32) -> Self {
        let mut free = BTreeMap::new();
        if capacity > 0 {
            free.insert(0, capacity);
        }
        Self { free, capacity, used: 0, peak: 0 }
    }
    /// Where `alloc` would put `n`, without taking it.
    pub fn first_fit(&self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        self.free.iter().find(|(_, len)| **len >= n).map(|(&at, _)| at)
    }
    pub fn alloc(&mut self, n: u32) -> Option<u32> {
        if n == 0 {
            return Some(0);
        }
        let (&at, &len) = self.free.iter().find(|(_, len)| **len >= n)?;
        self.free.remove(&at);
        if len > n {
            self.free.insert(at + n, len - n);
        }
        self.used += n;
        self.peak = self.peak.max(self.used);
        Some(at)
    }
    pub fn free(&mut self, at: u32, n: u32) {
        if n == 0 {
            return;
        }
        self.used -= n;
        let mut start = at;
        let mut len = n;
        if let Some((&p, &pl)) = self.free.range(..at).next_back() {
            if p + pl == at {
                self.free.remove(&p);
                start = p;
                len += pl;
            }
        }
        if let Some(&nl) = self.free.get(&(at + n)) {
            self.free.remove(&(at + n));
            len += nl;
        }
        self.free.insert(start, len);
    }
}

/// Where the kit arenas start in the shared buffers, and their capacities.
#[derive(Clone, Copy, Debug, Default)]
pub struct KitArena {
    pub vertex_base: u32,
    pub vertex_capacity: u32,
    pub index_base: u32,
    pub index_capacity: u32,
    pub object_base: u32,
    pub object_capacity: u32,
}

// ---------------------------------------------------------------------------
// Runtime: requests, arrivals, uploads, eviction.
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Alloc {
    vertex: u32,
    vertices: u32,
    index: u32,
    indices: u32,
    object: u32,
    objects: u32,
    /// allocated from the near packs' own part of the arena.
    near_pool: bool,
}

impl Alloc {
    fn size(self) -> [u32; 3] {
        [self.vertices, self.indices, self.objects]
    }
}

enum Slot {
    Requested,
    /// Exactly one retry owns these ranges until it arrives or is cancelled.
    Reserved(Alloc),
    Uploading(Alloc),
    Resident(Alloc),
    /// The pack's vertex, index and object counts. Discard the geometry.
    Deferred([u32; 3]),
    // Failed validation. Leave the stand-in visible, never report settled,
    // and allow a fresh request when the tile leaves and re-enters demand.
    Rejected,
}

/// What `KitRuntime::trade` did for a waiting pack.
enum Trade {
    Room(Alloc),
    /// Mid packs were put out and more have to be, next frame.
    Gathering,
    No,
}

/// the near packs' part of the kit arena (`split_near`): ranges
/// relative to `base` (vertices, indices, objects from the arena's start).
struct NearPool {
    vtx: RangeAlloc,
    idx: RangeAlloc,
    obj: RangeAlloc,
    base: [u32; 3],
}

pub const TAG_KIT: u64 = 1 << 62;

/// `--shared-kit-room` (off by default; read at start): near and mid kit packs
/// in one room (`KitRuntime::share_room`) instead of a part each. No more
/// memory than the two parts together.
pub const SHARED_ROOM_SWITCHES: [&str; 2] = ["--shared-kit-room", "--no-shared-kit-room"];

pub fn accepts_shared_room(arg: &str) -> bool {
    SHARED_ROOM_SWITCHES.contains(&arg)
}

pub fn shared_room_asked() -> bool {
    let args: Vec<String> = std::env::args().collect();
    crate::facade::last_switch(&args, "--shared-kit-room", "--no-shared-kit-room")
}

fn tag_of(tile: u32, rung: u8) -> u64 {
    TAG_KIT | ((tile as u64) << 8) | rung as u64
}

#[derive(Clone, Debug, Default)]
pub struct KitStats {
    pub packs_from_cache: usize,
    pub packs_cooked: usize,
    pub packs_uploaded: usize,
    pub packs_evicted: usize,
    pub packs_dropped_unneeded: usize,
    pub packs_skipped_arena_full: usize,
    pub worker_ms: f64,
    pub cooked_buildings: usize,
    pub unplanned: usize,
    pub unknown_materials: BTreeMap<String, usize>,
    pub resident_near: usize,
    pub resident_mid: usize,
    pub resident_triangles: u64,
    pub resident_vertex_bytes: u64,
    pub resident_index_bytes: u64,
    pub group_bytes_written: u64,
    pub city_ready_at_ms: Option<f64>,
    /// arena use by rung (near, mid): vertices, indices, objects
    /// resident now and the most at once.
    pub rung_use: [[u64; 3]; 2],
    pub rung_peak: [[u64; 3]; 2],
    /// packs that arrived while their part of the arena was full.
    pub packs_deferred: usize,
}

/// (`--enterable-houses`) a resident near pack's front door leaf: where its
/// vertices lie in the vertex buffer and how they lie closed (the game turns
/// copies of them about the hinge and writes them back).
#[derive(Clone, Debug)]
pub struct DoorSpan {
    /// The leaf's first vertex in the vertex buffer (a vertex index, not bytes).
    pub first: u64,
    pub closed: Vec<Vertex>,
    /// (`--front-fittings`) the library items on the leaf, each like the two above.
    pub items: Vec<(u64, Vec<Vertex>)>,
}

#[derive(Default)]
struct RetryScratch {
    waiting: Vec<(f32, (u32, u8), [u32; 3])>,
    offscreen: Vec<(f32, u32, Alloc)>,
}

type WorkerPack = (PackArrival, crate::cluster_draw::kit::Upload, u32);

const LIVE_ORDER: usize = 0;
const SORT_KEYS: usize = 1;
const LOCK_ADMISSION: usize = 2;

/// Whether a pack the view decides about is wanted: held by the view, and, while a
/// pack in view waits for room in its part of the arena (`short`), seen itself. One
/// already refused for room stays wanted (it waits, deferred). A pack out of view gives
/// its room to one in view only: given up for another out of view, it was asked for again
/// as soon as that one had its room, that one was given up in turn, and the frame never settled.
fn view_wants(held: bool, short: bool, seen: bool, deferred: bool) -> bool {
    held && (!short || seen || deferred)
}

/// A live host resumes its previous streaming policy even if a shot unwinds.
/// A fixed-camera settle can nest inside a clip's sorted-key scope.
#[must_use]
pub struct CaptureOrder {
    order: Arc<AtomicUsize>,
    previous: usize,
}

impl Drop for CaptureOrder {
    fn drop(&mut self) {
        self.order.store(self.previous, Ordering::Release);
    }
}

pub struct KitRuntime {
    pub set: Arc<KitSet>,
    pub arena: KitArena,
    pub radii: KitRadii,
    pub split_materials: bool,
    pub split_glass: bool,
    vtx: RangeAlloc,
    idx: RangeAlloc,
    obj: RangeAlloc,
    slots: HashMap<(u32, u8), Slot>,
    capture_order: Arc<AtomicUsize>,
    // At most one locked wave. Unconsumed replies stay with the runtime on unwind.
    capture_ready: Vec<WorkerPack>,
    mirror: Vec<GpuLodGroup>,
    // Only partial uploads need a list. Indices are relative to the kit mirror.
    omitted_pending: HashMap<(u32, u8), Vec<u32>>,
    pending: Arc<Mutex<Vec<(u32, u8)>>>,
    /// requests and cancellations not yet applied to `pending`.
    outbox: crate::hitch::Outbox<(u32, u8)>,
    camera: Arc<Mutex<Vec3>>,
    rx: Receiver<WorkerPack>,
    cluster_config: Arc<std::sync::OnceLock<crate::cluster_geometry::KitConfig>>,
    cluster_pending: HashMap<(u32, u8), crate::cluster_draw::kit::Upload>,
    /// (`--city-clusters`) the worker's clusters of the pack `make_job` is staging, then by pack with their objects
    city_staged: Vec<crate::city_clusters::Range>,
    city_pending: HashMap<(u32, u8), Vec<crate::city_clusters::Placed>>,
    stop: Arc<AtomicBool>,
    in_flight: Arc<AtomicUsize>,
    threads: Vec<std::thread::JoinHandle<()>>,
    started: Instant,
    pub stats: KitStats,
    /// Group bytes written by the last `after_pump` (counted with the frame's uploads).
    pub last_group_bytes: u64,
    pub updates: u64,
    /// the widened view the workers order requests by, every
    /// tile's height range, the near packs' hysteresis, and how many near
    /// packs inside their radius the last `update` left out as out of view.
    view: Arc<Mutex<Option<crate::view_detail::ViewCone>>>,
    tile_y: Arc<Vec<[f32; 2]>>,
    hold: crate::view_detail::ViewHold<u32>,
    pub near_out_of_view: usize,
    /// resident packs the last `update` found no longer wanted (evicted
    /// EVICTIONS_PER_FRAME a frame): what an earlier camera left behind.
    pub stale_resident: usize,
    /// The one line saying the arena is too small has been written.
    short_logged: bool,
    /// the near packs' own part of the arena (None: one arena for
    /// both rungs, as before). Reconsider blocked packs after a release or
    /// a new deferral in that part (near, mid).
    near_pool: Option<NearPool>,
    /// (`--shared-kit-room`) near and mid in one list: a waiting pack may put
    /// out mid packs farther than it and ranked below it (`trade`).
    shared: bool,
    refill: [bool; 2],
    retry_scratch: RetryScratch,
    /// (`--rt-gi`) each uploading pack's buildings as acceleration-structure
    /// geometries, handed to the renderer when the pack is resident.
    rt_pending: HashMap<(u32, u8), (
        (Vec<crate::rt_scene::RtGeom>, Vec3, Vec3),
        Option<Box<crate::rt_gi::lumen::scene::source::Plan>>,
    )>,
    /// (`--hybrid-rooms`) each uploading `RUNG_NEAR` tile's Tier A 3D rooms,
    /// registered into `Renderer::hybrid_rooms` when resident and evicted with the tile.
    rooms_pending: HashMap<u32, (Vec<eo_kit::interiors::PlannedRoom>, Vec<Vec<crate::hybrid_rooms::HrInstance>>)>,
    /// Reusable per-frame scratch sets (`update`) to avoid heap allocations.
    wanted_scratch: HashSet<(u32, u8)>,
    gone_scratch: HashSet<(u32, u8)>,
    /// Reusable zeroed object buffer for `evict`.
    evict_zeros: Vec<GpuObject>,
    /// Dense 2D tile-key lookup grid built once from `set.tiles` (avoids per-frame HashMap probes).
    tile_grid: Vec<u32>,
    tile_grid_min: (i32, i32),
    tile_grid_dim: (i32, i32),
    /// (`--enterable-houses`) the resident near packs' front doors by building,
    /// the uploading ones' by tile, and a count that moves when either changes
    /// (a door the game holds open is written again after its pack reloads).
    doors: HashMap<u32, DoorSpan>,
    doors_by_tile: HashMap<u32, Vec<u32>>,
    doors_pending: HashMap<u32, Vec<(u32, DoorSpan)>>,
    pub door_generation: u64,
    /// The resident near packs' plan panes by tile, and the uploading ones'.
    plan_panes: HashMap<u32, Vec<PlanPanes>>,
    plan_panes_pending: HashMap<u32, Vec<PlanPanes>>,
    /// (`--front-fittings`) the resident near packs' lamps by tile, and a count of their changes.
    fit_lights: HashMap<u32, Vec<crate::shop_lights::GpuShopLight>>,
    fit_lights_pending: HashMap<u32, Vec<crate::shop_lights::GpuShopLight>>,
    pub fit_light_generation: u64,
    /// the cook's context once the planner's city is there (`kit_city`).
    ctx_slot: Arc<Mutex<Option<Arc<CookContext>>>>,
    /// The walls' rows an edit of `wall/weather` changes (wall_settings.rs).
    walls: crate::wall_settings::WallRows,
}

// Hash iteration otherwise changes which equally ranked tile enters a
// full arena first. Sorting belongs only to the offline capture control.
fn visit_pack_keys(keys: impl Iterator<Item = (u32, u8)>, stable: bool, visit: impl FnMut((u32, u8))) {
    if stable {
        let mut ordered: Vec<_> = keys.collect();
        ordered.sort_unstable();
        ordered.into_iter().for_each(visit);
    } else {
        keys.for_each(visit);
    }
}

#[test]
fn capture_order_is_independent_of_hash_iteration() {
    let keys = [(42, 1), (10, 1), (42, 0), (6, 0), (7, 1)];
    let choose = |keys: &[(u32, u8)], stable| {
        let mut admitted = Vec::new();
        visit_pack_keys(keys.iter().copied(), stable, |k| {
            if admitted.len() < EVICTIONS_PER_FRAME {
                admitted.push(k);
            }
        });
        admitted
    };
    let mut reversed = keys;
    reversed.reverse();
    assert_eq!(choose(&keys, true), choose(&reversed, true));
    assert_eq!(choose(&keys, false), keys[..EVICTIONS_PER_FRAME]);
    assert_ne!(choose(&keys, false), choose(&reversed, false));
}

#[cfg(test)]
mod pressure_tests {
    use super::*;

    // A closed city channel keeps these allocator tests independent of disk,
    // GPU and worker arrival order. The camera looks along negative Z.
    fn fixture(z: &[f32]) -> (KitRuntime, crate::view_detail::ViewCone) {
        fixture_with(z, |_| {})
    }

    fn fixture_with(z: &[f32], configure: impl FnOnce(&mut KitSet)) -> (KitRuntime, crate::view_detail::ViewCone) {
        let tiles = z.iter().enumerate().map(|(i, &z)| KitTile {
            key: (i as i32, 0), buildings: vec![], group_first: 0,
            min: [-1., z - 1.], max: [1., z + 1.],
        }).collect();
        let mut set = KitSet {
            tiles, tile_of_key: Default::default(), building_group: vec![], group_base: 0,
            groups: vec![], base_y: vec![], palette_base: 0, palette: vec![],
            palette_index: Default::default(), palette_glass: vec![], buildings: 0, excluded: 0, streets: None,
        };
        configure(&mut set);
        let arena = KitArena { vertex_capacity: 12, index_capacity: 12, object_capacity: 12, ..Default::default() };
        let rt = KitRuntime::start(Arc::new(set), std::sync::mpsc::channel().1, None, arena,
            KitRadii::default(), 1, Vec3::ZERO, false, Instant::now());
        let cone = crate::view_detail::ViewCone {
            eye: Vec3::ZERO, yaw: 0., pitch: 0., left: 0.6, right: 0.6, up: 0.6, down: 0.6,
            half_h: 0.6, t: 0., hold_s: 0., blind: false,
        };
        (rt, cone)
    }

    /// A landmark's plot opened as a house lost the landmark's own walls: in an open house only
    /// that house's shell meets a body, and it walked through the Ferry Building's desk and piers.
    #[test]
    fn a_plot_a_landmark_draws_is_no_house_to_open() {
        let (rt, _) = fixture_with(&[0.0], |set| {
            set.tile_of_key.insert((0, 0), 0);
            set.tiles[0].buildings = vec![0, 1, 2];
            set.group_base = 100;
            set.building_group = vec![100, 101, 102];
            let group = |kind| GpuLodGroup { center: [0.0; 3], radius: 10.0, ready: 0, detailed: 0, kind, level: 0 };
            set.groups = vec![group(GROUP_KIND_KIT), group(GROUP_KIND_CLAIMED), group(GROUP_KIND_KIT)];
        });
        assert_eq!(rt.set.houses_in([(0, 0), (5, 5)].into_iter()), [0, 2]);
        assert!(rt.set.a_landmark_draws(1) && !rt.set.a_landmark_draws(0));
    }

    #[test]
    fn kit_door_guard_rejects_bad_owners_even_with_a_valid_digest() {
        let mut pack = Pack {
            rung: RUNG_NEAR,
            vertices: (0..6).map(|color| Vertex { pos: [0.; 3], normal: 0, color }).collect(),
            buildings: vec![
                PackBuilding { vertex_count: 3, door_first: 1, door_count: 2, ..Default::default() },
                PackBuilding { building: 1, vertex_start: 3, vertex_count: 3, ..Default::default() },
            ],
            ..Default::default()
        };
        assert_eq!(Pack::decode(&pack.encode()).unwrap(), pack);
        for (first, count, owner) in [(2, 2, 3), (u32::MAX, 2, 3), (2, 2, 4)] {
            let mut bad = pack.clone();
            let b = &mut bad.buildings[0];
            (b.door_first, b.door_count, b.vertex_count) = (first, count, owner);
            assert!(Pack::decode(&bad.encode()).is_err());
        }
        let tile = KitTile { key: (0, 0), buildings: vec![0, 9, 1], group_first: 0, min: [0.; 2], max: [1.; 2] };
        assert!(pack.matches_tile(&tile));
        for id in [0, 7] {
            pack.buildings[1].building = id;
            assert!(!pack.matches_tile(&tile));
        }
        pack.buildings[1].building = 1;
        pack.rung = RUNG_MID;
        assert!(Pack::decode(&pack.encode()).is_err());
    }

    #[test]
    fn kit_door_guard_stages_only_source_vertices_and_retires_before_reuse() {
        let (mut rt, _) = fixture(&[-10.]);
        rt.arena.vertex_base = 100;
        let held = rt.alloc_ranges(false, [2, 0, 0]).unwrap();
        let alloc = rt.alloc_ranges(true, [6, 0, 0]).unwrap();
        let mut a = PackArrival {
            pack: Pack {
                rung: RUNG_NEAR,
                vertices: (0..6).map(|color| Vertex { pos: [0.; 3], normal: 0, color }).collect(),
                buildings: vec![PackBuilding {
                    vertex_start: 1, vertex_count: 4, door_first: 1, door_count: 2, ..Default::default()
                }],
                ..Default::default()
            },
            source: PackSource::Cooked, ms: 0., stats: Default::default(),
            vbytes: vec![], ibytes: vec![], nv: 0, ni: 0, opaque_glass_counts: vec![],
        }.into_upload();
        let spans = a.door_spans(5, rt.arena, alloc).unwrap();
        assert_eq!(spans[0].1.first, 104);
        assert_eq!(spans[0].1.closed.iter().map(|v| v.color).collect::<Vec<_>>(), [2, 3]);
        a.pack.buildings[0].vertex_count = 5;
        a.pack.buildings[0].door_first = 3; // last vertex is a synthesized corner
        assert!(a.door_spans(5, rt.arena, alloc).is_err());
        assert!(rt.doors_pending.is_empty());
        a.pack.buildings[0].vertex_count = 4;
        a.pack.buildings[0].door_first = 1;
        a.vbytes.pop();
        assert!(a.door_spans(5, rt.arena, alloc).is_err());
        assert!(rt.make_job(&mut a, 5, alloc, None).is_err());
        rt.doors_pending.insert(0, spans);
        rt.cancel_upload((0, RUNG_MID), held);
        assert!(rt.doors_pending.contains_key(&0));
        rt.cancel_upload((0, RUNG_NEAR), alloc);
        assert!(rt.doors_pending.is_empty());
        assert!(rt.alloc_ranges(true, [12; 3]).is_some());
    }

    #[test]
    fn kit_partial_upload_keeps_other_rung_or_box_and_forgets_cancelled_gaps() {
        let (mut rt, _) = fixture_with(&[-10.], |set| {
            set.group_base = 10;
            set.tiles[0].group_first = 1;
            set.tiles[0].buildings = vec![3, 0, 2, 1];
            set.building_group = vec![12, 14, 13, 11];
            set.groups = vec![GpuLodGroup {
                center: [0.; 3], radius: 1., ready: 0, detailed: 2, kind: GROUP_KIND_KIT, level: 2,
            }; 5];
        });
        let stage = |rt: &mut KitRuntime, rung, ids: &[u32]| {
            let mut pack = Pack { rung, ..Default::default() };
            for &building in ids {
                pack.buildings.push(PackBuilding {
                    building, vertex_start: pack.vertices.len() as u32, vertex_count: 3,
                    index_start: pack.indices.len() as u32, index_count: 3, ..Default::default()
                });
                pack.vertices.extend((0..3).map(|color| Vertex { pos: [0.; 3], normal: 0, color }));
                pack.indices.extend([0, 1, 2]);
            }
            let mut a = PackArrival {
                pack, source: PackSource::Cooked, ms: 0., stats: Default::default(),
                vbytes: vec![], ibytes: vec![], nv: 0, ni: 0, opaque_glass_counts: vec![],
            }.into_upload();
            let alloc = rt.alloc_ranges(rung == RUNG_NEAR, rt.upload_size(&a)).unwrap();
            let nv = a.nv;
            rt.make_job(&mut a, nv, alloc, None).unwrap();
            alloc
        };
        let ready = |rt: &KitRuntime| [0, 1, 2, 3, 4].map(|i| rt.group_ready(i));
        let cancelled = stage(&mut rt, RUNG_NEAR, &[0]);
        rt.cancel_upload((0, RUNG_NEAR), cancelled);
        assert_eq!(ready(&rt), [0; 5]);
        let full = stage(&mut rt, RUNG_NEAR, &[3, 0, 2, 1]);
        rt.set_ready(0, RUNG_NEAR, true);
        assert_eq!(ready(&rt), [0, 1, 1, 1, 1]);
        rt.set_ready(0, RUNG_NEAR, false);
        rt.free(full);
        stage(&mut rt, RUNG_MID, &[3, 0]);
        rt.set_ready(0, RUNG_MID, true);
        assert_eq!(ready(&rt), [0, 2, 2, 0, 0]);
        stage(&mut rt, RUNG_NEAR, &[3, 2]);
        assert_eq!(ready(&rt), [0, 2, 2, 0, 0]);
        rt.set_ready(0, RUNG_NEAR, true);
        assert_eq!(ready(&rt), [0, 3, 2, 1, 0]);
        rt.set_ready(0, RUNG_NEAR, false);
        assert_eq!(ready(&rt), [0, 2, 2, 0, 0]);
    }

    #[test]
    fn plan_panes_are_an_object_of_their_own_that_starts_painted_and_lets_rays_through() {
        // (`--interior-light`) an enterable house's other clear glass too, and no other building's
        let house = PackBuilding { door_count: 2, tier_a_index_count: 9, plan_pane_index_count: 6, ..Default::default() };
        let shut = PackBuilding { door_count: 0, ..house.clone() };
        assert_eq!([ray_clear(&house, true, 12), ray_clear(&house, false, 12)], [21, 6]);
        // (`--front-fittings`) a house whose leaf is a fitted item has none in its pack, and has rooms all the same
        assert_eq!([enterable(&house, &[]), enterable(&shut, &[]), enterable(&shut, &[shut.building]), enterable(&shut, &[shut.building + 1])], [true, false, true, false]);
        let b = PackBuilding { vertex_count: 3, index_count: 12, tier_a_index_count: 9, plan_pane_index_count: 6, ..Default::default() };
        let pack = Pack {
            rung: RUNG_NEAR,
            vertices: (0..3).map(|color| Vertex { pos: [0.; 3], normal: 0, color }).collect(),
            indices: [0, 1, 2].repeat(4),
            buildings: vec![b.clone()],
            ..Default::default()
        };
        assert_eq!(Pack::decode(&pack.encode()).unwrap(), pack);
        let mut bad = pack.clone();
        bad.buildings[0].plan_pane_index_count = 12;
        assert!(Pack::decode(&bad.encode()).is_err());

        let groups = [GpuLodGroup { center: [0.; 3], radius: 1., ready: 0, detailed: 2, kind: GROUP_KIND_KIT, level: 2 }];
        let (geoms, ..) = build_rt_geoms(&pack.buildings, &[0], &groups, 0, 0, 0, 0, &[], None, &[]).unwrap();
        assert_eq!(geoms[0].index_count, 6);

        let (mut rt, _) = fixture_with(&[-10.], |set| {
            set.tiles[0].buildings = vec![0];
            set.building_group = vec![0];
            set.groups = groups.to_vec();
        });
        rt.arena.object_base = 40;
        let mut a = PackArrival {
            pack, source: PackSource::Cooked, ms: 0., stats: Default::default(),
            vbytes: vec![], ibytes: vec![], nv: 0, ni: 0, opaque_glass_counts: vec![],
        }.into_upload();
        assert_eq!(rt.upload_size(&a), [3, 12, 3]);
        let alloc = rt.alloc_ranges(true, [3, 12, 3]).unwrap();
        let job = rt.make_job(&mut a, 3, alloc, None).unwrap();
        let Data::Objects(objects) = &job.finish[0].data else { panic!("the objects first") };
        assert_eq!(objects.iter().map(|o| (o.first_index, o.index_count, o.far_index_count)).collect::<Vec<_>>(), [
            (alloc.index, 3, 0),
            (alloc.index + 3, 3, 0),
            (alloc.index + 6, 6, plan_pane_word(0)),
        ]);
        assert_eq!(rt.plan_panes_pending[&0], [PlanPanes { building: 0, object: 40 + alloc.object + 2, share: 0 }]);
        rt.cancel_upload((0, RUNG_NEAR), alloc);
        assert!(rt.plan_panes_pending.is_empty());
        assert_eq!(plan_pane_word(255), 0xff02);
    }

    fn worker_pack(tile: u32, count: u32) -> WorkerPack {
        let pack = Pack {
            tile, rung: RUNG_MID,
            buildings: vec![PackBuilding { index_count: count, ..Default::default() }],
            ..Default::default()
        };
        let a = PackArrival {
            pack, source: PackSource::Cache, ms: 0., stats: CookStats::default(),
            vbytes: vec![], ibytes: vec![], nv: count, ni: count, opaque_glass_counts: vec![],
        };
        (a, Default::default(), count)
    }

    #[test]
    fn capture_wave_jobs_restore_the_live_cameras_held_tiles() {
        let (mut rt, mut shot) = fixture(&[50., -50.]);
        shot.t = 10.;
        shot.hold_s = 2.5;
        let live = crate::view_detail::ViewCone { yaw: std::f32::consts::PI, t: 300., ..shot };
        let (back_min, back_max) = rt.set.tile_box(0, &rt.tile_y);
        let (front_min, front_max) = rt.set.tile_box(1, &rt.tile_y);
        assert!(rt.hold.wanted(&live, 0, back_min, back_max));
        assert!(!shot.sees_box(back_min, back_max));
        assert!(!live.sees_box(front_min, front_max));
        let mut saved = Default::default();
        rt.exchange_view_hold(&mut saved);
        assert!(!rt.hold.wanted(&shot, 0, back_min, back_max));
        assert!(rt.hold.wanted(&shot, 1, front_min, front_max));
        rt.exchange_view_hold(&mut Default::default());
        let next = crate::view_detail::ViewCone { t: 10.1, ..live };
        assert!(!rt.hold.wanted(&next, 1, front_min, front_max));
        let long_job = crate::view_detail::ViewCone { t: 600., ..shot };
        assert!(rt.hold.wanted(&long_job, 1, front_min, front_max));
        rt.exchange_view_hold(&mut saved);
        assert!(!rt.hold.wanted(&live, 1, front_min, front_max));
        let turned = crate::view_detail::ViewCone { t: 301., ..shot };
        assert!(rt.hold.wanted(&turned, 0, back_min, back_max));
        let expired = crate::view_detail::ViewCone { t: 303., ..shot };
        assert!(!rt.hold.wanted(&expired, 0, back_min, back_max));
    }

    #[test]
    fn capture_wave_full_arena_ignores_worker_finish_order() {
        // 1 and 2 tie in view, 0 is farther, 3 is close but behind the camera.
        // 0 arriving first would leave too little space for either 1 or 2.
        for order in [[0, 1, 2], [2, 1, 0], [1, 0, 2]] {
            let (mut rt, cone) = fixture(&[-120., -10., -10., 5.]);
            let (tx, rx) = std::sync::mpsc::channel();
            rt.rx = rx;
            rt.updates = 1;
            let _guard = rt.lock_capture_admission();
            rt.wanted_scratch.extend((0..4).map(|tile| (tile, RUNG_MID)));
            assert!(rt.capture_wave(Vec3::ZERO, Some(&cone), 3));
            assert!(rt.outbox.flush(&rt.pending));
            let requests = std::mem::take(&mut *rt.pending.lock().unwrap());
            assert_eq!(requests, [(1, RUNG_MID), (2, RUNG_MID), (0, RUNG_MID)]);
            rt.in_flight.store(3, Ordering::SeqCst);
            for tile in order {
                tx.send(worker_pack(tile, [8, 7, 5][tile as usize])).unwrap();
                assert!(!rt.collect_capture_wave(Vec3::ZERO, Some(&cone)));
                assert!(rt.next_arrival(true).is_none());
                rt.in_flight.fetch_sub(1, Ordering::SeqCst);
            }
            assert!(rt.collect_capture_wave(Vec3::ZERO, Some(&cone)));
            let mut admitted = vec![];
            while let Some((a, _, _)) = rt.next_arrival(true) {
                let key = (a.pack.tile, a.pack.rung);
                let size = rt.upload_size(&a);
                let slot = match rt.admit(key.1, size, None) {
                    Some(alloc) => {
                        admitted.push((key.0, alloc.vertex));
                        Slot::Resident(alloc)
                    }
                    None => Slot::Deferred(size),
                };
                rt.slots.insert(key, slot);
            }
            assert_eq!(admitted, [(1, 0), (2, 7)]);
            assert_eq!(rt.deferred_count(), 1);
            assert!(!rt.settled(), "a wave ended but a wanted key remains");
            assert!(rt.capture_wave(Vec3::ZERO, Some(&cone), 3));
            assert!(rt.outbox.flush(&rt.pending));
            assert_eq!(*rt.pending.lock().unwrap(), [(3, RUNG_MID)]);
        }
    }

    #[test]
    fn capture_wave_unwind_restores_play_and_keeps_unread_replies() {
        let (mut rt, _) = fixture(&[-10., -20.]);
        let (tx, rx) = std::sync::mpsc::channel();
        rt.rx = rx;
        rt.updates = 1;
        tx.send(worker_pack(0, 99)).unwrap(); // cancelled before the away flush ended
        let sorted = rt.sort_capture_keys();
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = rt.lock_capture_admission();
            rt.slots.insert((0, RUNG_MID), Slot::Requested);
            tx.send(worker_pack(0, 7)).unwrap();
            assert!(rt.collect_capture_wave(Vec3::ZERO, None));
            panic!("shot abandoned");
        }));
        assert!(result.is_err());
        assert_eq!(rt.capture_order.load(Ordering::Acquire), SORT_KEYS);
        drop(sorted);
        assert_eq!(rt.capture_order.load(Ordering::Acquire), LIVE_ORDER);
        tx.send(worker_pack(1, 5)).unwrap();
        assert_eq!(rt.next_arrival(false).unwrap().0.nv, 7);
        assert_eq!(rt.next_arrival(false).unwrap().0.nv, 5);
        assert!(rt.next_arrival(false).is_none());
    }

    #[test]
    fn kit_demand_reports_pressure_without_reserving_or_waking_deferred_packs() {
        let (mut rt, _) = fixture(&[-20., -60., -100., -150., -170.]);
        let a = rt.alloc_ranges(false, [4; 3]).unwrap();
        let b = rt.alloc_ranges(false, [4; 3]).unwrap();
        rt.free(a);
        for (tile, size) in [[6, 1, 1], [1, 9, 1], [1, 1, 13], [4; 3]].into_iter().enumerate() {
            let key = (tile as u32, RUNG_MID);
            if tile != 3 { assert!(rt.admit(RUNG_MID, size, None).is_none()); }
            rt.wanted_scratch.insert(key);
            rt.slots.insert(key, Slot::Deferred(size));
        }
        rt.wanted_scratch.insert((4, RUNG_MID));
        rt.slots.insert((4, RUNG_MID), Slot::Rejected);
        let old = rt.arena_use();
        let snap = rt.demand_at(None, None, DEFAULT_KIT_RADII);
        let mid = &snap["mid"];
        assert_eq!(mid["pool"], "shared");
        assert_eq!(mid["slots"]["rejected"], 1);
        assert_eq!(mid["slots"]["deferred"], 4);
        assert_eq!(mid["pressure"], serde_json::json!({
            "oversized":1, "insufficient_free":1, "fragmentation_only":1, "fits_now":1
        }));
        assert_eq!(mid["blocked"], serde_json::json!([1,1,1]));
        assert!(mid["deferred_in_widened_cone"].is_null());
        assert_eq!(old, rt.arena_use());
        assert_eq!(rt.deferred_count(), 4);
        assert_eq!(rt.requested(), 0);
        rt.free(b);
        assert_eq!(rt.demand_at(None, None, DEFAULT_KIT_RADII)["mid"]["pressure"]["fits_now"], 3);
    }

    #[test]
    fn kit_demand_distinguishes_partial_rung_and_clip_from_worker_cone() {
        let (mut rt, cone) = fixture_with(&[-30.], |set| {
            set.group_base = 10;
            set.tiles[0].buildings = vec![3, 0, 2, 1];
            set.building_group = vec![11, 13, 12, 10];
            set.groups = [-30., -31., -68., 20.].map(|z| GpuLodGroup {
                center: [0., 0., z], radius: 1., ready: 0, detailed: 2, kind: GROUP_KIND_KIT, level: 2,
            }).to_vec();
        });
        rt.split_near(4, 4, 4);
        let mid = rt.alloc_ranges(false, [3; 3]).unwrap();
        rt.slots.insert((0, RUNG_MID), Slot::Resident(mid));
        rt.omitted_pending.insert((0, RUNG_MID), vec![1]);
        rt.set_ready(0, RUNG_MID, true);
        rt.slots.insert((0, RUNG_NEAR), Slot::Deferred([5, 2, 1]));
        rt.wanted_scratch.extend([(0, RUNG_NEAR), (0, RUNG_MID)]);
        let camera = (glam::camera::rh::proj::directx::perspective(1., 1., 1000., 0.1), Vec3::ZERO);
        let snap = rt.demand_at(Some(cone), Some(camera), DEFAULT_KIT_RADII);
        let near = &snap["near"];
        assert_eq!(near["pool"], "near");
        assert_eq!(near["pressure"]["oversized"], 1);
        assert_eq!(near["deferred_in_widened_cone"], 1);
        assert_eq!(near["deferred_groups"], serde_json::json!({
            "other_ready":1, "hlod_or_box":1, "hysteresis_band":1, "outside_clip_sphere":1
        }));
        assert_eq!(snap["samples"][1]["city_index"], 0);
        assert_eq!(snap["samples"][1]["lod_group"], 11);
        let absent = rt.demand_at(Some(cone), None, DEFAULT_KIT_RADII);
        assert_eq!(absent["near"]["unmeasured_groups"], 4);
        assert!(absent["near"]["deferred_with_clip_candidate"].is_null());
    }

    #[test]
    fn kit_demand_distinguishes_missing_preferred_from_unneeded_alternate() {
        let (mut rt, cone) = fixture_with(&[-20.], |set| {
            set.tiles[0].buildings = vec![0, 1];
            set.building_group = vec![0, 1];
            set.groups = vec![GpuLodGroup {
                center: [0., 0., -20.], radius: 1., ready: 0, detailed: 2, kind: GROUP_KIND_KIT, level: 2,
            }; 2];
        });
        rt.split_near(4, 4, 4);
        rt.slots.insert((0, RUNG_MID), Slot::Deferred([10, 2, 1]));
        rt.wanted_scratch.insert((0, RUNG_MID));
        let camera = (glam::camera::rh::proj::directx::perspective(1., 1., 1000., 0.1), Vec3::ZERO);
        let missing = rt.demand_at(Some(cone), Some(camera), DEFAULT_KIT_RADII);
        assert_eq!(missing["near"]["wanted"], 0);
        assert_eq!(missing["mid"]["deferred_groups"]["alternate_gap"], 2);

        // The tile now has its preferred rung but one building was omitted.
        let near = rt.alloc_ranges(true, [3; 3]).unwrap();
        rt.slots.insert((0, RUNG_NEAR), Slot::Resident(near));
        rt.wanted_scratch.insert((0, RUNG_NEAR));
        rt.omitted_pending.insert((0, RUNG_NEAR), vec![1]);
        rt.set_ready(0, RUNG_NEAR, true);
        let partial = rt.demand_at(Some(cone), Some(camera), DEFAULT_KIT_RADII);
        assert_eq!(partial["mid"]["deferred_groups"]["preferred_ready"], 1);
        assert_eq!(partial["mid"]["deferred_groups"]["alternate_gap"], 1);
        assert_eq!(partial["samples"][0]["lod_group"], 1);
        assert_eq!(partial["samples"].as_array().unwrap().len(), 1);
    }

    #[test]
    fn kit_demand_keeps_landmark_pack_pressure_out_of_kit_fallbacks() {
        // Landmark claims keep their cached kit groups and can even have
        // ready bits, but LEVEL_NONE selects neither a rung nor the box.
        let depths = [-20., -30., -40., -50.];
        let (mut rt, cone) = fixture_with(&depths, |set| {
            set.group_base = 10;
            for (tile, z) in depths.into_iter().enumerate() {
                let claimed = tile < 2;
                set.tiles[tile].group_first = tile as u32;
                set.tiles[tile].buildings = vec![tile as u32];
                set.building_group.push(set.group_base + tile as u32);
                set.groups.push(GpuLodGroup {
                    center: [0., 0., z], radius: 1., ready: 0, detailed: 2,
                    kind: if claimed { GROUP_KIND_CLAIMED } else { GROUP_KIND_KIT },
                    level: if claimed { LEVEL_NONE } else { 2 },
                });
            }
        });
        rt.split_near(4, 4, 4);
        for tile in 0..4 {
            rt.wanted_scratch.extend([(tile, RUNG_NEAR), (tile, RUNG_MID)]);
            rt.slots.insert((tile, RUNG_NEAR), Slot::Deferred([5, 2, 1]));
            if tile % 2 == 1 {
                let mid = rt.alloc_ranges(false, [3; 3]).unwrap();
                rt.slots.insert((tile, RUNG_MID), Slot::Resident(mid));
                rt.set_ready(tile, RUNG_MID, true);
            } else {
                rt.slots.insert((tile, RUNG_MID), Slot::Requested);
            }
        }
        let camera = (glam::camera::rh::proj::directx::perspective(1., 1., 1000., 0.1), Vec3::ZERO);
        let snap = rt.demand_at(Some(cone), Some(camera), DEFAULT_KIT_RADII);
        let near = &snap["near"];
        assert_eq!(near["slots"]["deferred"], 4);
        assert_eq!(near["deferred_sum"], serde_json::json!([20, 8, 4]));
        assert_eq!(near["deferred_in_widened_cone"], 4);
        assert_eq!(near["deferred_with_clip_candidate"], 2);
        assert_eq!(near["deferred_groups"]["hlod_or_box"], 1);
        assert_eq!(near["deferred_groups"]["other_ready"], 1);
        assert_eq!(near["unmeasured_groups"], 0);
        let samples = snap["samples"].as_array().unwrap();
        assert_eq!(samples.len(), 2);
        assert!(samples.iter().any(|s| s["lod_group"] == 12 && s["coverage"] == "hlod_or_box"));
        assert!(samples.iter().any(|s| s["lod_group"] == 13 && s["coverage"] == "other_ready"));
    }

    #[test]
    fn one_release_reserves_only_the_best_fitting_request() {
        let (mut rt, cone) = fixture(&[20., -300., -100., -50.]);
        for t in 0..3 {
            rt.slots.insert((t, RUNG_MID), Slot::Deferred([12; 3]));
        }
        // Closest but short of object slots. Failed partial fits must roll back.
        rt.slots.insert((3, RUNG_MID), Slot::Deferred([1, 1, 13]));
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], false, |_, _, _| unreachable!());
        assert_eq!(rt.requested(), 1);
        assert_eq!(rt.deferred_count(), 3);
        assert!(rt.outbox.flush(&rt.pending));
        assert_eq!(*rt.pending.lock().unwrap(), [(2, RUNG_MID)]);
        let Slot::Reserved(a) = rt.slots[&(2, RUNG_MID)] else { panic!("no reservation for the near visible tile") };
        assert!(rt.alloc_ranges(false, [1; 3]).is_none());
        assert!(rt.admit(RUNG_MID, [12; 3], Some(a)).is_some());
        // Geometry repacked for another camera cannot overrun a reservation.
        assert!(rt.admit(RUNG_MID, [12, 13, 12], Some(a)).is_none());
        assert_eq!((rt.vtx.used, rt.idx.used, rt.obj.used), (0, 0, 0));
    }

    #[test]
    fn fragmented_space_never_dispatches_an_unplaceable_pack() {
        let (mut rt, cone) = fixture(&[-20., -60., -100.]);
        let a = rt.alloc_ranges(false, [4; 3]).unwrap();
        let _b = rt.alloc_ranges(false, [4; 3]).unwrap();
        let c = rt.alloc_ranges(false, [4; 3]).unwrap();
        rt.free(a);
        rt.free(c);
        rt.slots.insert((0, RUNG_MID), Slot::Deferred([6; 3]));
        for t in [1, 2] {
            rt.slots.insert((t, RUNG_MID), Slot::Deferred([4; 3]));
        }
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], false, |_, _, _| unreachable!());
        assert_eq!(rt.requested(), 2);
        assert!(matches!(rt.slots[&(0, RUNG_MID)], Slot::Deferred(_)));
        assert_eq!((rt.vtx.used, rt.idx.used, rt.obj.used), (12, 12, 12));
    }

    #[test]
    fn one_room_lets_a_near_pack_in_over_farther_mids_and_never_over_a_nearer_one() {
        // tiles ahead, at growing distance
        let (mut rt, cone) = fixture(&[-20., -100., -200., -300., -400.]);
        rt.share_room();
        for t in [1, 2, 3, 4] {
            let a = rt.alloc_ranges(false, [3; 3]).unwrap();
            rt.slots.insert((t, RUNG_MID), Slot::Resident(a));
        }
        // the room is full; the nearest tile's near pack needs two of the four
        rt.slots.insert((0, RUNG_NEAR), Slot::Deferred([6; 3]));
        let mut put_out = vec![];
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], true, |kit, key, a| {
            put_out.push(key);
            kit.free(a);
        });
        assert_eq!(put_out, [(4, RUNG_MID), (3, RUNG_MID)], "the lowest ranked first, only as many as needed");
        assert!(matches!(rt.slots[&(0, RUNG_NEAR)], Slot::Reserved(_)));
        assert_eq!(rt.stats.packs_evicted, 2);
        // the put out ones wait, and can put out nobody nearer than themselves
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], true, |_, _, _| unreachable!());
        assert!(matches!(rt.slots[&(3, RUNG_MID)], Slot::Deferred(_)));
        // nothing is put out when the farther mids together could not hold the pack
        rt.slots.insert((4, RUNG_NEAR), Slot::Deferred([12; 3]));
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], true, |_, _, _| unreachable!());
    }

    #[test]
    fn one_room_gathers_over_frames_for_a_pack_that_needs_more_than_a_frames_evictions() {
        let (mut rt, cone) = fixture(&[-20., -100., -150., -200., -250., -300., -400.]);
        rt.share_room();
        for t in 1..7 {
            let a = rt.alloc_ranges(false, [2; 3]).unwrap();
            rt.slots.insert((t, RUNG_MID), Slot::Resident(a));
        }
        rt.slots.insert((0, RUNG_NEAR), Slot::Deferred([10; 3]));
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], true, |kit, _, a| kit.free(a));
        assert_eq!(rt.stats.packs_evicted, EVICTIONS_PER_FRAME);
        assert!(matches!(rt.slots[&(0, RUNG_NEAR)], Slot::Deferred(_)));
        // the farthest of the put out did not take the room back
        assert!((3..7).all(|t| matches!(rt.slots[&(t, RUNG_MID)], Slot::Deferred(_))));
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], true, |kit, _, a| kit.free(a));
        assert!(matches!(rt.slots[&(0, RUNG_NEAR)], Slot::Reserved(_)));
        assert_eq!(rt.stats.packs_evicted, 5);
        assert!(matches!(rt.slots[&(1, RUNG_MID)], Slot::Resident(_)), "the nearest mid stays");
    }

    #[test]
    fn reclaim_respects_the_eviction_limit_near_fallback_and_view() {
        let (mut rt, cone) = fixture(&[80., -450., 400., -100., -120.]);
        rt.split_near(6, 6, 6);
        let near = rt.alloc_ranges(true, [6; 3]).unwrap();
        rt.slots.insert((0, RUNG_NEAR), Slot::Resident(near));
        for t in 0..3 {
            let a = rt.alloc_ranges(false, [2; 3]).unwrap();
            rt.slots.insert((t, RUNG_MID), Slot::Resident(a));
        }
        for t in [3, 4] {
            rt.slots.insert((t, RUNG_MID), Slot::Deferred([2; 3]));
        }
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], false, |_, _, _| unreachable!());
        assert_eq!(rt.requested(), 0);
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], true, |kit, key, a| {
            assert_eq!(key, (2, RUNG_MID));
            kit.free(a);
        });
        assert!(matches!(rt.slots[&(0, RUNG_NEAR)], Slot::Resident(_)));
        assert!(matches!(rt.slots[&(0, RUNG_MID)], Slot::Resident(_)));
        assert!(matches!(rt.slots[&(1, RUNG_MID)], Slot::Resident(_)));
        assert!(matches!(rt.slots[&(2, RUNG_MID)], Slot::Deferred(_)));
        assert!(matches!(rt.slots[&(3, RUNG_MID)], Slot::Reserved(_)));
        assert_eq!(rt.requested(), 1);
        rt.retry_deferred(Vec3::ZERO, Some(&cone), [false, true], true, |_, _, _| unreachable!());
        assert_eq!(rt.stats.packs_evicted, 1);
    }
}

impl KitRuntime {
    /// Hysteresis timestamps belong to the camera clock that observed them.
    pub fn exchange_view_hold(&mut self, other: &mut crate::view_detail::ViewHold<u32>) {
        std::mem::swap(&mut self.hold, other);
    }

    /// (`--shared-kit-room`) instead of `split_near`: one list for both rungs.
    pub fn share_room(&mut self) {
        assert!(self.near_pool.is_none(), "one list or two, not both");
        self.shared = true;
    }

    /// (`--shared-kit-room`) Room for a waiting pack of `size` by putting out
    /// resident mid packs that are farther from the eye than it and ranked
    /// below it, the lowest ranked first. Near packs are never put out, and
    /// nothing is unless it opens a place the pack fits in.
    /// `victims`: (rank, distance, tile, ranges), lowest ranked first; a taken
    /// one leaves the list. At most `left` are taken a frame: a pack that needs
    /// more waits for the next, and `Trade::Gathering` keeps the freed room for it.
    fn trade(
        &mut self,
        rank: f32,
        distance: f32,
        size: [u32; 3],
        victims: &mut Vec<(f32, f32, u32, Alloc)>,
        left: &mut usize,
        evict: &mut impl FnMut(&mut Self, (u32, u8), Alloc),
    ) -> Trade {
        let may = |v: &(f32, f32, u32, Alloc)| v.0 > rank && v.1 > distance;
        // Nothing is put out unless it really makes room. The free ranges have to lie
        // together, so that is tried on a copy of the lists, lowest ranked first: put out
        // for a pack that then did not fit, they came back into their own places and were
        // put out again, and the city loaded them for ever at a still camera.
        let mut room = [self.vtx.clone(), self.idx.clone(), self.obj.clone()];
        let ranges = |a: &Alloc| [(a.vertex, a.vertices), (a.index, a.indices), (a.object, a.objects)];
        let mut tried = Vec::new();
        let mut at = None;
        for (k, v) in victims.iter().enumerate().filter(|(_, v)| may(v)) {
            for (list, (start, n)) in room.iter_mut().zip(ranges(&v.3)) {
                list.free(start, n);
            }
            tried.push(k);
            if let [Some(v), Some(i), Some(o)] = std::array::from_fn(|p| room[p].first_fit(size[p])) {
                at = Some([v, i, o]);
                break;
            }
        }
        let Some(at) = at else { return Trade::No };
        // only those lying in the place found
        tried.retain(|&k| ranges(&victims[k].3).iter().zip(at.iter().zip(size)).any(|(&(s, n), (&to, need))| s < to + need && to < s + n));
        // (lowest ranked first; each one taken moves the later ones down the list)
        for (taken, &k) in tried.iter().enumerate() {
            if *left == 0 {
                return Trade::Gathering;
            }
            let (_, _, tile, a) = victims.remove(k - taken);
            self.slots.insert((tile, RUNG_MID), Slot::Deferred(a.size()));
            evict(self, (tile, RUNG_MID), a);
            self.stats.packs_evicted += 1;
            *left -= 1;
            if let Some(ranges) = self.alloc_ranges(false, size) {
                return Trade::Room(ranges);
            }
        }
        // the place found was already free in part and held by none of these
        self.alloc_ranges(false, size).map_or(Trade::No, Trade::Room)
    }

    /// give the near packs (rung 0) their own part of the arena,
    /// at its end: `vertices`, `indices` and `objects` of the capacities. The
    /// mid packs (the radial layer) keep the rest, so a full near part can
    /// never keep a mid pack, and with it the stand-in, out. Call before
    /// anything is allocated.
    pub fn split_near(&mut self, vertices: u32, indices: u32, objects: u32) {
        assert!(self.vtx.used == 0 && self.idx.used == 0 && self.obj.used == 0, "split_near before the first pack");
        let a = self.arena;
        // (`--hybrid-rooms`) Buildings with >= 1 Tier A opening split into an extra `tier_a_glass_obj`,
        // so give the near pool headroom when enabled (models.rs already scales `objects` for `CITY_GLASS`).
        let o_req = if crate::hybrid_rooms::enabled() && !crate::city_glass_active() { objects.saturating_mul(2) } else { objects };
        let (v, i, o) = (vertices.min(a.vertex_capacity / 2), indices.min(a.index_capacity / 2), o_req.min(a.object_capacity / 2));
        self.vtx = RangeAlloc::new(a.vertex_capacity - v);
        self.idx = RangeAlloc::new(a.index_capacity - i);
        self.obj = RangeAlloc::new(a.object_capacity - o);
        self.near_pool = Some(NearPool {
            vtx: RangeAlloc::new(v),
            idx: RangeAlloc::new(i),
            obj: RangeAlloc::new(o),
            base: [a.vertex_capacity - v, a.index_capacity - i, a.object_capacity - o],
        });
    }

    /// the near part's capacities, if split (vertices, indices, objects).
    pub fn near_pool_capacity(&self) -> Option<[u32; 3]> {
        self.near_pool.as_ref().map(|p| [p.vtx.capacity, p.idx.capacity, p.obj.capacity])
    }

    /// Start the workers. `city_rx` delivers the planner's city (built off the
    /// render thread at load); nothing is requested until it arrives.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        set: Arc<KitSet>,
        city_rx: Receiver<Result<(Arc<KitCity>, String), String>>,
        cache_dir: Option<PathBuf>,
        arena: KitArena,
        radii: KitRadii,
        threads: usize,
        camera: Vec3,
        split_materials: bool,
        started: Instant,
    ) -> Self {
        let (tx, rx) = std::sync::mpsc::channel();
        let cluster_config = Arc::new(std::sync::OnceLock::new());
        let pending: Arc<Mutex<Vec<(u32, u8)>>> = Arc::new(Mutex::new(vec![]));
        let cam = Arc::new(Mutex::new(camera));
        let stop = Arc::new(AtomicBool::new(false));
        let in_flight = Arc::new(AtomicUsize::new(0));
        let ctx_slot: Arc<Mutex<Option<Arc<CookContext>>>> = Arc::new(Mutex::new(None));
        let view: Arc<Mutex<Option<crate::view_detail::ViewCone>>> = Arc::new(Mutex::new(None));
        let tile_y = Arc::new(set.tile_heights());
        // One thread waits for the city, then hands every worker the context.
        {
            let (ctx_slot, set, cache_dir) = (ctx_slot.clone(), set.clone(), cache_dir.clone());
            std::thread::spawn(move || {
                if let Ok(Ok((city, key))) = city_rx.recv() {
                    let key = tile_cache_key(&key);
                    *ctx_slot.lock().unwrap() = Some(Arc::new(CookContext { city, set, cache_dir, inputs_key: key }));
                }
            });
        }
        let split_glass = crate::city_glass_active();
        let mut handles = vec![];
        let capture_order = Arc::new(AtomicUsize::new(LIVE_ORDER));
        for _ in 0..threads.max(1) {
            let capture_order = capture_order.clone();
            let (tx, pending, cam, stop, in_flight, ctx_slot, set) =
                (tx.clone(), pending.clone(), cam.clone(), stop.clone(), in_flight.clone(), ctx_slot.clone(), set.clone());
            let (view, tile_y) = (view.clone(), tile_y.clone());
            let worker_split_glass = split_glass && !split_materials;
            let cluster_config = cluster_config.clone();
            handles.push(std::thread::spawn(move || {
                crate::hitch::worker_started(); // below the render thread
                while !stop.load(Ordering::Relaxed) {
                    let ctx = ctx_slot.lock().unwrap().clone();
                    let Some(ctx) = ctx else {
                        std::thread::sleep(std::time::Duration::from_millis(10));
                        continue;
                    };
                    let next = {
                        let c = *cam.lock().unwrap();
                        let v = *view.lock().unwrap();
                        let mut p = pending.lock().unwrap();
                        // in view first by screen importance, then nearest (no view: nearest, as before).
                        let best = p
                            .iter()
                            .enumerate()
                            .map(|(k, &key)| (k, set.pack_rank(key, c, v.as_ref(), &tile_y)))
                            .min_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
                        best.map(|(k, _)| {
                            in_flight.fetch_add(1, Ordering::SeqCst);
                            (p.swap_remove(k), v)
                        })
                    };
                    let Some(((tile, rung), cluster_view)) = next else {
                        std::thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    };
                    // A worker can have read the old view before taking the pending lock.
                    // The locked shot publishes its cone before dispatching any of its keys.
                    let cluster_view = if capture_order.load(Ordering::Acquire) == LOCK_ADMISSION {
                        *view.lock().unwrap()
                    } else {
                        cluster_view
                    };
                    let mut arrival = load_pack(&ctx, tile, rung);
                    crate::tower_glass::stamp_pack(&mut arrival.pack, &ctx.set);
                    if rung == RUNG_NEAR && crate::window_identity::kept() {
                        arrival.stats.glass = crate::window_identity::room_glass(&arrival.pack, &ctx.set);
                    }
                    let mut arrival = arrival.into_upload_for_glass(worker_split_glass.then_some(ctx.set.palette_glass.as_slice()));
                    let source_vertices = arrival.nv;
                    let clusters = crate::cluster_draw::kit::Upload::build(
                        &mut arrival, cluster_config.get().filter(|_| !split_materials), cluster_view.as_ref(), &ctx.set,
                    );
                    let sent = tx.send((arrival, clusters, source_vertices));
                    in_flight.fetch_sub(1, Ordering::SeqCst);
                    if sent.is_err() {
                        break;
                    }
                }
            }));
        }
        let mirror = set.groups.clone();
        let (tile_grid, tile_grid_min, tile_grid_dim) = if set.tiles.is_empty() {
            (vec![], (0, 0), (0, 0))
        } else {
            let (mut x0, mut x1) = (i32::MAX, i32::MIN);
            let (mut z0, mut z1) = (i32::MAX, i32::MIN);
            for t in &set.tiles {
                x0 = x0.min(t.key.0);
                x1 = x1.max(t.key.0);
                z0 = z0.min(t.key.1);
                z1 = z1.max(t.key.1);
            }
            let (w, h) = (x1 - x0 + 1, z1 - z0 + 1);
            if w > 0 && h > 0 && (w as i64) * (h as i64) <= 262_144 {
                let mut g = vec![u32::MAX; (w * h) as usize];
                for (idx, t) in set.tiles.iter().enumerate() {
                    let gx = (t.key.0 - x0) as usize;
                    let gz = (t.key.1 - z0) as usize;
                    g[gz * w as usize + gx] = idx as u32;
                }
                (g, (x0, z0), (w, h))
            } else {
                (vec![], (0, 0), (0, 0))
            }
        };
        Self {
            vtx: RangeAlloc::new(arena.vertex_capacity),
            idx: RangeAlloc::new(arena.index_capacity),
            obj: RangeAlloc::new(arena.object_capacity),
            set,
            arena,
            radii,
            split_materials,
            split_glass,
            slots: HashMap::new(),
            capture_order,
            capture_ready: Vec::new(),
            mirror,
            omitted_pending: HashMap::new(),
            pending,
            outbox: Default::default(),
            camera: cam,
            rx,
            cluster_config,
            cluster_pending: HashMap::new(),
            city_staged: Vec::new(),
            city_pending: HashMap::new(),
            stop,
            in_flight,
            threads: handles,
            started,
            stats: KitStats::default(),
            last_group_bytes: 0,
            updates: 0,
            view,
            tile_y,
            hold: Default::default(),
            near_out_of_view: 0,
            stale_resident: 0,
            short_logged: false,
            near_pool: None,
            shared: false,
            refill: [false; 2],
            retry_scratch: RetryScratch::default(),
            rt_pending: HashMap::new(),
            rooms_pending: HashMap::new(),
            doors: HashMap::new(),
            doors_by_tile: HashMap::new(),
            doors_pending: HashMap::new(),
            door_generation: 0,
            plan_panes: HashMap::new(),
            plan_panes_pending: HashMap::new(),
            fit_lights: HashMap::new(),
            fit_lights_pending: HashMap::new(),
            fit_light_generation: 0,
            ctx_slot: ctx_slot.clone(),
            walls: Default::default(),
            wanted_scratch: HashSet::new(),
            gone_scratch: HashSet::new(),
            evict_zeros: vec![],
            tile_grid,
            tile_grid_min,
            tile_grid_dim,
        }
    }

    /// readiness bits of a kit group (relative to the kit groups):
    /// bit 0 the near pack is resident, bit 1 the mid pack (the GPU's copy).
    pub fn group_ready(&self, rel: usize) -> u32 {
        self.mirror.get(rel).map(|g| g.ready).unwrap_or(0)
    }

    /// every tile's height range (for a caller's view tests).
    pub fn tile_heights(&self) -> &[[f32; 2]] {
        &self.tile_y
    }

    // A shared arena uses the mid pool for both rungs.
    fn pool_of(split: bool, rung: u8) -> usize {
        usize::from(!split || rung != RUNG_NEAR)
    }

    fn order_scope(&self, mode: usize) -> CaptureOrder {
        CaptureOrder {
            order: self.capture_order.clone(),
            previous: self.capture_order.swap(mode, Ordering::AcqRel),
        }
    }

    /// Break equal-priority request and eviction ties throughout a synced capture.
    pub fn sort_capture_keys(&self) -> CaptureOrder {
        self.order_scope(SORT_KEYS)
    }

    /// Enter only after the away-camera flush has emptied both arenas and workers.
    pub fn lock_capture_admission(&mut self) -> CaptureOrder {
        assert!(self.slots.is_empty() && self.settled());
        // A cancelled worker can send between the flush's last try_recv and
        // its idle check. Never let this reply satisfy a new shot's same key.
        for (arrival, _, _) in self.rx.try_iter() {
            self.stats.packs_dropped_unneeded += 1;
            crate::upload::bury(Box::new(arrival));
        }
        self.order_scope(LOCK_ADMISSION)
    }

    // The shot starts empty. Give the workers one wave of the best missing
    // requests at a time. Only retry after all first admissions and uploads,
    // so a trade cannot depend on which upload happened to finish this pump.
    fn capture_wave(&mut self, cam: Vec3, cone: Option<&crate::view_detail::ViewCone>, limit: usize) -> bool {
        if self.slots.values().any(|s| matches!(s, Slot::Requested | Slot::Reserved(_) | Slot::Uploading(_))) {
            return true;
        }
        let mut missing: Vec<_> = self.wanted_scratch.iter().copied()
            .filter(|k| !self.slots.contains_key(k))
            .map(|k| (self.set.pack_rank(k, cam, cone, &self.tile_y), k))
            .collect();
        if missing.is_empty() {
            return false;
        }
        missing.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        for (_, key) in missing.into_iter().take(limit) {
            self.slots.insert(key, Slot::Requested);
            self.outbox.request(key);
        }
        true
    }

    fn workers_idle(&self) -> bool {
        self.outbox.is_empty()
            && self.pending.lock().unwrap().is_empty()
            && self.in_flight.load(Ordering::SeqCst) == 0
    }

    fn collect_capture_wave(&mut self, cam: Vec3, cone: Option<&crate::view_detail::ViewCone>) -> bool {
        // Workers increment under the pending lock and send before decrementing.
        // Never block on a reply: the normal settle timeout still applies.
        if !self.workers_idle() {
            return false;
        }
        self.capture_ready.extend(self.rx.try_iter());
        let priority = |(a, _, _): &WorkerPack| {
            let key = (a.pack.tile, a.pack.rung);
            (self.set.pack_rank(key, cam, cone, &self.tile_y), key)
        };
        // Pop the most important first, breaking exact ties by tile and rung.
        self.capture_ready.sort_unstable_by(|a, b| {
            let (a, ka) = priority(a);
            let (b, kb) = priority(b);
            b.total_cmp(&a).then(kb.cmp(&ka))
        });
        true
    }

    fn next_arrival(&mut self, locked: bool) -> Option<WorkerPack> {
        self.capture_ready.pop().or_else(|| if locked { None } else { self.rx.try_recv().ok() })
    }

    /// The packs this camera wants (`wanted_scratch`); no GPU, no workers.
    fn want(&mut self, cam: Vec3, cone: Option<&crate::view_detail::ViewCone>, r: KitRadii, old_mid_drop: f32) -> [bool; 2] {
        self.near_out_of_view = 0;
        // While a pack waits, that part of the arena is under pressure:
        // near packs out of view are not held, and mid packs
        // past their load radius are not kept.
        let split = self.near_pool.is_some();
        let (mut pressure, mut short) = ([false; 2], [false; 2]);
        for (k, s) in &self.slots {
            if matches!(s, Slot::Deferred(_)) {
                let pool = Self::pool_of(split, k.1);
                pressure[pool] = true;
                short[pool] = short[pool] || cone.as_ref().is_some_and(|c| {
                    let (mn, mx) = self.set.tile_box(k.0 as usize, &self.tile_y);
                    c.sees_box(mn, mx)
                });
            }
        }
        let reach = (r.mid_drop as f64 / KIT_TILE_M).ceil() as i32 + 1;
        let (cx, cz) = tile_key(cam.x as f64, cam.z as f64);
        self.wanted_scratch.clear();
        let use_grid = !self.tile_grid.is_empty();
        let (gx0, gz0) = self.tile_grid_min;
        let (gw, gh) = self.tile_grid_dim;
        let tz_lo = if use_grid { (cz - reach).max(gz0) } else { cz - reach };
        let tz_hi = if use_grid { (cz + reach).min(gz0 + gh - 1) } else { cz + reach };
        let tx_lo = if use_grid { (cx - reach).max(gx0) } else { cx - reach };
        let tx_hi = if use_grid { (cx + reach).min(gx0 + gw - 1) } else { cx + reach };
        for tz in tz_lo..=tz_hi {
            let row = if use_grid { ((tz - gz0) * gw) as usize } else { 0 };
            for tx in tx_lo..=tx_hi {
                let t = if use_grid {
                    let v = self.tile_grid[row + (tx - gx0) as usize];
                    if v == u32::MAX {
                        continue;
                    }
                    v
                } else {
                    let Some(&v) = self.set.tile_of_key.get(&(tx, tz)) else { continue };
                    v
                };
                let d = self.set.tile_distance(t as usize, cam);
                if d > r.mid_drop {
                    continue;
                }
                for (rung, load, drop) in [(RUNG_NEAR, r.near_load, r.near_drop), (RUNG_MID, r.mid_load, r.mid_drop)] {
                    let pool = Self::pool_of(split, rung);
                    let under = pressure[pool];
                    if d <= load || (d <= drop && !(under && rung == RUNG_MID) && self.slots.contains_key(&(t, rung))) {
                        // Past the old distance a mid pack too is wanted only in view: turning toward
                        // it shows its cell of the far layer until it is in.
                        if let (true, Some(c)) = (rung == RUNG_NEAR || d > old_mid_drop, cone) {
                            let (mn, mx) = self.set.tile_box(t as usize, &self.tile_y);
                            let held = self.hold.wanted(c, t, mn, mx);
                            let deferred = matches!(self.slots.get(&(t, rung)), Some(Slot::Deferred(_)));
                            if !view_wants(held, short[pool], c.sees_box(mn, mx), deferred) {
                                self.near_out_of_view += usize::from(rung == RUNG_NEAR);
                                continue;
                            }
                        }
                        self.wanted_scratch.insert((t, rung));
                    }
                }
            }
        }
        if let Some(c) = cone {
            self.hold.prune(c);
        }
        pressure
    }

    /// The slots no longer wanted (resident ones at most `EVICTIONS_PER_FRAME`, the rest
    /// stay drawn one more frame), and how many resident ones are stale.
    fn unwanted(&mut self, order: usize) -> (Vec<(u32, u8)>, usize) {
        let mut evictable = 0;
        let mut gone = Vec::new();
        let stale = self.slots.keys().filter(|k| !self.wanted_scratch.contains(*k)).copied();
        visit_pack_keys(stale, order != LIVE_ORDER, |k| {
            if matches!(self.slots[&k], Slot::Resident(_)) {
                evictable += 1;
                if evictable > EVICTIONS_PER_FRAME {
                    return;
                }
            }
            gone.push(k);
        });
        self.stale_resident = evictable;
        (gone, evictable)
    }

    /// Requests and evictions for the camera, then arrivals into upload jobs.
    /// Per-tile work only (the tiles around the camera).
    pub fn update(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, uploads: &mut UploadQueue, cam: Vec3) {
        self.updates += 1;
        if let Some(config) = renderer.cluster_draw.as_ref().and_then(|c| c.kit_config.as_ref()) {
            self.cluster_config.get_or_init(|| config.clone());
        }
        crate::hitch::try_set(&self.camera, cam); // never wait for a worker's lock
        // the mid packs stay radial; a near pack is wanted only while
        // its tile is in the widened view (or was, within the hold).
        let cone = renderer.view_cone();
        let order = self.capture_order.load(Ordering::Acquire);
        let locked = order == LOCK_ADMISSION;
        if locked {
            *self.view.lock().unwrap() = cone;
        } else {
            crate::hitch::try_set(&self.view, cone);
        }
        // (`--lens-detail`) the bands the level pass draws with stand `out` metres farther
        // out; the load and drop margins stay.
        let far = renderer.reach.now();
        let (old, out) = (self.radii, [0, 2].map(|k| crate::lens_detail::farther(renderer.kit_radii[k], far)));
        let r = KitRadii { near_load: old.near_load + out[0], near_drop: old.near_drop + out[0], mid_load: old.mid_load + out[1], mid_drop: old.mid_drop + out[1] };
        let pressure = self.want(cam, cone.as_ref(), r, old.mid_drop);
        let split = self.near_pool.is_some();
        // Evict and cancel what is no longer wanted (resident packs: at most
        // EVICTIONS_PER_FRAME a frame, the rest stay drawn one more frame).
        let (gone, evictable) = self.unwanted(order);
        if !gone.is_empty() {
            self.gone_scratch.clear();
            self.gone_scratch.extend(gone.iter().copied());
            for k in &self.gone_scratch {
                self.outbox.cancel(*k); // applied without waiting for the workers' lock
            }
            let gone_ref = &self.gone_scratch;
            uploads.cancel(|tag| {
                if tag & TAG_KIT == 0 {
                    return true;
                }
                !gone_ref.contains(&(((tag >> 8) & 0xffff_ffff) as u32, (tag & 0xff) as u8))
            });
            for k in gone {
                match self.slots.remove(&k) {
                    Some(Slot::Resident(a)) => {
                        self.evict(renderer, queue, k, a);
                        self.stats.packs_evicted += 1;
                    }
                    Some(Slot::Reserved(a)) => self.free(a),
                    Some(Slot::Uploading(a)) => {
                        self.cancel_upload(k, a);
                        self.stats.packs_dropped_unneeded += 1;
                    }
                    _ => {}
                }
            }
        }
        // A turn can expose a waiting mid pack even when nothing leaves
        // the load radius. Revisit those cases every eight frames.
        if !locked || !self.capture_wave(cam, cone.as_ref(), self.threads.len()) {
            let mut refill = std::mem::take(&mut self.refill);
            if (split || self.shared) && cone.is_some() && self.updates.is_multiple_of(8) {
                refill[1] = true;
            }
            if (pressure[0] && refill[0]) || (pressure[1] && refill[1]) {
                self.retry_deferred(cam, cone.as_ref(), refill, evictable < EVICTIONS_PER_FRAME, |kit, k, a| {
                    kit.evict(renderer, queue, k, a);
                });
            }
        }
        if !locked {
            visit_pack_keys(self.wanted_scratch.iter().copied(), order == SORT_KEYS, |k| {
                if !self.slots.contains_key(&k) {
                    self.slots.insert(k, Slot::Requested);
                    self.outbox.request(k); // hitch
                }
            });
        }
        self.outbox.flush(&self.pending); // try_lock only
        if !self.short_logged && self.settled() {
            let waiting = self.slots.values().filter(|s| matches!(s, Slot::Deferred(_))).count();
            if waiting > 0 {
                self.short_logged = true;
                eprintln!("kit: the arena holds less than the view wants: {waiting} packs wait and are drawn coarser");
            }
        }
        if locked && !self.collect_capture_wave(cam, cone.as_ref()) {
            return;
        }
        // Arrivals: allocate and queue the upload.
        while let Some((mut a, mut candidates, source_vertices)) = self.next_arrival(locked) {
            crate::hitch::count(crate::hitch::Event::Arrival, 1); // hitch
            self.stats.worker_ms += a.ms;
            match a.source {
                PackSource::Cache => self.stats.packs_from_cache += 1,
                PackSource::Cooked => {
                    self.stats.packs_cooked += 1;
                    self.stats.cooked_buildings += a.stats.buildings;
                    self.stats.unplanned += a.stats.unplanned;
                    for (k, v) in &a.stats.unknown_materials {
                        *self.stats.unknown_materials.entry(k.clone()).or_default() += v;
                    }
                }
            }
            if self.stats.city_ready_at_ms.is_none() {
                self.stats.city_ready_at_ms = Some(self.started.elapsed().as_secs_f64() * 1e3);
            }
            let key = (a.pack.tile, a.pack.rung);
            let reserved = match self.slots.get(&key) {
                Some(Slot::Requested) => None,
                Some(Slot::Reserved(ranges)) => Some(*ranges),
                _ => {
                    self.stats.packs_dropped_unneeded += 1;
                    crate::upload::bury(Box::new(a)); // a whole pack (MBs) is not freed on the render thread
                    continue;
                }
            };
            let mut size = self.upload_size(&a);
            let mut ranges = self.admit(key.1, size, reserved);
            // A replacement must never turn a fitting source pack into
            // a permanent deferral. admit already returned any reservation.
            if ranges.is_none() && candidates.discard_corners(&mut a) {
                size = self.upload_size(&a);
                ranges = self.admit(key.1, size, None);
            }
            match ranges {
                Some(alloc) => {
                    self.city_staged = std::mem::take(&mut candidates.city);
                    let job = match self.make_job(&mut a, source_vertices, alloc, renderer.rt_scene()) {
                        Ok(job) => job,
                        Err(e) => {
                            eprintln!("kit {key:?}: upload rejected ({e})");
                            self.cancel_upload(key, alloc);
                            self.slots.insert(key, Slot::Rejected);
                            crate::upload::bury(Box::new(a));
                            continue;
                        }
                    };
                    self.slots.insert(key, Slot::Uploading(alloc));
                    if !candidates.is_empty() {
                        self.cluster_pending.insert(key, candidates);
                    }
                    uploads.push(job);
                }
                None => {
                    self.slots.insert(key, Slot::Deferred(size));
                    self.refill[Self::pool_of(split, key.1)] = true;
                    self.stats.packs_skipped_arena_full += 1;
                    self.stats.packs_deferred += 1;
                }
            }
            crate::upload::bury(Box::new(a)); // the pack's buildings (and the bytes of a skipped one) freed off this thread
        }
    }

    /// Refill in the workers' view order. Reserve contiguous ranges before
    /// asking a worker to read a pack again: one release must not wake every
    /// blocked pack, and later arrivals cannot claim the same free space.
    fn retry_deferred(
        &mut self,
        cam: Vec3,
        cone: Option<&crate::view_detail::ViewCone>,
        refill: [bool; 2],
        can_evict: bool,
        mut evict: impl FnMut(&mut Self, (u32, u8), Alloc),
    ) {
        let split = self.near_pool.is_some();
        let mut scratch = std::mem::take(&mut self.retry_scratch);
        let view = cone.filter(|_| split && refill[1] && can_evict);
        let shared = self.shared;
        let mut victims: Vec<(f32, f32, u32, Alloc)> = Vec::new();
        let mut trades = if shared && can_evict { EVICTIONS_PER_FRAME } else { 0 };
        // Test each resident against the widened view once per refill, never
        // once per waiting tile. Keep the near zone's fallback in every direction.
        for (&key, slot) in &self.slots {
            let (tile, rung) = key;
            if let Slot::Deferred(size) = slot {
                if refill[Self::pool_of(split, rung)] {
                    scratch.waiting.push((self.set.pack_rank(key, cam, cone, &self.tile_y), key, *size));
                }
            } else if let (Some(c), RUNG_MID, Slot::Resident(a)) = (view, rung, slot) {
                let d = self.set.tile_distance(tile as usize, cam);
                let (mn, mx) = self.set.tile_box(tile as usize, &self.tile_y);
                if d > self.radii.near_drop && !c.sees_box(mn, mx) {
                    scratch.offscreen.push((d, tile, *a));
                }
            } else if let (true, RUNG_MID, Slot::Resident(a)) = (trades > 0, rung, slot) {
                victims.push((self.set.pack_rank(key, cam, cone, &self.tile_y), self.set.tile_distance(tile as usize, cam), tile, *a));
            }
        }
        scratch.waiting.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        scratch.offscreen.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        victims.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.2.cmp(&b.2)));
        let mut permits = if self.capture_order.load(Ordering::Acquire) == LOCK_ADMISSION { self.threads.len() } else { usize::MAX };
        for (rank, key, size) in scratch.waiting.drain(..) {
            if permits == 0 {
                self.refill = [true; 2];
                break;
            }
            let mut alloc = self.alloc_ranges(key.1 == RUNG_NEAR, size);
            // At most one trade within the frame's eviction cap. The farther
            // pack alone must supply all three ranges, even with fragmentation.
            if alloc.is_none() && key.1 == RUNG_MID && !scratch.offscreen.is_empty() && let Some(c) = view {
                let (mn, mx) = self.set.tile_box(key.0 as usize, &self.tile_y);
                if !c.sees_box(mn, mx) {
                    continue;
                }
                let d = self.set.tile_distance(key.0 as usize, cam);
                if let Some(&(_, t, a)) = scratch.offscreen.iter().find(|(dist, _, a)| {
                    *dist > d && size.iter().zip(a.size()).all(|(&need, have)| need <= have)
                }) {
                    self.slots.insert((t, RUNG_MID), Slot::Deferred(a.size()));
                    evict(self, (t, RUNG_MID), a);
                    self.stats.packs_evicted += 1;
                    scratch.offscreen.clear();
                    alloc = self.alloc_ranges(false, size);
                }
            }
            if alloc.is_none() && trades > 0 {
                let distance = self.set.tile_distance(key.0 as usize, cam);
                match self.trade(rank, distance, size, &mut victims, &mut trades, &mut evict) {
                    Trade::Room(ranges) => alloc = Some(ranges),
                    // no pack ranked below it may take what it is gathering
                    Trade::Gathering => {
                        self.refill = [true; 2];
                        break;
                    }
                    Trade::No => {}
                }
            }
            if let Some(ranges) = alloc {
                permits -= 1;
                self.slots.insert(key, Slot::Reserved(ranges));
                self.outbox.request(key);
            }
        }
        scratch.offscreen.clear();
        self.retry_scratch = scratch;
    }

    fn admit(&mut self, rung: u8, size: [u32; 3], reserved: Option<Alloc>) -> Option<Alloc> {
        if let Some(a) = reserved {
            if a.size() == size {
                return Some(a);
            }
            // The worker can repack geometry against a different camera.
            self.free(a);
        }
        self.alloc_ranges(rung == RUNG_NEAR, size)
    }

    fn cancel_upload(&mut self, key: (u32, u8), a: Alloc) {
        self.omitted_pending.remove(&key);
        self.rt_pending.remove(&key);
        self.cluster_pending.remove(&key);
        self.city_pending.remove(&key);
        if key.1 == RUNG_NEAR {
            self.rooms_pending.remove(&key.0);
            self.doors_pending.remove(&key.0);
            self.plan_panes_pending.remove(&key.0);
            self.fit_lights_pending.remove(&key.0);
        }
        self.free(a);
    }

    fn free(&mut self, a: Alloc) {
        // back to the part it came from; a deferred pack may now fit.
        match (&mut self.near_pool, a.near_pool) {
            (Some(p), true) => {
                p.vtx.free(a.vertex - p.base[0], a.vertices);
                p.idx.free(a.index - p.base[1], a.indices);
                p.obj.free(a.object - p.base[2], a.objects);
                self.refill[0] = true;
            }
            _ => {
                self.vtx.free(a.vertex, a.vertices);
                self.idx.free(a.index, a.indices);
                self.obj.free(a.object, a.objects);
                self.refill[1] = true;
            }
        }
    }

    /// vertex, index and object ranges (from the arena's start)
    /// from the pack's part of the arena, or None when it is full.
    fn alloc_ranges(&mut self, near: bool, [nv, ni, no]: [u32; 3]) -> Option<Alloc> {
        let (vtx, idx, obj, base, pooled) = match (&mut self.near_pool, near) {
            (Some(p), true) => (&mut p.vtx, &mut p.idx, &mut p.obj, p.base, true),
            _ => (&mut self.vtx, &mut self.idx, &mut self.obj, [0; 3], false),
        };
        let v = vtx.alloc(nv)?;
        let Some(i) = idx.alloc(ni) else {
            vtx.free(v, nv);
            return None;
        };
        let Some(o) = obj.alloc(no) else {
            vtx.free(v, nv);
            idx.free(i, ni);
            return None;
        };
        Some(Alloc {
            vertex: v + base[0], vertices: nv, index: i + base[1], indices: ni,
            object: o + base[2], objects: no, near_pool: pooled,
        })
    }

    fn upload_size(&self, a: &PackArrival) -> [u32; 3] {
        let building_objs = |(bi, b): (usize, &PackBuilding)| -> u32 {
            let opaque_count = b.index_count.saturating_sub(b.tier_a_index_count);
            let tier_a = b.clear_objects();
            if self.split_materials {
                b.splits.len() as u32 + tier_a
            } else if let Some(&gc) = a.opaque_glass_counts.get(bi) {
                u32::from(opaque_count > gc) + u32::from(gc > 0) + tier_a
            } else {
                u32::from(opaque_count > 0) + tier_a
            }
        };
        let objects_needed: u32 = a.pack.buildings.iter().enumerate().map(building_objs).sum::<u32>() + a.stats.fits.len() as u32;
        [a.nv, a.ni, objects_needed]
    }

    fn make_job(&mut self, a: &mut PackArrival, source_vertices: u32, alloc: Alloc, ray_scene: Option<&crate::rt_scene::RtScene>) -> Result<Job, String> {
        let pack = &a.pack;
        let Alloc { vertex: v, index: i, object: o, objects: objects_needed, .. } = alloc;
        let spans = a.door_spans(source_vertices, self.arena, alloc)?;
        if !spans.is_empty() {
            if self.set.tiles.get(pack.tile as usize).is_none_or(|tile| !pack.matches_tile(tile)) {
                return Err("door outside owning tile".into());
            }
            self.doors_pending.insert(pack.tile, spans);
        }
        let ar = self.arena;
        let role = if pack.rung == RUNG_NEAR { LOD_KIT_NEAR } else { LOD_KIT_MID };
        let mut objects = Vec::with_capacity(objects_needed as usize);
        let tile = &self.set.tiles[pack.tile as usize];
        let mut next = tile.group_first;
        let mut omitted = Vec::new();
        let mut plan_panes = Vec::new();
        for (bi, b) in pack.buildings.iter().enumerate() {
            let before = objects.len();
            let group = self.set.building_group[b.building as usize];
            let base_vertex = (ar.vertex_base + v + b.vertex_start) as i32;
            let foot = a.stats.foot.get(bi).copied().unwrap_or(0);
            let mk = |first: u32, count: u32, mn: [f32; 3], mx: [f32; 3], blend: bool, glass: bool| {
                let mut ob = GpuObject::new(ObjectKind::Kit, mn, mx, ar.index_base + i + first, count, base_vertex);
                if blend {
                    ob.kind |= crate::scene::BLEND_BIT;
                } else {
                    debug_assert!(foot == 0 || role == LOD_KIT_NEAR);
                    ob.far_first_index = foot; // (`--one-foot-dirt`) the word is for the shader: no cull draws from it on this role
                }
                if glass {
                    // Routed to `CITY_GLASS` by `cull.wgsl::city_class` when `params.occ.w & 4 != 0`.
                    ob.far_index_count = GLASS_PART_MARK;
                }
                ob.material = self.set.palette_base;
                ob.lod_group = group;
                ob.lod_role = role;
                ob
            };
            let opaque_count = b.index_count.saturating_sub(b.tier_a_index_count);
            if self.split_materials {
                for &(s, c, pal) in &b.splits {
                    let is_g = self.split_glass && self.set.palette_glass.get(pal as usize).copied().unwrap_or(false);
                    objects.push(mk(s, c, b.min, b.max, false, is_g));
                }
            } else if let Some(&gc) = a.opaque_glass_counts.get(bi) {
                let non_glass = opaque_count.saturating_sub(gc);
                if non_glass > 0 {
                    objects.push(mk(b.index_start, non_glass, b.min, b.max, false, false));
                }
                if gc > 0 {
                    objects.push(mk(b.index_start + non_glass, gc, b.min, b.max, false, true));
                }
            } else if opaque_count > 0 {
                objects.push(mk(b.index_start, opaque_count, b.min, b.max, false, false));
            }
            let other_clear = b.tier_a_index_count.saturating_sub(b.plan_pane_index_count);
            if other_clear > 0 {
                objects.push(mk(b.index_start + opaque_count, other_clear, b.tier_a_min, b.tier_a_max, true, false));
            }
            if b.plan_pane_index_count > 0 {
                plan_panes.push(PlanPanes { building: b.building, object: ar.object_base + o + objects.len() as u32, share: 0 });
                let mut ob = mk(b.index_start + opaque_count + other_clear, b.plan_pane_index_count, b.tier_a_min, b.tier_a_max, true, false);
                ob.far_index_count = plan_pane_word(0);
                objects.push(ob);
            }
            // The cook and checked cache preserve tile order. Gaps, including
            // buildings with no drawable split, still need their previous LOD.
            if objects[before..].iter().any(|o| o.index_count >= 3) {
                let relative = group - self.set.group_base;
                omitted.extend(next..relative);
                next = relative + 1;
            }
        }
        if !plan_panes.is_empty() {
            self.plan_panes_pending.insert(pack.tile, plan_panes);
        }
        // (`--front-fittings`) the items: model objects on their building's near role
        for f in &a.stats.fits {
            let mut ob = GpuObject::new(ObjectKind::Model, f.min, f.max, ar.index_base + i + f.index_start, f.index_count, (ar.vertex_base + v + f.vertex_start) as i32);
            if f.blend {
                ob.kind |= crate::scene::BLEND_BIT;
            }
            ob.material = f.material;
            ob.lod_group = self.set.building_group[f.building as usize];
            ob.lod_role = role;
            objects.push(ob);
        }
        omitted.extend(next..tile.group_first + tile.buildings.len() as u32);
        if !omitted.is_empty() {
            self.omitted_pending.insert((pack.tile, pack.rung), omitted);
        }
        if let Some(scene) = ray_scene {
            let fitted_leaves: Vec<u32> = a.stats.fits.iter().filter(|f| f.swings).map(|f| f.building).collect();
            // (`--rt-gi`) one geometry per active (non-claimed) building, its FULL contiguous range
            // in the arena (opaque + Tier A outward glass panes) so opposing windows stay solid in
            // RT reflections while claimed landmarks (Conservatory, Windmills, Ferry Building,
            // 21 Beaver St, Bay Market) never inject invisible phantom kit shells into RT shadows.
            if let Some(mut entry) = build_rt_geoms(
                &pack.buildings,
                &self.set.building_group,
                &self.set.groups,
                self.set.group_base,
                ar.vertex_base + v,
                ar.index_base + i,
                self.set.palette_base,
                if self.split_materials { &[] } else { &a.opaque_glass_counts },
                self.split_materials.then_some(self.set.palette_glass.as_slice()),
                &fitted_leaves,
            ) {
                // (`--front-fittings`) the items are traced with their tile
                entry.0.extend(a.stats.fits.iter().filter(|f| !f.blend).map(|f| crate::rt_scene::RtGeom {
                    base_vertex: ar.vertex_base + v + f.vertex_start,
                    vertex_count: f.vertex_count,
                    first_index: ar.index_base + i + f.index_start,
                    index_count: f.index_count,
                    material: f.material,
                    kind: ObjectKind::Model as u32,
                }));
                for f in a.stats.fits.iter().filter(|f| !f.blend) {
                    entry.1 = entry.1.min(Vec3::from(f.min));
                    entry.2 = entry.2.max(Vec3::from(f.max));
                }
                // (`--mirrored-windows`) which building each geometry is
                let near = pack.rung == RUNG_NEAR;
                scene.set_windows(crate::rt_scene::RtKey::Kit(pack.tile, pack.rung), pack.buildings.iter().map(|b| {
                    let group = self.set.building_group.get(b.building as usize).copied().unwrap_or(NO_GROUP);
                    ((ar.vertex_base + v + b.vertex_start, ar.index_base + i + b.index_start), crate::mirrored_windows::row(group, b.age[2], near))
                }).collect());
                // The pack already owns the exact upload buffers. The plan
                // follows the same pending/resident/cancellation boundary.
                let plan = if scene.lumen_surface_cache_active() {
                    bytemuck::try_cast_slice(&a.vbytes).ok()
                        .zip(bytemuck::try_cast_slice(&a.ibytes).ok())
                        .and_then(|(vertices, indices)| {
                            let source = crate::rt_gi::lumen::scene::source::Source {
                                vertices, indices, vertex_at: ar.vertex_base + v, index_at: ar.index_base + i,
                            };
                            scene.prepare_cards(crate::rt_scene::RtKey::Kit(pack.tile, pack.rung),
                                &entry.0, entry.1, entry.2, source)
                        })
                } else { None };
                self.rt_pending.insert((pack.tile, pack.rung), (entry, plan));
            }
        }
        if pack.rung == RUNG_NEAR && !a.stats.lights.is_empty() {
            self.fit_lights_pending.insert(pack.tile, a.stats.lights.clone());
        }
        let tile_id = pack.tile;
        let rung_id = pack.rung;
        if rung_id == RUNG_NEAR && !a.pack.rooms.is_empty() {
            // Re-filter against live `GROUP_KIND_CLAIMED` even when loaded from disk cache so
            // dynamic landmark claims (`--supermarket`, `--beaver-house`, skyline towers) never
            // register phantom Tier A rooms.
            let raw_rooms = std::mem::take(&mut a.pack.rooms);
            let mut active_rooms = Vec::with_capacity(raw_rooms.len());
            let mut active_glass = vec![];
            for b in &a.pack.buildings {
                if b.room_count == 0 {
                    continue;
                }
                if self.set.a_landmark_draws(b.building) {
                    continue;
                }
                let s = b.room_start as usize;
                let e = (s + b.room_count as usize).min(raw_rooms.len());
                if s < e {
                    active_rooms.extend_from_slice(&raw_rooms[s..e]);
                    active_glass.extend_from_slice(a.stats.glass.get(s..e).unwrap_or_default());
                }
            }
            if !active_rooms.is_empty() {
                self.rooms_pending.insert(tile_id, (active_rooms, active_glass));
            }
        }
        let pack = &a.pack;
        let vsize = std::mem::size_of::<Vertex>() as u64;
        let osize = std::mem::size_of::<GpuObject>() as u64;
        // the buildings' appearance, one contiguous write over the tile's groups.
        let gs: Vec<u32> = pack.buildings.iter().map(|b| self.set.building_group[b.building as usize]).collect();
        let ranges = std::mem::take(&mut self.city_staged);
        if !ranges.is_empty() {
            self.city_pending.insert((pack.tile, pack.rung), crate::city_clusters::place(ranges, &objects, ar.index_base + i, ar.object_base + o));
        }
        let mut finals = vec![Write { target: Target::Object, offset: (ar.object_base + o) as u64 * osize, data: Data::Objects(objects) }];
        if let (Some(&g0), Some(&g1)) = (gs.iter().min(), gs.iter().max()) {
            let mut ages = vec![[0f32, 0.0, 0.0, (512 * 1024 + 512) as f32]; (g1 - g0 + 1) as usize];
            for (b, g) in pack.buildings.iter().zip(&gs) {
                ages[(g - g0) as usize] = b.age;
            }
            self.walls.uploads(pack.tile, g0, &ages, gs.iter().copied().zip(pack.buildings.iter().map(|b| b.building)));
            finals.push(Write { target: Target::Age, offset: g0 as u64 * 16, data: Data::Bytes(bytemuck::cast_slice(&ages).to_vec()) });
        }
        Ok(Job::new(
            tag_of(pack.tile, pack.rung),
            vec![
                Write { target: Target::Vertex, offset: (ar.vertex_base + v) as u64 * vsize, data: Data::Bytes(std::mem::take(&mut a.vbytes)) },
                Write { target: Target::Index, offset: (ar.index_base + i) as u64 * 4, data: Data::Bytes(std::mem::take(&mut a.ibytes)) },
            ],
            finals,
        ))
    }

    /// Write the tile's groups from the mirror (ready bits changed).
    fn write_groups(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, tile: u32) {
        let t = &self.set.tiles[tile as usize];
        let first = t.group_first as usize;
        let n = t.buildings.len();
        let data = bytemuck::cast_slice(&self.mirror[first..first + n]);
        let at = (self.set.group_base as u64 + first as u64) * std::mem::size_of::<GpuLodGroup>() as u64;
        renderer.write(queue, Target::Group, at, data);
        self.last_group_bytes += data.len() as u64;
        self.stats.group_bytes_written += data.len() as u64;
    }

    fn set_ready(&mut self, tile: u32, rung: u8, on: bool) {
        let bit = if rung == RUNG_NEAR { 1 } else { 2 };
        let t = &self.set.tiles[tile as usize];
        for k in 0..t.buildings.len() {
            let g = &mut self.mirror[t.group_first as usize + k];
            if on {
                g.ready |= bit;
            } else {
                g.ready &= !bit;
            }
        }
        // Correct the mirror before the single group write. Never clear the
        // other rung when one pack omitted a building.
        if on && let Some(omitted) = self.omitted_pending.remove(&(tile, rung)) {
            for index in omitted {
                self.mirror[index as usize].ready &= !bit;
            }
        }
    }

    fn evict(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, key: (u32, u8), a: Alloc) {
        crate::hitch::count(crate::hitch::Event::Eviction, 1); // hitch
        renderer.rt_remove(crate::rt_scene::RtKey::Kit(key.0, key.1)); // (`--rt-gi`) out of the traced set this frame
        if let Some(c) = &renderer.cluster_draw {
            c.remove_kit_range(queue, self.arena.object_base + a.object, a.objects);
        }
        if let Some(c) = renderer.city_clusters() {
            c.release(queue, self.arena.object_base + a.object, a.objects);
        }
        if key.1 == RUNG_NEAR {
            self.rooms_pending.remove(&key.0);
            renderer.evict_hybrid_rooms(queue, key.0);
            self.doors_pending.remove(&key.0);
            self.plan_panes_pending.remove(&key.0);
            self.plan_panes.remove(&key.0);
            self.fit_lights_pending.remove(&key.0);
            if self.fit_lights.remove(&key.0).is_some() {
                self.fit_light_generation += 1;
            }
            if let Some(bs) = self.doors_by_tile.remove(&key.0) {
                for b in bs {
                    self.doors.remove(&b);
                }
                self.door_generation += 1;
            }
        }
        // Not ready first, then the objects emptied; the ranges are reused only
        // by later writes, which the queue orders after the frames in flight.
        self.set_ready(key.0, key.1, false);
        self.write_groups(renderer, queue, key.0);
        let n_obj = a.objects as usize;
        if self.evict_zeros.len() < n_obj {
            self.evict_zeros.resize(n_obj, GpuObject::zeroed_kit());
        }
        renderer.write(queue, Target::Object, (self.arena.object_base + a.object) as u64 * std::mem::size_of::<GpuObject>() as u64, bytemuck::cast_slice(&self.evict_zeros[..n_obj]));
        self.last_group_bytes += (n_obj * std::mem::size_of::<GpuObject>()) as u64;
        self.account(a, false, key.1);
        self.free(a);
    }

    fn account(&mut self, a: Alloc, add: bool, rung: u8) {
        let tris = a.indices as u64 / 3;
        let vb = a.vertices as u64 * std::mem::size_of::<Vertex>() as u64;
        let ib = a.indices as u64 * 4;
        // arena use by rung, and the most at once.
        let r = if rung == RUNG_NEAR { 0 } else { 1 };
        for (k, n) in [a.vertices, a.indices, a.objects].into_iter().enumerate() {
            let u = &mut self.stats.rung_use[r][k];
            *u = if add { *u + n as u64 } else { u.saturating_sub(n as u64) };
            self.stats.rung_peak[r][k] = self.stats.rung_peak[r][k].max(*u);
        }
        if add {
            self.stats.resident_triangles += tris;
            self.stats.resident_vertex_bytes += vb;
            self.stats.resident_index_bytes += ib;
            if rung == RUNG_NEAR {
                self.stats.resident_near += 1;
            } else {
                self.stats.resident_mid += 1;
            }
        } else {
            self.stats.resident_triangles -= tris;
            self.stats.resident_vertex_bytes -= vb;
            self.stats.resident_index_bytes -= ib;
            if rung == RUNG_NEAR {
                self.stats.resident_near -= 1;
            } else {
                self.stats.resident_mid -= 1;
            }
        }
    }

    /// The planner's city, once the load has built it (None before).
    pub fn kit_city(&self) -> Option<Arc<KitCity>> {
        self.ctx_slot.lock().unwrap().as_ref().map(|c| c.city.clone())
    }

    /// (`--front-fittings`) the resident near packs' lamps, in tile order.
    pub fn fit_lights(&self) -> Vec<crate::shop_lights::GpuShopLight> {
        let mut tiles: Vec<_> = self.fit_lights.iter().collect();
        tiles.sort_by_key(|t| *t.0);
        tiles.into_iter().flat_map(|t| t.1.iter().copied()).collect()
    }

    /// (`--enterable-houses`) the front door leaf of building `b`, when its near pack is resident.
    pub fn door_span(&self, b: u32) -> Option<&DoorSpan> {
        self.doors.get(&b)
    }

    /// Sets how much of the real room each building's plan panes show (`plan_pane_word`), writing
    /// only what changed. A pack starts at 0, so call it every frame.
    pub fn show_rooms(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, share: impl Fn(u32) -> u8) {
        for p in self.plan_panes.values_mut().flatten() {
            let want = share(p.building);
            if want != p.share {
                p.share = want;
                let at = u64::from(p.object) * std::mem::size_of::<GpuObject>() as u64 + std::mem::offset_of!(GpuObject, far_index_count) as u64;
                renderer.write(queue, Target::Object, at, bytemuck::bytes_of(&plan_pane_word(want)));
            }
        }
    }

    /// Mark the packs whose upload finished this frame resident (their
    /// objects were written by the job; their groups are written here).
    pub fn after_pump(&mut self, renderer: &crate::Renderer, queue: &wgpu::Queue, done: &[u64]) {
        let mut landed = vec![];
        for &tag in done {
            if tag & TAG_KIT == 0 {
                continue;
            }
            let key = (((tag >> 8) & 0xffff_ffff) as u32, (tag & 0xff) as u8);
            let Some(Slot::Uploading(a)) = self.slots.remove(&key) else { continue };
            self.slots.insert(key, Slot::Resident(a));
            if let Some(((g, mn, mx), plan)) = self.rt_pending.remove(&key)
                && let Some(scene) = renderer.rt_scene()
            {
                scene.add_prepared(crate::rt_scene::RtKey::Kit(key.0, key.1), g, mn, mx, plan);
            }
            if let Some(candidates) = self.cluster_pending.remove(&key)
                && let Some(c) = &renderer.cluster_draw
            {
                c.offer_upload(key.0, self.arena.object_base + a.object, a.objects, candidates);
            }
            if let Some(c) = renderer.city_clusters() {
                let placed = self.city_pending.remove(&key).unwrap_or_default();
                c.set(queue, self.arena.object_base + a.object, a.objects, self.set.palette_base, &placed);
            }
            if key.1 == RUNG_NEAR {
                if let Some(lights) = self.fit_lights_pending.remove(&key.0) {
                    self.fit_lights.insert(key.0, lights);
                    self.fit_light_generation += 1;
                }
                if let Some(spans) = self.doors_pending.remove(&key.0) {
                    self.doors_by_tile.insert(key.0, spans.iter().map(|d| d.0).collect());
                    self.doors.extend(spans);
                    self.door_generation += 1;
                }
                if let Some(panes) = self.plan_panes_pending.remove(&key.0) {
                    self.plan_panes.insert(key.0, panes);
                }
                if let Some((rooms, glass)) = self.rooms_pending.remove(&key.0) {
                    renderer.register_hybrid_rooms(queue, key.0, &rooms, &glass);
                } else if renderer.hybrid_rooms_live() {
                    renderer.evict_hybrid_rooms(queue, key.0);
                }
            }
            crate::hitch::mark(crate::hitch::Mark::KitPackResident, 1);
            self.set_ready(key.0, key.1, true);
            self.write_groups(renderer, queue, key.0);
            self.account(a, true, key.1);
            self.stats.packs_uploaded += 1;
            landed.push(key.0);
        }
        let mut walls = std::mem::take(&mut self.walls);
        walls.update(&landed, || self.kit_city(), |row, rows| renderer.write(queue, Target::Age, row as u64 * 16, bytemuck::cast_slice(rows)));
        self.walls = walls;
    }

    /// Reset the per-frame group byte count (call before `update`).
    pub fn begin_frame(&mut self) {
        self.last_group_bytes = 0;
    }

    /// Packs that could not get arena space at capture time.
    pub fn deferred_count(&self) -> usize {
        self.slots.values().filter(|slot| matches!(slot, Slot::Deferred(_))).count()
    }

    /// Called only by the offscreen status/frame reader. Use the most recent
    /// demand set, not the advisory worker camera (which can miss a try_lock).
    pub fn demand_status(&self, renderer: &crate::Renderer) -> serde_json::Value {
        let camera = renderer.look.current_camera().map(|(vp, eye, _, _)| (vp, eye));
        self.demand_at(renderer.view_cone(), camera, renderer.kit_radii)
    }

    fn demand_at(
        &self,
        cone: Option<crate::view_detail::ViewCone>,
        camera: Option<(glam::Mat4, Vec3)>,
        radii: [f32; 4],
    ) -> serde_json::Value {
        use serde_json::json;
        let view = camera.filter(|(vp, eye)| vp.is_finite() && eye.is_finite())
            .map(|(vp, eye)| (crate::camera::frustum_planes(vp), eye));
        let cone = cone.filter(|c| !c.blind);
        let city = self.ctx_slot.try_lock().ok().and_then(|s| s.as_ref().map(|c| c.city.clone()));
        let mut budget = 8192usize;
        let mut packs: Vec<_> = self.wanted_scratch.iter().copied().collect();
        packs.sort_unstable();
        let mut samples = Vec::new();
        let split = self.near_pool.is_some();
        let mut rung_status = |rung: u8| {
            let pool = Self::pool_of(split, rung);
            let a = match (&self.near_pool, pool) {
                (Some(p), 0) => [&p.vtx, &p.idx, &p.obj],
                _ => [&self.vtx, &self.idx, &self.obj],
            };
            let capacity = a.map(|p| p.capacity);
            let free = a.map(|p| p.capacity - p.used);
            let largest = a.map(|p| p.free.values().copied().max().unwrap_or(0));
            let mut states = BTreeMap::<&str, usize>::new();
            let mut pressure = BTreeMap::<&str, usize>::new();
            let mut cover = BTreeMap::<&str, usize>::new();
            let mut gaps = 0usize;
            let mut alternatives = 0usize;
            let mut blocked = [0usize; 3];
            let mut tiles_in_cone = 0;
            let mut deferred_in_cone = 0;
            let mut deferred_in_clip = 0usize;
            let mut skipped = 0usize;
            let mut waiters = Vec::new();
            let mut demand = [0_u64; 3];
            for &(tile, level) in &packs {
                if level != rung { continue; }
                let t = &self.set.tiles[tile as usize];
                let sees = cone.map(|c| {
                    let (lo, hi) = self.set.tile_box(tile as usize, &self.tile_y);
                    c.sees_box(lo, hi)
                });
                tiles_in_cone += usize::from(sees == Some(true));
                let slot = self.slots.get(&(tile, rung));
                let state = match slot {
                    None => "unqueued",
                    Some(Slot::Requested) => "requested",
                    Some(Slot::Reserved(_)) => "reserved",
                    Some(Slot::Uploading(_)) => "uploading",
                    Some(Slot::Resident(_)) => "resident",
                    Some(Slot::Deferred(_)) => "deferred",
                    Some(Slot::Rejected) => "rejected",
                };
                *states.entry(state).or_default() += 1;
                let Some(Slot::Deferred(size)) = slot else { continue };
                deferred_in_cone += usize::from(sees == Some(true));
                for i in 0..3 {
                    blocked[i] += usize::from(size[i] > largest[i]);
                    demand[i] += u64::from(size[i]);
                }
                // Snapshot, independently per pack. Fitting now neither reserves
                // a range nor implies all waiters can be admitted together.
                let why = if (0..3).any(|i| size[i] > capacity[i]) {
                    "oversized"
                } else if (0..3).any(|i| size[i] > free[i]) {
                    "insufficient_free"
                } else if (0..3).any(|i| size[i] > largest[i]) {
                    "fragmentation_only"
                } else {
                    "fits_now"
                };
                *pressure.entry(why).or_default() += 1;

                if waiters.len() < 16 {
                    waiters.push(json!({
                        "tile_index":tile, "need":size, "fit":why, "widened":sees,
                        "distance_m":view.map(|(_, eye)| self.set.tile_distance(tile as usize, eye)),
                    }));
                }
                let Some((planes, eye)) = &view else {
                    skipped += t.buildings.len();
                    continue;
                };
                let count = budget.min(t.buildings.len());
                budget -= count;
                skipped += t.buildings.len() - count;
                let mut in_clip = false;
                for (off, &b) in t.buildings[..count].iter().enumerate() {
                    let rel = t.group_first as usize + off;
                    let g = &self.mirror[rel];
                    // A landmark can retain its pack membership and ready
                    // bits. Its permanently unselected group is not a kit
                    // clip candidate, even when a kit rung could fit.
                    if g.kind == GROUP_KIND_CLAIMED && g.level == LEVEL_NONE {
                        *cover.entry("landmark_claimed").or_default() += 1;
                        continue;
                    }
                    if g.kind != GROUP_KIND_KIT {
                        skipped += 1;
                        continue;
                    }
                    let center = Vec3::from(g.center);
                    let d = (eye.distance(center) - g.radius).max(0.);
                    // The mirror knows published bits (including omissions).
                    // The previous GPU zone, HLOD flags and pixel wins are not
                    // CPU facts. Keep both hysteresis intervals separate.
                    let kind = if planes.iter().any(|p| p.truncate().dot(center) + p.w < -g.radius) {
                        "outside_clip_sphere"
                    } else {
                        in_clip = true;
                        let preferred = if d <= radii[0] { Some(RUNG_NEAR) }
                            else if d > radii[1] && d <= radii[2] { Some(RUNG_MID) }
                            else { None };
                        if d > radii[3] {
                            "far_zone"
                        } else if preferred.is_none() {
                            "hysteresis_band"
                        } else {
                            let (other, bit) = if rung == RUNG_NEAR { (RUNG_MID, 2) } else { (RUNG_NEAR, 1) };
                            let alternate = preferred != Some(rung);
                            if g.ready == 0 {
                                // A deferred alternate still matters when the
                                // preferred pack is absent or omitted this site.
                                if alternate { "alternate_gap" } else { "hlod_or_box" }
                            } else if g.ready == bit && matches!(self.slots.get(&(tile, other)), Some(Slot::Resident(_))) {
                                if alternate { "preferred_ready" } else { "other_ready" }
                            } else {
                                "inconsistent_ready"
                            }
                        }
                    };
                    *cover.entry(kind).or_default() += 1;
                    let n = match kind {
                        "other_ready" => &mut alternatives,
                        "hlod_or_box" | "alternate_gap" | "inconsistent_ready" => &mut gaps,
                        _ => continue,
                    };
                    if *n < 2 {
                        samples.push(json!({
                            "tile_index":tile, "tile_key":t.key, "rung":rung, "need":size, "fit":why,
                            "city_index":b, "lod_group":self.set.group_base + rel as u32,
                            "source_id":city.as_ref().and_then(|c| c.records.get(b as usize))
                                .map(|r| r.key.as_str()).filter(|s| s.len() <= 96),
                            "distance_m":d, "ready":g.ready, "coverage":kind,
                        }));
                    }
                    *n += 1;
                }
                deferred_in_clip += usize::from(in_clip);
            }
            json!({
                "wanted":states.values().sum::<usize>(), "slots":states, "refill":self.refill[pool],
                "pool":if !split { "shared" } else if pool == 0 { "near" } else { "mid" },
                "capacity":capacity, "free":free, "largest":largest, "blocked":blocked, "pressure":pressure,
                "deferred_sum":demand, "first_16_waiters":waiters,
                "wanted_in_widened_cone":cone.map(|_| tiles_in_cone),
                "deferred_in_widened_cone":cone.map(|_| deferred_in_cone),
                "deferred_with_clip_candidate":view.map(|_| deferred_in_clip),
                "deferred_groups":cover, "unmeasured_groups":skipped,
            })
        };
        let near = rung_status(RUNG_NEAR);
        let mid = rung_status(RUNG_MID);
        json!({
            "scope":"Wanted packs at last streaming update. Clip, widened cone and fit sampled after submit, possibly from a different camera. No GPU selection or pixel claim.",
            "coverage_scope":"Per deferred rung, not unique buildings. alternate_gap means neither kit rung ready where the deferred rung was the alternate. Clip counts are lower bounds when unmeasured.",
            "demand_update":self.updates,
            "units":["vertices","indices","objects"], "near":near, "mid":mid, "samples":samples,
            "eye_m":view.map(|(_, eye)| eye.to_array()), "cone_eye_m":cone.map(|c| c.eye.to_array()),
            "radii_m":radii, "near_excluded":self.near_out_of_view,
            "stale_resident_before_eviction":self.stale_resident,
            "evicted_total":self.stats.packs_evicted, "deferred_total":self.stats.packs_deferred,
            "discarded_total":self.stats.packs_dropped_unneeded,
        })
    }

    /// Everything wanted around the camera is resident (nothing requested,
    /// cooking or uploading).
    pub fn settled(&self) -> bool {
        let split = self.near_pool.is_some();
        let deferred_waiting_on_refill = self.refill.iter().any(|&f| f)
            && self.slots.iter().any(|(k, s)| {
                matches!(s, Slot::Deferred(_)) && self.refill[Self::pool_of(split, k.1)]
            });
        self.updates > 0
            && self.workers_idle()
            && self.capture_ready.is_empty()
            && (self.capture_order.load(Ordering::Acquire) != LOCK_ADMISSION
                || self.wanted_scratch.iter().all(|k| self.slots.contains_key(k)))
            && !deferred_waiting_on_refill
            && self.slots.values().all(|s| matches!(s, Slot::Resident(_) | Slot::Deferred(_))) // + deferred (waits for space, not for work)
    }

    pub fn requested(&self) -> usize {
        self.slots.values().filter(|s| matches!(s, Slot::Requested | Slot::Reserved(_))).count()
    }

    /// Used and peak of the arena (both parts summed when split;
    /// the peaks of the two parts may fall in different frames).
    pub fn arena_use(&self) -> (u32, u32, u32, u32, u32, u32) {
        let (mut u, p) = ((self.vtx.used, self.vtx.peak, self.idx.used, self.idx.peak, self.obj.used, self.obj.peak), &self.near_pool);
        if let Some(p) = p {
            u = (u.0 + p.vtx.used, u.1 + p.vtx.peak, u.2 + p.idx.used, u.3 + p.idx.peak, u.4 + p.obj.used, u.5 + p.obj.peak);
        }
        u
    }

    /// the near part's own use and peak (vertices, indices, objects), when split.
    pub fn near_pool_use(&self) -> Option<[(u32, u32); 3]> {
        self.near_pool.as_ref().map(|p| [(p.vtx.used, p.vtx.peak), (p.idx.used, p.idx.peak), (p.obj.used, p.obj.peak)])
    }

    /// Compare what the GPU can draw, independent of allocator offsets.
    pub fn capture_packs(&self) -> Vec<(u32, u8, u32)> {
        let mut keys: Vec<_> = self.resident().into_iter().map(|((tile, rung), (_, count))| (tile, rung, count)).collect();
        keys.sort_unstable();
        keys
    }

    /// Resident packs, for tests: (tile, rung) -> object range.
    pub fn resident(&self) -> Vec<((u32, u8), (u32, u32))> {
        self.slots
            .iter()
            .filter_map(|(k, s)| if let Slot::Resident(a) = s { Some((*k, (self.arena.object_base + a.object, a.objects))) } else { None })
            .collect()
    }
}

impl Drop for KitRuntime {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        for h in self.threads.drain(..) {
            let _ = h.join();
        }
    }
}

/// (`--interior-light`) Whether real rooms stand behind a building's windows: a house with a
/// front door that opens. Its leaf is in the pack, or (`--front-fittings`) hangs as a fitted item
/// of its own, and then the pack holds no leaf (`fitted_leaves`: those buildings).
fn enterable(b: &PackBuilding, fitted_leaves: &[u32]) -> bool {
    b.door_count > 0 || fitted_leaves.contains(&b.building)
}

/// The indices at a building's tail that no ray meets.
fn ray_clear(b: &PackBuilding, enterable: bool, solid_panes: u32) -> u32 {
    if enterable { b.tier_a_index_count.max(b.plan_pane_index_count) + solid_panes } else { b.plan_pane_index_count }
}

/// The runs of a building's indices (`first`, `count`, from the pack's start) that a ray meets
/// when its glass stands in one run a palette slot (`--glass-by-material`): every run but the
/// glass, neighbours joined. `None`: the runs do not make up the whole, so no run is left out.
fn runs_without_glass(b: &PackBuilding, glass: &[bool]) -> Option<Vec<(u32, u32)>> {
    let opaque = b.index_count.saturating_sub(b.tier_a_index_count.max(b.plan_pane_index_count));
    let is_glass = |pal: u8| glass.get(usize::from(pal)).copied().unwrap_or(false);
    if b.splits.iter().map(|r| r.1).sum::<u32>() < opaque || !b.splits.iter().any(|r| is_glass(r.2)) {
        return None;
    }
    let mut out: Vec<(u32, u32)> = vec![];
    for &(first, count, _) in b.splits.iter().filter(|r| !is_glass(r.2) && r.1 > 0) {
        match out.last_mut() {
            Some(last) if last.0 + last.1 == first => last.1 += count,
            _ => out.push((first, count)),
        }
    }
    Some(out)
}

/// Build RT acceleration-structure geometries for a kit tile pack while excluding
/// buildings claimed by hand-built landmarks (`GROUP_KIND_CLAIMED`), so cached kit
/// packs never inject invisible opaque shells into `--rt-shadows`/`--rt-reflect`/`--rt-gi`.
fn build_rt_geoms(
    buildings: &[PackBuilding],
    building_group: &[u32],
    groups: &[GpuLodGroup],
    group_base: u32,
    vertex_base: u32,
    index_base: u32,
    palette_base: u32,
    // each building's solid panes, the run before its clear glass (`into_upload_for_glass`; none
    // where the glass is not split off)
    solid_panes: &[u32],
    // (`--glass-by-material`) which palette slots are glass, where a building's runs are one a slot
    split_glass: Option<&[bool]>,
    // the buildings whose front door's leaf hangs as a fitted item (`enterable`)
    fitted_leaves: &[u32],
) -> Option<(Vec<crate::rt_scene::RtGeom>, Vec3, Vec3)> {
    let (mut mn, mut mx) = (Vec3::splat(f32::MAX), Vec3::splat(f32::MIN));
    let mut geoms = Vec::with_capacity(buildings.len());
    for (bi, b) in buildings.iter().enumerate() {
        let g = building_group.get(b.building as usize).copied().unwrap_or(NO_GROUP);
        let claimed = g != NO_GROUP
            && g.checked_sub(group_base)
                .and_then(|idx| groups.get(idx as usize))
                .is_some_and(|gr| gr.kind == GROUP_KIND_CLAIMED);
        if claimed {
            continue;
        }
        mn = mn.min(Vec3::from(b.min));
        mx = mx.max(Vec3::from(b.max));
        let rooms = crate::room_base::asked() && enterable(b, fitted_leaves);
        // (`--interior-light`) an enterable house's glass in runs of its own is left out run by run
        if let Some(runs) = split_glass.filter(|_| rooms).and_then(|g| runs_without_glass(b, g)) {
            geoms.extend(runs.into_iter().filter(|r| r.1 >= 3).map(|(first, count)| crate::rt_scene::RtGeom {
                base_vertex: vertex_base + b.vertex_start,
                vertex_count: b.vertex_count,
                first_index: index_base + first,
                index_count: count / 3 * 3,
                material: palette_base,
                kind: ObjectKind::Kit as u32,
            }));
            continue;
        }
        geoms.push(crate::rt_scene::RtGeom {
            base_vertex: vertex_base + b.vertex_start,
            vertex_count: b.vertex_count,
            first_index: index_base + b.index_start,
            // a `fixed` plan's panes, the last indices, let rays through
            // (`--interior-light`) and so do an enterable house's clear windows, or its rooms get
            // no daylight by the rays
            index_count: b.index_count.saturating_sub(ray_clear(b, rooms, solid_panes.get(bi).copied().unwrap_or(0))) / 3 * 3,
            material: palette_base,
            kind: ObjectKind::Kit as u32,
        });
    }
    (!geoms.is_empty()).then_some((geoms, mn, mx))
}

impl GpuObject {
    /// An empty kit-arena slot (never drawn).
    pub fn zeroed_kit() -> Self {
        let mut o = GpuObject::new(ObjectKind::Kit, [0.0; 3], [0.0; 3], 0, 0, 0);
        o.lod_role = LOD_KIT_NEAR;
        o.lod_group = 0;
        o
    }
}

/// The kit city `spawn_kit_city` built, shared with other loaders that plan
/// buildings (eo-app's yards: the back walls' doors and stairs from the plans
/// the tiles are cooked from), and whether one is on its way (0 none asked, 1
/// building, 2 built, 3 failed).
static SHARED_CITY: std::sync::OnceLock<Arc<KitCity>> = std::sync::OnceLock::new();
static SHARED_STATE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

/// The kit city once `spawn_kit_city`'s thread has built it: waits up to
/// `spawn_wait` for the spawn (a loader may start before it) and up to
/// `build_wait` for the build; None without the kit or when it failed.
pub fn shared_kit_city(spawn_wait: std::time::Duration, build_wait: std::time::Duration) -> Option<Arc<KitCity>> {
    use std::sync::atomic::Ordering;
    let t = std::time::Instant::now();
    loop {
        if let Some(c) = SHARED_CITY.get() {
            return Some(c.clone());
        }
        let state = SHARED_STATE.load(Ordering::Acquire);
        if state == 3 || t.elapsed() >= if state == 0 { spawn_wait } else { build_wait } {
            return None;
        }
        std::thread::sleep(std::time::Duration::from_millis(25));
    }
}

/// Build the planner's city off the render thread (load time). `street_tag`:
/// the street world's `structures_tag` (empty without the structures' joins).
pub fn spawn_kit_city(city: Arc<eo_data::City>, repo_root: PathBuf, palette: Vec<String>, streets: bool, street_tag: String) -> Receiver<Result<(Arc<KitCity>, String), String>> {
    spawn_kit_city_from(None, city, repo_root, palette, streets, street_tag)
}

/// [`spawn_kit_city`] with the planner's city the load already built from the same data
/// (`made`), which is then not built again.
pub fn spawn_kit_city_from(made: Option<Arc<KitCity>>, city: Arc<eo_data::City>, repo_root: PathBuf, palette: Vec<String>, streets: bool, street_tag: String) -> Receiver<Result<(Arc<KitCity>, String), String>> {
    let (tx, rx) = std::sync::mpsc::channel();
    SHARED_STATE.store(1, std::sync::atomic::Ordering::Release);
    // (stage S1) the shop signs' words drawn meanwhile (with `--facade-clutter`; the renderer waits for them).
    crate::sign_letters::start();
    std::thread::spawn(move || {
        let r = (|| {
            eo_data::roof_colours::install(&repo_root); // before the planner and the cache key read it
            let kc = match made {
                Some(kc) => kc,
                None => {
                    let tenancy = eo_kit::tenancy::Tenancy::load(&repo_root)?;
                    Arc::new(KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions()))
                }
            };
            let _ = SHARED_CITY.set(kc.clone());
            Ok((kc, inputs_key_with(&repo_root, &palette, streets, &street_tag)))
        })();
        SHARED_STATE.store(if r.is_ok() { 2 } else { 3 }, std::sync::atomic::Ordering::Release);
        let _ = tx.send(r);
    });
    rx
}

#[cfg(test)]
mod window_depth_tests {
    use super::*;
    use eo_kit::elevation::{PartArgs, Plan};
    use eo_kit::frame::{footprint_frame, FrameOptions, P2};

    /// A 10 m facade of a tower's punched grid: one ribbon of glass 0.26 m in, behind three piers
    /// (0.2 m proud) and two floor bands (0.12 m proud), on the frame's edge 0.
    fn tower() -> (eo_kit::frame::Frame, Plan) {
        let poly = [P2 { x: 0.0, z: 0.0 }, P2 { x: 10.0, z: 0.0 }, P2 { x: 10.0, z: 8.0 }, P2 { x: 0.0, z: 8.0 }];
        let frame = footprint_frame(&poly, 0, &FrameOptions::default()).expect("a frame");
        let e = &frame.edges[0];
        let (b, len) = (e.basis, e.length);
        let mut plan = Plan::empty();
        plan.add_box(&b, PartArgs::new("glass", "glass", 0.0, len, 3.0, 12.0, -0.272, -0.26).edge(0).shadow(false));
        for s in [0.0, (len - 0.9) * 0.5, len - 0.9] {
            plan.add_box(&b, PartArgs::new("pier", "trim", s, s + 0.9, 3.0, 12.0, -0.03, 0.2).edge(0));
        }
        for y in [5.0, 8.0] {
            plan.add_box(&b, PartArgs::new("floor-band", "spandrel", 0.0, len, y, y + 1.5, -0.04, 0.12).edge(0).meta(serde_json::json!({ "part": "floor-band" })));
        }
        (frame, plan)
    }

    #[test]
    fn a_ribbon_behind_piers_and_bands_is_cut_into_its_openings() {
        let (_, plan) = tower();
        let split = split_ribbons(&plan).expect("the ribbon is split");
        let glass: Vec<_> = split.parts.iter().filter(|p| p.kind == "glass").collect();
        assert_eq!(glass.len(), 6, "two bays by three storeys");
        assert!(glass.iter().all(|g| g.s1 - g.s0 > 3.0 && g.y1 - g.y0 >= 1.5 - 1e-9), "each the gap the piers and bands leave");
        let bands: Vec<_> = split.parts.iter().filter(|p| p.kind == "floor-band").collect();
        assert_eq!(bands.len(), 4, "each band cut at the piers, one piece an opening");
        assert!(bands.iter().all(|p| p.meta_flag(WD_BAY_META) && (p.w0 + 0.272).abs() < 1e-9));
        assert!(split.parts.iter().filter(|p| p.kind == "pier").all(|p| (p.w0 + 0.272).abs() < 1e-9), "carried back to the glass");
        // a facade with nothing in front of its glass is left alone
        let mut plain = Plan::empty();
        plain.parts.extend(plan.parts.iter().filter(|p| p.kind == "glass").cloned());
        assert!(split_ribbons(&plain).is_none());
    }

    #[test]
    fn an_opening_packs_its_depth_behind_its_piers_and_its_bands() {
        let (frame, plan) = tower();
        let split = split_ribbons(&plan).expect("the ribbon is split");
        let occ = reveal_occluders(&split);
        let g = split.parts.iter().find(|p| p.kind == "glass").expect("an opening");
        let b = g.basis;
        let corner = |s: f64, y: f64| {
            let (x, z) = b.at(s, g.w1);
            [x, y, z]
        };
        let positions = vec![corner(g.s0, g.y0), corner(g.s1, g.y0), corner(g.s1, g.y1), corner(g.s0, g.y1)];
        let normals = vec![[b.n[0] as f32, 0.0, b.n[1] as f32]; 4];
        let indices = [0u32, 1, 2, 0, 2, 3];
        let frames = crate::rooms::bake(&positions, &normals, &indices, Some(0.0), None);
        let d = glass_depths(&frame, &occ, &positions, &normals, &indices, &frames);
        // across: 0.26 + 0.2 = 0.46 m, past the 4 bits (0.45 m); up: 0.26 + 0.12 = 0.38 m, 13 steps
        assert!(d.iter().all(|v| *v == 15 | (13 << 4)), "{d:?}");
        // without the piers and bands it is a punched window 0.26 m behind the wall's face
        let d = glass_depths(&frame, &[], &positions, &normals, &indices, &frames);
        assert!(d.iter().all(|v| *v == 9 | (9 << 4)), "{d:?}");
    }

    #[test]
    fn hybrid_rooms_pack_round_trip_and_cache_tag() {
        // Default pack (empty rooms, zero tier_a_index_count) encodes without trailer.
        let base_pack = Pack {
            tile: 7,
            rung: RUNG_NEAR,
            vertices: vec![Vertex { pos: [1.0, 2.0, 3.0], normal: 0, color: 0xff }],
            indices: vec![0, 0, 0],
            buildings: vec![PackBuilding {
                building: 11,
                vertex_start: 0,
                vertex_count: 1,
                index_start: 0,
                index_count: 3,
                min: [0.0; 3],
                max: [1.0; 3],
                splits: vec![(0, 3, 1)],
                age: [0.1, 0.2, 0.3, 1.0],
                tier_a_index_count: 0,
                tier_a_min: [0.0; 3],
                tier_a_max: [0.0; 3],
                plan_pane_index_count: 0,
                room_start: 0,
                room_count: 0,
                door_first: 0,
                door_count: 0,
            }],
            rooms: vec![],
        };
        let enc_plain = base_pack.encode();
        let dec_plain = Pack::decode(&enc_plain).expect("plain v3 decode");
        assert_eq!(dec_plain, base_pack);

        // Hybrid pack with Tier A glass range + PlannedRoom round-trips identically.
        let mut hyb_pack = base_pack.clone();
        hyb_pack.indices = vec![0, 0, 0, 0, 0, 0];
        hyb_pack.buildings[0].index_count = 6;
        hyb_pack.buildings[0].tier_a_index_count = 3;
        hyb_pack.buildings[0].tier_a_min = [0.2, 0.5, 0.0];
        hyb_pack.buildings[0].tier_a_max = [1.8, 2.6, 0.1];
        hyb_pack.buildings[0].room_start = 0;
        hyb_pack.buildings[0].room_count = 1;
        hyb_pack.rooms.push(eo_kit::interiors::PlannedRoom {
            origin: [1.0, 0.0, -0.3],
            right: [1.0, 0.0, 0.0],
            into: [0.0, 0.0, -1.0],
            up: [0.0, 1.0, 0.0],
            rw: 3.4,
            rh: 3.1,
            d_safe: 3.8,
            archetype: 0,
            tier_b_room: 18,
            seed: 98765,
            flip_x: true,
            kelvin: 2850.0,
            wall_rgb: [0.75, 0.70, 0.64],
            floor_rgb: [0.30, 0.21, 0.13],
            storey: 0,
            kind: 1,
        });
        let enc_hyb = hyb_pack.encode();
        assert!(enc_hyb.len() > enc_plain.len());
        let dec_hyb = Pack::decode(&enc_hyb).expect("hybrid v3+HR01 decode");
        assert_eq!(dec_hyb, hyb_pack);

        // Cache key changes when hybrid rooms is toggled on and returns unchanged when off.
        let prev = crate::hybrid_rooms::enabled();
        crate::hybrid_rooms::set_enabled(false);
        let k_off = tile_cache_key("deadbeef");
        crate::hybrid_rooms::set_enabled(true);
        let k_on = tile_cache_key("deadbeef");
        crate::hybrid_rooms::set_enabled(prev);
        assert_ne!(k_off, k_on);
    }

    #[test]
    fn rt_geoms_skips_claimed_landmark_buildings() {
        let mk_b = |building: u32, vertex_start: u32, index_start: u32, mn: [f32; 3], mx: [f32; 3]| PackBuilding {
            building,
            vertex_start,
            vertex_count: 12,
            index_start,
            index_count: 18,
            min: mn,
            max: mx,
            splits: vec![(index_start, 18, 1)],
            age: [0.0; 4],
            tier_a_index_count: 0,
            tier_a_min: [0.0; 3],
            tier_a_max: [0.0; 3],
            plan_pane_index_count: 0,
            room_start: 0,
            room_count: 0,
            door_first: 0,
            door_count: 0,
        };
        let b_claimed = mk_b(0, 0, 0, [-3630.0, 74.0, 588.0], [-3553.0, 94.0, 613.0]);
        let b_active = mk_b(1, 12, 18, [-3500.0, 70.0, 500.0], [-3480.0, 82.0, 520.0]);
        let group_base = 100u32;
        let groups = [
            GpuLodGroup { center: [0.0; 3], radius: 20.0, ready: 0, detailed: 0, kind: GROUP_KIND_CLAIMED, level: LEVEL_NONE },
            GpuLodGroup { center: [0.0; 3], radius: 10.0, ready: 0, detailed: 0, kind: GROUP_KIND_KIT, level: 0 },
        ];
        let building_group = [group_base, group_base + 1];

        let (geoms, mn, mx) = build_rt_geoms(&[b_claimed.clone(), b_active], &building_group, &groups, group_base, 1000, 2000, 7, &[], None, &[])
            .expect("active kit building remains traced");
        assert_eq!(geoms.len(), 1, "claimed landmark must be excluded from Kit RT BLAS");
        assert_eq!(geoms[0].base_vertex, 1012);
        assert_eq!(geoms[0].first_index, 2018);
        assert_eq!(mn, Vec3::new(-3500.0, 70.0, 500.0));
        assert_eq!(mx, Vec3::new(-3480.0, 82.0, 520.0));

        // Tile containing ONLY claimed landmarks must return None (never empty/inverted bounds).
        assert!(build_rt_geoms(&[b_claimed], &building_group, &groups, group_base, 1000, 2000, 7, &[], None, &[]).is_none());
    }
}

#[cfg(test)]
mod lined_glass_tests {
    use super::lined_glass;

    #[test]
    fn a_lined_pane_keeps_its_outward_face_and_other_glass_is_left() {
        let basis = eo_kit::frame::Basis { origin: [10.0, 20.0], u: [1.0, 0.0], n: [0.0, 1.0] };
        let front = crate::enterable::BasisBox { basis, s0: 1.0, s1: 2.0, y0: 4.0, y1: 5.0, w0: -0.06, w1: -0.04 };
        let back = crate::enterable::BasisBox { w0: -8.96, w1: -8.94, ..front };
        let (panes, middle) = ([front, back], [3.0, -4.5]);
        let tri = |w: f64, n: f32| lined_glass(&panes, middle, [11.5, 4.5, 20.0 + w], [0.0, 0.0, n]);
        assert_eq!((tri(-0.04, 1.0), tri(-0.06, -1.0)), (Some(true), Some(false)));
        assert_eq!((tri(-8.96, -1.0), tri(-8.94, 1.0)), (Some(true), Some(false)));
        assert_eq!(tri(-0.5, 1.0), None, "glass off the lined panes");
        assert_eq!(lined_glass(&[], middle, [11.5, 4.5, 19.96], [0.0, 0.0, 1.0]), None, "no fixed plan");
    }
}

#[cfg(test)]
mod still_camera_tests;

#[cfg(test)]
mod short_arena_tests {
    use super::view_wants;

    /// Packs of one size, all held by the view; `room` of them fit. Frames run as `update`
    /// does: decide what is wanted, forget the rest, ask for the new, admit or defer.
    /// How often a pack was still asked for after thirty frames. `by_view`: only a waiting pack in view counts as short.
    fn frames(room: usize, seen: &[bool], by_view: bool) -> usize {
        #[derive(Clone, Copy, PartialEq)]
        enum S { None, Deferred, Resident }
        let mut slots = vec![S::None; seen.len()];
        let mut asked = 0;
        for frame in 0..60 {
            let short = (0..seen.len()).any(|k| slots[k] == S::Deferred && (seen[k] || !by_view));
            let wanted: Vec<bool> = (0..seen.len()).map(|k| view_wants(true, short, seen[k], slots[k] == S::Deferred)).collect();
            for k in 0..seen.len() {
                if !wanted[k] {
                    slots[k] = S::None;
                }
            }
            // what is in view first, as the workers and the refill take them
            for k in (0..seen.len()).filter(|&k| seen[k]).chain((0..seen.len()).filter(|&k| !seen[k])) {
                let free = room - slots.iter().filter(|s| **s == S::Resident).count();
                if wanted[k] && (slots[k] == S::None || (slots[k] == S::Deferred && free > 0)) {
                    if slots[k] == S::None && frame >= 30 {
                        asked += 1;
                    }
                    slots[k] = if free > 0 { S::Resident } else { S::Deferred };
                }
            }
        }
        assert!((0..seen.len()).filter(|&k| seen[k] && slots[k] == S::Resident).count() == room.min(seen.iter().filter(|s| **s).count()), "what is in view has its room");
        asked
    }

    #[test]
    fn a_wanted_set_larger_than_the_arena_settles() {
        let seen = [false, true, false, true, true];
        assert!(frames(4, &seen, false) > 0, "two packs out of view take turns for one place");
        for room in 1..=5 {
            assert_eq!(frames(room, &seen, true), 0, "room {room}");
            assert_eq!(frames(room, &[false; 6], true), 0, "none in view, room {room}");
        }
    }
}

#[cfg(test)]
mod split_glass_ray_tests {
    use super::{PackBuilding, runs_without_glass};

    /// A house with its runs one a palette slot: the glass runs go, the walls before and after
    /// them stay joined, and the clear panes at the tail are not met at all.
    #[test]
    fn a_houses_split_glass_is_left_out_of_the_rays() {
        let glass = [false, true, false];
        let b = PackBuilding { index_start: 100, index_count: 66, tier_a_index_count: 6,
            splits: vec![(100, 30, 0), (130, 6, 1), (136, 12, 2), (148, 12, 0)], ..Default::default() };
        assert_eq!(runs_without_glass(&b, &glass), Some(vec![(100, 30), (136, 24)]));
        assert_eq!(runs_without_glass(&b, &[false; 3]), None, "no glass: the one run as before");
        let short = PackBuilding { splits: vec![(100, 6, 1)], ..b };
        assert_eq!(runs_without_glass(&short, &glass), None, "runs that do not make the whole are left alone");
    }
}

#[cfg(test)]
mod lot_line_tests {
    use super::{FIR_STRIP_M, OAK_STRIP_M, abuts, strip_floor};

    /// 37th Avenue's short lot: the end of its bay stands at x -6701.6, the neighbour's front
    /// wall 0.3 m behind the glass and its corner just past the lot line.
    #[test]
    fn a_pane_against_the_neighbour_is_wall_and_a_front_window_is_not() {
        let neighbour = vec![[-6701.8, 3973.3], [-6701.1, 3985.6], [-6708.6, 3985.9], [-6709.3, 3972.9], [-6705.3, 3972.7], [-6705.2, 3973.4]];
        let hoods = [(7, neighbour, 47.0)];
        assert!(abuts([-6701.62, 43.8, 3973.0], [-1.0, 0.0, 0.0], 3, &hoods));
        // a front window right at the corner looks past the neighbour's front, and one above its roof sees sky
        assert!(!abuts([-6701.4, 43.8, 3972.45], [0.07, 0.0, -0.997], 3, &hoods));
        assert!(!abuts([-6699.0, 43.8, 3972.5], [0.07, 0.0, -0.997], 3, &hoods));
        assert!(!abuts([-6701.62, 48.0, 3973.0], [-1.0, 0.0, 0.0], 3, &hoods));
        // its own footprint is no neighbour
        assert!(!abuts([-6701.62, 43.8, 3973.0], [-1.0, 0.0, 0.0], 7, &hoods));
    }

    #[test]
    fn a_floor_is_laid_in_narrow_strips_with_hairline_joints() {
        for width in [OAK_STRIP_M, FIR_STRIP_M] {
            let rect = [0.28, 3.55, 0.28, 4.01];
            let pieces = strip_floor(rect, width, 0xd4ae82);
            // the pieces cover the floor once: no gap for the dark under it
            let area: f64 = pieces.iter().map(|(p, _)| (p[1] - p[0]) * (p[3] - p[2])).sum();
            assert!((area - (rect[1] - rect[0]) * (rect[3] - rect[2])).abs() < 1e-6, "{area}");
            let joint = pieces[0].1;
            for (p, tint) in &pieces {
                let (across, along) = (p[1] - p[0], p[3] - p[2]);
                assert!(across <= width + 1e-9 && (*tint == joint || along <= 1.8 + 1e-9));
                if *tint == joint {
                    assert!(across.min(along) <= 0.0008 + 1e-9, "a joint under a millimetre");
                }
            }
            let strips = ((rect[1] - rect[0]) / width).ceil() as usize;
            assert!(pieces.len() > strips * 4 && pieces.len() < strips * 24, "{}", pieces.len());
        }
    }
}
