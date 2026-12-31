//! `eo-streetscape`: Worldwide fundamental street, sidewalk, junction,
//! parking, and creator-bound traffic/signal layout engine.
//!
//! Pipeline stages (each pure, deterministic, zero region-specific Rust branches):
//! - S0 (`ingest`): Global tile-local f64 frame & source records with provenance.
//! - S1 (`network`): Divided-road merging, tight node clustering, parallel footway folding, levels & stable IDs.
//! - S2 (`section`): Parametric strip cross-sections & ruled tapers strictly from `Rulebook`.
//! - S3 (`junction`): Overlap-free single-polygon junctions (3-12+ legs, roundabouts, gores, curb ramps).
//! - S4 (`blocks`): Enclosed DCEL city blocks & continuous unbroken block-perimeter sidewalks.
//! - S5-S6 (`access`): Driveways, surface parking lots, roadside zones & trees (consumed by `eo-props`).
//! - S7 (`contract`): Bound `StreetContract` (`TrafficGraph`, `ParkingMap`, `PedestrianGraph`, `IntersectionSignalPlan`).
//! - S8 (`heights`): Unified 3D elevation solve, grade limits, hill junctions, retaining walls.
//! - S9 (`mesh`): Welded 128 m tile meshes + 32-byte `VertexSemantics` (consumed by `eo-street` & `eo-render`).

pub mod access;
pub mod blocks;
pub mod contract;
pub mod cook;
pub mod geom2d;
pub mod hardset;
pub mod heights;
pub mod ingest;
pub mod junction;
pub mod mesh;
pub mod network;
pub mod paving_material;
pub mod report;
pub mod section;
pub mod stairway;
pub mod structures_handoff;
pub mod switchback;
pub mod validate;

use anyhow::Result;
use bytemuck::{Pod, Zeroable};
use eo_data::standards::Rulebook;
use serde::{Deserialize, Serialize};

/// Deterministic 64-bit FNV-1a stable ID derived from source way/node IDs.
pub fn stable_id(namespace: &str, key: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for b in namespace
        .as_bytes()
        .iter()
        .chain(std::iter::once(&b':'))
        .chain(key.as_bytes())
    {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Canonical per-vertex surface kind byte (coordinated with `eo-render` `--streetscape-look`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
pub enum SurfaceKind {
    #[default]
    Asphalt = 0,
    Gutter = 1,
    JunctionPad = 2,
    CurbFace = 3,
    CurbTop = 4,
    Sidewalk = 5,
    CurbRamp = 6,
    Marking = 7,
    Verge = 8,
    Grass = 9,
    DrivewayApron = 10,
    ParkingLot = 11,
    RetainingWall = 12,
    Plaza = 13,
    BikeLane = 14,
    Median = 15,
    Handrail = 16,
}

/// Semantic vertex flag bits (coordinated with `eo-render` #15).
pub mod sem_flags {
    pub const RED_CURB: u32 = 1 << 0;
    pub const CROSSWALK: u32 = 1 << 1;
    pub const JUNCTION: u32 = 1 << 2;
    pub const TACTILE_DOME: u32 = 1 << 3;
    pub const LOW_SPOT: u32 = 1 << 4;
    pub const TAPER: u32 = 1 << 5;
    pub const BUS_STOP: u32 = 1 << 6;
    pub const NO_PARK_ZONE: u32 = 1 << 7;
    pub const ELEVATED: u32 = 1 << 8;
    pub const UNDERGROUND: u32 = 1 << 9;
    /// Horizontal stair tread step (step-local `u_across` in `wheel_path_coord`, `d_nosing` in `stop_line_dist_m`).
    pub const STAIR_TREAD: u32 = 1 << 10;
    /// Vertical stair riser face (step-local `u_across` in `wheel_path_coord`, `h_riser` in `stop_line_dist_m`).
    pub const STAIR_RISER: u32 = 1 << 11;
    /// Level pedestrian stairway landing (`u_across` in `wheel_path_coord`).
    pub const STAIR_LANDING: u32 = 1 << 12;
    /// SFMTA painted-curb color code packed in bits `13..=15` (3 bits:
    /// `0 = auto/plain`, `1 = Red`, `2 = Yellow`, `3 = Green`, `4 = Blue`, `5 = White`).
    pub const CURB_COLOR_SHIFT: u32 = 13;
    pub const CURB_COLOR_MASK: u32 = 0x7 << CURB_COLOR_SHIFT;
    pub const CURB_COLOR_RED: u32 = 1 << CURB_COLOR_SHIFT;
    pub const CURB_COLOR_YELLOW: u32 = 2 << CURB_COLOR_SHIFT;
    pub const CURB_COLOR_GREEN: u32 = 3 << CURB_COLOR_SHIFT;
    pub const CURB_COLOR_BLUE: u32 = 4 << CURB_COLOR_SHIFT;
    pub const CURB_COLOR_WHITE: u32 = 5 << CURB_COLOR_SHIFT;
    /// Dark charcoal architectural paver tint/roughness hint (e.g. Fillmore Bridge dark running-bond brick).
    pub const DARK_PAVER: u32 = 1 << 16;

    /// Pack a 3-bit SFMTA curb-color code (`0..=5`) into `VertexSemantics::flags`.
    #[inline]
    pub const fn curb_color_flags(code: u8) -> u32 {
        ((code as u32) & 0x7) << CURB_COLOR_SHIFT
    }
}

/// Exact 32-byte GPU-ready per-vertex layout semantics (zero padding, `std430`-aligned,
/// coordinated byte-for-byte with `eo-render` `StreetVertexSemantics`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable, Serialize, Deserialize)]
pub struct VertexSemantics {
    pub surface_kind: u8,
    pub material_id: u8,
    pub lane_id: u16,
    /// `[longitudinal_m, lateral_m]` in real metres along and across strip/block perimeter.
    pub uv: [f32; 2],
    /// Signed normalized offset within lane (`-1.0..=1.0`, wheel paths at `±0.52`; `-2.0` off-lane).
    pub wheel_path_coord: f32,
    /// Metres upstream of stop/yield bar (`>= 0.0`), or `-1.0` when not applicable.
    pub stop_line_dist_m: f32,
    /// Metres to nearest gutter/kerb flowline (`>= 0.0`), or `-1.0` when not applicable.
    pub gutter_dist_m: f32,
    pub wear_seed: u32,
    pub flags: u32,
}

impl Default for VertexSemantics {
    fn default() -> Self {
        Self {
            surface_kind: SurfaceKind::Asphalt as u8,
            material_id: 0,
            lane_id: 0,
            uv: [0.0, 0.0],
            wheel_path_coord: -2.0,
            stop_line_dist_m: -1.0,
            gutter_dist_m: -1.0,
            wear_seed: 0,
            flags: 0,
        }
    }
}

const _: () = assert!(std::mem::size_of::<VertexSemantics>() == 32);

/// Build options for [`StreetscapeWorld::build_with_build_options`] and
/// [`StreetscapeWorld::build_tile_from_topology`].
#[derive(Clone, Debug)]
pub struct StreetscapeBuildOptions<'a> {
    pub paving_overlay: Option<&'a paving_material::PavingOverlay>,
    pub real_paving: bool,
    /// Use curb-face survey widths, distinct per-side block offsets and precise
    /// fitting of ordinary curb-to-curb sections. Legacy dimensions when off.
    pub surveyed_frontages: bool,
    /// Opt-in universal Z-style serpentine switchback roadway, curved retaining walls,
    /// concentric curb rim, and watertight teardrop terraces (`--switchback-streets`).
    /// Defaults to `false` so existing output is 100% preserved when off.
    pub switchback_streets: bool,
    /// Automatically snap/merge converging, building-unobstructed, grade-feasible,
    /// modal-compatible near-miss endpoints (`--no-auto-merge` disables). Defaults to `true`.
    pub auto_merge_gaps: bool,
    /// Emit procedural traffic signs in S7 contract (`--no-procedural-signs` disables).
    /// Defaults to `true`.
    pub procedural_signs: bool,
    /// (`--ground-banks`) Stair footings and end skirts reach 2 m further down, below the drawn
    /// ground. Defaults to `false`.
    pub deep_footings: bool,
}

impl<'a> Default for StreetscapeBuildOptions<'a> {
    fn default() -> Self {
        Self {
            paving_overlay: None,
            real_paving: false,
            surveyed_frontages: false,
            switchback_streets: false,
            auto_merge_gaps: true,
            procedural_signs: true,
            deep_footings: false,
        }
    }
}

/// 128 m spatial tile index over a [`ingest::SourceNetwork`] built once during Phase I
/// [`StreetscapeWorld::build_topology`] so Phase II per-tile clipping runs in O(tile items)
/// instead of O(citywide items).
#[derive(Clone, Debug, Default)]
pub(crate) struct SourceTileIndex {
    ways: std::collections::HashMap<(i32, i32), Vec<usize>>,
    lots: std::collections::HashMap<(i32, i32), Vec<usize>>,
    driveways: std::collections::HashMap<(i32, i32), Vec<usize>>,
    buildings: std::collections::HashMap<(i32, i32), Vec<usize>>,
    barriers: std::collections::HashMap<(i32, i32), Vec<usize>>,
    trees: std::collections::HashMap<(i32, i32), Vec<usize>>,
    hydrants: std::collections::HashMap<(i32, i32), Vec<usize>>,
    signals: std::collections::HashMap<(i32, i32), Vec<usize>>,
    crossings: std::collections::HashMap<(i32, i32), Vec<usize>>,
    bus_stops: std::collections::HashMap<(i32, i32), Vec<usize>>,
    stops: std::collections::HashMap<(i32, i32), Vec<usize>>,
    turn_restrictions: std::collections::HashMap<(i32, i32), Vec<usize>>,
    garages: std::collections::HashMap<(i32, i32), Vec<usize>>,
    drive_throughs: std::collections::HashMap<(i32, i32), Vec<usize>>,
    rail_crossings: std::collections::HashMap<(i32, i32), Vec<usize>>,
    curb_zones: std::collections::HashMap<(i32, i32), Vec<usize>>,
}

impl SourceTileIndex {
    fn build(source: &ingest::SourceNetwork) -> Self {
        let mut idx = Self::default();
        let t = mesh::TILE_M;
        let ins_pt = |m: &mut std::collections::HashMap<(i32, i32), Vec<usize>>, p: geom2d::P2, i: usize| {
            m.entry(((p[0] / t).floor() as i32, (p[1] / t).floor() as i32)).or_default().push(i);
        };
        let ins_poly = |m: &mut std::collections::HashMap<(i32, i32), Vec<usize>>, pts: &[geom2d::P2], i: usize| {
            if pts.is_empty() {
                return;
            }
            let (mn, mx) = geom2d::bbox(pts);
            let tx0 = (mn[0] / t).floor() as i32;
            let tx1 = (mx[0] / t).floor() as i32;
            let tz0 = (mn[1] / t).floor() as i32;
            let tz1 = (mx[1] / t).floor() as i32;
            for tz in tz0..=tz1 {
                for tx in tx0..=tx1 {
                    m.entry((tx, tz)).or_default().push(i);
                }
            }
        };
        for (i, w) in source.ways.iter().enumerate() {
            ins_poly(&mut idx.ways, &w.points, i);
        }
        for (i, l) in source.lots.iter().enumerate() {
            ins_poly(&mut idx.lots, &l.polygon, i);
            ins_pt(&mut idx.lots, l.entry_point, i);
        }
        for (i, d) in source.driveways.iter().enumerate() {
            ins_pt(&mut idx.driveways, d.curb_point, i);
            ins_pt(&mut idx.driveways, d.inner_point, i);
        }
        for (i, r) in source.buildings.iter().enumerate() {
            ins_poly(&mut idx.buildings, r, i);
        }
        for (i, b) in source.barriers.iter().enumerate() {
            ins_poly(&mut idx.barriers, &b.points, i);
        }
        for (i, tr) in source.trees.iter().enumerate() {
            ins_pt(&mut idx.trees, tr.pos, i);
        }
        for (i, &p) in source.hydrants.iter().enumerate() {
            ins_pt(&mut idx.hydrants, p, i);
        }
        for (i, &p) in source.signals.iter().enumerate() {
            ins_pt(&mut idx.signals, p, i);
        }
        for (i, &p) in source.crossings.iter().enumerate() {
            ins_pt(&mut idx.crossings, p, i);
        }
        for (i, b) in source.bus_stops.iter().enumerate() {
            ins_pt(&mut idx.bus_stops, b.pos, i);
        }
        for (i, s) in source.stops.iter().enumerate() {
            ins_pt(&mut idx.stops, s.pos, i);
        }
        for (i, tr) in source.turn_restrictions.iter().enumerate() {
            ins_pt(&mut idx.turn_restrictions, tr.pos, i);
        }
        for (i, g) in source.garages.iter().enumerate() {
            ins_pt(&mut idx.garages, g.pos, i);
        }
        for (i, dt) in source.drive_throughs.iter().enumerate() {
            ins_pt(&mut idx.drive_throughs, dt.entry_pos, i);
            ins_poly(&mut idx.drive_throughs, &dt.points, i);
        }
        for (i, r) in source.rail_crossings.iter().enumerate() {
            ins_pt(&mut idx.rail_crossings, r.pos, i);
        }
        for (i, c) in source.curb_zones.iter().enumerate() {
            ins_pt(&mut idx.curb_zones, c.pos, i);
        }
        idx
    }

    fn clip_aabb(
        &self,
        source: &ingest::SourceNetwork,
        mn: geom2d::P2,
        mx: geom2d::P2,
    ) -> ingest::SourceNetwork {
        let t = mesh::TILE_M;
        let tx0 = (mn[0] / t).floor() as i32;
        let tx1 = (mx[0] / t).floor() as i32;
        let tz0 = (mn[1] / t).floor() as i32;
        let tz1 = (mx[1] / t).floor() as i32;
        let gather = |m: &std::collections::HashMap<(i32, i32), Vec<usize>>| -> Vec<usize> {
            let mut out = Vec::new();
            for tz in tz0..=tz1 {
                for tx in tx0..=tx1 {
                    if let Some(v) = m.get(&(tx, tz)) {
                        out.extend_from_slice(v);
                    }
                }
            }
            out.sort_unstable();
            out.dedup();
            out
        };
        let in_box = |p: geom2d::P2| -> bool {
            p[0] >= mn[0] && p[0] <= mx[0] && p[1] >= mn[1] && p[1] <= mx[1]
        };
        let poly_hits = |pts: &[geom2d::P2]| -> bool {
            !pts.is_empty() && geom2d::bboxes_overlap(geom2d::bbox(pts), (mn, mx), 0.0)
        };
        ingest::SourceNetwork {
            name: source.name.clone(),
            rulebook_id: source.rulebook_id.clone(),
            frame: source.frame,
            ways: gather(&self.ways)
                .into_iter()
                .filter_map(|i| {
                    let w = source.ways.get(i)?;
                    poly_hits(&w.points).then(|| w.clone())
                })
                .collect(),
            lots: gather(&self.lots)
                .into_iter()
                .filter_map(|i| {
                    let l = source.lots.get(i)?;
                    (poly_hits(&l.polygon) || in_box(l.entry_point)).then(|| l.clone())
                })
                .collect(),
            driveways: gather(&self.driveways)
                .into_iter()
                .filter_map(|i| {
                    let d = source.driveways.get(i)?;
                    (in_box(d.curb_point) || in_box(d.inner_point)).then(|| d.clone())
                })
                .collect(),
            buildings: gather(&self.buildings)
                .into_iter()
                .filter_map(|i| {
                    let r = source.buildings.get(i)?;
                    poly_hits(r).then(|| r.clone())
                })
                .collect(),
            barriers: gather(&self.barriers)
                .into_iter()
                .filter_map(|i| {
                    let b = source.barriers.get(i)?;
                    poly_hits(&b.points).then(|| b.clone())
                })
                .collect(),
            trees: gather(&self.trees)
                .into_iter()
                .filter_map(|i| {
                    let tr = source.trees.get(i)?;
                    in_box(tr.pos).then(|| tr.clone())
                })
                .collect(),
            hydrants: gather(&self.hydrants)
                .into_iter()
                .filter_map(|i| {
                    let &p = source.hydrants.get(i)?;
                    in_box(p).then_some(p)
                })
                .collect(),
            signals: gather(&self.signals)
                .into_iter()
                .filter_map(|i| {
                    let &p = source.signals.get(i)?;
                    in_box(p).then_some(p)
                })
                .collect(),
            crossings: gather(&self.crossings)
                .into_iter()
                .filter_map(|i| {
                    let &p = source.crossings.get(i)?;
                    in_box(p).then_some(p)
                })
                .collect(),
            bus_stops: gather(&self.bus_stops)
                .into_iter()
                .filter_map(|i| {
                    let b = source.bus_stops.get(i)?;
                    in_box(b.pos).then(|| b.clone())
                })
                .collect(),
            overrides: source.overrides.clone(),
            stops: gather(&self.stops)
                .into_iter()
                .filter_map(|i| {
                    let s = source.stops.get(i)?;
                    in_box(s.pos).then(|| s.clone())
                })
                .collect(),
            turn_restrictions: gather(&self.turn_restrictions)
                .into_iter()
                .filter_map(|i| {
                    let tr = source.turn_restrictions.get(i)?;
                    in_box(tr.pos).then(|| tr.clone())
                })
                .collect(),
            garages: gather(&self.garages)
                .into_iter()
                .filter_map(|i| {
                    let g = source.garages.get(i)?;
                    in_box(g.pos).then(|| g.clone())
                })
                .collect(),
            drive_throughs: gather(&self.drive_throughs)
                .into_iter()
                .filter_map(|i| {
                    let dt = source.drive_throughs.get(i)?;
                    (in_box(dt.entry_pos) || poly_hits(&dt.points)).then(|| dt.clone())
                })
                .collect(),
            rail_crossings: gather(&self.rail_crossings)
                .into_iter()
                .filter_map(|i| {
                    let r = source.rail_crossings.get(i)?;
                    in_box(r.pos).then(|| r.clone())
                })
                .collect(),
            curb_zones: gather(&self.curb_zones)
                .into_iter()
                .filter_map(|i| {
                    let c = source.curb_zones.get(i)?;
                    in_box(c.pos).then(|| c.clone())
                })
                .collect(),
        }
    }
}

/// Phase I immutable citywide/region street topology (`S0-S2`) indexed onto the 128 m tile grid.
///
/// Built once off-thread via [`StreetscapeWorld::build_topology`] so every 128 m Phase II tile
/// cook (`StreetscapeWorld::build_tile_from_topology`) inherits frozen tile-invariant corridor IDs,
/// cluster centers, `LevelSeam` welds, S2 cross-sections, global `StructuresHandoff`, and planar
/// face-enclosure IDs across every tile seam.
#[derive(Clone, Debug)]
pub struct CityStreetTopology {
    pub rulebook_id: String,
    pub network: network::CleanedNetwork,
    pub sections: Vec<section::CorridorSection>,
    pub handoff: structures_handoff::StructuresHandoff,
    pub tile_corridors: std::collections::HashMap<(i32, i32), Vec<usize>>,
    pub tile_clusters: std::collections::HashMap<(i32, i32), Vec<usize>>,
    /// Phase I O(V + E) citywide planar half-edge cycle face IDs per corridor `[left_face, right_face]`.
    pub corridor_enclosed_sides: Vec<[Option<u64>; 2]>,
    /// Pre-indexed bounded city-block corridor lists per planar face ID (`<= 40` edges and
    /// `<= 450 m` span) so Phase II tile cooks pull complete border-straddling blocks in O(1).
    pub(crate) face_corridors: std::collections::HashMap<u64, Vec<usize>>,
    /// Pre-indexed 128 m tile lookup over the `SourceNetwork` used to build this topology.
    pub(crate) source_index: SourceTileIndex,
    /// Frozen Phase I citywide per-cluster elevation datums (ground + multi-level `LevelSeam`
    /// chains solved globally) so Phase II tile cooks match bit-identically across 128 m borders.
    pub(crate) cluster_datums: Vec<f64>,
    /// Cached Tier 2 regional paving overlay resolved once from `Rulebook::special_paving_corridors`
    /// against the full Phase I `SourceNetwork` so Phase II tile cooks incur 0 ms overlay scan cost.
    pub(crate) default_paving_overlay: Option<paving_material::PavingOverlay>,
}

/// Immutable solved streetscape world produced by running stages S0–S9 end-to-end.
#[derive(Clone, Debug)]
pub struct StreetscapeWorld {
    pub name: String,
    pub rulebook_id: String,
    pub coverage: report::CoverageSummary,
    pub network: network::CleanedNetwork,
    pub sections: Vec<section::CorridorSection>,
    pub junctions: junction::JunctionLayout,
    pub blocks: blocks::BlockLayout,
    pub access: access::AccessAndRoadsideLayout,
    pub contract: contract::StreetContract,
    pub heights: heights::HeightSolution,
    pub handoff: structures_handoff::StructuresHandoff,
    pub paving_plan: Option<paving_material::ResolvedPavingPlan>,
    pub switchbacks: switchback::SwitchbackLayout,
    pub meshes: mesh::MeshWorld,
    /// Mirrors `StreetscapeBuildOptions::auto_merge_gaps` for `validate_world`.
    pub auto_merge_gaps: bool,
    /// Source building footprints retained for building-occlusion checks in `validate_world`.
    pub(crate) source_buildings: Vec<Vec<geom2d::P2>>,
    /// When built via Phase II [`Self::build_tile_from_topology`], records the target 128 m tile
    /// so S9 Near/Far/Coarse mesh generation only meshes and stores that tile instead of 15–30 halo tiles.
    pub(crate) target_tile: Option<(i32, i32)>,
}

impl StreetscapeWorld {
    /// Phase I: Solve authoritative citywide/region S0–S2 topology (`CityStreetTopology`),
    /// index all corridors & clusters onto the 128 m tile grid, compute planar face-enclosure
    /// IDs, and emit global `StructuresHandoff` with pre-welded `LevelSeam` heights.
    pub fn build_topology(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        auto_merge: bool,
    ) -> Result<CityStreetTopology> {
        Self::build_topology_with_switchbacks(
            source,
            rb,
            terrain,
            &std::collections::HashSet::new(),
            auto_merge,
            false,
        )
    }

    fn build_topology_with_switchbacks(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        switchback_way_ids: &std::collections::HashSet<String>,
        auto_merge: bool,
        surveyed_frontages: bool,
    ) -> Result<CityStreetTopology> {
        let network = network::clean_network_full_with_frontages(
            source,
            rb,
            Some(terrain),
            switchback_way_ids,
            auto_merge,
            surveyed_frontages,
        )?;
        let sections = section::build_sections_with_frontages(&network, rb, surveyed_frontages)?;
        let mut handoff = structures_handoff::build_structures_handoff(&network, &sections, rb)?;
        structures_handoff::populate_handoff_seam_heights(&mut handoff, &network, terrain, rb)?;
        let corridor_enclosed_sides = network::compute_planar_enclosed_sides(&network);
        let mut raw_face_corridors: std::collections::HashMap<u64, Vec<usize>> =
            std::collections::HashMap::new();
        for (ci, sides) in corridor_enclosed_sides.iter().enumerate() {
            for fid in sides.into_iter().flatten() {
                raw_face_corridors.entry(*fid).or_default().push(ci);
            }
        }
        let mut face_corridors: std::collections::HashMap<u64, Vec<usize>> =
            std::collections::HashMap::new();
        for (fid, mut list) in raw_face_corridors {
            list.sort_unstable();
            list.dedup();
            if list.len() >= 3 && list.len() <= 40 {
                let (mut fx0, mut fx1, mut fz0, mut fz1) =
                    (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
                for &ci in &list {
                    for &p in &network.corridors[ci].points {
                        fx0 = fx0.min(p[0]);
                        fx1 = fx1.max(p[0]);
                        fz0 = fz0.min(p[1]);
                        fz1 = fz1.max(p[1]);
                    }
                }
                if (fx1 - fx0) <= 450.0 && (fz1 - fz0) <= 450.0 {
                    face_corridors.insert(fid, list);
                }
            }
        }

        let tile_m = mesh::TILE_M;
        let mut tile_corridors: std::collections::HashMap<(i32, i32), Vec<usize>> =
            std::collections::HashMap::new();
        let mut tile_clusters: std::collections::HashMap<(i32, i32), Vec<usize>> =
            std::collections::HashMap::new();

        for (ci, (c, sec)) in network.corridors.iter().zip(&sections).enumerate() {
            if c.points.is_empty() {
                continue;
            }
            let (mn, mx) = geom2d::bbox(&c.points);
            let pad = sec.max_carriage_half()
                + sec.walk_left_m.max(sec.walk_right_m).max(sec.verge_left_m).max(sec.verge_right_m)
                + 4.0;
            let tx0 = ((mn[0] - pad) / tile_m).floor() as i32;
            let tx1 = ((mx[0] + pad) / tile_m).floor() as i32;
            let tz0 = ((mn[1] - pad) / tile_m).floor() as i32;
            let tz1 = ((mx[1] + pad) / tile_m).floor() as i32;
            for tz in tz0..=tz1 {
                for tx in tx0..=tx1 {
                    tile_corridors.entry((tx, tz)).or_default().push(ci);
                }
            }
        }

        for (cl_idx, cl) in network.clusters.iter().enumerate() {
            let max_h = cl
                .legs
                .iter()
                .map(|l| sections[l.corridor_idx].max_carriage_half())
                .fold(4.0_f64, f64::max);
            let pad = max_h + 24.0;
            let tx0 = ((cl.center[0] - pad) / tile_m).floor() as i32;
            let tx1 = ((cl.center[0] + pad) / tile_m).floor() as i32;
            let tz0 = ((cl.center[1] - pad) / tile_m).floor() as i32;
            let tz1 = ((cl.center[1] + pad) / tile_m).floor() as i32;
            for tz in tz0..=tz1 {
                for tx in tx0..=tx1 {
                    tile_clusters.entry((tx, tz)).or_default().push(cl_idx);
                }
            }
        }

        for v in tile_corridors.values_mut() {
            v.sort_unstable();
            v.dedup();
        }
        for v in tile_clusters.values_mut() {
            v.sort_unstable();
            v.dedup();
        }

        let source_index = SourceTileIndex::build(source);
        let cluster_datums = heights::compute_cluster_datums(&network, terrain, rb)?;
        let default_paving_overlay =
            paving_material::PavingOverlay::from_rulebook_for_source(rb, source).ok();

        Ok(CityStreetTopology {
            rulebook_id: rb.id().to_string(),
            network,
            sections,
            handoff,
            tile_corridors,
            tile_clusters,
            corridor_enclosed_sides,
            face_corridors,
            source_index,
            cluster_datums,
            default_paving_overlay,
        })
    }

    /// Phase II: Pure deterministic per-128m-tile S3–S9 cook extracted directly from an immutable
    /// Phase I [`CityStreetTopology`] plus its exact 1-hop frozen topological neighbor ring.
    pub fn build_tile_from_topology(
        topo: &CityStreetTopology,
        source: &ingest::SourceNetwork,
        key: (i32, i32),
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        opts: StreetscapeBuildOptions<'_>,
    ) -> Result<Self> {
        let mut core_corridors: std::collections::BTreeSet<usize> = topo
            .tile_corridors
            .get(&key)
            .into_iter()
            .flatten()
            .copied()
            .collect();
        let mut core_clusters: std::collections::BTreeSet<usize> = topo
            .tile_clusters
            .get(&key)
            .into_iter()
            .flatten()
            .copied()
            .collect();

        let seed_corridors: Vec<usize> = core_corridors.iter().copied().collect();
        for &ci in &seed_corridors {
            let c = &topo.network.corridors[ci];
            core_clusters.insert(c.start_cluster);
            core_clusters.insert(c.end_cluster);
        }

        // Pull both sides of any `LevelSeam` touching a core cluster or seed corridor so
        // cross-level heights and turn arcs stay complete across every 128 m tile seam.
        let mut seam_extra_clusters = Vec::new();
        for seam in &topo.network.level_seams {
            if core_clusters.contains(&seam.cluster_idx)
                || core_clusters.contains(&seam.upper_cluster_idx)
                || core_clusters.contains(&seam.lower_cluster_idx)
                || core_corridors.contains(&seam.upper_corridor_idx)
                || core_corridors.contains(&seam.lower_corridor_idx)
            {
                seam_extra_clusters.push(seam.cluster_idx);
                seam_extra_clusters.push(seam.upper_cluster_idx);
                seam_extra_clusters.push(seam.lower_cluster_idx);
                core_corridors.insert(seam.upper_corridor_idx);
                core_corridors.insert(seam.lower_corridor_idx);
            }
        }
        core_clusters.extend(seam_extra_clusters);

        // 1-hop frozen neighbor ring around tile `key`'s core clusters ONLY (keeps downtown
        // tile cooks lean ~40 corridors instead of 350+ while giving every cluster bordering
        // or entering tile `key` its complete identical leg fan!).
        for &cl_idx in &core_clusters {
            if let Some(cl) = topo.network.clusters.get(cl_idx) {
                for leg in &cl.legs {
                    core_corridors.insert(leg.corridor_idx);
                }
            }
        }

        // Pull complete bounded city-block cycles for enclosed seed corridors touching `key`
        // AFTER the 1-hop cluster ring so blocks straddling a 128 m tile border close
        // identically on BOTH adjacent tiles WITHOUT pulling 2-hop outer leg fans 300 m away!
        for ci in seed_corridors {
            if let Some(sides) = topo.corridor_enclosed_sides.get(ci) {
                for fid in sides.into_iter().flatten() {
                    if let Some(face_list) = topo.face_corridors.get(fid) {
                        core_corridors.extend(face_list.iter().copied());
                    }
                }
            }
        }

        let tile_mn = [key.0 as f64 * mesh::TILE_M, key.1 as f64 * mesh::TILE_M];
        let tile_mx = [tile_mn[0] + mesh::TILE_M, tile_mn[1] + mesh::TILE_M];

        let mut selected_clusters = core_clusters;
        for &ci in &core_corridors {
            let c = &topo.network.corridors[ci];
            selected_clusters.insert(c.start_cluster);
            selected_clusters.insert(c.end_cluster);
        }
        // Guarantee complete identical leg fans & neighbor junction/corridor shedding context
        // for EVERY cluster/corridor near tile `key`'s border so adjacent 128 m tiles solve
        // identical junctions, shedding decisions, and nearest-road sidewalk heights along
        // their shared border!
        let border_cl_pad = 36.0;
        let border_corr_pad = 24.0;
        for dx in -1..=1 {
            for dz in -1..=1 {
                if dx == 0 && dz == 0 {
                    continue;
                }
                let nk = (key.0 + dx, key.1 + dz);
                if let Some(n_cls) = topo.tile_clusters.get(&nk) {
                    for &cl_idx in n_cls {
                        if let Some(cl) = topo.network.clusters.get(cl_idx) {
                            if cl.center[0] >= tile_mn[0] - border_cl_pad
                                && cl.center[0] <= tile_mx[0] + border_cl_pad
                                && cl.center[1] >= tile_mn[1] - border_cl_pad
                                && cl.center[1] <= tile_mx[1] + border_cl_pad
                            {
                                selected_clusters.insert(cl_idx);
                            }
                        }
                    }
                }
                if let Some(n_corrs) = topo.tile_corridors.get(&nk) {
                    for &ci in n_corrs {
                        if let Some(c) = topo.network.corridors.get(ci) {
                            let (cmn, cmx) = geom2d::bbox(&c.points);
                            if cmx[0] >= tile_mn[0] - border_corr_pad
                                && cmn[0] <= tile_mx[0] + border_corr_pad
                                && cmx[1] >= tile_mn[1] - border_corr_pad
                                && cmn[1] <= tile_mx[1] + border_corr_pad
                            {
                                core_corridors.insert(ci);
                                selected_clusters.insert(c.start_cluster);
                                selected_clusters.insert(c.end_cluster);
                            }
                        }
                    }
                }
            }
        }
        // Expand complete leg fans for every cluster within `border_cl_pad` AND for both endpoint
        // clusters of every corridor passing within `16 m` of tile `key`'s border, so border
        // shedding (`build_junctions_and_shed`) agrees 100% identically across adjacent 128 m tiles!
        let mut border_endpoint_clusters: std::collections::BTreeSet<usize> =
            std::collections::BTreeSet::new();
        for &ci in &core_corridors {
            let c = &topo.network.corridors[ci];
            let (cmn, cmx) = geom2d::bbox(&c.points);
            if cmx[0] >= tile_mn[0] - 16.0
                && cmn[0] <= tile_mx[0] + 16.0
                && cmx[1] >= tile_mn[1] - 16.0
                && cmn[1] <= tile_mx[1] + 16.0
            {
                border_endpoint_clusters.insert(c.start_cluster);
                border_endpoint_clusters.insert(c.end_cluster);
            }
        }
        for cl_idx in border_endpoint_clusters {
            if let Some(cl) = topo.network.clusters.get(cl_idx) {
                for leg in &cl.legs {
                    core_corridors.insert(leg.corridor_idx);
                }
            }
        }
        for &ci in &core_corridors {
            let c = &topo.network.corridors[ci];
            selected_clusters.insert(c.start_cluster);
            selected_clusters.insert(c.end_cluster);
        }
        for _hop in 0..2 {
            let near_tile_clusters: Vec<usize> = selected_clusters
                .iter()
                .copied()
                .filter(|&cl_idx| {
                    topo.network.clusters.get(cl_idx).is_some_and(|cl| {
                        cl.center[0] >= tile_mn[0] - border_cl_pad
                            && cl.center[0] <= tile_mx[0] + border_cl_pad
                            && cl.center[1] >= tile_mn[1] - border_cl_pad
                            && cl.center[1] <= tile_mx[1] + border_cl_pad
                    })
                })
                .collect();
            let prev_c = core_corridors.len();
            for cl_idx in near_tile_clusters {
                if let Some(cl) = topo.network.clusters.get(cl_idx) {
                    for leg in &cl.legs {
                        core_corridors.insert(leg.corridor_idx);
                    }
                }
            }
            for &ci in &core_corridors {
                let c = &topo.network.corridors[ci];
                selected_clusters.insert(c.start_cluster);
                selected_clusters.insert(c.end_cluster);
            }
            if core_corridors.len() == prev_c {
                break;
            }
        }
        // Pull every `LevelSeam` touching ANY selected cluster or corridor (iterated to fixed
        // point for multi-level L3<->L2<->L1<->L0 chains) so elevated profiles weld identically!
        loop {
            let prev_c = core_corridors.len();
            let prev_cl = selected_clusters.len();
            for seam in &topo.network.level_seams {
                if core_corridors.contains(&seam.upper_corridor_idx)
                    || core_corridors.contains(&seam.lower_corridor_idx)
                    || selected_clusters.contains(&seam.cluster_idx)
                    || selected_clusters.contains(&seam.upper_cluster_idx)
                    || selected_clusters.contains(&seam.lower_cluster_idx)
                {
                    selected_clusters.insert(seam.cluster_idx);
                    selected_clusters.insert(seam.upper_cluster_idx);
                    selected_clusters.insert(seam.lower_cluster_idx);
                    core_corridors.insert(seam.upper_corridor_idx);
                    core_corridors.insert(seam.lower_corridor_idx);
                }
            }
            let added_corrs: Vec<usize> = core_corridors.iter().copied().collect();
            for ci in added_corrs {
                let c = &topo.network.corridors[ci];
                selected_clusters.insert(c.start_cluster);
                selected_clusters.insert(c.end_cluster);
            }
            if core_corridors.len() == prev_c && selected_clusters.len() == prev_cl {
                break;
            }
        }

        let sel_corr_vec: Vec<usize> = core_corridors.into_iter().collect();
        let sel_cl_vec: Vec<usize> = selected_clusters.into_iter().collect();
        let corr_remap: std::collections::HashMap<usize, usize> = sel_corr_vec
            .iter()
            .enumerate()
            .map(|(new_i, &old_i)| (old_i, new_i))
            .collect();
        let cl_remap: std::collections::HashMap<usize, usize> = sel_cl_vec
            .iter()
            .enumerate()
            .map(|(new_i, &old_i)| (old_i, new_i))
            .collect();

        let mut local_corridors = Vec::with_capacity(sel_corr_vec.len());
        let mut local_sections = Vec::with_capacity(sel_corr_vec.len());
        let mut local_enclosed_sides = Vec::with_capacity(sel_corr_vec.len());
        for (new_ci, &old_ci) in sel_corr_vec.iter().enumerate() {
            let mut c = topo.network.corridors[old_ci].clone();
            c.start_cluster = cl_remap[&c.start_cluster];
            c.end_cluster = cl_remap[&c.end_cluster];
            local_corridors.push(c);

            let mut sec = topo.sections[old_ci].clone();
            sec.corridor_idx = new_ci;
            local_sections.push(sec);

            local_enclosed_sides.push(
                topo.corridor_enclosed_sides
                    .get(old_ci)
                    .copied()
                    .unwrap_or([None, None]),
            );
        }

        let mut local_clusters = Vec::with_capacity(sel_cl_vec.len());
        let mut pinned_datums = std::collections::HashMap::with_capacity(sel_cl_vec.len());
        for &old_cl in &sel_cl_vec {
            let mut cl = topo.network.clusters[old_cl].clone();
            if let Some(&y) = topo.cluster_datums.get(old_cl) {
                pinned_datums.insert(cl.id, y);
            }
            cl.legs = cl
                .legs
                .into_iter()
                .filter_map(|mut l| {
                    let &new_ci = corr_remap.get(&l.corridor_idx)?;
                    l.corridor_idx = new_ci;
                    Some(l)
                })
                .collect();
            local_clusters.push(cl);
        }

        let mut local_seams = Vec::new();
        for seam in &topo.network.level_seams {
            if let (Some(&nb), Some(&nu), Some(&nl), Some(&nuc), Some(&nlc)) = (
                cl_remap.get(&seam.cluster_idx),
                cl_remap.get(&seam.upper_cluster_idx),
                cl_remap.get(&seam.lower_cluster_idx),
                corr_remap.get(&seam.upper_corridor_idx),
                corr_remap.get(&seam.lower_corridor_idx),
            ) {
                let mut s = seam.clone();
                s.cluster_idx = nb;
                s.upper_cluster_idx = nu;
                s.lower_cluster_idx = nl;
                s.upper_corridor_idx = nuc;
                s.lower_corridor_idx = nlc;
                local_seams.push(s);
            }
        }

        let local_net = network::CleanedNetwork {
            corridors: local_corridors,
            clusters: local_clusters,
            folded_footways: topo.network.folded_footways,
            merged_divided_pairs: topo.network.merged_divided_pairs,
            split_crossings: topo.network.split_crossings,
            level_seams: local_seams,
            auto_merged_gaps: topo.network.auto_merged_gaps,
        };

        // Clip auxiliary source records via Phase I O(1) tile index to the target tile + 64 m halo
        // instead of scanning all 170k+ citywide buildings & ways on every tile cook!
        let pad = 64.0;
        let local_source = topo.source_index.clip_aabb(
            source,
            [tile_mn[0] - pad, tile_mn[1] - pad],
            [tile_mx[0] + pad, tile_mx[1] + pad],
        );

        let eff_opts = if opts.real_paving && opts.paving_overlay.is_none() {
            StreetscapeBuildOptions {
                paving_overlay: topo.default_paving_overlay.as_ref(),
                ..opts
            }
        } else {
            opts
        };

        Self::finish_from_topology_slice(
            &format!("{}:tile_{}_{}", source.name, key.0, key.1),
            &local_source,
            local_net,
            local_sections,
            Some(&local_enclosed_sides),
            Some(&pinned_datums),
            Some(key),
            rb,
            terrain,
            &std::collections::HashSet::new(),
            eff_opts,
        )
    }

    /// Run the full worldwide S0–S9 pipeline using a bundled rulebook matching `source.rulebook_id`.
    pub fn build(
        source: &ingest::SourceNetwork,
        terrain: &dyn heights::ElevationSampler,
    ) -> Result<Self> {
        let rb = Rulebook::bundled(&source.rulebook_id)?;
        Self::build_with_rulebook(source, &rb, terrain)
    }

    /// Run the full worldwide S0–S9 pipeline with an explicit `Rulebook`.
    pub fn build_with_rulebook(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
    ) -> Result<Self> {
        Self::build_with_options(source, rb, terrain, None, false)
    }

    /// Run the full worldwide S0–S9 pipeline with an explicit `Rulebook` and optional
    /// 3-tier `--real-paving` material resolution (Tier 1 OSM tags -> Tier 2 optional
    /// `PavingOverlay` -> Tier 3 `Rulebook` palette + per-block slab variation).
    pub fn build_with_options(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        paving_overlay: Option<&paving_material::PavingOverlay>,
        real_paving: bool,
    ) -> Result<Self> {
        Self::build_with_build_options(
            source,
            rb,
            terrain,
            StreetscapeBuildOptions {
                paving_overlay,
                real_paving,
                switchback_streets: false,
                surveyed_frontages: false,
                ..Default::default()
            },
        )
    }

    /// Run the full worldwide S0–S9 pipeline with explicit [`StreetscapeBuildOptions`]
    /// via Phase I (`build_topology`) + Phase II (`S3-S9`).
    pub fn build_with_build_options(
        source: &ingest::SourceNetwork,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        opts: StreetscapeBuildOptions<'_>,
    ) -> Result<Self> {
        let (patched_src_owned, switchback_way_ids) = if opts.switchback_streets {
            switchback::prepare_switchback_source(source, terrain, rb)?
        } else {
            (None, std::collections::HashSet::new())
        };
        let active_src = patched_src_owned.as_ref().unwrap_or(source);
        let topo = Self::build_topology_with_switchbacks(
            active_src,
            rb,
            terrain,
            &switchback_way_ids,
            opts.auto_merge_gaps,
            opts.surveyed_frontages,
        )?;
        let eff_opts = if opts.real_paving && opts.paving_overlay.is_none() {
            StreetscapeBuildOptions {
                paving_overlay: topo.default_paving_overlay.as_ref(),
                ..opts
            }
        } else {
            opts
        };
        Self::finish_from_topology_slice(
            &source.name,
            active_src,
            topo.network,
            topo.sections,
            Some(&topo.corridor_enclosed_sides),
            None,
            None,
            rb,
            terrain,
            &switchback_way_ids,
            eff_opts,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finish_from_topology_slice(
        world_name: &str,
        active_src: &ingest::SourceNetwork,
        mut network: network::CleanedNetwork,
        mut sections: Vec<section::CorridorSection>,
        corridor_enclosed_sides: Option<&[[Option<u64>; 2]]>,
        pinned_datums: Option<&std::collections::HashMap<u64, f64>>,
        target_tile: Option<(i32, i32)>,
        rb: &Rulebook,
        terrain: &dyn heights::ElevationSampler,
        switchback_way_ids: &std::collections::HashSet<String>,
        opts: StreetscapeBuildOptions<'_>,
    ) -> Result<Self> {
        let coverage = active_src.coverage_summary();
        let junctions = junction::build_junctions_and_shed(&mut network, &mut sections, rb)?;
        let blocks = blocks::build_blocks_full(
            &network,
            &sections,
            &junctions,
            rb,
            corridor_enclosed_sides,
            opts.surveyed_frontages,
            opts.switchback_streets && !switchback_way_ids.is_empty(),
        )?;
        let mut access = access::build_access_and_roadside(active_src, &network, &sections, &junctions, &blocks, rb)?;
        let mut contract = contract::build_street_contract_with_options(
            active_src,
            &network,
            &sections,
            &junctions,
            &blocks,
            &access,
            rb,
            opts.procedural_signs,
        )?;
        let mut handoff = structures_handoff::build_structures_handoff(&network, &sections, rb)?;
        let heights = heights::solve_heights_with_datums(
            &network,
            &sections,
            &junctions,
            &blocks,
            &access,
            terrain,
            rb,
            pinned_datums,
        )?;
        heights::apply_heights_to_contract(&network, &sections, &junctions, &heights, &mut contract, &mut handoff);
        contract::apply_contract_heights(&network, &sections, &junctions, &heights, terrain, &mut contract);
        let has_switchback_or_stairs = opts.switchback_streets
            && (!switchback_way_ids.is_empty()
                || network.corridors.iter().any(|c| c.stairway && c.level_id == 0));
        let mut switchbacks = if has_switchback_or_stairs {
            let mut layout = if !switchback_way_ids.is_empty() {
                switchback::build_switchback_layout(
                    &network,
                    &sections,
                    &junctions,
                    &heights,
                    active_src,
                    terrain,
                    rb,
                )?
            } else {
                switchback::SwitchbackLayout::default()
            };
            layout.stairways = stairway::build_stairways(
                &layout,
                &network,
                &sections,
                &junctions,
                &heights,
                terrain,
                rb,
            )?;
            layout
        } else {
            switchback::SwitchbackLayout::default()
        };
        let paving_plan = if opts.real_paving {
            let mut plan = paving_material::resolve_network_paving(&network, &junctions, opts.paving_overlay, rb)?;
            if !switchbacks.is_empty() {
                paving_material::apply_switchback_grade_paving(&mut plan, &switchbacks);
            }
            Some(plan)
        } else {
            None
        };
        switchbacks.deep_footings = opts.deep_footings;
        if !switchbacks.corridors.is_empty() {
            switchback::populate_switchback_plantings(
                &mut switchbacks,
                &network,
                paving_plan.as_ref(),
                &heights,
                terrain,
                rb,
            )?;
            access::append_switchback_roadside_zones(&mut access, &switchbacks);
        }
        let meshes = mesh::build_meshes_lod_full_for_tile(
            &network,
            &sections,
            &junctions,
            &blocks,
            &access,
            &contract,
            &heights,
            terrain,
            &mut handoff,
            mesh::StreetscapeLod::Near,
            paving_plan.as_ref(),
            &switchbacks,
            target_tile,
        );

        Ok(Self {
            name: world_name.to_string(),
            rulebook_id: rb.id().to_string(),
            coverage,
            network,
            sections,
            junctions,
            blocks,
            access,
            contract,
            heights,
            handoff,
            paving_plan,
            switchbacks,
            meshes,
            auto_merge_gaps: opts.auto_merge_gaps,
            source_buildings: active_src.buildings.clone(),
            target_tile,
        })
    }

    /// Build tile-clipped meshes at an alternate LOD (`Far` or `Coarse`) from this already-solved
    /// world without re-running S1–S8.
    pub fn build_lod_meshes(
        &self,
        terrain: &dyn heights::ElevationSampler,
        lod: mesh::StreetscapeLod,
    ) -> mesh::MeshWorld {
        let mut dummy_handoff = structures_handoff::StructuresHandoff::default();
        mesh::build_meshes_lod_full_for_tile(
            &self.network,
            &self.sections,
            &self.junctions,
            &self.blocks,
            &self.access,
            &self.contract,
            &self.heights,
            terrain,
            &mut dummy_handoff,
            lod,
            self.paving_plan.as_ref(),
            &self.switchbacks,
            self.target_tile,
        )
    }

    /// Convert this solved world into an offline SVG/HTML `ReportScene` with validation defects!
    pub fn to_report_scene(&self, id: &str, title: &str, description: &str) -> report::ReportScene {
        let val = validate::validate_world(self);
        let mut polygons = Vec::new();
        let mut polylines = Vec::new();
        let mut markers = Vec::new();

        for b in &self.blocks.blocks {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Sidewalk,
                label: format!("Block {} ({:.0} m²)", b.id, b.area_m2),
                points: b.kerb_loop.clone(),
            });
            if let Some(ref inner) = b.sidewalk_inner_loop {
                polygons.push(report::ReportPolygon {
                    layer: report::ReportLayerKind::Frontage,
                    label: format!("Block {} interior", b.id),
                    points: inner.clone(),
                });
            }
        }
        for ext in &self.blocks.exterior_strips {
            polygons.push(report::ReportPolygon {
                layer: if ext.kind == section::StripKind::Verge {
                    report::ReportLayerKind::GrassVerge
                } else {
                    report::ReportLayerKind::Sidewalk
                },
                label: format!("Exterior {:?} {}", ext.kind, ext.id),
                points: ext.polygon.clone(),
            });
        }
        for tc in &self.junctions.trimmed_corridors {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Carriageway,
                label: format!("Corridor {} (L{})", tc.corridor_id, tc.level_id),
                points: tc.carriageway_polygon.clone(),
            });
        }
        for j in &self.junctions.junctions {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::JunctionPolygon,
                label: format!("Junction {} ({:?}, {} legs)", j.cluster_id, j.kind, j.leg_mouths.len()),
                points: j.polygon.clone(),
            });
            for r in &j.curb_ramps {
                polygons.push(report::ReportPolygon {
                    layer: report::ReportLayerKind::CurbRamp,
                    label: format!("Curb ramp {}", r.id),
                    points: r.polygon.clone(),
                });
            }
        }
        for d in &self.access.driveways {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Driveway,
                label: format!("Driveway {}", d.source_id),
                points: d.apron_polygon.clone(),
            });
        }
        for lot in &self.access.parking_lots {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::ParkingLot,
                label: format!("Lot {} ({} stalls)", lot.source_id, lot.stalls.len()),
                points: lot.polygon.clone(),
            });
        }
        for mask in &self.contract.parking_map.no_park_masks {
            if matches!(
                mask.reason,
                contract::NoParkReason::RedCurbDaylighting
                    | contract::NoParkReason::HydrantClearance
                    | contract::NoParkReason::DrivewayApron
                    | contract::NoParkReason::BusZone
            ) {
                polygons.push(report::ReportPolygon {
                    layer: report::ReportLayerKind::NoParkMask,
                    label: format!("NoPark: {:?}", mask.reason),
                    points: mask.polygon_2d.clone(),
                });
            }
        }
        for bay in &self.contract.parking_map.bays {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::ParkingBay,
                label: format!("Legal {:?} {}", bay.kind, bay.id),
                points: bay.polygon_2d.clone(),
            });
        }
        for cw in &self.contract.pedestrian_graph.crosswalks {
            polygons.push(report::ReportPolygon {
                layer: report::ReportLayerKind::Crosswalk,
                label: format!("Crosswalk {:.1}m", cw.length_m),
                points: cw.polygon_2d.clone(),
            });
        }
        for lane in &self.contract.traffic_graph.lanes {
            let color = match lane.kind {
                section::StripKind::BikeOnly => "#34d399",
                section::StripKind::BusOnly => "#f87171",
                section::StripKind::TurnOnly => "#fbbf24",
                _ => "#93c5fd",
            };
            polylines.push(report::ReportPolyline {
                color: color.into(),
                width_m: 0.22,
                dashed: false,
                arrow: true,
                label: format!("Lane {} ({:?})", lane.id, lane.role),
                points: lane.centerline_3d.iter().map(|p| [p[0], p[2]]).collect(),
            });
        }
        for tree in &self.access.trees {
            markers.push(report::ReportMarker {
                pos: tree.pos,
                radius_m: 1.0,
                color: "#22c55e".into(),
                label: format!("Tree {:?} {}", tree.provenance, tree.id),
            });
        }

        let total_errors = val.total_errors();
        let tri_count: usize = self.meshes.tiles.values().map(|t| t.triangles()).sum();
        report::ReportScene {
            id: id.to_string(),
            title: title.to_string(),
            rulebook_id: self.rulebook_id.clone(),
            driving_side: format!("{:?}", self.contract.driving_side),
            description: description.to_string(),
            polygons,
            polylines,
            markers,
            defects: val.defects,
            coverage: self.coverage.clone(),
            metrics: vec![
                ("corridors".into(), self.network.corridors.len().to_string()),
                ("junctions".into(), self.junctions.junctions.len().to_string()),
                ("blocks".into(), self.blocks.blocks.len().to_string()),
                ("lanes".into(), self.contract.traffic_graph.lanes.len().to_string()),
                ("parking_bays".into(), self.contract.parking_map.bays.len().to_string()),
                ("signal_plans".into(), self.contract.signal_plans.len().to_string()),
                ("triangles".into(), tri_count.to_string()),
                ("errors".into(), total_errors.to_string()),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hardset::WORLD_HARD_SET;
    use crate::heights::{AnalyticHillElevation, FlatElevation};
    use crate::ingest::build_world_hardset_network;
    use crate::validate::validate_world;

    #[test]
    fn vertex_semantics_is_exact_32_bytes_and_stable_id_is_deterministic() {
        assert_eq!(std::mem::size_of::<VertexSemantics>(), 32);
        assert_eq!(std::mem::align_of::<VertexSemantics>(), 4);
        let a = stable_id("corridor", "way:23848405");
        let b = stable_id("corridor", "way:23848405");
        let c = stable_id("corridor", "way:23848406");
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn all_12_worldwide_hardset_topologies_pass_zero_error_validation_and_determinism() {
        for case in WORLD_HARD_SET {
            let src = build_world_hardset_network(case.id).unwrap();
            let hill = AnalyticHillElevation {
                base_y: 10.0,
                ridge_x: 10.0,
                ridge_height: 16.0,
                ridge_half_width: 45.0,
                cross_slope_z: 0.14,
            };
            let world1 = if case.id == "bridge-hill-ground-tunnel-corridor" {
                StreetscapeWorld::build(&src, &hill).unwrap()
            } else {
                StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap()
            };
            let world2 = if case.id == "bridge-hill-ground-tunnel-corridor" {
                StreetscapeWorld::build(&src, &hill).unwrap()
            } else {
                StreetscapeWorld::build(&src, &FlatElevation(0.0)).unwrap()
            };
            let rep = validate_world(&world1);
            assert!(
                rep.is_zero_error(),
                "{} failed validation: {:?} (defects: {:?})",
                case.id,
                rep,
                rep.defects
            );
            // 100% deterministic rebuild check!
            assert_eq!(world1.network.corridors.len(), world2.network.corridors.len(), "{}", case.id);
            assert_eq!(world1.contract.traffic_graph.lanes.len(), world2.contract.traffic_graph.lanes.len(), "{}", case.id);
            assert_eq!(world1.contract.parking_map.bays.len(), world2.contract.parking_map.bays.len(), "{}", case.id);
            let tris1: usize = world1.meshes.tiles.values().map(|t| t.triangles()).sum();
            let tris2: usize = world2.meshes.tiles.values().map(|t| t.triangles()).sum();
            assert_eq!(tris1, tris2, "{}: non-deterministic triangle count", case.id);
            assert!(tris1 > 0, "{}: emitted empty mesh", case.id);
        }
    }

    #[test]
    fn same_sf_network_builds_cleanly_under_sf_tokyo_and_amsterdam_rulebooks_with_zero_errors() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let sampler = heights::GridElevationSampler(&elev);
        let site = &hardset::SF_HARD_SET[0]; // real SF Market & Van Ness corridor
        let mut src = ingest::SourceNetwork::from_sf_sim_source(
            "sf-multi-region-test",
            &sim,
            None,
            Some((site.game_xz(), site.radius_m)),
        );
        for rb_id in ["us-ca-sf", "jp-tokyo", "nl-amsterdam"] {
            src.rulebook_id = rb_id.to_string();
            let w = StreetscapeWorld::build(&src, &sampler).unwrap();
            let rep = validate_world(&w);
            assert!(
                rep.is_zero_error(),
                "real SF network under rulebook {rb_id} had errors: {rep:?} (defects: {:?})",
                rep.defects
            );
        }
    }

    #[test]
    fn all_real_sf_hardset_sites_pass_zero_error_validation() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let sampler = heights::GridElevationSampler(&elev);
        let mut checked = 0usize;
        for site in hardset::SF_HARD_SET {
            let src = ingest::SourceNetwork::from_sf_sim_source(
                site.id,
                &sim,
                None,
                Some((site.game_xz(), site.radius_m)),
            );
            assert!(!src.ways.is_empty(), "SF site {} had 0 roads", site.id);
            let w = StreetscapeWorld::build(&src, &sampler).unwrap();
            let rep = validate_world(&w);
            assert!(
                rep.is_zero_error(),
                "SF Hard Set site {} failed validation: {:?} (defects: {:?})",
                site.id,
                rep,
                rep.defects
            );
            checked += 1;
        }
        assert_eq!(checked, hardset::SF_HARD_SET.len());
    }

    #[test]
    fn sf_citywide_distributed_tiles_pass_zero_error_validation() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let sim = eo_data::sim_source::SimSource::load(&paths).unwrap();
        let elev = eo_data::ElevationGrid::load(&paths).unwrap();
        let sampler = heights::GridElevationSampler(&elev);
        // Sample a citywide grid spanning downtown, Mission, Castro, Sunset, Richmond,
        // Marina, Pacific Heights, Potrero, Bernal, Bayview, Embarcadero, and Excelsior!
        let mut tiles_checked = 0usize;
        let mut total_corridors = 0usize;
        let mut total_junctions = 0usize;
        let mut total_bays = 0usize;
        for gz in (-3500..=6500).step_by(2000) {
            for gx in (-6500..=3500).step_by(2000) {
                let center = [gx as f64, gz as f64];
                let src = ingest::SourceNetwork::from_sf_sim_source(
                    &format!("sf-grid-{gx}-{gz}"),
                    &sim,
                    None,
                    Some((center, 96.0)),
                );
                if src.ways.is_empty() {
                    continue;
                }
                let w = StreetscapeWorld::build(&src, &sampler).unwrap();
                let rep = validate_world(&w);
                assert!(
                    rep.is_zero_error(),
                    "SF citywide sample ({gx}, {gz}) failed validation: {:?} (defects: {:?})",
                    rep,
                    rep.defects
                );
                tiles_checked += 1;
                total_corridors += w.network.corridors.len();
                total_junctions += w.junctions.junctions.len();
                total_bays += w.contract.parking_map.bays.len();
            }
        }
        assert!(tiles_checked >= 20, "expected >= 20 populated SF citywide tiles, got {tiles_checked}");
        assert!(total_corridors > 200);
        assert!(total_junctions > 50);
        assert!(total_bays > 50);
    }

    #[test]
    fn sem_flags_dark_paver_and_curb_color_bits_non_overlapping() {
        assert_eq!(sem_flags::DARK_PAVER, 1 << 16);
        assert_eq!(sem_flags::DARK_PAVER & sem_flags::ELEVATED, 0);
        assert_eq!(sem_flags::DARK_PAVER & sem_flags::CURB_COLOR_MASK, 0);
        assert_eq!(sem_flags::CURB_COLOR_MASK & ((1 << 13) - 1), 0);
        assert_eq!(sem_flags::curb_color_flags(1), sem_flags::CURB_COLOR_RED);
        assert_eq!(sem_flags::curb_color_flags(2), sem_flags::CURB_COLOR_YELLOW);
        assert_eq!(sem_flags::curb_color_flags(3), sem_flags::CURB_COLOR_GREEN);
        assert_eq!(sem_flags::curb_color_flags(4), sem_flags::CURB_COLOR_BLUE);
        assert_eq!(sem_flags::curb_color_flags(5), sem_flags::CURB_COLOR_WHITE);
    }
}
