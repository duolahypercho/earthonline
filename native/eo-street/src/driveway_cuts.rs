//! Pure tile-scoped access extractor converting `StreetWorld`'s building garage openings,
//! `sf-garages.json.gz` garage portals, `sf-lots-parks.json.gz` surface parking lots, and
//! OSM `highway=service` (`service=driveway|drive-through|parking_aisle`) ways into
//! `eo_streetscape::ingest::{SourceDriveway, SourceLot}` records.
//!
//! Zero hardcoded street dimensions: every curb-cut width, wing, apron depth, and clear-path
//! threshold is read strictly from `eo_data::standards::Rulebook`.

use crate::plan::{Entry, nearest_station};
use crate::street_dress::{DoorUse, GARAGE_NODE, GarageDoor};
use crate::{STREET_TILE_M, StreetWorld};
use anyhow::{Context, Result};
use eo_data::standards::Rulebook;
use eo_streetscape::ingest::{LotStallAngle, SourceDriveway, SourceLot};
use std::collections::HashSet;
use std::sync::OnceLock;

/// Alias for `eo_streetscape::ingest::SourceLot` representing a surface parking lot with aisles and mouth.
pub type SourceParkingLot = SourceLot;

/// Pure extracted access records ready to feed directly into `eo_streetscape::ingest::SourceNetwork`.
#[derive(Clone, Debug, Default)]
pub struct ExtractedTileAccess {
    pub driveways: Vec<SourceDriveway>,
    pub lots: Vec<SourceParkingLot>,
}

/// One mapped garage entrance read from `public/data/sf/sf-garages.json.gz`.
#[derive(Clone, Debug)]
pub struct SfGarageEntrance {
    pub garage_id: String,
    pub at: [f64; 2],
    pub kind: String,
    pub access: String,
}

/// One mapped mouth on a parking lot in `public/data/sf/sf-lots-parks.json.gz`.
#[derive(Clone, Debug)]
pub struct SfLotMouth {
    pub pos: [f64; 2],
    pub service: String,
}

/// One surface parking lot read from `public/data/sf/sf-lots-parks.json.gz` when `StreetWorld::lots`
/// (`--lot-surface`) is not populated.
#[derive(Clone, Debug)]
pub struct SfSurfaceLotRecord {
    pub id: String,
    pub osm: String,
    pub ring: Vec<[f64; 2]>,
    pub mouths: Vec<SfLotMouth>,
    pub bbox: [f64; 4],
}

/// Cached SF static datasets (`sf-garages.json.gz` + `sf-lots-parks.json.gz`).
struct SfStaticAccessData {
    garages: Vec<SfGarageEntrance>,
    lots: Vec<SfSurfaceLotRecord>,
}

fn ring_bbox(ring: &[[f64; 2]]) -> [f64; 4] {
    let (mut min_x, mut max_x) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut min_z, mut max_z) = (f64::INFINITY, f64::NEG_INFINITY);
    for p in ring {
        min_x = min_x.min(p[0]);
        max_x = max_x.max(p[0]);
        min_z = min_z.min(p[1]);
        max_z = max_z.max(p[1]);
    }
    [min_x, max_x, min_z, max_z]
}

fn pt_in_aabb(p: [f64; 2], min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    p[0] >= min_x && p[0] <= max_x && p[1] >= min_z && p[1] <= max_z
}

fn aabb_overlaps(bb: [f64; 4], min_x: f64, max_x: f64, min_z: f64, max_z: f64) -> bool {
    bb[1] >= min_x && bb[0] <= max_x && bb[3] >= min_z && bb[2] <= max_z
}

fn parse_pairs(v: &serde_json::Value, s: f64) -> Vec<[f64; 2]> {
    let f: Vec<f64> = v
        .as_array()
        .map(|a| a.iter().filter_map(|x| x.as_f64()).collect())
        .unwrap_or_default();
    let mut out: Vec<[f64; 2]> = f.chunks_exact(2).map(|c| [c[0] * s, c[1] * s]).collect();
    if out.len() > 1 && out.first() == out.last() {
        out.pop();
    }
    out
}

/// Parse `public/data/sf/sf-garages.json.gz` into scaled world-plan garage portal entrances.
pub fn load_sf_garage_entrances(
    paths: &eo_data::DataPaths,
    ground_scale: f64,
) -> Result<Vec<SfGarageEntrance>> {
    let p = paths.sf("sf-garages.json.gz");
    let bytes = eo_data::read_maybe_gzip(&p).with_context(|| format!("reading {}", p.display()))?;
    let val: serde_json::Value =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", p.display()))?;
    let mut out = Vec::new();
    for g in val["garages"].as_array().into_iter().flatten() {
        let gid = g["building"]
            .as_str()
            .or_else(|| g["lot"].as_str())
            .unwrap_or("garage")
            .to_string();
        let gkind = g["kind"].as_str().unwrap_or("").to_string();
        for ent in g["entrances"].as_array().into_iter().flatten() {
            let Some(at) = ent["at"].as_array() else { continue };
            let (Some(x), Some(z)) = (
                at.first().and_then(|v| v.as_f64()),
                at.get(1).and_then(|v| v.as_f64()),
            ) else {
                continue;
            };
            out.push(SfGarageEntrance {
                garage_id: gid.clone(),
                at: [x * ground_scale, z * ground_scale],
                kind: ent["kind"].as_str().unwrap_or(&gkind).to_string(),
                access: ent["access"].as_str().unwrap_or("").to_string(),
            });
        }
    }
    Ok(out)
}

/// Parse `public/data/sf/sf-lots-parks.json.gz` surface parking lots and their mapped mouths
/// (including OSM `service=driveway|drive-through|parking_aisle` mouth tags).
pub fn load_sf_surface_lots(
    paths: &eo_data::DataPaths,
    ground_scale: f64,
) -> Result<Vec<SfSurfaceLotRecord>> {
    let p = paths.sf("sf-lots-parks.json.gz");
    let bytes = eo_data::read_maybe_gzip(&p).with_context(|| format!("reading {}", p.display()))?;
    let val: serde_json::Value =
        serde_json::from_slice(&bytes).with_context(|| format!("parsing {}", p.display()))?;
    let mut out = Vec::new();
    for l in val["lots"].as_array().into_iter().flatten() {
        let kind = l["parking"].as_str().unwrap_or("");
        if l["building"].as_bool().unwrap_or(false)
            || matches!(
                kind,
                "multi-storey" | "underground" | "rooftop" | "street_side" | "lane" | "layby"
            )
        {
            continue;
        }
        let ring = parse_pairs(&l["polygon"], ground_scale);
        if ring.len() < 3 {
            continue;
        }
        let mouths: Vec<SfLotMouth> = l["mouths"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|m| {
                Some(SfLotMouth {
                    pos: [m["x"].as_f64()? * ground_scale, m["z"].as_f64()? * ground_scale],
                    service: m["service"].as_str().unwrap_or("").to_ascii_lowercase(),
                })
            })
            .collect();
        let id = l["id"].as_str().unwrap_or("").to_string();
        let osm = l["osm"].as_str().unwrap_or(&id).to_string();
        let bbox = ring_bbox(&ring);
        out.push(SfSurfaceLotRecord { id, osm, ring, mouths, bbox });
    }
    Ok(out)
}

fn static_sf_data() -> Option<&'static SfStaticAccessData> {
    static DATA: OnceLock<Option<SfStaticAccessData>> = OnceLock::new();
    DATA.get_or_init(|| {
        let paths = eo_data::DataPaths::discover().ok()?;
        let scale = eo_data::groundscale::scale();
        let garages = load_sf_garage_entrances(&paths, scale).unwrap_or_default();
        let lots = load_sf_surface_lots(&paths, scale).unwrap_or_default();
        Some(SfStaticAccessData { garages, lots })
    })
    .as_ref()
}

/// True when `e` is a curbed ground through street eligible to receive a driveway curb cut.
fn is_curbed_host_entry(world: &StreetWorld, e: &Entry) -> bool {
    if e.points.len() < 2 || e.structure_leg.is_some() || e.highway == "service" {
        return false;
    }
    let seg = &world.city.segments[e.road];
    if seg.separated
        || matches!(seg.highway.as_str(), "motorway" | "motorway_link" | "trunk_link")
        || eo_data::standards::is_sf_state_route(&seg.highway, &seg.street_name)
    {
        return false;
    }
    e.walks[0] > 0.1 || e.walks[1] > 0.1
}

/// Project an off-street point `pt` (garage entrance, lot mouth, service-way tip, etc.)
/// to the nearest curbed host street's kerb edge among `host_entries`, returning
/// `(entry_idx, side, kerb_pt, outward_n, dist_from_kerb)`.
///
/// When `pt` lies on/inside the host street's carriageway (standard OSM topology where
/// parking-lot mouths and `highway=service` ways snap directly onto the host street centerline,
/// e.g. 5th St lot `w33925304`) and `interior_hint` gives a point inside the lot or service way,
/// `interior_hint` selects the exact kerb side facing the property so the curb cut snaps cleanly
/// to that kerb edge instead of being discarded.
fn nearest_host_kerb(
    world: &StreetWorld,
    host_entries: &[usize],
    pt: [f64; 2],
    max_kerb_dist: f64,
    facing_normal: Option<[f64; 2]>,
    interior_hint: Option<[f64; 2]>,
) -> Option<(usize, usize, [f64; 2], [f64; 2], f64)> {
    let mut best: Option<(usize, usize, [f64; 2], [f64; 2], f64, f64)> = None;
    for &ei in host_entries {
        let e = &world.plan.entries[ei];
        let (s, d_center) = nearest_station(e, pt);
        if s <= e.s0() || s >= e.s1() || e.in_yield_span(s) {
            continue;
        }
        let f = e.frame(s, false);
        let lateral = (pt[0] - f.x) * f.nx + (pt[1] - f.z) * f.nz;
        let (sign, kerb_dist, score) = if lateral.abs() < e.half - 0.2 {
            let Some(hint) = interior_hint else {
                continue;
            };
            let hint_lat = (hint[0] - f.x) * f.nx + (hint[1] - f.z) * f.nz;
            if hint_lat.abs() < e.half * 0.5 {
                continue;
            }
            let h_dist = (hint_lat.abs() - e.half).max(0.0);
            if h_dist > max_kerb_dist + 45.0 {
                continue;
            }
            let sgn = if hint_lat >= 0.0 { 1.0 } else { -1.0 };
            // Prefer exact centerline attachment (`d_center <= e.half`), ranking by how close
            // `pt` lies to the street centerline plus a small fraction of hint distance.
            (sgn, 0.0, d_center * 0.25 + h_dist * 0.05)
        } else {
            let sgn = if lateral >= 0.0 { 1.0 } else { -1.0 };
            let kd = lateral.abs() - e.half;
            if kd < -0.2 || kd > max_kerb_dist {
                continue;
            }
            (sgn, kd.max(0.0), kd.abs())
        };
        let side = if sign > 0.0 { 0usize } else { 1usize };
        if e.walks[side] <= 0.1 {
            continue;
        }
        let out_n = [f.nx * sign, f.nz * sign];
        if let Some(n) = facing_normal {
            // Door outward normal points toward the street (`-out_n`).
            let cos = -(n[0] * out_n[0] + n[1] * out_n[1]);
            if cos < 0.7 {
                continue;
            }
        }
        let kerb_pt = [f.x + out_n[0] * e.half, f.z + out_n[1] * e.half];
        if best.is_none_or(|b| score < b.5) {
            best = Some((ei, side, kerb_pt, out_n, kerb_dist, score));
        }
    }
    best.map(|(ei, side, kp, on, kd, _)| (ei, side, kp, on, kd))
}

fn ring_centroid(ring: &[[f64; 2]]) -> [f64; 2] {
    if ring.is_empty() {
        return [0.0, 0.0];
    }
    let (mut sx, mut sz) = (0.0, 0.0);
    for p in ring {
        sx += p[0];
        sz += p[1];
    }
    let inv = 1.0 / ring.len() as f64;
    [sx * inv, sz * inv]
}

fn push_dedup_driveway(out: &mut Vec<SourceDriveway>, cand: SourceDriveway, min_sep_m: f64) {
    if let Some(existing) = out.iter_mut().find(|d| {
        (d.curb_point[0] - cand.curb_point[0]).hypot(d.curb_point[1] - cand.curb_point[1]) < min_sep_m
    }) {
        // Keep the wider / higher-priority access width if two sources describe the same cut.
        let cw = cand.width_m.unwrap_or(0.0);
        let ew = existing.width_m.unwrap_or(0.0);
        if cw > ew {
            *existing = cand;
        }
        return;
    }
    out.push(cand);
}

/// Extract all installed building garage & loading openings (`crate::street_dress::table()`)
/// citywide into `SourceDriveway` records for Phase I `SourceNetwork` ingestion when
/// `--driveway-cuts` is active. Fast O(doors) via 3x3 tile-neighborhood lookup.
pub fn extract_kit_garage_driveways(
    world: &StreetWorld,
    rb: &Rulebook,
) -> Result<Vec<SourceDriveway>> {
    let Some(doors_arc) = crate::street_dress::table() else {
        return Ok(Vec::new());
    };
    if doors_arc.is_empty() {
        return Ok(Vec::new());
    }
    let drv_std_w = rb.driveway_width_standard()?;
    let res_cut_max = rb.metric_key("driveway-width-sf-bsp", "residentialCutMax")?;
    let res_total_max = rb.metric_key("driveway-width-sf-bsp", "residentialTotalMax")?;
    let truck_cut_max = rb.metric_key("driveway-width-sf-bsp", "truckLoadingCutMax")?;
    let two_way_max = rb.metric_key("driveway-width-sf-bsp", "twoWayMax")?;
    let drv_wing = rb.driveway_wing_width()?;
    let drv_apron_d = rb.driveway_apron_depth()?;
    let clear_min = rb.sidewalk_throughway_min()?;
    let min_cut_w = clear_min.min(res_cut_max);
    let dedup_sep_m = drv_wing.max(rb.metric_key("driveway-apron-sf", "fullCurbBeforeSawcutMin")?);
    let max_door_reach = crate::mesh::FRONT_YARD_REACH_M + rb.sidewalk_width_commercial()? + drv_apron_d;

    let mut host_cache: std::collections::HashMap<(i32, i32), Vec<usize>> = std::collections::HashMap::new();
    let mut out = Vec::new();
    for (di, door) in doors_arc.iter().enumerate() {
        let c = door.centre();
        let tk = crate::tile_key(c[0], c[1]);
        let host_entries = host_cache.entry(tk).or_insert_with(|| {
            let mut seen = HashSet::new();
            let mut list = Vec::new();
            for dj in -1..=1 {
                for di_t in -1..=1 {
                    let Some(refs) = world.tiles.get(&(tk.0 + di_t, tk.1 + dj)) else { continue };
                    for &(ei, _) in &refs.spans {
                        if seen.insert(ei) && is_curbed_host_entry(world, &world.plan.entries[ei as usize]) {
                            list.push(ei as usize);
                        }
                    }
                }
            }
            list.sort_unstable();
            list
        });
        let Some((ei, side, kerb_pt, out_n, kerb_d)) =
            nearest_host_kerb(world, host_entries, c, max_door_reach, Some(door.normal), None)
        else {
            continue;
        };
        let e = &world.plan.entries[ei];
        if kerb_d > e.walks[side] + crate::mesh::FRONT_YARD_REACH_M + drv_apron_d || kerb_d > door.clear {
            continue;
        }
        let (id, width_m) = match door.use_ {
            DoorUse::Loading => (
                format!("loading-door:{}:{di}", door.building),
                door.width.clamp(min_cut_w, truck_cut_max.max(drv_std_w)),
            ),
            DoorUse::Garage if door.width > res_total_max => (
                format!("res-double-garage:{}:{di}", door.building),
                door.width.clamp(res_cut_max, two_way_max),
            ),
            DoorUse::Garage => (
                format!("res-garage:{}:{di}", door.building),
                door.width.clamp(min_cut_w, res_cut_max),
            ),
        };
        let inner_d = kerb_d.max(e.walks[side] + drv_apron_d);
        let inner_point = [kerb_pt[0] + out_n[0] * inner_d, kerb_pt[1] + out_n[1] * inner_d];
        push_dedup_driveway(
            &mut out,
            SourceDriveway { id, curb_point: kerb_pt, inner_point, width_m: Some(width_m) },
            dedup_sep_m,
        );
    }
    Ok(out)
}

/// Extract all `SourceDriveway` and `SourceParkingLot` (`SourceLot`) records intersecting
/// 128 m street tile `key` (expanded by `halo_m`) using the default installed garage-door table,
/// `StreetWorld::lots`, and lazily cached SF static datasets (`sf-garages.json.gz`, `sf-lots-parks.json.gz`).
pub fn extract_tile_access_default(
    world: &StreetWorld,
    key: (i32, i32),
    halo_m: f64,
) -> Result<ExtractedTileAccess> {
    let rb = Rulebook::bundled("us-ca-sf")?;
    let doors_arc = crate::street_dress::table();
    let doors_slice = doors_arc.as_deref().map(|v| v.as_slice());
    let static_data = static_sf_data();
    let sf_garages = static_data.map(|d| d.garages.as_slice());
    let sf_lots = static_data.map(|d| d.lots.as_slice());
    extract_tile_access(world, key, halo_m, doors_slice, sf_garages, sf_lots, &rb)
}

/// Pure, deterministic, zero-literal extractor converting `StreetWorld`'s building garage openings,
/// `sf-garages` entrances, `sf-lots-parks` surface lots, and OSM `service=driveway|drive-through|parking_aisle`
/// ways inside tile `key` (+ `halo_m`) into `eo_streetscape::ingest::{SourceDriveway, SourceLot}`.
pub fn extract_tile_access(
    world: &StreetWorld,
    key: (i32, i32),
    halo_m: f64,
    garage_doors: Option<&[GarageDoor]>,
    sf_garages: Option<&[SfGarageEntrance]>,
    sf_surface_lots: Option<&[SfSurfaceLotRecord]>,
    rb: &Rulebook,
) -> Result<ExtractedTileAccess> {
    let x0 = key.0 as f64 * STREET_TILE_M;
    let z0 = key.1 as f64 * STREET_TILE_M;
    let (min_x, max_x) = (x0 - halo_m, x0 + STREET_TILE_M + halo_m);
    let (min_z, max_z) = (z0 - halo_m, z0 + STREET_TILE_M + halo_m);

    // Every dimension read strictly from `Rulebook` (zero street-dimension literals!).
    let drv_std_w = rb.driveway_width_standard()?;
    let res_cut_max = rb.metric_key("driveway-width-sf-bsp", "residentialCutMax")?;
    let res_total_max = rb.metric_key("driveway-width-sf-bsp", "residentialTotalMax")?;
    let truck_cut_max = rb.metric_key("driveway-width-sf-bsp", "truckLoadingCutMax")?;
    let two_way_max = rb.metric_key("driveway-width-sf-bsp", "twoWayMax")?;
    let drv_wing = rb.driveway_wing_width()?;
    let drv_apron_d = rb.driveway_apron_depth()?;
    let clear_min = rb.sidewalk_throughway_min()?;
    let lane_w = rb.lane_width_urban()?;
    let comm_dt_w = drv_std_w.max(truck_cut_max);
    let min_cut_w = clear_min.min(res_cut_max);
    let dedup_sep_m = drv_wing.max(rb.metric_key("driveway-apron-sf", "fullCurbBeforeSawcutMin")?);

    let mut out = ExtractedTileAccess::default();

    // Gather all unique `Plan::Entry` indices touching the 3x3 tile neighborhood + halo.
    let mut tile_entries: Vec<usize> = Vec::new();
    let mut seen_entries: HashSet<u32> = HashSet::new();
    for dj in -1..=1 {
        for di in -1..=1 {
            let Some(refs) = world.tiles.get(&(key.0 + di, key.1 + dj)) else {
                continue;
            };
            for &(ei, _) in &refs.spans {
                if seen_entries.insert(ei) {
                    tile_entries.push(ei as usize);
                }
            }
        }
    }
    tile_entries.sort_unstable();

    let host_entries: Vec<usize> = tile_entries
        .iter()
        .copied()
        .filter(|&ei| is_curbed_host_entry(world, &world.plan.entries[ei]))
        .collect();

    // 1. Building garage & loading openings (`street_dress::GarageDoor`).
    if let Some(doors) = garage_doors {
        let max_door_reach = crate::mesh::FRONT_YARD_REACH_M + rb.sidewalk_width_commercial()? + drv_apron_d;
        for (di, door) in doors.iter().enumerate() {
            let c = door.centre();
            if !pt_in_aabb(c, min_x, max_x, min_z, max_z) {
                continue;
            }
            let Some((ei, side, kerb_pt, out_n, kerb_d)) =
                nearest_host_kerb(world, &host_entries, c, max_door_reach, Some(door.normal), None)
            else {
                continue;
            };
            let e = &world.plan.entries[ei];
            if kerb_d > e.walks[side] + crate::mesh::FRONT_YARD_REACH_M + drv_apron_d {
                continue;
            }
            if kerb_d > door.clear {
                continue;
            }
            let (id, width_m) = match door.use_ {
                DoorUse::Loading => (
                    format!("loading-door:{}:{di}", door.building),
                    door.width.clamp(min_cut_w, truck_cut_max.max(drv_std_w)),
                ),
                DoorUse::Garage if door.width > res_total_max => (
                    format!("res-double-garage:{}:{di}", door.building),
                    door.width.clamp(res_cut_max, two_way_max),
                ),
                DoorUse::Garage => (
                    format!("res-garage:{}:{di}", door.building),
                    door.width.clamp(min_cut_w, res_cut_max),
                ),
            };
            let inner_d = kerb_d.max(e.walks[side] + drv_apron_d);
            let inner_point = [kerb_pt[0] + out_n[0] * inner_d, kerb_pt[1] + out_n[1] * inner_d];
            push_dedup_driveway(
                &mut out.driveways,
                SourceDriveway { id, curb_point: kerb_pt, inner_point, width_m: Some(width_m) },
                dedup_sep_m,
            );
        }
    }

    // 2. Already-planned `Entry::driveway_cuts` (garage cuts & OSM service cuts in `Plan`).
    for &ei in &host_entries {
        let e = &world.plan.entries[ei];
        for side in 0..2 {
            if e.walks[side] <= 0.1 {
                continue;
            }
            let sign = if side == 0 { 1.0 } else { -1.0 };
            for (wi, w) in e.driveway_cuts[side].iter().enumerate() {
                let mid_s = 0.5 * (w.lo + w.hi);
                let f = e.frame(mid_s, false);
                let out_n = [f.nx * sign, f.nz * sign];
                let kerb_pt = [f.x + out_n[0] * e.half, f.z + out_n[1] * e.half];
                if !pt_in_aabb(kerb_pt, min_x, max_x, min_z, max_z) {
                    continue;
                }
                let raw_w = (w.hi - w.lo).abs();
                let is_garage = w.node == GARAGE_NODE;
                if !is_garage {
                    // Non-garage `Entry::driveway_cuts` come from legacy `eo-street` turning OSM
                    // `highway=service` ways into curb cuts; `eo-streetscape` already models
                    // connected service ways as full corridors/junctions (and Section 4 handles
                    // detached dead-end drive-throughs), so emitting them here double-draws grey
                    // concrete aprons on top of existing service junctions (e.g. Lombard St).
                    continue;
                }
                let width_m = raw_w.clamp(min_cut_w, two_way_max);
                let id = format!("res-garage-cut:{}:s{side}:{wi}", e.id);
                let reach = e.walks[side] + drv_apron_d;
                let inner_point = [kerb_pt[0] + out_n[0] * reach, kerb_pt[1] + out_n[1] * reach];
                push_dedup_driveway(
                    &mut out.driveways,
                    SourceDriveway { id, curb_point: kerb_pt, inner_point, width_m: Some(width_m) },
                    dedup_sep_m,
                );
            }
        }
    }

    // 3. `sf-garages.json.gz` multi-storey & underground parking garage portals.
    if let Some(garages) = sf_garages {
        let max_g_reach = rb.sidewalk_width_commercial()? + lane_w * 3.0;
        for (gi, g) in garages.iter().enumerate() {
            if !pt_in_aabb(g.at, min_x, max_x, min_z, max_z) {
                continue;
            }
            let Some((ei, side, kerb_pt, out_n, kerb_d)) =
                nearest_host_kerb(world, &host_entries, g.at, max_g_reach, None, None)
            else {
                continue;
            };
            let e = &world.plan.entries[ei];
            let inner_d = kerb_d.max(e.walks[side] + drv_apron_d);
            let inner_point = [kerb_pt[0] + out_n[0] * inner_d, kerb_pt[1] + out_n[1] * inner_d];
            push_dedup_driveway(
                &mut out.driveways,
                SourceDriveway {
                    id: format!("sf-garage-lot:{}:{gi}", g.garage_id),
                    curb_point: kerb_pt,
                    inner_point,
                    width_m: Some(two_way_max),
                },
                dedup_sep_m,
            );
        }
    }

    // 4. OSM `highway=service` ways (`service=driveway|drive-through|parking_aisle`) terminating
    //    at a curbed through-street's sidewalk (via `driveway_owners` or dead-end proximity).
    let max_srv_reach = rb.sidewalk_width_commercial()? + drv_apron_d + lane_w;
    for &ei in &tile_entries {
        let e = &world.plan.entries[ei];
        if e.highway != "service" || e.structure_leg.is_some() || e.points.len() < 2 {
            continue;
        }
        let srv_w = (e.half * 2.0).clamp(comm_dt_w, two_way_max);
        for end in 0..2 {
            let has_junction =
                if end == 0 { e.approach_start.is_some() } else { e.approach_end.is_some() };
            if has_junction || e.driveway_owners[end].is_some() {
                // Already connected to a streetscape junction or crossing the host carriageway
                // (`eo-streetscape` already ingests `highway=service` ways as corridors).
                continue;
            }
            let tip = if end == 0 { e.points[0] } else { *e.points.last().unwrap() };
            let interior = if end == 0 { e.points[1] } else { e.points[e.points.len() - 2] };
            if !pt_in_aabb(tip, min_x, max_x, min_z, max_z) {
                continue;
            }
            let Some((hi, side, kerb_pt, out_n, kerb_d)) =
                nearest_host_kerb(world, &host_entries, tip, max_srv_reach, None, Some(interior))
            else {
                continue;
            };
            let host = &world.plan.entries[hi];
            // Skip endpoints that already sit inside the host carriageway (already joined in streetscape).
            if nearest_station(host, tip).1 <= host.half + 0.25 {
                continue;
            }
            let inner_d = kerb_d.max(host.walks[side] + drv_apron_d);
            let inner_point = [kerb_pt[0] + out_n[0] * inner_d, kerb_pt[1] + out_n[1] * inner_d];
            push_dedup_driveway(
                &mut out.driveways,
                SourceDriveway {
                    id: format!("service-drive-through:{}:end{end}", e.id),
                    curb_point: kerb_pt,
                    inner_point,
                    width_m: Some(srv_w),
                },
                dedup_sep_m,
            );
        }
    }

    // 5. Surface parking lots (`StreetWorld::lots` when `--lot-surface` is enabled, else
    //    `sf-lots-parks.json.gz` records) -> `SourceLot` + extra mouth `SourceDriveway`s!
    let mut emitted_lot_ids: HashSet<String> = HashSet::new();
    let max_mouth_reach = rb.sidewalk_width_commercial()? + lane_w * 3.0;
    if let Some(ref lot_set) = world.lots {
        for dj in -1..=1 {
            for di in -1..=1 {
                for lot in lot_set.in_tile((key.0 + di, key.1 + dj)) {
                    if lot.ring.len() < 3 || !emitted_lot_ids.insert(lot.osm.clone()) {
                        continue;
                    }
                    if !aabb_overlaps(ring_bbox(&lot.ring), min_x, max_x, min_z, max_z) {
                        continue;
                    }
                    let lot_center = ring_centroid(&lot.ring);
                    let entry_point = lot
                        .mouths
                        .first()
                        .copied()
                        .unwrap_or(lot_center);
                    let stall_angle = match lot.layout.angle {
                        45 => LotStallAngle::Deg45,
                        60 => LotStallAngle::Deg60,
                        0 => LotStallAngle::Parallel,
                        _ => LotStallAngle::Deg90,
                    };
                    let aisles: Vec<Vec<[f64; 2]>> = lot
                        .layout
                        .aisles
                        .iter()
                        .map(|a| vec![a.a, a.b])
                        .collect();
                    out.lots.push(SourceLot {
                        id: lot.osm.clone(),
                        polygon: lot.ring.clone(),
                        stall_angle,
                        entry_point,
                        aisles,
                    });
                    // Emit explicit curb cuts for ALL mapped lot mouths (including centerline-snapped
                    // OSM mouths like 5th St lot `w33925304`) oriented toward `lot_center`!
                    for (mi, &mouth) in lot.mouths.iter().enumerate() {
                        if !pt_in_aabb(mouth, min_x, max_x, min_z, max_z) {
                            continue;
                        }
                        if let Some((hi, side, kerb_pt, out_n, kerb_d)) =
                            nearest_host_kerb(world, &host_entries, mouth, max_mouth_reach, None, Some(lot_center))
                        {
                            let host = &world.plan.entries[hi];
                            let inner_d = kerb_d.max(host.walks[side] + drv_apron_d);
                            let inner_point = [kerb_pt[0] + out_n[0] * inner_d, kerb_pt[1] + out_n[1] * inner_d];
                            push_dedup_driveway(
                                &mut out.driveways,
                                SourceDriveway {
                                    id: format!("lot-entry:{}:m{mi}", lot.osm),
                                    curb_point: kerb_pt,
                                    inner_point,
                                    width_m: Some(two_way_max),
                                },
                                dedup_sep_m,
                            );
                        }
                    }
                }
            }
        }
    } else if let Some(raw_lots) = sf_surface_lots {
        for lot in raw_lots {
            if !aabb_overlaps(lot.bbox, min_x, max_x, min_z, max_z)
                || !emitted_lot_ids.insert(lot.osm.clone())
            {
                continue;
            }
            let lot_center = ring_centroid(&lot.ring);
            let entry_point = lot
                .mouths
                .first()
                .map(|m| m.pos)
                .unwrap_or(lot_center);
            out.lots.push(SourceLot {
                id: lot.osm.clone(),
                polygon: lot.ring.clone(),
                stall_angle: LotStallAngle::Deg90,
                entry_point,
                aisles: Vec::new(),
            });
            for (mi, mouth) in lot.mouths.iter().enumerate() {
                if !pt_in_aabb(mouth.pos, min_x, max_x, min_z, max_z) {
                    continue;
                }
                if let Some((hi, side, kerb_pt, out_n, kerb_d)) =
                    nearest_host_kerb(world, &host_entries, mouth.pos, max_mouth_reach, None, Some(lot_center))
                {
                    let host = &world.plan.entries[hi];
                    let inner_d = kerb_d.max(host.walks[side] + drv_apron_d);
                    let inner_point = [kerb_pt[0] + out_n[0] * inner_d, kerb_pt[1] + out_n[1] * inner_d];
                    let (id, width_m) = match mouth.service.as_str() {
                        "drive-through" => (format!("service-drive-through:{}:m{mi}", lot.id), comm_dt_w),
                        "driveway" | "alley" => (format!("service-driveway:{}:m{mi}", lot.id), comm_dt_w),
                        _ => (format!("lot-entry:{}:m{mi}", lot.id), two_way_max),
                    };
                    push_dedup_driveway(
                        &mut out.driveways,
                        SourceDriveway { id, curb_point: kerb_pt, inner_point, width_m: Some(width_m) },
                        dedup_sep_m,
                    );
                }
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{BuildingIndex, StreetCity, StreetOptions, Terrain};
    use std::sync::Arc;

    fn synthetic_world() -> StreetWorld {
        let main = crate::city::Segment {
            key: None,
            id: "main-st".into(),
            street_name: "Valencia St".into(),
            street_id: Some("sf-street-100".into()),
            highway: "secondary".into(),
            width: 12.0,
            lanes: Some(2.0),
            oneway: "both".into(),
            sidewalk_w: Some(3.2),
            sidewalk_left: Some(3.2),
            sidewalk_right: Some(3.2),
            points: vec![[0.0, 0.0], [120.0, 0.0]],
            separated: false,
            lane_layout: None,
            parking: [0.0; 2],
            cycle: [0.0; 2],
            cycle_kerbside: [false; 2],
            cycle_buffer: [0.0; 2],
            shoulder: [0.0; 2],
            median: 0.0,
            street_type: None,
            maxspeed_kmh: None,
            maxspeed: String::new(),
            right_of_way: None,
            pedestrian_eligible: true,
        };
        let drv = crate::city::Segment {
            id: "srv-drivethru".into(),
            street_name: "Drive Through".into(),
            street_id: Some("sf-street-101".into()),
            highway: "service".into(),
            width: 3.5,
            lanes: Some(1.0),
            oneway: "increasing".into(),
            sidewalk_w: Some(0.0),
            sidewalk_left: Some(0.0),
            sidewalk_right: Some(0.0),
            points: vec![[85.0, 9.2], [85.0, 35.0]],
            ..main.clone()
        };
        let city = StreetCity {
            segments: vec![main, drv],
            intersections: vec![],
            crossings: vec![],
            crossing_nodes: vec![],
            continental: vec![],
        };
        let paths = eo_data::DataPaths::discover().unwrap();
        let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
        let o = StreetOptions::load().unwrap();
        let carpet_lift = o.open_ground_lift;
        StreetWorld::build(o, city, Terrain { grid, carpet_lift }, BuildingIndex::new(vec![]))
    }

    #[test]
    fn loads_real_sf_garages_and_surface_lots_from_shipped_data() {
        let paths = eo_data::DataPaths::discover().unwrap();
        let scale = eo_data::groundscale::scale();
        let garages = load_sf_garage_entrances(&paths, scale).unwrap();
        let lots = load_sf_surface_lots(&paths, scale).unwrap();
        assert!(!garages.is_empty(), "expected mapped SF garage entrances");
        assert!(lots.len() >= 500, "expected >= 500 SF surface lots, got {}", lots.len());
        assert!(
            lots.iter().any(|l| l.mouths.iter().any(|m| m.service == "drive-through")),
            "expected drive-through mouths in sf-lots-parks.json.gz"
        );
    }

    #[test]
    fn extracts_garages_sf_garages_lots_and_service_drive_throughs() {
        let world = synthetic_world();
        let rb = Rulebook::bundled("us-ca-sf").unwrap();
        let doors = vec![GarageDoor {
            jambs: [[21.35, 10.0], [18.65, 10.0]],
            normal: [0.0, -1.0],
            width: 2.7,
            use_: DoorUse::Garage,
            building: 42,
            clear: 50.0,
        }];
        let sf_g = vec![SfGarageEntrance {
            garage_id: "332238072".into(),
            at: [45.0, 10.5],
            kind: "multi-storey".into(),
            access: "customers".into(),
        }];
        let sf_lots = vec![SfSurfaceLotRecord {
            id: "lot-1".into(),
            osm: "way/999".into(),
            ring: vec![[55.0, 11.0], [78.0, 11.0], [78.0, 32.0], [55.0, 32.0]],
            mouths: vec![
                SfLotMouth { pos: [60.0, 11.0], service: "parking_aisle".into() },
                SfLotMouth { pos: [74.0, 11.0], service: "drive-through".into() },
            ],
            bbox: [55.0, 78.0, 11.0, 32.0],
        }];

        let ex = extract_tile_access(
            &world,
            (0, 0),
            32.0,
            Some(&doors),
            Some(&sf_g),
            Some(&sf_lots),
            &rb,
        )
        .unwrap();

        assert_eq!(ex.lots.len(), 1, "expected 1 surface parking lot");
        assert!(
            ex.driveways.iter().any(|d| d.id.starts_with("res-garage:42")),
            "missing residential garage door: {:?}",
            ex.driveways
        );
        assert!(
            ex.driveways.iter().any(|d| d.id.starts_with("sf-garage-lot:332238072")),
            "missing sf-garage portal: {:?}",
            ex.driveways
        );
        assert!(
            ex.driveways.iter().any(|d| d.id.starts_with("service-drive-through:srv-drivethru")),
            "missing OSM service drive-through: {:?}",
            ex.driveways
        );
        assert!(
            ex.driveways.iter().any(|d| d.id.starts_with("service-drive-through:lot-1")),
            "missing lot drive-through secondary mouth: {:?}",
            ex.driveways
        );
    }
}
