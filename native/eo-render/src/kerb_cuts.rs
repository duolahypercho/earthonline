//! (`--street-dress`) The garage-door table the street pass cuts kerbs at
//! (eo-street `street_dress`): every storey-0 `roller` opening the building kit
//! plans on a frame edge, with its jambs, the wall's outward normal, its width,
//! what it serves (a garage, or a loading door on a commercial or industrial
//! archetype) and how far the ground before it stays clear of other footprints.
//!
//! The positions are the kit's own: each record the kit draws (not one the
//! authored registry draws, `KitCity::excluded`) is planned with
//! `eo_kit::pipeline::plan_building`, as the kit tiles plan it (the floor does not
//! move a plan's positions). Archetypes that never plan a roller door (Victorian
//! rows, period paint, civic concrete) are classified and skipped unplanned.
//!
//! Planning the city is expensive, so the table is cached on disk under
//! `<cache>/street-dress/`, keyed by the kit's own inputs key (the planner's port
//! version and source digest, its rule switches, the ground scale, the city data)
//! with the row-front rule and the authored exclusions; read warm in a few
//! milliseconds. Nothing here runs with the switch off.

use eo_street::BuildingIndex;
use eo_street::street_dress::{DoorUse, GarageDoor};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Bump when the table's contents or format change.
const TABLE_VERSION: &str = "kerb-cuts-table-v1";
const MAGIC: &[u8; 8] = b"EOKCUT01";
/// The clear ground before a door is looked for this far out (m), in these steps (m),
/// from just off the wall (m). The street pass reads no farther than the walk plus
/// its yard reach; drawing tolerances, not street dimensions.
const CLEAR_SEARCH_M: f64 = 40.0;
const CLEAR_STEP_M: f64 = 0.25;
const CLEAR_START_M: f64 = 0.3;

/// What a roller door on archetype `arch` serves; None for an archetype that never plans one.
pub fn door_use(arch: &str) -> Option<DoorUse> {
    use eo_kit::classify::*;
    match arch {
        STUCCO_ROW | COTTAGE_GARAGE | MIDCENTURY_STUCCO | EDWARDIAN_FLATS | BAY_WINDOW_APARTMENT => Some(DoorUse::Garage),
        SOMA_WAREHOUSE | INDUSTRIAL_SHED | DOWNTOWN_TOWER | RETAIL_STRIP => Some(DoorUse::Loading),
        _ => None,
    }
}

/// The storey-0 roller doors of one planned building `b`.
pub fn doors_of(planned: &eo_kit::pipeline::Planned, b: u32, use_: DoorUse) -> Vec<GarageDoor> {
    let mut out = vec![];
    for rec in &planned.plan.edges {
        let Some(e) = planned.frame.edges.iter().find(|e| e.index == rec.index) else { continue };
        for op in rec.openings.iter().filter(|op| op.storey == 0 && op.type_ == "roller") {
            let at = |s: f64| [e.start.x + e.u.x * s, e.start.z + e.u.z * s];
            let width = (op.s1 - op.s0).abs();
            if !(width > 0.5) {
                continue;
            }
            out.push(GarageDoor { jambs: [at(op.s0), at(op.s1)], normal: [e.n.x, e.n.z], width, use_, building: b, clear: CLEAR_SEARCH_M });
        }
    }
    out
}

/// How far out along the door's normal the ground stays clear of other footprints.
fn clear_of(d: &GarageDoor, bi: &BuildingIndex) -> f64 {
    let c = d.centre();
    let mut t = CLEAR_START_M;
    while t < CLEAR_SEARCH_M {
        if let Some(k) = bi.at(c[0] + d.normal[0] * t, c[1] + d.normal[1] * t) {
            if k != d.building {
                return t;
            }
        }
        t += CLEAR_STEP_M;
    }
    CLEAR_SEARCH_M
}

/// The table of every kit record's storey-0 roller doors, planned on `threads` threads.
pub fn build_table(kc: &eo_kit::city::KitCity, bi: &BuildingIndex, threads: usize) -> Vec<GarageDoor> {
    let next = AtomicUsize::new(0);
    let n = kc.records.len();
    const CHUNK: usize = 256;
    let mut parts: Vec<(usize, Vec<GarageDoor>)> = std::thread::scope(|s| {
        let handles: Vec<_> = (0..threads.max(1))
            .map(|_| {
                s.spawn(|| {
                    let mut got = vec![];
                    loop {
                        let start = next.fetch_add(CHUNK, Ordering::Relaxed);
                        if start >= n {
                            break;
                        }
                        let mut doors = vec![];
                        for i in start..(start + CHUNK).min(n) {
                            if kc.excluded.contains(&i) {
                                continue;
                            }
                            let rec = &kc.records[i];
                            let Some(c) = eo_kit::pipeline::classify_loaded(rec) else { continue };
                            let Some(use_) = door_use(c.archetype) else { continue };
                            let Some(p) = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, 0.0) else { continue };
                            for mut d in doors_of(&p, i as u32, use_) {
                                d.clear = clear_of(&d, bi);
                                doors.push(d);
                            }
                        }
                        got.push((start, doors));
                    }
                    got
                })
            })
            .collect();
        handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    parts.sort_by_key(|p| p.0);
    parts.into_iter().flat_map(|p| p.1).collect()
}

/// The table's cache key: the kit's inputs key (no palette, no streets), the
/// row-front rule and the authored exclusions.
pub fn table_key(repo_root: &Path, cache_dir: Option<&Path>) -> String {
    eo_data::roof_colours::install(repo_root); // as the kit city's thread does, before the key reads it
    // (`--lidar-roofs`) as the kit city's thread does: the planner and `inputs_key_with`'s
    // `rules_cache_tag` (which carries `roof_plan::cache_tag`) read the LiDAR massing table.
    if eo_kit::roof_plan::enabled() {
        eo_data::lidar_buildings::install(repo_root, cache_dir);
    }
    let mut h = Sha256::new();
    h.update(TABLE_VERSION.as_bytes());
    h.update(crate::kit::inputs_key_with(repo_root, &[], false, "").as_bytes());
    h.update(eo_kit::pipeline::row_front_cache_tag().as_bytes());
    let mut ex: Vec<String> = eo_kit::city::load_exclusions().into_iter().collect();
    ex.sort();
    for id in ex {
        h.update(id.as_bytes());
        h.update([0u8]);
    }
    h.finalize().iter().take(8).map(|b| format!("{b:02x}")).collect()
}

fn encode(doors: &[GarageDoor]) -> Vec<u8> {
    let mut b = Vec::with_capacity(16 + doors.len() * 77);
    b.extend_from_slice(MAGIC);
    b.extend_from_slice(&(doors.len() as u64).to_le_bytes());
    for d in doors {
        for v in [d.jambs[0][0], d.jambs[0][1], d.jambs[1][0], d.jambs[1][1], d.normal[0], d.normal[1], d.width, d.clear] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.extend_from_slice(&d.building.to_le_bytes());
        b.push(match d.use_ {
            DoorUse::Garage => 0,
            DoorUse::Loading => 1,
        });
    }
    b
}

fn decode(b: &[u8]) -> Option<Vec<GarageDoor>> {
    const REC: usize = 8 * 8 + 4 + 1;
    if b.len() < 16 || &b[..8] != MAGIC {
        return None;
    }
    let n = u64::from_le_bytes(b[8..16].try_into().ok()?) as usize;
    if b.len() != 16 + n * REC {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    for r in b[16..].chunks_exact(REC) {
        let f = |k: usize| f64::from_le_bytes(r[k * 8..k * 8 + 8].try_into().unwrap());
        out.push(GarageDoor {
            jambs: [[f(0), f(1)], [f(2), f(3)]],
            normal: [f(4), f(5)],
            width: f(6),
            clear: f(7),
            building: u32::from_le_bytes(r[64..68].try_into().unwrap()),
            use_: if r[68] == 1 { DoorUse::Loading } else { DoorUse::Garage },
        });
    }
    Some(out)
}

fn table_path(cache_dir: &Path, key: &str) -> PathBuf {
    cache_dir.join("street-dress").join(format!("kerb-doors-{key}.bin"))
}

/// The table: read from `cache_dir` when it is there, else built (from `city`, or
/// the city loaded here) and written. `(doors, warm, ms)`.
pub fn load_or_build(repo_root: &Path, cache_dir: Option<&Path>, city: Option<&eo_data::City>) -> anyhow::Result<(Vec<GarageDoor>, bool, f64)> {
    let t = std::time::Instant::now();
    let key = table_key(repo_root, cache_dir);
    if let Some(dir) = cache_dir {
        if let Some(doors) = std::fs::read(table_path(dir, &key)).ok().and_then(|b| decode(&b)) {
            return Ok((doors, true, t.elapsed().as_secs_f64() * 1e3));
        }
    }
    let loaded;
    let city = match city {
        Some(c) => c,
        None => {
            loaded = eo_data::City::load(&eo_data::DataPaths::discover()?)?;
            &loaded
        }
    };
    let tenancy = eo_kit::tenancy::Tenancy::load(repo_root).map_err(|e| anyhow::anyhow!(e))?;
    let kc = eo_kit::city::KitCity::build(city, &tenancy, &eo_kit::city::load_exclusions());
    let bi = BuildingIndex::new(city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect());
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get()).clamp(1, 8);
    let doors = build_table(&kc, &bi, threads);
    if let Some(dir) = cache_dir {
        let p = table_path(dir, &key);
        if let Some(parent) = p.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let tmp = p.with_extension(format!("tmp{}", std::process::id()));
        if std::fs::write(&tmp, encode(&doors)).is_ok() {
            let _ = std::fs::rename(&tmp, &p);
        }
    }
    Ok((doors, false, t.elapsed().as_secs_f64() * 1e3))
}

/// eo-app (`--street-dress`, on the street plan's thread before its plan): the table
/// from the default cache, installed for every street plan built after this.
pub fn install_cached() {
    let root = match eo_data::DataPaths::discover() {
        Ok(p) => p.repo_root,
        Err(e) => {
            eprintln!("street-dress: no data ({e}); no garage cuts");
            return;
        }
    };
    match load_or_build(&root, Some(&eo_assets::default_cache_dir()), None) {
        Ok((doors, warm, ms)) => {
            eprintln!("startup: street-dress garage table {} doors, {ms:.0} ms ({})", doors.len(), if warm { "warm" } else { "cold, cached" });
            eo_street::street_dress::install(Arc::new(doors));
        }
        Err(e) => eprintln!("street-dress: the garage table failed ({e}); no garage cuts"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_table_round_trips() {
        let d = GarageDoor { jambs: [[1.0, 2.0], [3.5, -4.0]], normal: [0.0, -1.0], width: 2.7, use_: DoorUse::Loading, building: 77, clear: 12.25 };
        let e = GarageDoor { use_: DoorUse::Garage, ..d };
        assert_eq!(decode(&encode(&[d, e])).unwrap(), vec![d, e]);
        assert!(decode(b"EOKCUT01").is_none());
    }
}
