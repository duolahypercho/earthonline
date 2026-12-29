//! Slice 4 at load time: the street world (eo-street, built on its own
//! thread beside the rest of the load), the street tiles' groups and static
//! levels, and the foundation skirts of the Blender-built buildings.

use anyhow::Result;
use eo_data::{City, ElevationGrid};
use eo_render::authored::AuthoredSet;
use eo_render::scene::Skirt;
use eo_render::street::{StreetPalette, StreetSet, StreetStatic};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;
use std::thread::JoinHandle;

/// The street plan needs only the street data: start it first thing.
pub fn spawn_plan(park_widths: bool) -> JoinHandle<Result<(StreetOptions, StreetCity, eo_street::Plan)>> {
    std::thread::spawn(move || {
        let t = std::time::Instant::now();
        let o = StreetOptions::load()?;
        let sc = StreetCity::load_with_park_widths(park_widths)?;
        // (`--street-dress` / `--driveway-cuts`) the kit's garage doors, installed before plan / driveway extraction
        if eo_street::street_dress::street_dress() || o.driveway_cuts { eo_render::kerb_cuts::install_cached(); }
        let plan = eo_street::plan::build_plan(&sc, &o);
        eprintln!("startup: street plan {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
        Ok((o, sc, plan))
    })
}

/// Where the street world is cached (eo-street `world_cache`,
/// `<dir>/street-world/<key>.bin`): the cache folder (None, `--no-cache`:
/// built, nothing read or written), and `rebuild` (`--no-street-world-cache`:
/// built even when the entry is there, and written again).
#[derive(Clone, Debug, Default)]
pub struct WorldCache {
    pub dir: Option<std::path::PathBuf>,
    pub rebuild: bool,
}

pub fn spawn(plan: JoinHandle<Result<(StreetOptions, StreetCity, eo_street::Plan)>>, city: &Arc<City>, elevation: &ElevationGrid, cache: WorldCache) -> JoinHandle<Result<Arc<StreetWorld>>> {
    let city = city.clone();
    let grid = Arc::new(elevation.clone());
    std::thread::spawn(move || {
        let t = std::time::Instant::now();
        let (o, sc, plan) = plan.join().map_err(|_| anyhow::anyhow!("street plan thread panicked"))??;
        let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
        let lift = o.open_ground_lift;
        let (w, outcome) = StreetWorld::from_plan_cached(o, sc, plan, Terrain { grid, carpet_lift: lift }, BuildingIndex::new(rings), cache.dir.as_deref(), cache.rebuild);
        let ms = t.elapsed().as_secs_f64() * 1e3;
        use eo_street::world_cache::{Miss, Outcome};
        match outcome {
            Outcome::Hit { key_ms, read_ms, bytes } => {
                eprintln!("startup: street world from the cache in {ms:.0} ms");
                eprintln!("street world cache: hit (key {key_ms:.0} ms, read {read_ms:.0} ms, {:.0} MiB)", bytes as f64 / (1 << 20) as f64);
            }
            Outcome::Built { miss, key_ms, build_ms, write_ms, wrote } => {
                eprintln!("startup: street world {ms:.0} ms after its plan");
                let why = match miss {
                    Miss::Forced => "rebuilt (--no-street-world-cache)",
                    Miss::Absent => "no entry",
                    Miss::Unreadable => "unreadable entry",
                };
                let wrote = match wrote {
                    Ok(b) => format!("wrote {:.0} MiB", b as f64 / (1 << 20) as f64),
                    Err(e) => format!("not written ({e})"),
                };
                eprintln!("street world cache: {why}; built in {build_ms:.0} ms (key {key_ms:.0} ms), {wrote} in {write_ms:.0} ms");
            }
            Outcome::Uncached => eprintln!("startup: street world {ms:.0} ms after its plan"),
        }
        if eo_street::gutter_pan() {
            // `--gutter-pan`: every carriageway run's section reads these options; the
            // runs drawn with a kerb on at least one side are the ones it reshapes.
            let kerbed = w.plan.entries.iter().filter(|e| e.walks[0] > 0.0 || e.walks[1] > 0.0).count();
            eprintln!(
                "gutter-pan: on; gutter {:.4} m wide, {:.4} m deep, road lift {:.4} m, footway lift {:.4} m; {kerbed} of {} carriageway runs kerbed",
                w.o.gutter_width,
                w.o.gutter_depth,
                w.o.road_lift,
                w.o.footway_lift,
                w.plan.entries.len()
            );
        }
        // (`--street-relief`) which ground the street world stands behind its walks
        match eo_street::ground::measured_relief() {
            Some((_, id)) => eprintln!("street relief: the measured ground behind walks ({id})"),
            None => eprintln!("street relief: off (the cut slope behind walks)"),
        }
        let w = Arc::new(w);
        if w.o.streetscape {
            // Kick off Phase I `CityStreetTopology` immediately in the background so it
            // overlaps with `KitSet::prepare`, `StreetSet::prepare`, and `build_scene` instead
            // of stalling `street_job.join()`; any early reader coalesces on the shared build lock.
            // (The street world cache holds no topology: a cached world builds it here too.)
            let w_bg = w.clone();
            let city_bg = city.clone();
            std::thread::spawn(move || {
                w_bg.prebuild_streetscape_topology(Some(&city_bg));
            });
        }
        Ok(w)
    })
}

/// the survey the street wear decals place by (eo-render cc0_decals.rs):
/// shopfronts (the ring points of buildings whose OSM record names a walk-in
/// use: a shop or food `amenity`, or a retail / commercial `building`) and
/// the surveyed storm-drain inlets (DataSF `sf-storm-drains.json.gz`, the
/// SFPUC's catch basins and curb inlets in the street gutter), in world
/// metres. Missing data leaves the matching rule without points.
pub fn cc0_survey(city: &City) {
    // Not walk-in shopfronts: worship, schools, services behind a lobby, parking.
    const NOT_SHOPS: &[&str] = &["place_of_worship", "school", "university", "kindergarten", "college", "parking", "fire_station", "police", "company", "social_facility", "clinic", "hospital", "doctors", "dentist", "toilets", "grave_yard", "prison", "townhall", "courthouse"];
    const SHOP_BUILDINGS: &[&str] = &["retail", "commercial", "supermarket", "kiosk"];
    let mut shops = vec![];
    for b in &city.buildings {
        let am = b.tags.amenity.as_str();
        let walk_in = (!am.is_empty() && !NOT_SHOPS.contains(&am)) || SHOP_BUILDINGS.contains(&b.tags.building.as_str());
        if walk_in {
            shops.extend(b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]));
        }
    }
    let frame = eo_data::Frame::from_meta(&city.meta);
    let drains: Vec<[f64; 2]> = eo_data::DataPaths::discover()
        .ok()
        .and_then(|p| eo_data::read_maybe_gzip(&p.sf("sf-storm-drains.json.gz")).ok())
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|v| v["drains"].as_array().cloned())
        .map(|rows| {
            rows.iter()
                .filter_map(|r| {
                    let (lat, lon) = (r.get(0)?.as_f64()?, r.get(1)?.as_f64()?);
                    // `projectLatLon` (z is south): the inverse of `Frame::unproject`;
                    // on the scaled plan, as the streets are.
                    Some(eo_data::groundscale::plan([(lon - frame.center_lon) * frame.m_per_deg_lon, -(lat - frame.center_lat) * frame.m_per_deg_lat]))
                })
                .collect()
        })
        .unwrap_or_default();
    eprintln!("cc0: decal survey: {} shopfront points, {} storm-drain inlets", shops.len(), drains.len());
    eo_render::cc0_decals::set_points(shops, drains);
    if eo_render::surface_wear::kerb_marks() {
        // the buildings that ask a kerb colour, at their footprint's centre
        let places = city
            .buildings
            .iter()
            .filter_map(|b| {
                let colour = eo_render::cc0_decals::kerb_colour_for(&b.tags.amenity, &b.tags.building)?;
                let n = b.ring.len().max(1) as f64;
                let c = b.ring.iter().fold([0.0, 0.0], |a, p| [a[0] + p[0] as f64 / n, a[1] + p[1] as f64 / n]);
                Some((c, colour))
            })
            .collect();
        eo_render::cc0_decals::set_kerb_places(places);
    }
    let gdecals = eo_render::garage_stalls::floor_decals(city);
    if !gdecals.is_empty() {
        eprintln!("cc0: garage floor decals: {} records", gdecals.len());
        eo_render::cc0_decals::set_garage_decals(gdecals);
    }
    let wcount = eo_render::cc0_decals::world_decal_count();
    if wcount > 0 && eo_render::cc0_decals::world_decals_enabled() {
        eprintln!("cc0: world weathering decals active: {wcount} records");
    }
}

/// Register Y-banded world PBR weathering decals (`station_modular`, `ggb_heroes`, `city_heroes`)
/// into the shared 128 m `cc0_decals` tile grid. No-op when `--no-world-decals` is active.
pub fn register_world_decals(tag: &str, decals: Vec<eo_render::cc0_decals::Decal>) {
    if !eo_render::cc0_decals::world_decals_enabled() || decals.is_empty() {
        return;
    }
    eprintln!("cc0: world decals ({tag}): {} records", decals.len());
    eo_render::cc0_decals::add_world_decals(decals);
}

/// Wire `eo_street::TileMesh::semantics` (populated when `--streetscape` is active)
/// into `eo_render::street::set_semantics_provider` so `--streetscape-look` consumes
/// explicit 32-byte per-vertex layout semantics and falls back cleanly on legacy tiles.
pub fn install_semantics_provider() {
    eo_render::street::set_semantics_provider(Arc::new(|_key, mesh| {
        if mesh.semantics.is_empty() || mesh.semantics.len() != mesh.positions.len() {
            return None;
        }
        Some(
            mesh.semantics
                .iter()
                .map(|s| eo_render::street::StreetVertexSemantics {
                    surface_kind: s.surface_kind,
                    material_id: s.material_id,
                    lane_id: s.lane_id,
                    uv: s.uv,
                    wheel_path_coord: s.wheel_path_coord,
                    stop_line_dist_m: s.stop_line_dist_m,
                    gutter_dist_m: s.gutter_dist_m,
                    wear_seed: s.wear_seed,
                    flags: s.flags,
                })
                .collect(),
        )
    }));
}

/// Street tiles (groups after `group_base`), their static far/coarse levels,
/// and the skirts of the Blender-built buildings.
pub fn prepare(world: Arc<StreetWorld>, group_base: u32, authored: &mut AuthoredSet, city: &City, palette: Option<StreetPalette>) -> (StreetSet, StreetStatic, Vec<Skirt>) {
    cc0_survey(city); // before any street tile places its decals
    install_semantics_provider(); // before any street tile cooks semantics (`--streetscape` + `--streetscape-look`)
    // before any street tile is cooked: the carriageway's normals smoothed in every mode
    // (`--no-smooth-carriageway`: only with a literal `--street-pbr`, as before)
    eo_render::street::set_smooth_carriageway(eo_render::street_render::smooth_carriageway() || crate::street_pbr());
    eprintln!("{}", eo_render::street_render::describe());
    let t = std::time::Instant::now();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(16);
    let (set, st) = StreetSet::prepare(world.clone(), group_base, palette, threads);
    eprintln!("startup: street tiles {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    let t = std::time::Instant::now();
    let by_id: std::collections::HashMap<&str, &eo_data::Building> = city.buildings.iter().map(|b| (b.id.as_str(), b)).collect();
    let list: Vec<_> = authored.buildings.iter().filter_map(|b| by_id.get(b.record_key.as_str()).map(|r| (*r, b.placement.base_y, b.placement.frame.edge_index))).collect();
    let chunk = list.len().div_ceil(threads).max(1);
    let skirts: Vec<Skirt> = std::thread::scope(|s| {
        let hs: Vec<_> = list
            .chunks(chunk)
            .map(|c| {
                let world = &world;
                s.spawn(move || {
                    c.iter()
                        .map(|(rec, js_base, edge)| {
                            let ring: Vec<[f64; 2]> = rec.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
                            let record: Vec<[f64; 2]> = rec.record_polygon().iter().map(|p| [p[0] as f64, p[1] as f64]).collect();
                            let (base, _) = world.authored_floor(&record, *edge, *js_base);
                            let f = world.foundation(&ring, base, world.o.archetype_foundation_skirt_m);
                            Skirt { ring: rec.ring.clone(), base: base as f32, bottom: f.bottom_y as f32 }
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        hs.into_iter().flat_map(|h| h.join().unwrap()).collect()
    });
    // Raise each model to its floor: one translation in front of its placement.
    let mut raised = 0;
    for (b, s) in authored.buildings.iter_mut().zip(&skirts) {
        let dy = s.base as f64 - b.placement.base_y;
        if dy.abs() > 1e-6 {
            raised += 1;
            b.placement.world_from_model = glam::DMat4::from_translation(glam::DVec3::new(0.0, dy, 0.0)) * b.placement.world_from_model;
            b.placement.lod_center.y += dy;
            b.placement.base_y += dy;
            if let Some(g) = authored.groups.get_mut(b.group as usize) {
                g.center[1] += dy as f32;
            }
        }
    }
    eprintln!("startup: {raised} Blender-built buildings raised to the walk");
    eprintln!("startup: authored skirts {:.0} ms", t.elapsed().as_secs_f64() * 1e3);
    (set, st, skirts)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn semantics_provider_bridges_tile_mesh_semantics_and_preserves_legacy_fallback() {
        install_semantics_provider();
        let mut legacy = eo_street::TileMesh::default();
        legacy.positions.push([0.0, 0.0, 0.0]);
        assert!(
            eo_render::street::tile_semantics((0, 0), &legacy).is_none(),
            "legacy TileMesh with empty semantics must fall back to None"
        );

        let mut modern = eo_street::TileMesh::default();
        modern.positions.push([1.0, 2.0, 3.0]);
        let mut sem = eo_street::TileMesh::default().semantics;
        let sample = bytemuck::Zeroable::zeroed();
        sem.push(sample);
        sem[0].surface_kind = 5;
        sem[0].material_id = 3;
        sem[0].lane_id = 2;
        sem[0].uv = [12.5, -1.25];
        sem[0].wheel_path_coord = 0.52;
        sem[0].stop_line_dist_m = 4.0;
        sem[0].gutter_dist_m = 0.35;
        sem[0].wear_seed = 0xCAFE_BABE;
        sem[0].flags = eo_render::street::sem_flags::CROSSWALK | eo_render::street::sem_flags::RED_CURB;
        modern.semantics = sem;

        let out = eo_render::street::tile_semantics((0, 0), &modern)
            .expect("populated TileMesh::semantics must stream to eo-render");
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].surface_kind, 5);
        assert_eq!(out[0].material_id, 3);
        assert_eq!(out[0].lane_id, 2);
        assert_eq!(out[0].uv, [12.5, -1.25]);
        assert_eq!(out[0].wheel_path_coord, 0.52);
        assert_eq!(out[0].stop_line_dist_m, 4.0);
        assert_eq!(out[0].gutter_dist_m, 0.35);
        assert_eq!(out[0].wear_seed, 0xCAFE_BABE);
        assert_eq!(out[0].flags, eo_render::street::sem_flags::CROSSWALK | eo_render::street::sem_flags::RED_CURB);
    }

    #[test]
    fn register_world_decals_respects_kill_switch() {
        use eo_render::cc0_decals::{
            DK_STATION_SCUFF, WorldDecal, set_world_decals, set_world_decals_enabled, world_decal_count,
        };
        set_world_decals(vec![]);
        let d = WorldDecal::new([1980.0, -4.8, -1640.0], [1.0, 0.0], [10.0, 2.0], DK_STATION_SCUFF, 0.25).to_decal();
        set_world_decals_enabled(false);
        register_world_decals("test-off", vec![d]);
        assert_eq!(world_decal_count(), 0);
        set_world_decals_enabled(true);
        register_world_decals("test-on", vec![d]);
        assert_eq!(world_decal_count(), 1);
        set_world_decals(vec![]);
    }
}
