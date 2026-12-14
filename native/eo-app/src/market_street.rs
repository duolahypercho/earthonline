//! App-layer adapter connecting `eo-street` + `eo-data` + `eo-props` street tree survey data
//! to `eo_landmarks::market_street_detail` (`--no-market-street-detail`,
//! `--no-market-street-detail-cache`).

use eo_data::{CaStandards, City};
use eo_landmarks::LandmarkSet;
use eo_landmarks::market_street_detail::{MarketBuilding, MarketRun, StreetQuery};
use eo_street::StreetWorld;
use std::collections::{BTreeSet, HashSet};
use std::path::Path;

/// Append 1:1 Market Street corridor detail structures, walkable boarding-island
/// surfaces, and night shelter/kiosk lights into `set`. Uses the build-once
/// startup disk cache under `cache_dir` unless `--no-market-street-detail-cache`
/// is passed. No-op when `--no-market-street-detail` is active.
#[allow(clippy::too_many_arguments)]
pub(crate) fn add(
    set: &mut LandmarkSet,
    repo_root: &Path,
    standards: &CaStandards,
    sw: &StreetWorld,
    city: &City,
    authored_records: &HashSet<String>,
    cache_dir: Option<&Path>,
    rail_lift: f64,
) {
    if !eo_landmarks::market_street_detail::enabled() {
        return;
    }
    let o = &sw.o;
    let market_entries: Vec<&eo_street::plan::Entry> = sw
        .plan
        .entries
        .iter()
        .filter(|e| sw.city.segments[e.road].street_name == "Market Street")
        .collect();

    let mut claimed_buildings =
        eo_landmarks::set::claimed_records_with(eo_landmarks::set::Options::default());
    claimed_buildings.extend(authored_records.iter().cloned());
    claimed_buildings.extend(
        eo_kit::city::load_exclusions()
            .into_iter()
            .map(|id| id.trim_start_matches("sf-building-").to_string()),
    );

    let mut cache_tag = format!(
        "runs={};claimed={};streetscape={};brick={};ml={:.4};rl={:.4};ctw={:.4};fl={:.4};og={:.4}",
        market_entries.len(),
        claimed_buildings.len(),
        u8::from(o.streetscape),
        u8::from(o.market_brick),
        o.marking_lift,
        rail_lift,
        o.curb_top_width,
        o.footway_lift,
        o.open_ground_lift,
    );
    if eo_landmarks::features::market_corridor_look() {
        cache_tag.push_str(";mcl=3");
    }

    let surface_at = |x: f64, z: f64| sw.surface_at(x, z, None);
    let open_ground_at = |x: f64, z: f64| sw.street_ground(x, z).max(sw.open_ground_at(x, z));
    let is_sidewalk = |x: f64, z: f64| {
        matches!(
            sw.paved_layer_at(x, z),
            Some(eo_street::Layer::Sidewalk | eo_street::Layer::CurbTop)
        )
    };
    let is_carriageway = |x: f64, z: f64| {
        matches!(sw.paved_layer_at(x, z), Some(eo_street::Layer::Carriageway))
    };
    let is_building = |x: f64, z: f64| sw.buildings.contains(x, z);
    let is_ramp = |x: f64, z: f64| matches!(sw.paved_layer_at(x, z), Some(eo_street::Layer::Ramp));

    let build_query = || {
        // Pre-warm Market Street's ~35 street tiles (+1 halo ring) in parallel on cache miss
        // so subsequent `sw.surface_at` / `sw.paved_layer_at` queries hit warm tile caches.
        let mut tile_keys = BTreeSet::<(i32, i32)>::new();
        for e in &market_entries {
            for p in &e.points {
                let (tx, tz) = eo_street::tile_key(p[0], p[1]);
                for dz in -1..=1 {
                    for dx in -1..=1 {
                        tile_keys.insert((tx + dx, tz + dz));
                    }
                }
            }
        }
        let keys: Vec<(i32, i32)> = tile_keys.into_iter().collect();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(12);
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads.min(keys.len()) {
                let keys_ref = &keys;
                let next_ref = &next;
                sc.spawn(move || loop {
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&k) = keys_ref.get(idx) else { break };
                    let _ = sw.cached_mesh(k);
                });
            }
        });

        let runs: Vec<MarketRun> = market_entries
            .iter()
            .map(|e| {
                let ramps = eo_street::plan::segment_kerb_ramps(e, o);
                MarketRun {
                    id: e.id.clone(),
                    points: e.points.clone(),
                    half_width: e.half,
                    walks: e.walks,
                    s0: e.trim_start,
                    s1: (e.length - e.trim_end).max(e.trim_start),
                    ramp_spans: [
                        ramps[0].iter().map(|r| [r.flare_lo, r.flare_hi]).collect(),
                        ramps[1].iter().map(|r| [r.flare_lo, r.flare_hi]).collect(),
                    ],
                }
            })
            .collect();

        let gs = eo_data::groundscale::scale();
        let (x_lo, x_hi) = (-420.0 * gs, 2280.0 * gs);
        let (z_lo, z_hi) = (-1940.0 * gs, 760.0 * gs);

        let mut tree_sites = Vec::new();
        if let Ok(js) = eo_props::JsProps::load() {
            let t = &js.trees;
            let st = t.stride.max(2);
            for i in 0..t.data.len() / st {
                let x = t.data[i * st] as f64 / 10.0;
                let z = t.data[i * st + 1] as f64 / 10.0;
                if x >= x_lo && x <= x_hi && z >= z_lo && z <= z_hi {
                    tree_sites.push([x, z]);
                }
            }
        }

        // Feed corridor buildings directly from already-loaded `city.buildings`
        // (avoids re-decompressing and parsing 30 MB `sf-city.json.gz`).
        let buildings: Vec<MarketBuilding> = city
            .buildings
            .iter()
            .filter(|b| {
                b.height >= 4.0
                    && b.ring.len() >= 3
                    && b.ring.iter().any(|p| {
                        let (x, z) = (p[0] as f64, p[1] as f64);
                        x >= x_lo && x <= x_hi && z >= z_lo && z <= z_hi
                    })
            })
            .map(|b| MarketBuilding {
                id: b.id.trim_start_matches("sf-building-").to_string(),
                height: b.height as f64,
                ring: b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect(),
            })
            .collect();

        StreetQuery {
            surface_at: &surface_at,
            open_ground_at: Some(&open_ground_at),
            is_sidewalk: &is_sidewalk,
            is_carriageway: &is_carriageway,
            is_building: &is_building,
            is_ramp: &is_ramp,
            marking_lift: o.marking_lift,
            rail_lift,
            curb_top_width: o.curb_top_width,
            runs,
            tree_sites,
            buildings,
            claimed_buildings,
        }
    };

    match set.add_market_street_detail(repo_root, standards, cache_dir, &cache_tag, build_query) {
        Ok(Some(rep)) => {
            eprintln!(
                "market street detail ({}): {} islands ({} shelters, {} mini-high, {} totems, {} guardrails), {:.0} m extra rails, {} red lanes, {} granite curbs, {} patches, {} vaults, {} kiosks, {} bins, {} newsracks, {} hydrants, {} storefronts, {} lights, {} tris ({:.0} ms)",
                if rep.cache_hit { "cache hit" } else { "built" },
                rep.islands,
                rep.shelters,
                rep.mini_highs,
                rep.totems,
                rep.guardrails,
                rep.extra_rail_metres,
                rep.transit_lane_panels,
                rep.granite_curb_blocks,
                rep.utility_patches,
                rep.vault_hatches,
                rep.kiosks,
                rep.bigbelly_stations,
                rep.newsrack_banks,
                rep.hydrants,
                rep.storefront_bays,
                rep.lights,
                rep.triangles,
                rep.ms,
            );
        }
        Ok(None) => {}
        Err(e) => eprintln!("warning: market street detail not built ({e:#})"),
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn market_street_detail_switches_parse_in_every_mode() {
        let raw = |args: &[&str]| -> Vec<String> {
            args.iter().copied().map(str::to_string).collect()
        };
        for flag in [
            eo_landmarks::market_street_detail::ENABLE_SWITCH,
            eo_landmarks::market_street_detail::SWITCH,
            eo_landmarks::market_street_detail::NO_CACHE_SWITCH,
        ] {
            assert!(crate::parse_args_from(&raw(&[flag])).is_ok(), "free camera refused {flag}");
            assert!(crate::parse_args_from(&raw(&["--play-look", flag])).is_ok(), "--play-look refused {flag}");
            assert!(crate::play::parse_full_for_test(&raw(&["--play", flag])).is_ok(), "--play refused {flag}");
            assert!(crate::ui::parse_args(&raw(&["--ui", flag])).is_ok(), "--ui refused {flag}");
            assert!(crate::net::parse_connect_for_test(&raw(&["--connect", "local", flag])).is_ok(), "--connect refused {flag}");
        }
    }

    #[test]
    fn market_street_detail_real_corridor_budget_and_cache_hit() {
        let paths = eo_data::DataPaths::discover().expect("paths");
        let standards = eo_data::CaStandards::load(&paths).expect("ca standards");
        let city = eo_data::City::load(&paths).expect("city");
        let elev = eo_data::ElevationGrid::load(&paths).expect("elev");
        let o = eo_street::StreetOptions::load().expect("street options");
        let lift = o.open_ground_lift;
        let rail_lift = o.junction_paint_lift + (o.junction_paint_lift - o.marking_lift).abs();
        let rings: Vec<Vec<[f64; 2]>> = city
            .buildings
            .iter()
            .map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect())
            .collect();
        let sw = eo_street::StreetWorld::build(
            o,
            eo_street::StreetCity::load().expect("street city"),
            eo_street::Terrain { grid: std::sync::Arc::new(elev), carpet_lift: lift },
            eo_street::BuildingIndex::new(rings),
        );
        let tmp_cache = std::env::temp_dir().join(format!("eo-market-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp_cache);

        let authored = std::collections::HashSet::new();
        let mut set_cold = eo_landmarks::LandmarkSet::default();
        super::add(&mut set_cold, &paths.repo_root, &standards, &sw, &city, &authored, Some(&tmp_cache), rail_lift);
        let tris_cold: usize = set_cold.structures.iter().map(|s| s.mesh.triangles()).sum();
        assert!(tris_cold > 15_000 && tris_cold < 500_000, "unexpected Market Street triangle count: {tris_cold}");
        assert!(!set_cold.lights.is_empty(), "expected Market Street shelter & kiosk night lights");
        assert!(!set_cold.promenade_surfaces.is_empty(), "expected walkable boarding island promenade surfaces");

        // Second start must hit the build-once disk cache and return identical counts in < 500 ms.
        let t_warm = std::time::Instant::now();
        let mut set_warm = eo_landmarks::LandmarkSet::default();
        super::add(&mut set_warm, &paths.repo_root, &standards, &sw, &city, &authored, Some(&tmp_cache), rail_lift);
        let warm_ms = t_warm.elapsed().as_secs_f64() * 1e3;
        let tris_warm: usize = set_warm.structures.iter().map(|s| s.mesh.triangles()).sum();
        let _ = std::fs::remove_dir_all(&tmp_cache);

        assert_eq!(tris_warm, tris_cold, "warm cache triangles must match cold build exactly");
        assert_eq!(set_warm.lights.len(), set_cold.lights.len(), "warm cache lights must match cold build");
        assert!(warm_ms < 500.0, "warm cache load took {warm_ms:.1} ms (expected < 500 ms)");
    }
}
