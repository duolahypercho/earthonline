//! App-layer adapter connecting `eo-street` + `eo-data` to
//! `eo_landmarks::fillmore_geary_detail` (`--no-fillmore-geary-detail`,
//! `--fillmore-geary-detail`, `--no-fillmore-geary-detail-cache`).

use eo_data::CaStandards;
use eo_landmarks::LandmarkSet;
use eo_landmarks::fillmore_geary_detail::{FILLMORE_BRIDGE_CENTER_SURVEYED, StreetQuery};
use eo_street::StreetWorld;
use std::collections::BTreeSet;
use std::path::Path;

/// Append 1:1 Fillmore Street Bridge & Geary Boulevard underpass architectural
/// structures, walkable bridge sidewalk decks, safety barrier faces, and practical
/// underpass/canopy/median lights into `set`. Uses the build-once startup disk
/// cache under `cache_dir` unless `--no-fillmore-geary-detail-cache` is passed.
/// No-op when `--no-fillmore-geary-detail` is active.
pub(crate) fn add(
    set: &mut LandmarkSet,
    standards: &CaStandards,
    sw: &StreetWorld,
    structures: Option<&eo_structures::StructureWorld>,
    cache_dir: Option<&Path>,
) {
    if !eo_landmarks::fillmore_geary_detail::enabled() {
        return;
    }
    let o = &sw.o;
    let center = eo_data::groundscale::plan(FILLMORE_BRIDGE_CENTER_SURVEYED);

    // Measure Fillmore Bridge `254466689` exact paved half-width directly from `StructureWorld`
    // (`3.050 m`), NEVER from wider adjoining Fillmore St street segments (`4.27..5.49 m`) which
    // would open a gap between the bridge roadway and the bridge sidewalks!
    let fillmore_half_width = structures
        .and_then(|st| st.deck_surface_at("254466689", center[0], center[1]))
        .map(|(_, half)| half)
        .filter(|h| h.is_finite() && *h > 2.4 && *h < 5.5)
        .unwrap_or(3.05);

    let geary_entries = sw
        .plan
        .entries
        .iter()
        .filter(|e| {
            sw.city.segments[e.road].street_name == "Geary Boulevard"
                && e.points
                    .iter()
                    .any(|p| (p[0] - center[0]).hypot(p[1] - center[1]) < 140.0)
        })
        .count();

    let bridge_mid_y = structures
        .and_then(|st| st.deck_surface_at("254466689", center[0], center[1]))
        .map(|(y, _)| y)
        .unwrap_or(0.0);

    let cache_tag = format!(
        "geary={};fh={:.3};by={:.3};streetscape={};ml={:.4};fl={:.4};og={:.4}",
        geary_entries,
        fillmore_half_width,
        bridge_mid_y,
        u8::from(o.streetscape),
        o.marking_lift,
        o.footway_lift,
        o.open_ground_lift,
    );

    let surface_at = |x: f64, z: f64| sw.surface_at(x, z, None);
    let bridge_deck_at = |x: f64, z: f64| {
        structures
            .and_then(|st| st.deck_surface_at("254466689", x, z))
            .map(|(y, _)| y)
    };
    let is_carriageway = |x: f64, z: f64| {
        matches!(sw.paved_layer_at(x, z), Some(eo_street::Layer::Carriageway))
    };
    let is_building = |x: f64, z: f64| sw.buildings.contains(x, z);
    let is_ramp = |x: f64, z: f64| matches!(sw.paved_layer_at(x, z), Some(eo_street::Layer::Ramp));

    let build_query = || {
        // Pre-warm the small Fillmore-Geary tile patch in parallel on cache miss.
        let (cx, cz) = eo_street::tile_key(center[0], center[1]);
        let mut tile_keys = BTreeSet::<(i32, i32)>::new();
        for dz in -1..=1 {
            for dx in -1..=1 {
                tile_keys.insert((cx + dx, cz + dz));
            }
        }
        let keys: Vec<(i32, i32)> = tile_keys.into_iter().collect();
        let threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(keys.len().max(1));
        let next = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|sc| {
            for _ in 0..threads {
                let keys_ref = &keys;
                let next_ref = &next;
                sc.spawn(move || loop {
                    let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    let Some(&k) = keys_ref.get(idx) else { break };
                    let _ = sw.cached_mesh(k);
                });
            }
        });

        StreetQuery {
            surface_at: &surface_at,
            bridge_deck_at: structures.map(|_| &bridge_deck_at as &dyn Fn(f64, f64) -> Option<f64>),
            is_carriageway: &is_carriageway,
            is_building: &is_building,
            is_ramp: &is_ramp,
            marking_lift: o.marking_lift,
            fillmore_half_width,
        }
    };

    match set.add_fillmore_geary_detail(standards, cache_dir, &cache_tag, build_query) {
        Ok(Some(rep)) => {
            eprintln!(
                "fillmore-geary detail ({}): {} bridge decks, {} fascia letters, {} blue glass panels ({} cols, {} masts), {} soffit luminaires, {} median cobra lamps ({} banners), {} fence posts, {} benches, {} totems, {} hydrants, {} bins, {} lights, {} tris ({:.0} ms)",
                if rep.cache_hit { "cache hit" } else { "built" },
                rep.bridge_sidewalk_decks,
                rep.fascia_letters,
                rep.blue_glass_panels,
                rep.canopy_columns,
                rep.trolley_masts,
                rep.soffit_luminaires,
                rep.median_cobra_lamps,
                rep.street_banners,
                rep.retaining_fence_posts,
                rep.benches,
                rep.totems,
                rep.hydrants,
                rep.waste_bins,
                rep.lights,
                rep.triangles,
                rep.ms,
            );
        }
        Ok(None) => {}
        Err(e) => eprintln!("warning: fillmore-geary detail not built ({e:#})"),
    }
}
