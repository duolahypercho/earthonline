//! (`--no-hill-outcrops`, `--no-outcrop-cache`) The hills' scanned rock placed again on the
//! ground the scene draws (its 2 m relief now installed: eo_data::detail_ground), beside the
//! rest of the load; the renderer builds the scans once this is done (eo-landmarks rocks/hills.rs
//! `late_pass`). With the ground, what the outcrop cache (rocks/outcrop_cache.rs) needs to know of
//! it: the probe of what it reads that is cheap to read again, and the key of the rest.

use eo_data::ElevationGrid;
use eo_landmarks::rocks::outcrop_cache::{Probe, Tag};
use eo_street::StreetWorld;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// This file: the ground below is its code, so it is in the cache's key.
const SOURCE: &[u8] = include_bytes!("hill_outcrops.rs");

/// Place the hills' pieces again on the drawn ground, on a thread of their own.
pub fn spawn(g: ElevationGrid, root: PathBuf, sw: Option<Arc<StreetWorld>>) {
    // (`--streetscape`) the paving read from the street world's far-surface view
    // (eo-street `StreetWorld::far_surface_world`): the fast default builder's surface, not a
    // city-wide `eo-streetscape` tile solve, unless `--streetscape-far-lod` (off: the world itself).
    let far_sw = sw.as_ref().map(|s| s.far_surface_world());
    std::thread::spawn(move || {
        let ground = |x: f64, z: f64| {
            let grid_y = g.sample(x, z);
            let raw = eo_data::detail_ground::height(x, z).or(grid_y)?;
            if let (Some(sw), Some(far_sw)) = (sw.as_deref(), far_sw.as_deref()) {
                if sw.buildings.contains(x, z) || far_sw.paved_at(x, z).is_some() {
                    return None;
                }
                // Exclude street-carved hillside cuts (e.g. Twin Peaks Blvd) where
                // eo-street lowered the drawn terrain carpet beside a paved road below
                // the 2 m hill relief, preventing open rock shells from floating above
                // roadways while leaving natural hilltop summits (Corona Heights, etc.) intact.
                let near_road = [
                    (4.0, 0.0), (-4.0, 0.0), (0.0, 4.0), (0.0, -4.0),
                    (8.5, 0.0), (-8.5, 0.0), (0.0, 8.5), (0.0, -8.5),
                    (6.0, 6.0), (-6.0, 6.0), (6.0, -6.0), (-6.0, -6.0),
                ]
                .into_iter()
                .any(|(dx, dz)| far_sw.paved_at(x + dx, z + dz).is_some());
                if near_road {
                    let carpet = sw.carpet_y(x, z);
                    if (raw - carpet) > 0.45 || grid_y.is_some_and(|gy| (gy - carpet) > 0.45) {
                        return None;
                    }
                }
            }
            Some(raw)
        };
        // what `ground` reads at (x, z) that is cheap to read again: the grid, the 2 m relief, the
        // buildings and the carpet (the paving, which is not, is in `tag`)
        let probe = |x: f64, z: f64| {
            let p = Probe::new().height(g.sample(x, z)).height(eo_data::detail_ground::height(x, z));
            match sw.as_deref() {
                Some(sw) => p.bits(sw.buildings.contains(x, z) as u64).height(Some(sw.carpet_y(x, z))).finish(),
                None => p.finish(),
            }
        };
        let mapped = |x: f64, z: f64| eo_landmarks::ground_cover::installed().is_some_and(|c| c.tone_name_at(x, z) == Some("bareRock"));
        let late = eo_landmarks::rocks::hills::LateGround { ground: &ground, probe: &probe, tag: tag(&root, sw.as_deref()) };
        eo_landmarks::rocks::hills::late_pass(&root, &late, &mapped);
    });
}

/// What `ground` reads that the probe does not, by identity, with this file's code: the street
/// world's paving, keyed as the kit tiles key the street surface their floors stand on (eo-render
/// kit.rs `inputs_key_with`: the port's version and sources, its switches' tags, the city's
/// buildings and elevation), with the plan's runs (data no tag names: the park widths) and the
/// street's openings over the subway's decks.
fn tag(root: &Path, sw: Option<&StreetWorld>) -> String {
    let mut t = Tag::new();
    t.bytes(SOURCE);
    t.str(&eo_data::groundscale::cache_tag());
    let Some(sw) = sw else {
        t.str("no street world");
        return t.finish();
    };
    t.str(eo_street::STREET_PORT_VERSION);
    t.str(eo_street::STREET_SOURCE_HASH);
    t.str(&sw.o.structures_tag());
    // (`--streetscape-far-lod`) the paving read is the streetscape world's own, not the far view's
    // (off, or without `--streetscape`: the key as before)
    if sw.o.streetscape && eo_street::options::streetscape_far_lod() {
        t.str("streetscape-far-lod-v1");
    }
    t.str(&eo_street::grounding::cache_tag());
    t.str(&eo_street::street_dress::cache_tag());
    t.bytes(&[sw.o.pavement_repairs as u8]);
    for e in &sw.plan.entries {
        t.f64s(&[e.half, e.walks[0], e.walks[1], e.trim_start, e.trim_end]);
        t.f64s(e.points.as_flattened());
    }
    for ring in eo_street::ground_openings() {
        t.f64s(ring.as_flattened());
    }
    for f in ["public/data/sf/sf-city.json.gz", "public/data/sf/sf-elevation.bin.gz"] {
        t.file(f, &root.join(f));
    }
    t.finish()
}
