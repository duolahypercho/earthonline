//! Fire hydrants and curb/mid-zone street furniture must stand on drawn concrete
//! sidewalk (`Layer::Sidewalk`), never on lower asphalt (`Carriageway`), `CurbTop`,
//! `Ramp`, sloped `Verge`, or inside `walk_yield_spans` / `yield_spans` — including
//! around Harry Bridges Plaza `(2210, 3.5, -1908)` and on tapered streets.

use std::sync::Arc;

use eo_props::{Model, PropsWorld};
use eo_street::Layer;

fn world(tapers: bool) -> PropsWorld {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    // `--street-tapers` on this world's own options (as `eo_props::load_street_world`
    // builds it), not the process-wide `set_tapers`: this test shares its binary
    // (tests/integration.rs) with the others, whose worlds the switch would reach.
    let mut o = eo_street::StreetOptions::load().unwrap();
    o.tapers = tapers;
    let sc = eo_street::StreetCity::load().unwrap();
    let plan = eo_street::plan::build_plan(&sc, &o);
    let rings = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let grid = Arc::new(eo_data::ElevationGrid::load(&paths).unwrap());
    let lift = o.open_ground_lift;
    let street = Arc::new(eo_street::StreetWorld::from_plan(o, sc, plan, eo_street::Terrain { grid, carpet_lift: lift }, eo_street::BuildingIndex::new(rings)));
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    let w = PropsWorld::new(street, Arc::new(eo_props::JsProps::load().unwrap()), std);
    crate::installing(|| w.install_furniture(&city.buildings)).unwrap();
    w
}

fn check_plaza_neighborhood(w: &PropsWorld, label: &str) {
    let (cx, cz) = eo_street::tile_key(2210.0, -1908.0);
    let mut hydrant_count = 0usize;
    let mut curb_count = 0usize;
    let mut bad = Vec::new();

    for dz in -1..=1 {
        for dx in -1..=1 {
            let key = (cx + dx, cz + dz);
            let plan = w.plan_tile(key);
            for p in &plan.props {
                let is_hydrant = p.model == Model::Hydrant;
                let is_curb_furniture = matches!(
                    p.model,
                    Model::Hydrant
                        | Model::Bollard
                        | Model::ParkingMeter
                        | Model::PayStation
                        | Model::WasteBin
                        | Model::Mailbox
                        | Model::Bench
                        | Model::Planter
                        | Model::NewsBox
                );
                if !is_curb_furniture {
                    continue;
                }
                if is_hydrant {
                    hydrant_count += 1;
                }
                curb_count += 1;
                let layer = w.street.paved_layer_at(p.pos[0], p.pos[2]);
                if layer != Some(Layer::Sidewalk) {
                    bad.push((p.model, p.pos, layer));
                }
            }
        }
    }

    assert!(hydrant_count > 0, "{label}: expected hydrants near Harry Bridges Plaza");
    assert!(curb_count > 0, "{label}: expected curb furniture near Harry Bridges Plaza");
    assert!(
        bad.is_empty(),
        "{label}: found {} curb/mid-zone props off Layer::Sidewalk near Harry Bridges Plaza: {:?}",
        bad.len(),
        &bad[..bad.len().min(10)]
    );

    // Also verify no hydrant sits inside its ribbon's walk_yield_spans or yield_spans.
    for dz in -1..=1 {
        for dx in -1..=1 {
            let key = (cx + dx, cz + dz);
            let Some(tile_refs) = w.street.tiles.get(&key) else { continue };
            for &(ei_u32, _) in &tile_refs.spans {
                let ei = ei_u32 as usize;
                let e = &w.street.plan.entries[ei];
                for (station, side, pos) in eo_props::furniture::hydrants_of_entry(w, ei) {
                    let side_idx = if side > 0 { 0 } else { 1 };
                    let in_yield = e.walk_yield_spans[side_idx]
                        .iter()
                        .chain(e.yield_spans.iter())
                        .any(|sp| station >= sp[0] && station <= sp[1]);
                    assert!(
                        !in_yield,
                        "{label}: hydrant at ({:.2}, {:.2}, {:.2}) entry {ei} side {side} station {station:.2} is inside yield span",
                        pos[0], pos[1], pos[2]
                    );
                }
            }
        }
    }
}

#[test]
fn hydrants_and_curb_furniture_sit_on_sidewalk_near_harry_bridges_plaza() {
    let w_default = world(false);
    check_plaza_neighborhood(&w_default, "default");

    let w_tapers = world(true);
    check_plaza_neighborhood(&w_tapers, "street-tapers");
}
