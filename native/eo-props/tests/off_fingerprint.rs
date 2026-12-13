//! With `--npc-life` off, every tile's plan (props, parked cars, lamps) is what
//! origin/main 17d39008 plans: the kerb stalls' ids (`ParkedCar::stall_id`) and
//! the legal-stall listing must not move a car. The tiles round the scene cards'
//! foci and the bench's SoMa spawn are planned with the furniture and the
//! overhead installed as eo-app installs them, and hashed field by field (the
//! stall id left out: main has none). The expected fingerprint was taken by
//! this same file run against origin/main's tree. The OSM way table (eo-data
//! `way_traffic`) is off here too (eo-app `--no-osm-way-tags`): it turns the
//! drawn direction of 292 ways round, and their signals, signs and stalls with it.

use std::hash::{Hash, Hasher};

use eo_props::{Live, PropsWorld};

fn world() -> PropsWorld {
    eo_data::way_traffic::set_enabled(false);
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let street = eo_props::load_street_world(&paths).unwrap();
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).unwrap()).unwrap();
    let w = PropsWorld::new(street, std::sync::Arc::new(eo_props::JsProps::load().unwrap()), std);
    crate::installing(|| w.install_furniture(&city.buildings)).unwrap();
    eo_props::overhead::install(&w, eo_props::overhead::DropBuilding::from_city(&city.buildings)).unwrap();
    w
}

#[test]
fn the_tile_plans_round_the_cards_match_main() {
    let w = world();
    // the scene cards' foci (eo-app `--scene-cards`) and the bench's SoMa spawn.
    let foci = [[2577.0, -2139.0], [2658.0, -2579.0], [2337.0, -2144.0], [3081.0, -2085.0], [2830.0, -2366.0], eo_data::groundscale::plan([1539.0, -366.0])];
    let mut keys = vec![];
    for f in foci {
        let (tx, tz) = eo_street::tile_key(f[0], f[1]);
        for dz in -1..=1 {
            for dx in -1..=1 {
                keys.push((tx + dx, tz + dz));
            }
        }
    }
    keys.sort();
    keys.dedup();
    let mut h = std::collections::hash_map::DefaultHasher::new();
    let (mut props, mut parked, mut lights) = (0, 0, 0);
    for k in &keys {
        let t = w.plan_tile(*k);
        k.hash(&mut h);
        props += t.props.len();
        parked += t.parked.len();
        lights += t.lights.len();
        for p in &t.props {
            (p.model as u8, p.variant).hash(&mut h);
            p.pos.map(f64::to_bits).hash(&mut h);
            p.yaw.to_bits().hash(&mut h);
            p.scale.map(f32::to_bits).hash(&mut h);
            match p.live {
                Live::None => 0u8.hash(&mut h),
                Live::Vehicle { node, bearing } => (1u8, node.map(f64::to_bits), bearing.to_bits()).hash(&mut h),
                Live::Pedestrian { node, bearing, length_m } => (2u8, node.map(f64::to_bits), bearing.to_bits(), length_m.to_bits()).hash(&mut h),
            }
        }
        for c in &t.parked {
            (&c.spec, c.paint, c.entry, c.side).hash(&mut h);
            c.pos.map(f64::to_bits).hash(&mut h);
            (c.yaw.to_bits(), c.station.to_bits()).hash(&mut h);
        }
        for l in &t.lights {
            l.pos.map(f64::to_bits).hash(&mut h);
            l.base.map(f64::to_bits).hash(&mut h);
            l.colour_linear.map(f32::to_bits).hash(&mut h);
            [l.intensity, l.range_m, l.decay, l.angle, l.penumbra, l.source_lift_m].map(f32::to_bits).hash(&mut h);
            (l.kind as u8).hash(&mut h);
        }
    }
    let got = (h.finish(), keys.len(), props, parked, lights);
    eprintln!("FP tile plans: {:#018x}, {} tiles, {} props, {} parked cars, {} lamps", got.0, got.1, got.2, got.3, got.4);
    if std::env::var_os("EO_FINGERPRINT_PRINT").is_none() {
        assert_eq!(got, (0xba8783008ac714cb, 48, 5036, 534, 357), "with --npc-life off the tiles plan as on main");
    }
}
