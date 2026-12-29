//! Wall-mounted electric utility meters (surface-mounted PG&E meter in alleys & tucked residential
//! side walls + flush recessed stucco cabinet door on zero-lot-line SF rowhouses;
//! `eo_props::wall_meter`, eo-app `--wall-meter-model` / `--no-wall-meter-model`).

use eo_props::wall_meter::{VARIANT_RECESSED, VARIANT_SURFACE};
use eo_props::{Model, PropsWorld};
use std::collections::BTreeMap;
use std::sync::Arc;

// The city-scale runner gives this test a process of its own. Evaluate independent
// placements on its four cores, then check the original sample in street order.
fn placements<T: Sync, R: Send>(sample: &[T], plan: impl Fn(&T) -> R + Sync) -> Vec<R> {
    let workers = std::thread::available_parallelism().map_or(1, |n| n.get().min(4));
    let chunk = sample.len().div_ceil(workers).max(1);
    std::thread::scope(|scope| {
        let jobs: Vec<_> = sample.chunks(chunk)
            .map(|part| scope.spawn(|| part.iter().map(&plan).collect::<Vec<_>>()))
            .collect();
        jobs.into_iter().flat_map(|job| job.join().unwrap()).collect()
    })
}

#[test]
fn placement_batches_preserve_all_samples_in_order() {
    for n in [0, 1, 3, 5, 98, 10_003] {
        let sample: Vec<_> = (0..n).step_by(7).collect();
        assert_eq!(placements(&sample, |&index| index), sample);
    }
}

fn make_world(
    street: Arc<eo_street::StreetWorld>,
    js: Arc<eo_props::JsProps>,
    std: eo_props::Standards,
    buildings: &[eo_data::Building],
    wall_meter_on: bool,
    surveyed_first: bool,
    facade_clutter: bool,
) -> PropsWorld {
    let _switches = crate::furniture_switches();
    eo_props::furniture::set_surveyed_first(surveyed_first);
    eo_props::wall_meter::set_enabled(wall_meter_on);
    eo_props::wall_meter::set_facade_clutter_active(facade_clutter);
    let w = PropsWorld::new(street, js, std);
    w.install_furniture(buildings).expect("furniture");
    eo_props::wall_meter::set_enabled(false);
    eo_props::wall_meter::set_facade_clutter_active(false);
    eo_props::furniture::set_surveyed_first(false);
    w
}

#[test]
fn wall_meter_assets_match_provenance_and_place_in_realistic_sf_positions() {
    let paths = eo_data::DataPaths::discover().expect("repo data");
    let asset = eo_props::wall_meter::load(&paths.repo_root).expect("wall meter provenance");
    for (label, prop) in [("wallMeter", &asset.prop), ("wallMeterRecessed", &asset.recessed)] {
        assert_eq!(prop.sha256.len(), 64, "{label} sha256");
        let meta = std::fs::metadata(paths.repo_root.join(&prop.path)).unwrap_or_else(|_| panic!("{label} GLB on disk"));
        assert_eq!(meta.len(), prop.bytes, "{label} GLB byte size matches provenance");
    }

    let city = eo_data::City::load(&paths).expect("city");
    let street = eo_props::load_street_world(&paths).expect("street");
    let std = eo_props::Standards::load(&eo_data::CaStandards::load(&paths).expect("standards")).expect("std");
    let js = Arc::new(eo_props::JsProps::load().expect("js"));

    let off = make_world(street.clone(), js.clone(), std.clone(), &city.buildings, false, false, false);
    let med = make_world(street.clone(), js.clone(), std.clone(), &city.buildings, true, true, false);
    let high = make_world(street.clone(), js.clone(), std.clone(), &city.buildings, true, true, true);
    assert!(!off.furniture().wall_meter_model);
    assert!(med.furniture().wall_meter_model && !med.furniture().wall_meter_facade_clutter);
    assert!(high.furniture().wall_meter_model && high.furniture().wall_meter_facade_clutter);

    let mut arterial_checked = 0usize;
    let mut alley_surface = 0usize;
    let mut side_surface_med = 0usize;
    let mut side_surface_high = 0usize;
    let mut rowhouse_recessed_med = 0usize;
    let mut rowhouse_recessed_high = 0usize;
    let mut side_samples: Vec<String> = vec![];
    let mut recessed_samples: Vec<String> = vec![];

    let entries: Vec<_> = (0..med.street.plan.entries.len()).step_by(7).collect();
    let meters = placements(&entries, |&ei| {
        let at = |world: &PropsWorld| {
            world.furniture().entry(world, ei).props.iter()
                .filter(|p| p.model == Model::WallMeter).copied().collect::<Vec<_>>()
        };
        (at(&med), at(&high))
    });
    assert_eq!(meters.len(), entries.len());
    for (ei, (m_med, m_high)) in entries.into_iter().zip(meters) {
        let e = &med.street.plan.entries[ei];

        if e.class_rank >= 4 {
            arterial_checked += 1;
            assert!(m_med.is_empty(), "arterial/collector {:?} must never place wallMeters", med.segment_of(e).street_name);
            assert!(m_high.is_empty(), "arterial/collector {:?} must never place wallMeters on High", high.segment_of(e).street_name);
            continue;
        }

        let name = med.segment_of(e).street_name.clone();
        for p in &m_med {
            assert_eq!(p.scale, [1.0, 1.0, 1.0], "exact industrial scale");
            let into = [p.yaw.sin(), p.yaw.cos()];
            let out = [-into[0], -into[1]];
            let behind = [p.pos[0] + into[0] * 0.08, p.pos[2] + into[1] * 0.08];
            let front = [p.pos[0] + out[0] * 0.15, p.pos[2] + out[1] * 0.15];
            assert!(med.street.buildings.contains(behind[0], behind[1]), "meter at {:?} must back directly onto a building wall", p.pos);
            assert!(!med.street.buildings.contains(front[0], front[1]), "meter front at {:?} must sit outside buildings", p.pos);

            if e.class_rank == 1 {
                assert_eq!(p.variant, VARIANT_SURFACE, "alleys use surface PG&E meter");
                alley_surface += 1;
            } else if e.class_rank == 3 && p.variant == VARIANT_SURFACE {
                // Must sit in a clear side passage (>= 0.95 m working space in front).
                let clear = [p.pos[0] + out[0] * 0.95, p.pos[2] + out[1] * 0.95];
                assert!(!med.street.buildings.contains(clear[0], clear[1]), "side-wall meter at {:?} needs >= 0.95 m clear passage", p.pos);
                side_surface_med += 1;
                if side_samples.len() < 4 && !name.is_empty() && !name.starts_with("SF Rd") {
                    let side_v = [out[1], -out[0]];
                    let eye = [p.pos[0] + out[0] * 1.45 + side_v[0] * 2.2, p.pos[1] + 1.45, p.pos[2] + out[1] * 1.45 + side_v[1] * 2.2];
                    let look = [p.pos[0] + out[0] * 0.08, p.pos[1] + 1.28, p.pos[2] + out[1] * 0.08];
                    side_samples.push(format!(
                        "{name}: pos=[{:.2}, {:.2}, {:.2}] yaw={:.3} eye=[{:.2}, {:.2}, {:.2}] look=[{:.2}, {:.2}, {:.2}]",
                        p.pos[0], p.pos[1], p.pos[2], p.yaw, eye[0], eye[1], eye[2], look[0], look[1], look[2]
                    ));
                }
            } else if e.class_rank == 3 && p.variant == VARIANT_RECESSED {
                let bi = med.street.buildings.at(behind[0], behind[1]).expect("recessed meter backed by building") as usize;
                assert!(city.buildings[bi].height <= 8.5, "recessed single-family door must only sit on 1-2 storey rowhouses (got h={})", city.buildings[bi].height);
                rowhouse_recessed_med += 1;
                if recessed_samples.len() < 4 && !name.is_empty() && !name.starts_with("SF Rd") {
                    let side_v = [out[1], -out[0]];
                    let eye = [p.pos[0] + out[0] * 1.85 + side_v[0] * 0.85, p.pos[1] + 1.40, p.pos[2] + out[1] * 1.85 + side_v[1] * 0.85];
                    let look = [p.pos[0] + out[0] * 0.04, p.pos[1] + 1.35, p.pos[2] + out[1] * 0.04];
                    recessed_samples.push(format!(
                        "{name}: pos=[{:.2}, {:.2}, {:.2}] yaw={:.3} eye=[{:.2}, {:.2}, {:.2}] look=[{:.2}, {:.2}, {:.2}]",
                        p.pos[0], p.pos[1], p.pos[2], p.yaw, eye[0], eye[1], eye[2], look[0], look[1], look[2]
                    ));
                }
            }
        }

        for p in &m_high {
            if e.class_rank == 3 && p.variant == VARIANT_SURFACE {
                side_surface_high += 1;
            } else if e.class_rank == 3 && p.variant == VARIANT_RECESSED {
                rowhouse_recessed_high += 1;
            }
        }
    }

    for s in &side_samples {
        println!("side-wall surface sample: {s}");
    }
    for s in &recessed_samples {
        println!("rowhouse recessed sample: {s}");
    }
    println!(
        "checked {arterial_checked} arterials (0 meters); sampled alleys={alley_surface}, side-wall(med={side_surface_med}, high={side_surface_high}), rowhouse-recessed(med={rowhouse_recessed_med}, high={rowhouse_recessed_high})"
    );
    assert!(arterial_checked > 500);
    assert!(alley_surface > 0, "urban SF alleys receive surface PG&E meters");
    assert!(side_surface_med > 0, "residential side passages receive tucked surface meters on Medium");
    assert_eq!(side_surface_high, 0, "High/Hyper (--facade-clutter) skips eo-props side-wall surface meters so eo-kit owns them without duplicates");
    assert!(rowhouse_recessed_med > 0 && rowhouse_recessed_high > 0, "attached zero-lot-line SF rowhouses receive flush recessed cabinet doors on both Medium and High");

    let mut keys: Vec<(i32, i32)> = off.street.tiles.keys().copied().collect();
    keys.sort();
    let sample: Vec<(i32, i32)> = keys.into_iter().step_by(35).collect();

    let mut off_counts: BTreeMap<Model, usize> = BTreeMap::new();
    let mut on_counts: BTreeMap<Model, usize> = BTreeMap::new();
    let on_no_sf = make_world(street, js, std, &city.buildings, true, false, false);
    let counts = placements(&sample, |&k| {
        let tally = |world: &PropsWorld| {
            let mut counts = BTreeMap::<Model, usize>::new();
            for p in world.plan_tile(k).props {
                *counts.entry(p.model).or_default() += 1;
            }
            counts
        };
        (tally(&off), tally(&on_no_sf))
    });
    assert_eq!(counts.len(), sample.len());
    for (without, with) in counts {
        for (model, n) in without {
            *off_counts.entry(model).or_default() += n;
        }
        for (model, n) in with {
            *on_counts.entry(model).or_default() += n;
        }
    }
    for (&m, &c_off) in &off_counts {
        if m == Model::WallMeter {
            continue;
        }
        assert_eq!(on_counts.get(&m).copied().unwrap_or(0), c_off, "{m:?} unchanged");
    }
}
