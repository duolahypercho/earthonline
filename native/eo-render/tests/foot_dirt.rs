//! `--one-foot-dirt` on the real city, without a graphics card: how many buildings get a pavement
//! line (foot_dirt.rs), how well it lies on the pavement the street draws, what is left without one,
//! and how many facades of a finish that was measured the switch then reaches.

use eo_kit::city::KitCity;
use eo_render::foot_dirt::{PavementLine, STEEPEST, WORST_FIT_M};
use eo_render::kit::{kit_floor, kit_front};
use eo_street::{BuildingIndex, StreetCity, StreetOptions, StreetWorld, Terrain};
use std::sync::Arc;

fn at(v: &mut [f64], share: f64) -> f64 {
    v.sort_by(f64::total_cmp);
    if v.is_empty() { f64::NAN } else { v[((v.len() - 1) as f64 * share).round() as usize] }
}

#[test]
fn most_fronts_have_a_pavement_line_and_steps_have_none() {
    let paths = eo_data::DataPaths::discover().unwrap();
    let city = eo_data::City::load(&paths).unwrap();
    let elev = eo_data::ElevationGrid::load(&paths).unwrap();
    let tenancy = eo_kit::tenancy::Tenancy::load(&paths.repo_root).unwrap();
    let kc = KitCity::build(&city, &tenancy, &eo_kit::city::load_exclusions());
    let o = StreetOptions::load().unwrap();
    let lift = o.open_ground_lift;
    let rings: Vec<Vec<[f64; 2]>> = city.buildings.iter().map(|b| b.ring.iter().map(|p| [p[0] as f64, p[1] as f64]).collect()).collect();
    let sw = StreetWorld::build(o, StreetCity::load().unwrap(), Terrain { grid: Arc::new(elev.clone()), carpet_lift: lift }, BuildingIndex::new(rings));
    let pf = eo_data::roof_colours::PlanFrame::from_meta(&city.meta);
    // (the measured finishes: facade_age.wgsl `foot_measured`)
    let measured = |finish: &str| match eo_render::facade::age_class(finish) {
        eo_render::facade::AGE_RENDER | eo_render::facade::AGE_PAINTED => true,
        eo_render::facade::AGE_MASONRY => finish != "limestone-ashlar" && finish != "glazed-tile",
        _ => false,
    };
    for (place, lon, lat) in [("Sunset, 37th Avenue", -122.495155, 37.741850), ("SoMa, 7th and Harrison", -122.4072, 37.7755), ("Castro", -122.4350, 37.7609)] {
        let (cx, cz) = pf.to_plan(lon, lat);
        let [cx, cz] = eo_data::groundscale::plan([cx, cz]);
        let picks: Vec<usize> = (0..kc.records.len())
            .filter(|i| !kc.excluded.contains(i))
            .filter(|&i| kc.records[i].polygon.iter().all(|p| (p.x - cx).abs() < 220.0 && (p.z - cz).abs() < 220.0))
            .collect();
        assert!(picks.len() > 60, "{place}: {} buildings", picks.len());
        let (mut fronts, mut steps, mut steep, mut off_floor, mut lines) = (0, 0, 0, 0, 0);
        let (mut finish, mut reached, mut dirty) = (0, 0, 0);
        let (mut fits, mut between, mut wears, mut micros) = (vec![], vec![], vec![], vec![]);
        for &i in &picks {
            let rec = &kc.records[i];
            let (floor, _, _) = kit_floor(&kc, &sw, i as u32);
            let Some(planned) = eo_kit::pipeline::plan_building(rec, &kc.world, i as u32, floor.y) else { continue };
            let wall = eo_kit::pipeline::drawn_materials(&planned, 0).materials.get("wall").cloned().unwrap_or_default();
            let of_ours = measured(wall.split('@').next().unwrap_or(""));
            finish += usize::from(of_ours);
            let t0 = std::time::Instant::now();
            let front = kit_front(&kc, i as u32);
            let line = front.as_ref().and_then(|f| PavementLine::before(f, &sw));
            micros.push(t0.elapsed().as_secs_f64() * 1e6);
            let (Some(front), Some(line)) = (front, line) else { continue };
            fronts += 1;
            if line.slope.abs() > STEEPEST {
                steep += 1;
                continue;
            }
            if line.worst > WORST_FIT_M {
                steps += 1;
                continue;
            }
            let bound = |k: fn(&eo_kit::frame::P2) -> f64, f: fn(f64, f64) -> f64, from: f64| rec.polygon.iter().map(k).fold(from, f) as f32;
            let min = [bound(|p| p.x, f64::min, f64::MAX), floor.y as f32, bound(|p| p.z, f64::min, f64::MAX)];
            let max = [bound(|p| p.x, f64::max, f64::MIN), floor.y as f32 + 9.0, bound(|p| p.z, f64::max, f64::MIN)];
            if line.word(min, max, floor.y as f32) == 0 {
                off_floor += 1;
                continue;
            }
            lines += 1;
            fits.push(line.worst);
            // the drawn pavement between the probes, a hand from the wall
            let mut off = (0.0f64, 0.0);
            for k in 0..24 {
                let s = front.length * (0.06 + 0.88 * f64::from(k) / 23.0);
                let p = [front.start[0] + front.u[0] * s + front.n[0] * 0.12, front.start[1] + front.u[1] * s + front.n[1] * 0.12];
                let gap = sw.surface_at(p[0], p[1], Some(front.n)) - line.height(p[0], p[1]);
                off = if gap.abs() > off.0.abs() { (gap, s) } else { off };
                between.push(gap.abs());
            }
            if off.0.abs() > 0.05 {
                let q = [0, 1].map(|k| front.start[k] + front.u[k] * off.1);
                println!("  {} leaves its line by {:.0} cm at {:.1} of {:.1} m, x {:.1} z {:.1}", rec.id, off.0 * 100.0, off.1, front.length, q[0], q[1]);
            }
            if of_ours {
                reached += 1;
                let wear = f64::from(eo_kit::appearance::planned_appearance(rec, &planned, floor.y)[0]).fract();
                dirty += usize::from(wear > 0.525);
                wears.push(wear);
            }
        }
        let n = picks.len();
        println!(
            "{place}: {n} buildings, {fronts} with a street front; {lines} get a line, {steps} have a step or stair before them, {steep} stand on more than 12 %, {off_floor} have their pavement 2 m off the floor. \
             Largest fit error of a line {:.1} cm (median {:.1}). Between the probes, at the wall: median {:.1}, p95 {:.1}, worst {:.1} cm.",
            at(&mut fits, 1.0) * 100.0, at(&mut fits, 0.5) * 100.0, at(&mut between, 0.5) * 100.0, at(&mut between, 0.95) * 100.0, at(&mut between, 1.0) * 100.0
        );
        println!(
            "  walls of a measured finish: {finish} ({:.0} %), with a line {reached} ({:.0} %), of those with dirt {dirty}; wear p10 {:.2}, p25 {:.2}, p50 {:.2}, p75 {:.2}, p90 {:.2}. {:.0} us a building (p95 {:.0}).",
            100.0 * finish as f64 / n as f64, 100.0 * reached as f64 / n as f64,
            at(&mut wears, 0.1), at(&mut wears, 0.25), at(&mut wears, 0.5), at(&mut wears, 0.75), at(&mut wears, 0.9),
            at(&mut micros, 0.5), at(&mut micros, 0.95)
        );
        assert!(lines * 2 > fronts, "{place}: {lines} of {fronts} fronts have a line");
        assert!(at(&mut between, 0.95) < 0.05, "{place}: the line leaves the drawn pavement");
    }
}
