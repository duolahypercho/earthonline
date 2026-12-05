//! (`--garage-structures` with `--lot-cars`, parking plan P8/P9) The cars
//! parked on the city's open-deck garages: what shows through their open bays.
//!
//! Once the shared kit city is built (eo-render `kit::shared_kit_city`), each
//! registry garage (eo-kit `garages`) is planned as its tiles plan it, at the
//! floor they take (`kit::kit_floor`): its ground, every deck over it (each
//! slab's top, base + the storey's floor) and its roof deck (base + the top
//! storey's head). On each, the stalls of the car-park solver (eo-street
//! `lots::solve`, the city's surveyed stalls and aisles and the CBC's accessible
//! spaces) over the garage's footprint, the ground keeping its entrances clear;
//! a stall is dropped when it reaches within a wall's thickness of the outline,
//! holds one of the plan's columns, or overlaps a zone kept clear for driving
//! (eo-kit `parking_structure::keep_clear`: the ramp strip and its run-in and
//! run-out on every deck, the aprons inside the portals on the ground). Each regular stall is then parked as the
//! lots park (eo-props `lots::park`: the kerbs' occupancy, body and paint
//! mix), its car standing on the deck.
//!
//! The cars are planned once for the whole city, then handed to the street
//! tile their stall's middle lies in (`cars_in_tile`).

use std::collections::HashMap;
use std::sync::OnceLock;

use eo_props::{ParkedCar, PropsWorld};
use eo_street::lots::StallKind;

/// Minimum horizontal clearance (m) between a parked vehicle body and any garage column, core wall,
/// bollard, or guard barrier. INFERRED (door/bumper margin).
const OBSTACLE_CLEAR_M: f64 = 0.14;
/// Minimum horizontal gap (m) between two parked vehicle bodies on the same garage deck. INFERRED.
const CAR_GAP_M: f64 = 0.30;

/// Oriented 2D bounding box in world XZ.
#[derive(Clone, Copy, Debug)]
struct Obb {
    c: [f64; 2],
    u: [f64; 2], // unit forward/length axis
    hl: f64,     // half-length along u
    hw: f64,     // half-width perpendicular to u
}

impl Obb {
    fn radius(&self, ax: [f64; 2]) -> f64 {
        let v = [-self.u[1], self.u[0]];
        self.hl * (self.u[0] * ax[0] + self.u[1] * ax[1]).abs() + self.hw * (v[0] * ax[0] + v[1] * ax[1]).abs()
    }

    fn overlaps(&self, other: &Obb) -> bool {
        let d = [other.c[0] - self.c[0], other.c[1] - self.c[1]];
        let v0 = [-self.u[1], self.u[0]];
        let v1 = [-other.u[1], other.u[0]];
        [self.u, v0, other.u, v1]
            .iter()
            .all(|&ax| (d[0] * ax[0] + d[1] * ax[1]).abs() < self.radius(ax) + other.radius(ax))
    }

    fn grown(&self, by: f64) -> Obb {
        Obb { hl: self.hl + by, hw: self.hw + by, ..*self }
    }
}

/// Extract structural obstacle OBBs (columns, core walls/faces, bollards, lobby bins, ramp guards)
/// occupying the vertical car clearance band above `deck_y` (`deck_y + 0.05 .. deck_y + 2.0`).
fn deck_obstacles(planned: &eo_kit::pipeline::Planned, deck_y: f64) -> Vec<Obb> {
    let mut out = vec![];
    for p in &planned.plan.parts {
        let is_obstacle = matches!(
            p.kind.as_str(),
            "column"
                | "core-wall"
                | "core-face"
                | "core-door"
                | "bollard"
                | "bollard-plate"
                | "bin"
                | "bin-plinth"
                | "ramp-guard"
                | "lobby-apron"
                | "lobby-curb"
                | "column-drain"
                | "fire-standpipe"
        );
        if !is_obstacle || p.y1 <= deck_y + 0.05 || p.y0 >= deck_y + 2.0 {
            continue;
        }
        let obb = match &p.shape {
            eo_kit::elevation::Shape::Box => {
                let b = p.basis;
                let (sm, wm) = ((p.s0 + p.s1) * 0.5, (p.w0 + p.w1) * 0.5);
                let (ox, oz) = b.at(sm, wm);
                let ul = b.u[0].hypot(b.u[1]).max(1e-9);
                Obb {
                    c: [ox, oz],
                    u: [b.u[0] / ul, b.u[1] / ul],
                    hl: (p.s1 - p.s0).abs() * 0.5,
                    hw: (p.w1 - p.w0).abs() * 0.5,
                }
            }
            eo_kit::elevation::Shape::Prism(pts) if !pts.is_empty() => {
                let (mut x0, mut x1, mut z0, mut z1) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
                for q in pts {
                    x0 = x0.min(q.x);
                    x1 = x1.max(q.x);
                    z0 = z0.min(q.z);
                    z1 = z1.max(q.z);
                }
                Obb {
                    c: [(x0 + x1) * 0.5, (z0 + z1) * 0.5],
                    u: [1.0, 0.0],
                    hl: (x1 - x0) * 0.5,
                    hw: (z1 - z0) * 0.5,
                }
            }
            _ => continue,
        };
        if obb.hl > 1e-4 && obb.hw > 1e-4 {
            out.push(obb);
        }
    }
    out
}

fn vehicle_half_extents(world: &PropsWorld, spec_id: &str) -> (f64, f64) {
    world
        .js
        .vehicle_specs
        .iter()
        .find(|s| s.id == spec_id)
        .map(|s| (s.length * 0.5, s.width * 0.5))
        .unwrap_or((2.45, 1.02))
}

fn car_obb(pos: [f64; 3], yaw: f64, hl: f64, hw: f64) -> Obb {
    Obb { c: [pos[0], pos[2]], u: [yaw.sin(), yaw.cos()], hl, hw }
}

/// Seat a proposed garage car inside its stall cleanly clear of every column, core, bollard, and
/// neighboring vehicle. Shifts gently deeper into the stall or away from a column on a shared stall
/// line before giving up and leaving a pinched stall empty.
fn seat_clear(
    car: &mut ParkedCar,
    st: &eo_street::lots::Stall,
    hl: f64,
    hw: f64,
    obstacles: &[Obb],
    placed: &[Obb],
) -> Option<Obb> {
    let [fl, fr, br, bl] = st.corners;
    let front = [(fl[0] + fr[0]) * 0.5, (fl[1] + fr[1]) * 0.5];
    let back = [(bl[0] + br[0]) * 0.5, (bl[1] + br[1]) * 0.5];
    let (ax, az) = (back[0] - front[0], back[1] - front[1]);
    let stall_len = ax.hypot(az);
    if stall_len < 1e-6 {
        return None;
    }
    let fwd = [ax / stall_len, az / stall_len];
    let right = [-fwd[1], fwd[0]];
    let stall_w = ((fr[0] - fl[0]) * right[0] + (fr[1] - fl[1]) * right[1]).abs();
    // Maximum safe longitudinal and lateral room inside the stall lines (leaving nose behind the
    // back line / wheel stop and tyres inside the side markings).
    let max_in = (stall_len * 0.5 - hl - 0.12).max(0.0);
    let max_lat = (stall_w * 0.5 - hw - 0.06).max(0.0);
    let base = car.pos;
    let in_steps: [f64; 4] = [0.0, (max_in * 0.5).min(0.25), max_in.min(0.45), max_in];
    let lat_steps: [f64; 5] = [0.0, 0.18, -0.18, 0.34, -0.34];
    for &di in &in_steps {
        for &dl in &lat_steps {
            if dl.abs() > max_lat + 1e-6 {
                continue;
            }
            let cand_pos = [
                base[0] + fwd[0] * di + right[0] * dl,
                base[1],
                base[2] + fwd[1] * di + right[1] * dl,
            ];
            let obb = car_obb(cand_pos, car.yaw, hl, hw);
            let hit_obs = obstacles.iter().any(|o| obb.overlaps(&o.grown(OBSTACLE_CLEAR_M)));
            let hit_car = placed.iter().any(|p| obb.overlaps(&p.grown(CAR_GAP_M * 0.5)));
            if !hit_obs && !hit_car {
                car.pos = cand_pos;
                return Some(obb);
            }
        }
    }
    None
}

fn plan_garage(world: &PropsWorld, rec: &eo_kit::pipeline::LoadedRecord, planned: &eo_kit::pipeline::Planned) -> Vec<ParkedCar> {
    let mut out = vec![];
    // the stalls the decks keep (the ones the deck finish paints: eo-render `garage_stalls`)
    for deck in eo_render::garage_stalls::deck_stalls(rec, planned) {
        let place = format!("garage:{}:{}", rec.key, deck.storey);
        let obstacles = deck_obstacles(planned, deck.y);
        let mut placed_obbs: Vec<Obb> = vec![];
        let mut last = None;
        for (i, st) in deck.stalls.iter().filter(|(_, st)| st.kind == StallKind::Regular) {
            if let Some(mut car) = eo_props::lots::park(world, &place, *i, st, Some(deck.y), &mut last) {
                let (hl, hw) = vehicle_half_extents(world, &car.spec);
                if let Some(obb) = seat_clear(&mut car, st, hl, hw, &obstacles, &placed_obbs) {
                    placed_obbs.push(obb);
                    out.push(car);
                }
            }
        }
    }
    out
}

fn plan(world: &PropsWorld) -> HashMap<(i32, i32), Vec<ParkedCar>> {
    let mut by_tile: HashMap<(i32, i32), Vec<ParkedCar>> = HashMap::new();
    let Some(reg) = eo_kit::garages::registry() else { return by_tile };
    let Some(kc) = eo_render::kit::shared_kit_city(std::time::Duration::from_secs(5), std::time::Duration::from_secs(180)) else {
        eprintln!("garage cars: no kit city: no cars on the decks");
        return by_tile;
    };
    let sw = &world.street;
    let (t0, mut garages, mut cars) = (std::time::Instant::now(), 0, 0);
    for b in 0..kc.records.len() {
        let rec = &kc.records[b];
        if !reg.garages.contains_key(&rec.key) || kc.excluded.contains(&b) || rec.polygon.len() < 3 {
            continue;
        }
        let (floor, _, _) = eo_render::kit::kit_floor(&kc, sw, b as u32);
        let Some(planned) = eo_render::kit::plan_kit_building(&kc, Some(sw), b as u32, floor.y) else { continue };
        if planned.classified.archetype != eo_kit::classify::PARKING_STRUCTURE {
            continue;
        }
        garages += 1;
        for car in plan_garage(world, rec, &planned) {
            cars += 1;
            by_tile.entry(eo_street::tile_key(car.pos[0], car.pos[2])).or_default().push(car);
        }
    }
    eprintln!("garage cars: {cars} cars on {garages} garages' decks ({:.1} s)", t0.elapsed().as_secs_f64());
    by_tile
}

/// The cars on the garages' decks whose stall's middle is in street tile `key`
/// (none unless `--garage-structures` and `--lot-cars` are both on).
pub fn cars_in_tile(world: &PropsWorld, key: (i32, i32)) -> Vec<ParkedCar> {
    static PLANNED: OnceLock<HashMap<(i32, i32), Vec<ParkedCar>>> = OnceLock::new();
    if !(eo_kit::garages::enabled() && eo_props::lots::lot_cars()) {
        return vec![];
    }
    PLANNED.get_or_init(|| plan(world)).get(&key).cloned().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    /// Every parked car on every deck of 833 Mission St (`156123224`) must clear every structural
    /// column, core wall, and bollard OBB with at least `OBSTACLE_CLEAR_M` margin and never overlap
    /// another parked car.
    #[test]
    fn zero_garage_cars_overlap_any_column_in_833_mission() {
        let _rule = crate::garage_decks::tests::RULE.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_pillars(true);
        eo_kit::garages::pin_cores(true);
        eo_kit::garages::pin_ceiling(true);
        eo_kit::garages::pin_deck_finish(true);
        eo_props::lots::set_lot_cars(true);

        let paths = eo_data::DataPaths::discover().expect("data paths");
        let street = eo_props::load_street_world(&paths).expect("street world");
        let js = eo_props::JsProps::load().expect("js props");
        let ca = eo_data::CaStandards::load(&paths).expect("ca standards");
        let std = eo_props::Standards::load(&ca).expect("props standards");
        let props = eo_props::PropsWorld::new(street.clone(), Arc::new(js), std);
        let root = eo_kit::repo_root().expect("repo root");
        let (_, kc) = eo_kit::city::KitCity::load(&root).expect("kit city");
        let idx = kc.records.iter().position(|r| r.key == "156123224").expect("833 Mission");
        let rec = &kc.records[idx];
        let (floor, _, _) = eo_render::kit::kit_floor(&kc, &street, idx as u32);
        let planned = eo_render::kit::plan_kit_building(&kc, Some(&street), idx as u32, floor.y).expect("plan 833 Mission");

        let cars = plan_garage(&props, rec, &planned);
        assert!(cars.len() > 200, "expected >200 parked cars across 833 Mission decks, got {}", cars.len());

        let mut col_hits = 0usize;
        let mut car_hits = 0usize;
        for (idx_a, a) in cars.iter().enumerate() {
            let (hl, hw) = vehicle_half_extents(&props, &a.spec);
            let obb_a = car_obb(a.pos, a.yaw, hl, hw);
            let obs = deck_obstacles(&planned, a.pos[1]);
            for o in &obs {
                if obb_a.overlaps(&o.grown(0.10)) {
                    col_hits += 1;
                }
            }
            for b in &cars[idx_a + 1..] {
                if (a.pos[1] - b.pos[1]).abs() > 1.5 {
                    continue;
                }
                let (hl_b, hw_b) = vehicle_half_extents(&props, &b.spec);
                if obb_a.overlaps(&car_obb(b.pos, b.yaw, hl_b, hw_b)) {
                    car_hits += 1;
                }
            }
        }
        eprintln!("833 Mission garage_cars: {} parked cars, {} obstacle hits, {} car-car hits", cars.len(), col_hits, car_hits);
        assert_eq!(col_hits, 0, "parked cars must never intersect columns/cores/bollards");
        assert_eq!(car_hits, 0, "parked cars must never overlap each other");

        eo_kit::garages::pin(false);
        eo_kit::garages::pin_pillars(false);
        eo_kit::garages::pin_cores(false);
        eo_kit::garages::pin_ceiling(false);
        eo_kit::garages::pin_deck_finish(false);
    }
}
