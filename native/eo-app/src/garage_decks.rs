//! (`--garage-structures`, parking plan stage P9) The garages' decks, ramps,
//! walls and columns as the collision world's, so the player drives in at a
//! portal, up the ramps from deck to deck and along them, and is stopped by
//! the walls, the guards and the columns (single player: the collision world
//! of `play.rs`).
//!
//! Each registry garage the kit plans as a parking structure (eo-kit
//! `garages`, archetype `parking-structure`) is planned again here exactly as
//! its tiles plan it (eo-render `kit::plan_kit_building`: its aprons up or down
//! to the street at each portal), at the floor they take (`kit::kit_floor`), and
//! its near mesh (`pipeline::build_rung`, rung 0) is split: the faces of the
//! deck material that face up (each deck slab's top and each ramp's) are
//! walked on; every other face (walls, spandrels, columns, the ramp guards,
//! the slabs' edges and undersides, the parapet) is a barrier. What the player
//! drives on is what is drawn. The garage's own solid prism leaves the
//! building set (as the walkable house's and the market's do).

use std::sync::Arc;

use eo_player::world::DeckPart;

/// A face whose normal's up component is at least this is walked on (decks and 15 % ramps).
const WALK_NORMAL_Y: f32 = 0.7;

/// Each registry garage's collision (its building id, and the part), for the street world `street`.
pub fn collision_parts(
    street: &Arc<eo_street::StreetWorld>,
    shared: Option<&eo_kit::city::KitCity>,
    city: &eo_data::City,
    root: &std::path::Path,
) -> Vec<(String, DeckPart)> {
    let mut out = vec![];
    if !eo_kit::garages::enabled() {
        return out;
    }
    let Some(reg) = eo_kit::garages::registry() else { return out };
    let t0 = std::time::Instant::now();
    // Rendering and collision must plan the same structures. A world without
    // a published kit still has its source city in memory at this point.
    let built;
    let kc = if let Some(kc) = shared {
        kc
    } else {
        let tenancy = match eo_kit::tenancy::Tenancy::load(root) {
            Ok(t) => t,
            Err(e) => {
                eprintln!("garage decks: no kit city ({e}); the garages stay solid");
                return out;
            }
        };
        built = eo_kit::city::KitCity::build(city, &tenancy, &eo_kit::city::load_exclusions());
        &built
    };
    let (mut walk_n, mut barrier_n) = (0usize, 0usize);
    for b in 0..kc.records.len() {
        let rec = &kc.records[b];
        if !reg.garages.contains_key(&rec.key) || kc.excluded.contains(&b) || rec.polygon.len() < 3 {
            continue;
        }
        let (floor, _, _) = eo_render::kit::kit_floor(kc, street, b as u32);
        let Some(planned) = eo_render::kit::plan_kit_building(kc, Some(street), b as u32, floor.y) else { continue };
        if planned.classified.archetype != eo_kit::classify::PARKING_STRUCTURE {
            continue;
        }
        let deck = planned.plan.material("deck").unwrap_or("").to_string();
        // (`--garage-deck-finish`) the stalls' paint: a hair over the deck, nothing a wheel meets
        // (and the aisles' arrows where they are a colour of their own, the bays' green and white words)
        // (`--garage-ceiling`) and the services hung under the soffit, over any car's roof
        let paint: Vec<String> = [
            "marking",
            "marking-arrow",
            "bay-green",
            "marking-white",
            "pipe",
            "pipe-grey",
            "conduit",
            "hanger",
            "fire-pipe",
            "drain-pipe",
            "wheel-stop",
            "level-sign",
            "facade-sign",
            "portal-canopy",
            "clear-sign",
            "facade-teal",
            "sign-letters",
            "sign-letters-dark",
        ]
        .iter()
        .chain(eo_render::garage_clutter::COLLISION_SKIP_SLOTS.iter())
        .filter_map(|s| planned.plan.material(s))
        .map(str::to_string)
        .collect();
        let mesh = eo_kit::pipeline::build_rung_with(&planned, 0, 0);
        let mut part = DeckPart { name: format!("garage {}", rec.key), building_floor: true, ..Default::default() };
        for (name, _, sink) in &mesh.groups {
            if paint.iter().any(|p| p == name) {
                continue;
            }
            let is_deck = eo_kit::pipeline::base_material_name(name) == deck;
            for t in sink.indices.chunks_exact(3) {
                let tri = [t[0], t[1], t[2]].map(|i| sink.positions[i as usize]);
                let up = [t[0], t[1], t[2]].iter().map(|&i| sink.normals[i as usize][1]).sum::<f32>() / 3.0;
                if is_deck && up >= WALK_NORMAL_Y {
                    part.walk.push(tri);
                } else {
                    part.barrier.push(tri);
                }
            }
        }
        walk_n += part.walk.len();
        barrier_n += part.barrier.len();
        out.push((rec.key.clone(), part));
    }
    eprintln!("garage decks: {} garages drivable ({walk_n} floor and ramp triangles, {barrier_n} wall and column triangles, {:.1} s)", out.len(), t0.elapsed().as_secs_f64());
    out
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use eo_kit::frame::Edge;
    use eo_kit::pipeline::Planned;
    use eo_player::routes::DrivePilot;
    use eo_player::street_ground::StreetGround;
    use eo_player::world::{self, BuildingSet, CollisionWorld, Decks, GroundProvider};
    use eo_player::{Player, StepInput};
    use glam::DVec3;

    /// The 833 Mission St garage (Fifth and Mission) as its tiles plan it, and a collision world
    /// with the city's prisms less its own and its decks.
    struct Garage {
        planned: Planned,
        floor_y: f64,
        ground: Arc<dyn GroundProvider>,
        cw: CollisionWorld,
        geo: eo_data::geo::GeoFrame,
        street: Arc<eo_street::StreetWorld>,
    }

    const KEY: &str = "156123224";

    /// The garage rule is a process-wide switch: these tests take turns with it, so one ending
    /// (`pin(false)`) never turns it off under another still planning.
    pub(crate) static RULE: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn garage() -> Garage {
        garage_of(KEY)
    }

    fn garage_of(key: &str) -> Garage {
        garage_with(key, true)
    }

    /// The garage `key` and its collision world, the garages' excavations cut out of its ground
    /// (`cut`) as play cuts them, or not.
    fn garage_with(key: &str, cut: bool) -> Garage {
        eo_kit::garages::pin(true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let street = eo_props::load_street_world(&paths).unwrap();
        let root = &paths.repo_root;
        let (city, kc) = eo_kit::city::KitCity::load(root).unwrap();
        let parts = collision_parts(&street, Some(&kc), &city, root);
        let (_, part) = parts.iter().find(|(k, _)| k == key).expect("the garage is drivable");
        assert!(!part.walk.is_empty() && !part.barrier.is_empty(), "floors {} walls {}", part.walk.len(), part.barrier.len());
        let b = kc.records.iter().position(|r| r.key == key).unwrap();
        let (floor, _, _) = eo_render::kit::kit_floor(&kc, &street, b as u32);
        let planned = eo_render::kit::plan_kit_building(&kc, Some(&street), b as u32, floor.y).unwrap();
        let lift = eo_assets::placement::PlacementConstants::load().unwrap().construction_lift_m;
        let mut buildings = BuildingSet::from_city(&city, lift);
        let index = city.buildings.iter().position(|b| b.id == key).unwrap();
        for ids in buildings.by_tile.values_mut() {
            ids.retain(|&id| id as usize != index);
        }
        let decks = Decks { parts: vec![part.clone()], ..Default::default() };
        let mut sg = StreetGround::new(street.clone(), None);
        if cut {
            // (this garage's alone: the world here holds no other garage's decks)
            let cuts = eo_render::kit::garage_terrain_cuts(&city, &street, &|k| k != key);
            sg = sg.with_extra_cuts(Arc::new(eo_structures::cut_ground::CutIndex::new(cuts)));
        }
        let ground: Arc<dyn GroundProvider> = Arc::new(sg);
        let cw = CollisionWorld::new(ground.clone(), Arc::new(buildings.with_decks(decks)), 4);
        let floor_y = planned.plan.base_y;
        let storey = eo_kit::garages::registry().unwrap().floor_to_floor;
        assert!((floor_y - floor.y).abs() <= storey + 1e-9, "the ground deck within a storey of the street-front floor");
        Garage { planned, floor_y, ground, cw, geo: eo_data::geo::GeoFrame::of_city(&city.meta), street: street.clone() }
    }

    /// (along, across) of world (x, z) in an edge's frame.
    fn local(e: &Edge, x: f64, z: f64) -> (f64, f64) {
        let (dx, dz) = (x - e.basis.origin[0], z - e.basis.origin[1]);
        (dx * e.basis.u[0] + dz * e.basis.u[1], dx * e.basis.n[0] + dz * e.basis.n[1])
    }

    struct Drive {
        steps: usize,
        lowest: f64,
        end: DVec3,
        done: bool,
    }

    /// A car spawned at the path's start at height `y`, settled, and driven by the routes'
    /// pilot along `path` (a trace every 30 steps in `e`'s frame).
    fn drive(g: &mut Garage, path: Vec<[f64; 2]>, y: f64, e: &Edge) -> Drive {
        let cw = &mut g.cw;
        let p0 = path[0];
        cw.load_blocking(DVec3::new(p0[0], y, p0[1]), world::LOAD_RADIUS_M);
        let yaw = (path[1][0] - p0[0]).atan2(path[1][1] - p0[1]);
        let mut player = Player::new(DVec3::new(p0[0], y, p0[1]), yaw);
        player.spawn_vehicle(cw, p0[0], p0[1], yaw);
        for _ in 0..60 {
            player.fixed_step(cw, &StepInput::default());
        }
        // (the test is of driving: take the wheel without the walk to the door)
        player.enter_vehicle(0);
        let mut pilot = DrivePilot::new(path, 4.0);
        let (mut steps, mut lowest) = (0usize, f64::MAX);
        while !pilot.done() && steps < 60 * 60 {
            let input = pilot.input(&player, cw);
            player.fixed_step(cw, &input);
            let d = player.vehicles[0].datum(cw);
            cw.pump(d);
            lowest = lowest.min(d.y);
            steps += 1;
            if steps % 30 == 0 {
                let (s, w) = local(e, d.x, d.z);
                eprintln!("  step {steps}: along {s:.1} across {w:.2}, y {:.2}, wheels on {}, throttle {:.2} brake {:.2}", d.y, player.vehicles[0].wheels_in_contact(), input.throttle, input.brake);
            }
        }
        Drive { steps, lowest, end: player.vehicles[0].datum(cw), done: pilot.done() }
    }

    /// A car on the ground deck, driven up the first ramp by the routes' pilot, ends on the
    /// first deck's slab past the ramp, and never sinks through a deck.
    #[test]
    fn a_car_drives_up_the_first_ramp_of_the_fifth_and_mission_garage() {
        let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = garage();
        let ramp = g.planned.plan.extra["archetype"]["ramp"].clone();
        let e = g.planned.frame.edges.iter().find(|e| e.index as u64 == ramp["edge"].as_u64().unwrap()).unwrap().clone();
        let (s0, s1) = (ramp["s"][0].as_f64().unwrap(), ramp["s"][1].as_f64().unwrap());
        let w = (ramp["w"][0].as_f64().unwrap() + ramp["w"][1].as_f64().unwrap()) / 2.0;
        let deck1 = g.floor_y + g.planned.plan.storeys[1].y0;
        let at = |s: f64| {
            let (x, z) = e.basis.at(s, w);
            [x, z]
        };
        // the pilot is done 12 m before its path ends (routes::DrivePilot::done): run on 20 m onto the deck
        assert!(e.length > s1 + 22.0, "edge {} is {:.1} m: no room past the ramp", e.index, e.length);
        let path = vec![at(s0 - 5.0), at(s0), at((s0 + s1) / 2.0), at(s1), at(s1 + 8.0), at(s1 + 20.0)];
        let floor_y = g.floor_y;
        let r = drive(&mut g, path, floor_y, &e);
        let (along, _) = local(&e, r.end.x, r.end.z);
        eprintln!("ground deck {floor_y:.2}, first deck {deck1:.2}; the car ends {along:.1} m along at y {:.2} after {} steps, lowest {:.2} (ramp {s0:.1}..{s1:.1})", r.end.y, r.steps, r.lowest);
        assert!(r.done, "the pilot did not reach the end of the ramp in {} steps", r.steps);
        assert!(along > s1 + 3.0, "the car is {along:.1} m along, the ramp ends at {s1:.1}: not past it");
        assert!((r.end.y - deck1).abs() < 0.6, "the car is at {:.2}, the first deck at {deck1:.2}", r.end.y);
        assert!(r.lowest > floor_y - 0.6, "the car sank to {:.2} under the ground deck at {floor_y:.2}", r.lowest);
        eo_kit::garages::pin(false);
    }

    /// A car on the street drives in through the garage's portal with the largest step between
    /// the street and the ground deck, up or down its apron, and ends on the ground deck
    /// inside, past the facade.
    #[test]
    fn a_car_drives_in_from_the_street_through_a_portal() {
        let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = garage();
        let portals: Vec<(usize, f64, f64)> = eo_kit::archetypes::parking_structure::portals(&g.planned.plan).iter().filter(|p| p.storey == 0).map(|p| (p.edge, p.s0, p.s1)).collect();
        assert!(!portals.is_empty(), "no portal");
        let aprons = g.planned.plan.extra["archetype"]["aprons"].as_array().cloned().unwrap_or_default();
        let step_of = |ei: usize, a: f64| {
            aprons.iter().find(|ap| ap["edge"].as_u64() == Some(ei as u64) && (ap["s"][0].as_f64().unwrap() - a).abs() < 1e-6).map(|ap| ap["outsideY"].as_f64().unwrap() - ap["deckY"].as_f64().unwrap()).unwrap_or(0.0)
        };
        for &(ei, a, b) in &portals {
            let e = g.planned.frame.edges.iter().find(|e| e.index == ei).unwrap();
            let (x, z) = e.basis.at((a + b) / 2.0, 1.5);
            let (lat, lon) = g.geo.lat_lon(x, z);
            let heading = (-e.basis.n[0]).atan2(e.basis.n[1]).to_degrees().rem_euclid(360.0);
            eprintln!("portal on edge {ei} at {a:.1}..{b:.1}, {lat:.6} {lon:.6}, facing in {heading:.0} deg: the street {:+.2} m from the ground deck {:.2}", step_of(ei, a), g.floor_y);
        }
        assert!(!aprons.is_empty(), "no apron: every portal level with its street");
        let &(ei, a, b) = portals.iter().max_by(|p, q| step_of(p.0, p.1).abs().total_cmp(&step_of(q.0, q.1).abs())).unwrap();
        let e = g.planned.frame.edges.iter().find(|e| e.index == ei).unwrap().clone();
        let sc = (a + b) / 2.0;
        let at = |w: f64| {
            let (x, z) = e.basis.at(sc, w);
            [x, z]
        };
        let path = vec![at(14.0), at(8.0), at(3.0), at(0.0), at(-6.0), at(-14.0), at(-26.0)];
        let (x0, z0) = (path[0][0], path[0][1]);
        let y0 = g.ground.ground_y(x0, z0);
        let floor_y = g.floor_y;
        let r = drive(&mut g, path, y0, &e);
        let (_, across) = local(&e, r.end.x, r.end.z);
        eprintln!("the car ends {across:.1} m across the facade (inside is negative) at y {:.2} after {} steps; the ground deck {floor_y:.2}", r.end.y, r.steps);
        assert!(r.done, "the pilot did not get through the portal in {} steps", r.steps);
        assert!(across < -6.0, "the car is {across:.1} m across: not inside");
        assert!((r.end.y - floor_y).abs() < 0.6, "the car is at {:.2}, the ground deck at {floor_y:.2}", r.end.y);
        eo_kit::garages::pin(false);
    }

    /// Every registry garage planned as its tiles plan it: how each ground portal meets its
    /// street (eo-kit `parking_structure::add_aprons`: level, an apron, no room for one, or too
    /// little headroom), the driveways over unpaved frontage, and the decks raised to let more
    /// portals in, and the decks the portals open on (a hill garage's upper streets meet upper
    /// decks). The 833 Mission St garage's portals all let a car in. Across the city no more
    /// portals let no car in than the 6 of the count of 2026-12-02 (10 before upper-deck
    /// entrances; 2 while a street any depth under the ground deck counted an apron of any
    /// length, up to 50 m for 7.5 m): streets 3.1 to 7.5 m under the ground deck, more than a
    /// storey (a lower level's entrance).
    #[test]
    fn every_garage_portal_meets_its_street() {
        let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let street = eo_props::load_street_world(&paths).unwrap();
        let root = eo_kit::repo_root().unwrap();
        let (_, kc) = eo_kit::city::KitCity::load(&root).unwrap();
        let reg = eo_kit::garages::registry().unwrap();
        let mut meets: std::collections::BTreeMap<String, usize> = Default::default();
        let mut on_deck: std::collections::BTreeMap<u64, usize> = Default::default();
        let (mut garages, mut not_in, mut raised, mut driveways) = (0, vec![], vec![], vec![]);
        for b in 0..kc.records.len() {
            let rec = &kc.records[b];
            if !reg.garages.contains_key(&rec.key) || kc.excluded.contains(&b) || rec.polygon.len() < 3 {
                continue;
            }
            let (floor, _, _) = eo_render::kit::kit_floor(&kc, &street, b as u32);
            let Some(p) = eo_render::kit::plan_kit_building(&kc, Some(&street), b as u32, floor.y) else { continue };
            if p.classified.archetype != eo_kit::classify::PARKING_STRUCTURE {
                continue;
            }
            garages += 1;
            if (p.plan.base_y - floor.y).abs() > 1e-6 {
                raised.push(p.plan.base_y - floor.y);
            }
            let a = &p.plan.extra["archetype"];
            driveways.extend(a["aprons"].as_array().into_iter().flatten().filter_map(|a| a["reach"].as_f64()).filter(|r| *r > 0.02));
            for pl in a["portalLevels"].as_array().into_iter().flatten() {
                let m = pl["meets"].as_str().unwrap().to_string();
                if m != "level" && m != "apron" {
                    not_in.push(format!("{}/{} {m} {:+.2}", rec.key, pl["edge"], pl["step"].as_f64().unwrap()));
                    if rec.key == "156123224" {
                        panic!("the 833 Mission St garage: a portal a car cannot use ({m})");
                    }
                }
                *meets.entry(m).or_default() += 1;
                *on_deck.entry(pl["deck"].as_u64().unwrap_or(0)).or_default() += 1;
            }
        }
        raised.sort_by(f64::total_cmp);
        let q = |v: &[f64], f: f64| if v.is_empty() { 0.0 } else { v[((v.len() - 1) as f64 * f).round() as usize] };
        let portals: usize = meets.values().sum();
        eprintln!("{garages} garages, {portals} portals: {meets:?}, on decks {on_deck:?}; {} driveways over unpaved frontage (longest {:.1} m); {} ground decks moved to let more portals in (from {:+.2} to {:+.2} m, median {:+.2}); not drivable: {not_in:?}", driveways.len(), driveways.iter().copied().fold(0.0, f64::max), raised.len(), q(&raised, 0.0), q(&raised, 1.0), q(&raised, 0.5));
        assert!(portals > 0 && meets.get("apron").copied().unwrap_or(0) > 0);
        assert!(not_in.len() <= 6, "{} of {portals} portals let no car in (6 at the last count)", not_in.len());
        assert!(on_deck.keys().any(|k| *k > 0), "no portal on an upper deck");
        assert!(raised.iter().all(|r| r.abs() <= reg.floor_to_floor + 1e-9), "a ground deck moved over a storey");
        eo_kit::garages::pin(false);
    }

    /// A hill garage: the Sutter Stockton garage's Stockton Street portal opens on deck 1 (the
    /// street stands 1.8 m under it, 1.2 m over the ground deck). A car on the street drives in
    /// through the portal's throat in the storey below and up its apron, and ends on deck 1
    /// inside.
    #[test]
    fn a_car_drives_in_from_an_uphill_street_onto_an_upper_deck() {
        let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
        let mut g = garage_of("332238072");
        let pls = g.planned.plan.extra["archetype"]["portalLevels"].as_array().cloned().unwrap_or_default();
        let pl = pls.iter().find(|p| p["deck"].as_u64().unwrap_or(0) > 0 && p["step"].as_f64().unwrap_or(0.0) < 0.0).expect("a portal on an upper deck over its street").clone();
        let (ei, a, b) = (pl["edge"].as_u64().unwrap() as usize, pl["s"][0].as_f64().unwrap(), pl["s"][1].as_f64().unwrap());
        let k = pl["deck"].as_u64().unwrap() as usize;
        let deck_y = g.floor_y + g.planned.plan.storeys[k].y0;
        let e = g.planned.frame.edges.iter().find(|e| e.index == ei).unwrap().clone();
        let sc = (a + b) / 2.0;
        let at = |w: f64| {
            let (x, z) = e.basis.at(sc, w);
            [x, z]
        };
        let path = vec![at(14.0), at(8.0), at(3.0), at(0.0), at(-6.0), at(-14.0), at(-26.0)];
        let y0 = g.street.surface_at(path[0][0], path[0][1], None);
        let r = drive(&mut g, path, y0, &e);
        let (_, across) = local(&e, r.end.x, r.end.z);
        eprintln!("the street {:.2} ({:+.2} from deck {k} at {deck_y:.2}); the car ends {across:.1} m across at y {:.2} after {} steps", pl["outsideY"].as_f64().unwrap(), pl["step"].as_f64().unwrap(), r.end.y, r.steps);
        assert!(r.done, "the pilot did not get in in {} steps", r.steps);
        assert!(across < -6.0, "the car is {across:.1} m across: not inside");
        assert!((r.end.y - deck_y).abs() < 0.6, "the car is at {:.2}, deck {k} at {deck_y:.2}", r.end.y);
        eo_kit::garages::pin(false);
    }

    /// The excavation (`kit::garage_terrain_cuts`): the garage of record 1341114694 stands in a
    /// hillside whose terrain runs through its footprint up to 7.6 m over its ground deck. On a
    /// 3 m grid inside it (clear of its walls), a ray down from 2.4 m over the ground deck meets
    /// the hillside's heightfield over the deck at some points without the cut, and at none
    /// with the terrain inside cut out, as play cuts it.
    #[test]
    fn the_terrain_inside_a_hillside_garage_is_cut_out() {
        use eo_player::world::layer;
        let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
        let mut counts = vec![];
        for cut in [false, true] {
            let mut g = garage_with("1341114694", cut);
            let poly: Vec<[f64; 2]> = g.planned.frame.polygon.iter().map(|p| [p.x, p.z]).collect();
            let (mut lo, mut hi) = ([f64::MAX; 2], [f64::MIN; 2]);
            for p in &poly {
                lo = [lo[0].min(p[0]), lo[1].min(p[1])];
                hi = [hi[0].max(p[0]), hi[1].max(p[1])];
            }
            let c = DVec3::new((lo[0] + hi[0]) / 2.0, g.floor_y, (lo[1] + hi[1]) / 2.0);
            g.cw.load_blocking(c, world::LOAD_RADIUS_M);
            let near_wall = |x: f64, z: f64| (0..poly.len()).any(|i| {
                let (a, b) = (poly[i], poly[(i + 1) % poly.len()]);
                eo_structures::cut_ground::distance_to_segment(a, b, x, z) < 1.0
            });
            let (mut samples, mut terrain) = (0, 0);
            let mut x = lo[0];
            while x < hi[0] {
                let mut z = lo[1];
                while z < hi[1] {
                    if eo_street::point_in_ring(x, z, &poly) && !near_wall(x, z) {
                        samples += 1;
                        if let Some(h) = g.cw.raycast(DVec3::new(x, g.floor_y + 2.4, z), DVec3::NEG_Y, 3.0, layer::WORLD | layer::STREET, None) {
                            let field = g.cw.physics.colliders[h.collider].shape().as_heightfield().is_some();
                            if field && h.point.y > g.floor_y + 0.05 {
                                terrain += 1;
                            }
                        }
                    }
                    z += 3.0;
                }
                x += 3.0;
            }
            eprintln!("cut {cut}: {terrain} of {samples} points inside meet the hillside over the ground deck at {:.2}", g.floor_y);
            counts.push((samples, terrain));
        }
        assert!(counts[0].1 > 0, "the hillside should run through the garage without the cut");
        assert_eq!(counts[1].1, 0, "with the cut no terrain stands over the ground deck inside");
        eo_kit::garages::pin(false);
    }

    /// (`--garage-ceiling`) Both 833 Mission St's ground storey (in front of the middle lift lobby)
    /// and a hill garage's upper-deck down-apron throat (Sutter Stockton `332238072`, deck 1) present
    /// the soffit finish (`painted-concrete` / `concrete-precast`), never the deck's worn floor scan
    /// (`deck-concrete`), to an upward ray from the storey below.
    #[test]
    fn every_storey_ceiling_and_upper_apron_has_soffit() {
        let _rule = RULE.lock().unwrap_or_else(|e| e.into_inner());
        eo_kit::garages::pin(true);
        eo_kit::garages::pin_lights(true);
        eo_kit::garages::pin_deck_finish(true);
        eo_kit::garages::pin_pillars(true);
        eo_kit::garages::pin_cores(true);
        eo_kit::garages::pin_ceiling(true);
        let paths = eo_data::DataPaths::discover().unwrap();
        let street = eo_props::load_street_world(&paths).unwrap();
        let root = eo_kit::repo_root().unwrap();
        let (_, kc) = eo_kit::city::KitCity::load(&root).unwrap();
        let first_up_hit = |mesh: &eo_kit::pipeline::RungMesh, origin: [f64; 3]| -> Option<(f64, String)> {
            let mut best: Option<(f64, String)> = None;
            let dir = [0.0f64, 1.0, 0.0];
            for (name, _, sink) in &mesh.groups {
                for t in sink.indices.chunks_exact(3) {
                    let v0 = sink.positions[t[0] as usize].map(|v| v as f64);
                    let v1 = sink.positions[t[1] as usize].map(|v| v as f64);
                    let v2 = sink.positions[t[2] as usize].map(|v| v as f64);
                    let e1 = [v1[0] - v0[0], v1[1] - v0[1], v1[2] - v0[2]];
                    let e2 = [v2[0] - v0[0], v2[1] - v0[1], v2[2] - v0[2]];
                    let h = [dir[1] * e2[2] - dir[2] * e2[1], dir[2] * e2[0] - dir[0] * e2[2], dir[0] * e2[1] - dir[1] * e2[0]];
                    let a = e1[0] * h[0] + e1[1] * h[1] + e1[2] * h[2];
                    if a.abs() < 1e-9 { continue; }
                    let f = 1.0 / a;
                    let s = [origin[0] - v0[0], origin[1] - v0[1], origin[2] - v0[2]];
                    let u = f * (s[0] * h[0] + s[1] * h[1] + s[2] * h[2]);
                    if !(0.0..=1.0).contains(&u) { continue; }
                    let q = [s[1] * e1[2] - s[2] * e1[1], s[2] * e1[0] - s[0] * e1[2], s[0] * e1[1] - s[1] * e1[0]];
                    let v = f * (dir[0] * q[0] + dir[1] * q[1] + dir[2] * q[2]);
                    if v < 0.0 || u + v > 1.0 { continue; }
                    let dist = f * (e2[0] * q[0] + e2[1] * q[1] + e2[2] * q[2]);
                    if dist > 0.05 && best.as_ref().is_none_or(|b| dist < b.0) {
                        best = Some((dist, eo_kit::pipeline::base_material_name(name).to_string()));
                    }
                }
            }
            best
        };
        // 1. 833 Mission St ground storey over the lobby approach (1.6 m over ground deck)
        let b = kc.records.iter().position(|r| r.key == KEY).unwrap();
        let (floor, _, _) = eo_render::kit::kit_floor(&kc, &street, b as u32);
        let fm = eo_render::kit::plan_kit_building(&kc, Some(&street), b as u32, floor.y).unwrap();
        let fm_mesh = eo_kit::pipeline::build_rung_with(&fm, 0, 0);
        for d in [0.0, 4.0, 8.0] {
            let p = [1565.1654 + 0.698 * d, fm.plan.base_y + 1.6, -712.3730 + 0.715 * d];
            let (_, mat) = first_up_hit(&fm_mesh, p).expect("833 Mission ground storey ceiling");
            assert_ne!(mat, "deck-concrete", "833 Mission ground storey at d={d} hit floor scan instead of soffit");
        }
        // 2. Sutter Stockton (`332238072`) upper-deck down-apron throat: underside is soffit, not deck-concrete
        let sb = kc.records.iter().position(|r| r.key == "332238072").unwrap();
        let (sfloor, _, _) = eo_render::kit::kit_floor(&kc, &street, sb as u32);
        let ss = eo_render::kit::plan_kit_building(&kc, Some(&street), sb as u32, sfloor.y).unwrap();
        let ap = ss.plan.extra["archetype"]["aprons"].as_array().unwrap()
            .iter()
            .find(|a| a["deck"].as_u64().unwrap_or(0) > 0 && a["outsideY"].as_f64().unwrap() < a["deckY"].as_f64().unwrap())
            .expect("Sutter Stockton upper-deck down-apron");
        let ei = ap["edge"].as_u64().unwrap() as usize;
        let sc = (ap["s"][0].as_f64().unwrap() + ap["s"][1].as_f64().unwrap()) / 2.0;
        let len = ap["length"].as_f64().unwrap();
        let k = ap["deck"].as_u64().unwrap() as usize;
        let e = ss.frame.edges.iter().find(|e| e.index == ei).unwrap();
        let (ax, az) = e.basis.at(sc, -len * 0.5);
        let below_y = ss.plan.base_y + ss.plan.storeys[k - 1].y0 + 0.5;
        let ss_mesh = eo_kit::pipeline::build_rung_with(&ss, 0, 0);
        let (dist, mat) = first_up_hit(&ss_mesh, [ax, below_y, az]).expect("upper-deck down-apron underside");
        eprintln!("Sutter Stockton upper-deck apron underside hit at dist={dist:.3}: {mat}");
        assert_eq!(mat, ss.plan.material("soffit").unwrap(), "upper-deck down-apron underside must be soffit, not {mat}");
        eo_kit::garages::pin_ceiling(false);
        eo_kit::garages::pin_cores(false);
        eo_kit::garages::pin_pillars(false);
        eo_kit::garages::pin_deck_finish(false);
        eo_kit::garages::pin_lights(false);
        eo_kit::garages::pin(false);
    }
}
