//! The game rules both ends share: the collision world over the city, how a
//! player is spawned, and the one authoritative step of a player's
//! controller. Server and client run exactly this code, so the same inputs
//! give the same body on both (tested in `tests/determinism.rs`).

use crate::wire::{Check, NetInput, check_pos};
use anyhow::Result;
use eo_player::world::{self as pworld, BuildingSet, CollisionWorld, ElevationGround, GroundProvider};
use eo_player::{Mode, Player};
use eo_structures::{StructureOptions, StructureWorld};
use glam::DVec3;
use std::sync::Arc;

/// The city as the player's physics sees it (built as eo-app's `--play` builds it).
pub struct GameWorld {
    pub city: Arc<eo_data::City>,
    pub elevation: Arc<eo_data::ElevationGrid>,
    pub ground: Arc<dyn GroundProvider>,
    pub buildings: Arc<BuildingSet>,
    pub streets: bool,
    /// The very same street plan that supplied the collision world. A host
    /// without a street plan cannot authorize surveyed parking.
    pub street_plan: Option<Arc<eo_street::StreetWorld>>,
    /// The grade-separated roads the ground was built with (`--structures`,
    /// `--tunnels`; only on the street surface): the handshake refuses a
    /// client whose own differ (`proto::structures_code`).
    pub structures: Option<StructureOptions>,
    /// The grade-separated roads themselves, as built for the ground (with
    /// `structures`; None without them, and from `from_parts` unless a host
    /// hands them over with `with_decks`): the server's simulation takes
    /// its lanes' levels from them (`StructureWorld::way_levels`).
    pub decks: Option<Arc<StructureWorld>>,
}

impl GameWorld {
    /// `streets`: stand on the drawn street surface (eo-street), as `--play`
    /// does by default; else on the elevation grid. The landmarks' decks and
    /// lifts are in the collision world (`load_access` to leave them out).
    pub fn load(paths: &eo_data::DataPaths, streets: bool) -> Result<Self> {
        Self::load_with(paths, streets, None)
    }

    /// As `load`, and with `structures` (on the street surface only) the
    /// grade-separated roads built over it, as eo-app's `--structures` builds
    /// them: the street built again with the structures' joins (stage A6,
    /// `StreetGround::build_joined`), so a dedicated server and the app stand
    /// on the same street and collide alike. Without `structures` the street
    /// is the one `load` builds. The landmarks' decks and lifts are in.
    pub fn load_with(paths: &eo_data::DataPaths, streets: bool, structures: Option<StructureOptions>) -> Result<Self> {
        Self::load_access(paths, streets, structures, true)
    }

    /// `load_with`; `access`: the landmark decks and lifts (`--no-landmark-access` leaves them out).
    pub fn load_access(paths: &eo_data::DataPaths, streets: bool, structures: Option<StructureOptions>, access: bool) -> Result<Self> {
        let city = Arc::new(eo_data::City::load(paths)?);
        let elevation = Arc::new(eo_data::ElevationGrid::load(paths)?);
        let lift = eo_assets::placement::PlacementConstants::load()?.construction_lift_m;
        let structures = structures.filter(|_| streets);
        let (ground, decks, street): (Arc<dyn GroundProvider>, _, _) = if streets {
            // the joins from the cache as the app reads them (`--no-structures-cache` solves them again, `--no-cache` skips the cache)
            let args: Vec<String> = std::env::args().collect();
            let cache = eo_structures::cache::CacheUse {
                dir: (!args.iter().any(|a| a == "--no-cache")).then(eo_assets::default_cache_dir),
                read: !args.iter().any(|a| a == "--no-structures-cache"),
            };
            let sg = eo_player::street_ground::StreetGround::build_joined_cached(&city, elevation.clone(), structures, &cache)?;
            let decks = sg.structures.clone();
            let street = sg.world.clone();
            (Arc::new(sg), decks, Some(street))
        } else {
            (Arc::new(ElevationGround(elevation.clone())), None, None)
        };
        let ground: Arc<dyn GroundProvider> = if eo_player::world_ground::mountain_collision_enabled() {
            let farshore = (!std::env::args().any(|a| a == "--no-farshore"))
                .then(|| eo_farshore::load_or_bake(&paths.repo_root, Some(&eo_assets::default_cache_dir())).ok().flatten().map(Arc::new))
                .flatten();
            Arc::new(
                eo_player::WorldGround::with_farshore(ground, elevation.clone(), farshore)
                    .with_installed_detail_ground(),
            )
        } else {
            ground
        };
        let floors = city_decks(paths, &elevation, ground.as_ref(), street.as_deref(), access)?;
        let mut buildings = BuildingSet::from_city(&city, lift);
        buildings.open_tunnel_approaches(decks.as_deref());
        let buildings = Arc::new(buildings.with_decks(floors));
        Ok(Self { city, elevation, ground, buildings, streets, structures, decks, street_plan: street })
    }

    /// From parts a host already has (eo-app's loaded world); `structures`
    /// as the ground was built (None without grade-separated roads). The
    /// built roads are not among the parts: `with_decks` adds them.
    pub fn from_parts(city: Arc<eo_data::City>, elevation: Arc<eo_data::ElevationGrid>, ground: Arc<dyn GroundProvider>, buildings: Arc<BuildingSet>, streets: bool, structures: Option<StructureOptions>) -> Self {
        Self { city, elevation, ground, buildings, streets, structures, decks: None, street_plan: None }
    }

    /// Carry a host's street plan over with its collision ground.
    pub fn with_street_plan(mut self, plan: Option<Arc<eo_street::StreetWorld>>) -> Self {
        self.street_plan = plan.filter(|_| self.streets);
        self
    }

    /// The same world holding the grade-separated roads its ground was built
    /// with (a host that built them itself, as eo-app's `--structures` does).
    pub fn with_decks(mut self, decks: Option<Arc<StructureWorld>>) -> Self {
        self.decks = decks;
        self
    }

    /// The level table of the simulation's lanes (`StructureWorld::way_levels`;
    /// empty without grade-separated roads, which leaves every lane at grade).
    pub fn way_levels(&self) -> std::collections::HashMap<String, i8> {
        self.decks.as_ref().map(|d| d.way_levels().clone()).unwrap_or_default()
    }

    /// A collision world with its own tile cookers (a client), streaming in
    /// lockstep (`CollisionWorld::lockstep`): its colliders at each step follow
    /// the body's path, not the cookers' speed.
    pub fn collision_world(&self, threads: usize) -> CollisionWorld {
        let mut cw = CollisionWorld::new(self.ground.clone(), self.buildings.clone(), threads);
        cw.lockstep = true;
        cw
    }

    /// An authoritative world shares cooked tiles with other sessions. Like
    /// prediction, it must retire the old collision ring on a distant trip.
    pub fn server_collision_world(&self, tiles: Arc<dyn pworld::TileFeed>) -> CollisionWorld {
        let mut cw = CollisionWorld::fed(self.ground.clone(), self.buildings.clone(), tiles);
        cw.lockstep = true;
        cw
    }

    /// Construct the prediction world from the server's acceptance packet.
    pub fn join_player(&self, accepted: &crate::proto::Accept) -> Result<(Player, CollisionWorld)> {
        let state = crate::wire::read_player_state(&accepted.state)?;
        let fresh = || {
            let mut world = self.collision_world(2);
            if accepted.folds {
                fold_cars(&mut world);
            }
            world
        };
        // A car that starts against a wall has contacts from settling its
        // suspension. They affect the next impulse but are not in the packet.
        // Reproduce them only for a fresh driving start that matches exactly.
        if !accepted.resumed && accepted.input_seq == 0 && state.ticks == SETTLE_STEPS
            && state.driving == Some(0)
            && let ([spawn], [car]) = (&accepted.car_spawns[..], &state.vehicles[..])
        {
            let [x, z, yaw] = spawn.map(f64::from);
            let [px, _, pz] = state.character.position;
            if yaw.is_finite() && (x - px).hypot(z - pz) < pworld::LOAD_RADIUS_M {
                let mut trial = fresh();
                let (player, _) = spawn_configured_player(&mut trial, x, z, yaw, true, car.config);
                if player.state(&trial) == state {
                    return Ok((player, trial));
                }
            }
        }
        // Coordinates on the wire can round. A mismatch must leave no
        // contacts, damage or tiles from the trial in the restored world.
        let mut world = fresh();
        let player = rebuild_player(&mut world, &state, &accepted.car_spawns);
        Ok((player, world))
    }
}

/// How long after a crash has settled its dents count for the car, on a server and its clients
/// alike: a second, for them to have arrived (estimate: a round trip and a resend or two).
pub const DENTS_LATE_STEPS: u32 = 60;

/// Have the cars of a client's world fold up in a crash as the server's do
/// (`proto::Accept::folds`). It keeps no crash record: the server does.
pub fn fold_cars(cw: &mut CollisionWorld) {
    cw.damage.set_mode(eo_player::damage::DamageMode::Fold);
    cw.damage.crumple.force = Some(true);
    cw.damage.crumple.late = DENTS_LATE_STEPS;
}

/// The landmarks' walkable decks as the collision world takes them
/// (eo-landmarks access.rs on the drawn ground, the grid's `sample`, as the
/// renderer builds the landmarks): the same on a server and every client.
pub fn landmark_decks(elevation: &eo_data::ElevationGrid) -> eo_player::Decks {
    let set = eo_landmarks::access::AccessSet::build(&|x: f64, z: f64| elevation.sample(x, z));
    decks_of(&set)
}

/// The base city harbour surfaces participate on both network peers.
pub fn network_decks(paths: &eo_data::DataPaths, elevation: &eo_data::ElevationGrid) -> Result<eo_player::Decks> {
    let mut decks = landmark_decks(elevation);
    decks.parts.push(harbour_floor(paths, elevation)?);
    Ok(decks)
}

fn harbour_floor(paths: &eo_data::DataPaths, elevation: &eo_data::ElevationGrid) -> Result<eo_player::DeckPart> {
    let surfaces = eo_landmarks::waterfront::harbour_floors(&paths.repo_root, elevation)?;
    Ok(eo_player::DeckPart {
        name: "harbour piers and docks".into(),
        walk: surfaces.into_iter().map(|tri| tri.map(|p| p.map(f64::from))).collect(),
        ..Default::default()
    })
}

/// The base bridge draws the same sidewalk plates with its original railing.
/// Only the replacement rail, lifts and other access decks follow the switch.
pub fn base_bridge_walk(elevation: &eo_data::ElevationGrid) -> eo_player::DeckPart {
    let deck = eo_landmarks::access::golden_gate_sidewalk(eo_landmarks::LandmarksJs::get(),
        &|x, z| elevation.sample(x, z));
    eo_player::DeckPart { name: deck.id, walk: deck.walk, ..Default::default() }
}

/// Without the optional streamed structures, these drawn bridge roads belong
/// to the permanent collision world. A structured city installs the same faces per tile.
pub fn bridge_roads(paths: &eo_data::DataPaths, elevation: &eo_data::ElevationGrid) -> Result<Vec<eo_player::DeckPart>> {
    let ca = eo_landmarks::suspension::DeckStandards::load(&eo_data::CaStandards::load(paths)?)?;
    let roads = eo_landmarks::bridge_roads::surfaces(eo_landmarks::LandmarksJs::get(), &|x,z| elevation.sample(x,z), &ca);
    Ok(roads.into_iter().map(|r| eo_player::DeckPart { name: r.deck.name().into(), walk: r.road, barrier: r.barrier, ..Default::default() }).collect())
}

/// Shore walks are part of the base city. Tower lifts follow the access switch.
pub fn city_decks(paths: &eo_data::DataPaths, elevation: &eo_data::ElevationGrid, ground: &dyn GroundProvider, street: Option<&eo_street::StreetWorld>, access: bool) -> Result<eo_player::Decks> {
    let mut decks = if access { network_decks(paths, elevation)? } else {
        eo_player::Decks { parts: vec![base_bridge_walk(elevation), harbour_floor(paths, elevation)?], ..Default::default() }
    };
    if !ground.has_landmark_roads() { decks.parts.extend(bridge_roads(paths, elevation)?); }
    decks.parts.push(dragon_gate(ground));
    let coast = eo_landmarks::promenade::collision(&|x,z| ground.ground_y(x,z));
    decks.parts.extend(coast.iter().map(eo_player::DeckPart::from));
    if let Some(sw) = street {
        let level = |x, z| sw.ground(x, z) + sw.o.footway_lift;
        let carpet = |x, z| sw.carpet_y(x, z);
        let stitch = sw.o.urban_curb_edges || sw.o.streetscape;
        let paved = |x, z| {
            if stitch {
                return sw.paved_hard_at(x, z);
            }
            use eo_street::Layer::{Carriageway, CurbTop, Ramp, Sidewalk};
            match sw.paved_layer_at(x, z) {
                Some(Sidewalk | CurbTop | Ramp | Carriageway) => sw.paved_at(x, z),
                _ => None,
            }
        };
        let clip = |x, z, a, b| sw.sidewalk_clip_segments_in_bbox(x, z, a, b);
        let walk = eo_landmarks::ferry_building::walk_surface(
            &level, &paved, if stitch { Some(&clip) } else { None }, &carpet,
        );
        decks.parts.push(eo_player::DeckPart::from(&walk));
    }
    Ok(decks)
}

fn dragon_gate(ground: &dyn GroundProvider) -> eo_player::DeckPart {
    let gate = eo_landmarks::dragon_gate::collision(&|x, z| {
        ground.hard_paving_y(x, z).unwrap_or_else(|| ground.ground_y(x, z))
    });
    eo_player::DeckPart::from(&gate)
}

#[test]
fn chinatown_piers_use_the_same_paving_as_the_visible_gate() {
    struct Slope;
    impl GroundProvider for Slope {
        fn ground_y(&self, _: f64, _: f64) -> f64 { 8.0 }
        fn hard_paving_y(&self, x: f64, _: f64) -> Option<f64> {
            (x > 1214.0).then_some(8.2)
        }
    }
    let drawn = eo_landmarks::dragon_gate::collision(&|x, _| if x > 1214.0 { 8.2 } else { 8.0 });
    assert_eq!(dragon_gate(&Slope).barrier, eo_player::DeckPart::from(&drawn).barrier);
}

/// The underground stations' world switch (`--subway`, opt-in): their decks
/// (eo-landmarks `AccessSet::build`) and the stairwells opened in the street
/// surface and the terrain (`eo_street::set_ground_openings`). Process-wide,
/// before any street world draws or the access set is built; a server and
/// its clients must set it alike.
pub fn set_subway(on: bool) {
    eo_landmarks::features::set_subway(on);
    if !on {
        eo_street::set_ground_openings(vec![]);
        return;
    }
    match eo_landmarks::subway_deck::all_opening_rings() {
        Ok(rings) => eo_street::set_ground_openings(rings),
        Err(e) => eprintln!("subway: the stairwells are not opened ({e:#})"),
    }
}

/// An access set's collision, prism cuts and lifts.
pub fn decks_of(set: &eo_landmarks::access::AccessSet) -> eo_player::Decks {
    // compass heading to the player's yaw (forward = (sin yaw, 0, cos yaw)).
    let yaw = |h: f64| {
        let d = eo_landmarks::access::dir_of(h);
        d[0].atan2(d[1])
    };
    eo_player::Decks {
        parts: set.decks.iter().map(|d| eo_player::DeckPart { name: d.id.clone(), walk: d.walk.clone(), barrier: d.barrier.clone(), ..Default::default() }).collect(),
        cuts: set.decks.iter().flat_map(|d| d.cuts.iter()).map(|c| eo_player::PrismCut { centre: c.centre, radius_m: c.radius_m, y0: c.y0, y1: c.y1 }).collect(),
        lifts: set
            .lifts()
            .map(|l| eo_player::LiftDef { id: l.id.clone(), name: l.name.clone(), bottom_name: l.bottom_name.clone(), bottom: DVec3::from_array(l.bottom.feet), bottom_yaw: yaw(l.bottom.heading_deg), top: DVec3::from_array(l.top.feet), top_yaw: yaw(l.top.heading_deg), speed: l.speed, accel: l.accel })
            .collect(),
        lift_landing_doors: set.lifts().map(|l| l.landing_doors).collect(),
        openings: set.decks.iter().flat_map(|d| d.openings.iter()).map(|o| eo_player::DeckOpening { ring: o.ring.clone(), floor_y: o.floor_y }).collect(),
        underground: set.decks.iter().flat_map(|d| d.underground.iter()).map(|u| eo_player::UndergroundRegion { ring: u.ring.clone(), y0: u.y0, y1: u.y1 }).collect(),
        conveyors: set.decks.iter().flat_map(|d| d.conveyors.iter().cloned()).collect(),
    }
}

/// One authoritative fixed step: the tiles the step can reach made resident
/// (`CollisionWorld::ensure_step_tiles`, waiting for a late cook rather than
/// stepping over a missing tile), the input's camera yaw, then the step.
/// The server, a predicting client and a client replaying after a correction
/// all step through here, so the same state and inputs give the same body
/// whatever the machine's load (the defect `determinism.rs` caught: a replay
/// faster than real time outran the tile cookers and walked or drove over
/// ground that was not there).
#[inline]
pub fn step_player(player: &mut Player, cw: &mut CollisionWorld, input: &NetInput) {
    cw.ensure_step_tiles(player.position(cw));
    player.yaw = input.yaw();
    player.fixed_step(cw, &input.step_input());
}

/// Step the controller with the road and air at this input's simulation time.
pub fn step_player_in_weather(player: &mut Player, cw: &mut CollisionWorld, input: &NetInput, seq: u32, weather: &mut crate::weather::RoadWeather) {
    player.set_weather(weather.at(seq));
    step_player(player, cw, input);
}

/// The position a check compares: feet on foot, the car's datum driving.
pub fn check_of(seq: u32, player: &Player, cw: &CollisionWorld) -> Check {
    Check { seq, pos_mm: check_pos(player.position(cw)), driving: matches!(player.mode, Mode::Driving(_)) }
}

/// Where a car is put beside a newly spawned player (4 m to its left, as `--play`).
pub fn car_spawn(x: f64, z: f64, yaw: f64, driving: bool) -> [f64; 3] {
    if driving { [x, z, yaw] } else { [x - yaw.cos() * 4.0, z + yaw.sin() * 4.0, yaw] }
}

const SETTLE_STEPS: u64 = 30;

/// Spawn a player standing at (x, z) facing `yaw` with a car beside it, or
/// sitting in it (`driving`). Loads the collision tiles around it first.
pub fn spawn_player(cw: &mut CollisionWorld, x: f64, z: f64, yaw: f64, driving: bool) -> (Player, Vec<[f32; 3]>) {
    spawn_configured_player(cw, x, z, yaw, driving, Default::default())
}

pub fn spawn_configured_player(cw: &mut CollisionWorld, x: f64, z: f64, yaw: f64, driving: bool, config: eo_player::vehicle::VehicleConfig) -> (Player, Vec<[f32; 3]>) {
    let mut feet = DVec3::new(x, cw.ground.ground_y(x, z), z);
    cw.load_blocking(feet, pworld::LOAD_RADIUS_M);
    feet.y = cw.arrival_y(x, z);
    let mut player = Player::new(feet, yaw);
    player.spawn_config = config;
    let c = car_spawn(x, z, yaw, driving);
    player.spawn_vehicle(cw, c[0], c[1], c[2]);
    if driving {
        // Settle the car on its springs, then get in.
        for _ in 0..SETTLE_STEPS {
            player.fixed_step(cw, &eo_player::StepInput::default());
        }
        player.try_enter(cw);
    }
    (player, vec![[c[0] as f32, c[1] as f32, c[2] as f32]])
}

/// A client's copy of a player the server spawned: the same cars, then the server's state.
pub fn rebuild_player(cw: &mut CollisionWorld, state: &eo_player::PlayerState, cars: &[[f32; 3]]) -> Player {
    let p = state.character.position;
    let feet = DVec3::new(p[0], p[1] - eo_player::tuning::capsule::HALF_HEIGHT_M - eo_player::tuning::capsule::RADIUS_M, p[2]);
    cw.load_blocking(feet, pworld::LOAD_RADIUS_M);
    let mut player = Player::new(feet, state.yaw);
    for (i, c) in cars.iter().enumerate() {
        player.spawn_config = state.vehicles.get(i).map(|v| v.config).unwrap_or_default();
        player.spawn_vehicle(cw, c[0] as f64, c[1] as f64, c[2] as f64);
    }
    player.set_state(cw, state);
    player
}

/// Space kept free while landing a group. A session's collision world
/// contains its own cars, so reserve other players before choosing a spot.
/// The horizontal radius covers every heading while cars settle.
#[derive(Default)]
pub struct ArrivalParking {
    spaces: Vec<(f64, f64, f64)>,
}

impl ArrivalParking {
    pub fn keep_walk_clear(&mut self, x: f64, z: f64) {
        self.spaces.push((x, z, eo_player::tuning::capsule::RADIUS_M));
    }

    pub fn keep_player_clear(&mut self, player: &Player, cw: &CollisionWorld) {
        let at = player.position(cw);
        self.keep_walk_clear(at.x, at.z);
        self.keep_cars_clear(player, cw);
    }

    /// Overflow vehicles can stay at their departure point.
    pub fn keep_cars_clear(&mut self, player: &Player, cw: &CollisionWorld) {
        for car in &player.vehicles {
            let at = car.datum(cw);
            self.spaces.push((at.x, at.z, 0.5 * car.spec.length.hypot(car.spec.width)));
        }
    }

    /// Reserve a verified pose only after the whole car clears the group.
    pub fn reserve_car(&mut self, x: f64, z: f64, radius: f64) -> bool {
        if !x.is_finite() || !z.is_finite() || !radius.is_finite() || radius <= 0. || !self.clear(x, z, radius) {
            return false;
        }
        self.spaces.push((x, z, radius));
        true
    }

    fn clear(&self, x: f64, z: f64, radius: f64) -> bool {
        self.spaces.iter().all(|&(a, b, r)| (a - x).hypot(b - z) >= radius + r)
    }

    /// Use the same footprint for an arriving walker as for a reserved one.
    pub fn can_stand(&self, x: f64, z: f64) -> bool {
        self.clear(x, z, eo_player::tuning::capsule::RADIUS_M)
    }

    /// Look for a supported starting pose near the player. The caller can
    /// exclude occupied scenery before a candidate is reserved.
    pub fn nearby_pose(
        &mut self, car: &eo_player::vehicle::Vehicle, cw: &CollisionWorld,
        feet: DVec3, yaw: f64, index: usize, mut allowed: impl FnMut(DVec3, glam::DQuat) -> bool,
    ) -> Option<(DVec3, glam::DQuat)> {
        let radius = 0.5 * car.spec.length.hypot(car.spec.width);
        let mut try_at = |x: f64, z: f64| {
            if !self.clear(x, z, radius)
                || (x - feet.x).hypot(z - feet.z) + radius > pworld::STEP_RADIUS_M
            {
                return None;
            }
            let datum = DVec3::new(x, cw.surface_beside(feet, x, z), z);
            let pose = car.parking_pose(cw, datum, yaw)?;
            if !allowed(datum, pose.1) {
                return None;
            }
            self.spaces.push((x, z, radius));
            Some(pose)
        };
        // Preserve the original row wherever it fits. Else search outward
        // from the same distance, alternating sides of the original bearing.
        let [x, z, _] = car_spawn(feet.x, feet.z, yaw, false);
        let back = 6. * index as f64;
        if let Some(pose) = try_at(x - yaw.sin() * back, z - yaw.cos() * back) {
            return Some(pose);
        }
        let mut ring = 4.;
        while ring + radius <= pworld::STEP_RADIUS_M {
            for turn in [0, 1, -1, 2, -2, 3, -3, 4, -4, 5, -5, 6, -6, 7, -7, 8] {
                if index == 0 && ring == 4. && turn == 0 { continue; }
                let angle = yaw + f64::from(turn) * std::f64::consts::FRAC_PI_8;
                if let Some(pose) = try_at(feet.x - angle.cos() * ring, feet.z + angle.sin() * ring) {
                    return Some(pose);
                }
            }
            ring += 2.;
        }
        None
    }
}

/// Land on the walkable surface, on foot and off any lift. The first
/// choice for each car is 4 m to the left, then 6 m behind the previous
/// car. A blocked space needs another spot on the same resident ground.
pub fn arrival_state(player: &Player, cw: &mut CollisionWorld, x: f64, z: f64, yaw: f64) -> eo_player::PlayerState {
    arrival_with_parking(player, cw, [x, z, yaw], &mut ArrivalParking::default())
}

/// Physics-only placement for callers without a parking policy. Online
/// travel supplies the authoritative parking plan through arrival_using.
pub fn arrival_with_parking(player: &Player, cw: &mut CollisionWorld, at: [f64; 3],
                            parking: &mut ArrivalParking) -> eo_player::PlayerState {
    parking.keep_walk_clear(at[0], at[1]);
    arrival_using(player, cw, at, |k, car, cw, feet| {
        parking.nearby_pose(car, cw, feet, at[2], k, |_, _| true)
    })
}

/// Resolve the landing once, then choose cars on the resident destination
/// geometry. A missing pose preserves the old car. The correction transmits
/// the complete state, so a peer never has to run the parking policy.
pub fn arrival_using(
    player: &Player, cw: &mut CollisionWorld, [x, z, yaw]: [f64; 3],
    mut place: impl FnMut(usize, &eo_player::vehicle::Vehicle, &CollisionWorld, DVec3) -> Option<(DVec3, glam::DQuat)>,
) -> eo_player::PlayerState {
    let here = DVec3::new(x, cw.ground.ground_y(x, z), z);
    cw.ensure_step_tiles(here);
    cw.physics.detect_collisions(&(), &());
    let feet = DVec3::new(x, cw.arrival_y(x, z), z);
    let mut s = player.state(cw);
    let fresh = eo_player::character::Character::new(feet);
    s.character = eo_player::character::CharacterState { position: fresh.position.to_array(), grounded: true, crouched: false, ..fresh.state() };
    s.momentum = [0.0; 4];
    s.momentum_last = None;
    s.plant_yaw = None;
    s.yaw = yaw;
    s.facing_yaw = yaw;
    s.sprint_held_s = 0.0;
    s.sprint = 0.0;
    s.ground_speed = 0.0;
    s.driving = None;
    // an arrival ends a landmark lift ride (its move would take the body back).
    s.lift = None;
    for (k, v) in s.vehicles.iter_mut().enumerate() {
        // No safe spot in the loaded area: keep the car where it was.
        let Some((centre, rot)) = place(k, &player.vehicles[k], cw, feet) else {
            continue;
        };
        v.translation = centre.as_vec3().to_array();
        v.rotation = rot.as_quat().to_array();
        v.linvel = [0.0; 3];
        v.angvel = [0.0; 3];
        v.sleeping = false;
        v.time_since_can_sleep = 0.0;
        v.transmission = Default::default();
        v.steer_normalized = 0.0;
        v.controls = [0.0; 3];
        v.handbrake = true;
        // Slip is local to the previous tread contact and absent from the wire.
        v.wheel_slip = [0.; 4];
    }
    s
}
