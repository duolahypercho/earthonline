//! One authoritative dynamic body per contacted fleet vehicle. The region
//! keeps its route cursor while its driver follows that route in physics.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use eo_net::game::GameWorld;
use eo_player::traffic::{TrafficChassis, TrafficPose};
use eo_player::traffic_contact::{TrafficDriver, TrafficModel, TrafficTarget};
use eo_player::crumple::{Between, Side};
use eo_player::damage::{DamageBook, crush_for};
use eo_player::vehicle::{VehicleModel, resolve_peer_contact_hit};
use eo_player::world::{CollisionWorld, TileFeed};
use eo_player::{WeatherPhysics, tuning::FIXED_STEP_S};
use eo_sim::Network;
use eo_sim::grid::Grid;
use eo_sim::vehicle_catalogue::RENDERED_SEED;
use eo_sim::vehicles::{Fleet, TrafficObservation, TrafficObstacle};
use glam::{DQuat, DVec3};

use crate::{Regions, ServerConfig, Session};

const QUIET_STEPS: u32 = (0.5 / FIXED_STEP_S) as u32;
const REJOIN_DISTANCE_M: f64 = 0.20;
const REJOIN_SPEED_MPS: f64 = 0.5;
const REJOIN_ANGLE_COS: f64 = 0.999;

struct Peer {
    session: usize,
    vehicle: usize,
    centre: DVec3,
    reach: f64,
    observation: TrafficObservation,
}

struct Active {
    driver: TrafficDriver,
    quiet: u32,
    level: i8,
    /// Whether it moved since the last contacts, and the record revision its dents are known by.
    stepped: bool,
    dents_told: Option<u16>,
}

struct RouteContact {
    target: TrafficTarget,
    level: i8,
    peers: Vec<usize>,
}

pub(super) struct NpcContacts {
    world: CollisionWorld,
    bodies: BTreeMap<u32, Active>,
    grid: Grid,
    /// (`--crash-crumple`) the crashes with the players' cars.
    crashes: Option<Between>,
}

impl NpcContacts {
    /// (`--car-damage`) The world measures its traffic bodies' contacts for the server's crash
    /// record (damage.rs).
    pub(super) fn new(game: &GameWorld, tiles: Arc<dyn TileFeed>, cfg: &ServerConfig) -> Self {
        let mut world = CollisionWorld::fed(game.ground.clone(), game.buildings.clone(), tiles);
        world.damage.set_mode(crate::damage::mode(cfg.car_damage));
        world.damage.crumple.force = Some(cfg.folds());
        Self {
            world,
            crashes: cfg.folds().then(Between::default),
            bodies: BTreeMap::new(),
            grid: Grid::new(eo_sim::consts::PERSON_CELL_M),
        }
    }

    pub(super) fn pose(&self, id: u32) -> Option<(DVec3, DQuat, f64)> {
        let body = &self.bodies.get(&id)?.driver.car;
        Some((
            body.datum(&self.world),
            body.pose(&self.world).1,
            body.forward_speed(&self.world),
        ))
    }

    pub(super) fn step(
        &mut self,
        game: &GameWorld,
        sessions: &mut [Session],
        regions: &mut Regions,
        weather: &WeatherPhysics,
        mut damage: Option<&mut DamageBook>,
        tick: u32,
    ) {
        let peers = peers(game, sessions);
        let bounds = peers.iter().map(|p| p.reach).fold(0.0_f64, f64::max);
        let xs: Vec<_> = peers.iter().map(|p| p.centre.x).collect();
        let zs: Vec<_> = peers.iter().map(|p| p.centre.z).collect();
        self.grid
            .build(&xs, &zs, eo_sim::consts::PERSON_CELL_M, |_| true);

        let mut contacts = Vec::new();
        let mut live = BTreeSet::new();
        for region in &regions.world.regions {
            let fleet = &region.fleet;
            for (i, car) in fleet.cars.iter().enumerate() {
                let active = self.bodies.get_mut(&car.id);
                if active.is_none() && peers.is_empty() {
                    continue;
                }
                let (x, z, radius) = active.as_ref().map_or_else(
                    || {
                        (
                            fleet.x[i],
                            fleet.z[i],
                            car.len.hypot(car.wid) / 2.0 + fleet.spd[i].abs() * FIXED_STEP_S,
                        )
                    },
                    |active| {
                        let car = &active.driver.car;
                        let p = car.pose(&self.world).0;
                        let body = &self.world.physics.bodies[car.body];
                        let size = car.spec.length.hypot(car.spec.width).hypot(car.spec.height);
                        (
                            p.x,
                            p.z,
                            size / 2.0 + f64::from(body.linvel().length()) * FIXED_STEP_S,
                        )
                    },
                );
                let reach = bounds + radius;
                let mut nearby = Vec::new();
                self.grid
                    .query(x - reach, z - reach, x + reach, z + reach, |j| {
                        let peer = &peers[j as usize];
                        if (x - peer.centre.x).powi(2) + (z - peer.centre.z).powi(2)
                            < (radius + peer.reach).powi(2)
                        {
                            nearby.push(j as usize);
                        }
                    });
                if active.is_none() && nearby.is_empty() {
                    continue;
                }
                let target = route_target(game, &regions.world.net, fleet, i);
                if let Some(body) = active {
                    // Relinquish physics only at the same position, heading and speed.
                    if nearby.is_empty()
                        && body.quiet >= QUIET_STEPS
                        && rejoined(&self.world, body, &target)
                    {
                        continue;
                    }
                    body.driver.target = target;
                    body.level = fleet.level[i];
                    body.quiet = body.quiet.saturating_add(1);
                } else {
                    nearby.retain(|&j| {
                        let p = &peers[j];
                        let s = &sessions[p.session];
                        target.approaching(&s.player.vehicles[p.vehicle], &s.cw)
                    });
                    if nearby.is_empty() {
                        continue;
                    }
                }
                nearby.sort_unstable_by_key(|&j| {
                    (sessions[peers[j].session].player_id, peers[j].vehicle)
                });
                live.insert(car.id);
                contacts.push(RouteContact {
                    target,
                    level: fleet.level[i],
                    peers: nearby,
                });
            }
        }
        self.bodies.retain(|id, body| {
            if live.contains(id) {
                true
            } else {
                self.world.physics.remove_body(body.driver.car.body);
                self.world.damage.tell(crate::damage::traffic_car(*id), vec![]);
                false
            }
        });

        contacts.sort_unstable_by_key(|r| r.target.pose.id);
        let footprints: Vec<_> = contacts
            .iter()
            .map(|r| {
                let centre = self
                    .pose(r.target.pose.id as u32)
                    .map_or_else(|| datum(&r.target), |p| p.0);
                (centre, f64::from(r.target.pose.chassis.length()))
            })
            .collect();
        self.world.sync_traffic_tiles(&footprints);
        let mut corrected = BTreeSet::new();
        if let Some(crashes) = &mut self.crashes {
            crashes.begin();
        }
        for route in contacts {
            let id = route.target.pose.id as u32;
            let p = datum(&route.target);
            if !self.bodies.contains_key(&id) && !self.world.is_resident(p.x, p.z) {
                continue;
            }
            let active = self.bodies.entry(id).or_insert_with(|| Active {
                driver: TrafficDriver::spawn(&mut self.world, route.target),
                quiet: 0,
                level: route.level,
                stepped: false,
                dents_told: None,
            });
            let key = crate::damage::traffic_car(id);
            if self.crashes.is_some() && let Some(book) = damage.as_deref() {
                crate::damage::tell_world(book, &mut self.world, (key, key), &mut active.dents_told);
            }
            for j in route.peers {
                let peer = &peers[j];
                let s = &mut sessions[peer.session];
                let folded = self.crashes.as_mut().and_then(|crashes| {
                    let crush = crush_for(active.driver.target.model)?;
                    let traffic = Side { key, own: key, crush, car: &active.driver.car, world: &mut self.world, steps: u32::from(active.stepped) };
                    Some(crashes.meet(crate::damage::side(s, peer.vehicle)?, traffic))
                });
                let hit = folded.unwrap_or_else(|| resolve_peer_contact_hit(
                    &s.player.vehicles[peer.vehicle],
                    &mut s.cw,
                    &active.driver.car,
                    &mut self.world,
                ));
                if let Some(hit) = hit {
                    active.quiet = 0;
                    corrected.insert(peer.session);
                    if let Some(book) = damage.as_deref_mut() {
                        crate::damage::feed_traffic(book, tick, (s, peer.vehicle), (id, &active.driver, &self.world), &hit);
                    }
                }
            }
        }
        for session in corrected {
            let s = &mut sessions[session];
            s.stats.traffic_contact_ticks += 1;
            s.queue_state_correction();
        }
        if !self.bodies.is_empty() {
            for active in self.bodies.values_mut() {
                active.driver.drive(&mut self.world, weather);
                active.stepped = true;
            }
            // (`--car-damage`) the traffic bodies' contacts with each other in this step.
            if self.world.damage.measuring() {
                for (&id, active) in &self.bodies {
                    let model = active.driver.target.model;
                    self.world.damage.name(&self.world.physics, crate::damage::traffic_car(id), &active.driver.car, model);
                }
            }
            self.world.step_physics();
            for step in self.world.damage.take_steps() {
                if let Some(book) = damage.as_deref_mut() {
                    book.feed(tick, &step);
                }
            }
        }

        let physical = self.bodies.iter().map(|(&id, a)| {
            let car = &a.driver.car;
            observed(
                Some(id),
                car.datum(&self.world),
                car.yaw(&self.world),
                car.spec.length,
                car.spec.width,
                a.level,
            )
        });
        let observations: Vec<_> = peers
            .iter()
            .map(|p| p.observation)
            .chain(physical)
            .collect();
        for region in &mut regions.world.regions {
            region.traffic_observations.clear();
            region
                .traffic_observations
                .extend(observations.iter().copied().filter(|o| {
                    let [x, z] = o.obstacle.pos;
                    let reach = eo_sim::consts::LOCAL_RECYCLE_RADIUS;
                    let claim = region.claim;
                    claim.map_or_else(
                        || (x - region.focus.x).hypot(z - region.focus.z) <= reach,
                        |c| {
                            (c.min[0] - reach..=c.max[0] + reach).contains(&x)
                                && (c.min[1] - reach..=c.max[1] + reach).contains(&z)
                        },
                    )
                }));
        }
    }
}

fn datum(target: &TrafficTarget) -> DVec3 {
    DVec3::from(target.pose.datum.map(f64::from))
}

fn rejoined(world: &CollisionWorld, active: &Active, target: &TrafficTarget) -> bool {
    let car = &active.driver.car;
    let rotation = target.rotation();
    let agreement = car.pose(world).1.dot(rotation);
    let velocity = DVec3::from(
        world.physics.bodies[car.body]
            .linvel()
            .to_array()
            .map(f64::from),
    );
    let desired = rotation * DVec3::Z * f64::from(target.speed);
    car.datum(world).distance(datum(target)) <= REJOIN_DISTANCE_M
        && 2.0 * agreement * agreement - 1.0 >= REJOIN_ANGLE_COS
        && velocity.distance(desired) <= REJOIN_SPEED_MPS
}

fn observed(
    fleet_id: Option<u32>,
    datum: DVec3,
    yaw: f64,
    length: f64,
    width: f64,
    level: i8,
) -> TrafficObservation {
    TrafficObservation {
        fleet_id,
        surface_y: datum.y,
        obstacle: TrafficObstacle {
            pos: [datum.x, datum.z],
            yaw,
            length,
            width,
            level,
        },
    }
}

fn peers(game: &GameWorld, sessions: &[Session]) -> Vec<Peer> {
    let mut peers = Vec::new();
    for (session, s) in sessions.iter().enumerate().filter(|(_, s)| s.online) {
        for (vehicle, car) in s.player.vehicles.iter().enumerate() {
            let body = &s.cw.physics.bodies[car.body];
            if !body.is_enabled() {
                continue;
            }
            let at = car.datum(&s.cw);
            let mut separation = (at.y - game.ground.ground_y(at.x, at.z)).abs();
            let mut level = 0;
            if let Some(decks) = &game.decks {
                for (candidate, deck) in decks.decks_at(at.x, at.z) {
                    let distance = (deck.y - at.y).abs();
                    if distance < separation {
                        separation = distance;
                        level = candidate;
                    }
                }
            }
            peers.push(Peer {
                session,
                vehicle,
                centre: car.pose(&s.cw).0,
                reach: car.spec.length.hypot(car.spec.width).hypot(car.spec.height) / 2.0
                    + f64::from(body.linvel().length()) * FIXED_STEP_S,
                observation: observed(
                    None,
                    at,
                    car.yaw(&s.cw),
                    car.spec.length,
                    car.spec.width,
                    level,
                ),
            });
        }
    }
    peers
}

fn route_target(game: &GameWorld, net: &Network, fleet: &Fleet, i: usize) -> TrafficTarget {
    let car = &fleet.cars[i];
    let (x, z) = (fleet.x[i], fleet.z[i]);
    let height = fleet.surface_y[i];
    let level = fleet.level[i];
    let deck = game
        .decks
        .as_ref()
        .filter(|_| level != 0)
        .and_then(|world| world.deck_at(x, z, level).map(|d| (world, d.chain)));
    let measured = net.driving_model(RENDERED_SEED, car.id, car.kind);
    let (chassis, model, span) = match measured.and_then(|m| m.physical_chassis.map(|g| (m, g))) {
        Some((m, geometry)) => (
            TrafficChassis::Mesh {
                min: glam::Vec3::from_array(geometry.min_xyz_m),
                max: glam::Vec3::from_array(geometry.max_xyz_m),
                wheels: geometry.wheels_xz_m,
                wheel_radius: geometry.wheel_radius_m,
                // The scale report does not carry it: online, a car is a box to its roof.
                cabin: None,
            },
            TrafficModel::from_body(&m.model),
            geometry.half_wheelbase_m(),
        ),
        None => (
            TrafficChassis::Class {
                length: car.len as f32,
                width: car.wid as f32,
            },
            match car.kind {
                1 => TrafficModel::Taxi,
                2 => TrafficModel::BoxTruck,
                3 => TrafficModel::CityBus,
                _ => TrafficModel::Road(VehicleModel::Sedan),
            },
            car.len / 4.0,
        ),
    };
    let support = |x, z| {
        let own_deck = deck.and_then(|(world, chain)| world.deck_top(chain, x, z));
        if height.is_finite() {
            [own_deck, game.ground.arrival_road_y(x, z, height)]
                .into_iter()
                .flatten()
                .map(|y| ((y - height).abs(), y))
                .filter(|(rise, _)| *rise <= span)
                .min_by(|(a, _), (b, _)| a.total_cmp(b))
                .map_or(height, |(_, y)| y)
        } else {
            own_deck
                .or_else(|| deck.and_then(|(world, _)| world.deck_at(x, z, level).map(|d| d.y)))
                .unwrap_or_else(|| game.ground.ground_y(x, z))
        }
    };
    let (dx, dz) = fleet.yaw[i].sin_cos();
    let front = support(x + dx * span, z + dz * span);
    let rear = support(x - dx * span, z - dz * span);
    TrafficTarget {
        pose: TrafficPose {
            id: u64::from(car.id),
            datum: [x as f32, ((front + rear) / 2.0) as f32, z as f32],
            yaw: fleet.yaw[i] as f32,
            pitch: ((front - rear) / (2.0 * span)).atan() as f32,
            chassis,
        },
        speed: fleet.spd[i] as f32,
        model,
        parked: false,
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{Joining, Server, ServerConfig, Viewer, regions::RegionKey};
    use eo_net::{
        auth::Account,
        conn::Connection,
        proto::{self, Kind},
        snapshot::{self, Decoded, QState},
        wire::read_player_state,
    };
    use eo_player::{BuildingSet, GroundProvider};
    use eo_player::damage::DamageBook;
    use eo_sim::{NetworkBuild, People};
    use eo_sim::{
        geom::LaneRole,
        network::{ControlKind, LaneBuild},
        rng::Mulberry32,
    };
    use std::{
        net::UdpSocket,
        time::{Duration, Instant},
    };

    pub(crate) struct Flat;

    impl GroundProvider for Flat {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            0.0
        }

        fn arrival_road_y(&self, _: f64, _: f64, _: f64) -> Option<f64> {
            Some(0.0)
        }
    }

    pub(crate) fn join(server: &mut Server, id: u64, spawn: [f64; 3]) -> UdpSocket {
        let client = UdpSocket::bind("127.0.0.1:0").unwrap();
        client
            .set_read_timeout(Some(Duration::from_secs(1)))
            .unwrap();
        let mut cw = CollisionWorld::fed(
            server.game.ground.clone(),
            server.game.buildings.clone(),
            server.tiles.clone(),
        );
        cw.load_blocking(
            DVec3::new(spawn[0], 0.0, spawn[1]),
            eo_player::world::LOAD_RADIUS_M,
        );
        server.joining.push(Joining {
            vehicle: Default::default(),
            connection: id,
            addr: client.local_addr().unwrap(),
            account: Account {
                id,
                display_name: format!("driver-{id}"),
            },
            spawn,
            driving: true,
            cw,
            since: Instant::now(),
        });
        server.pump_joining();
        assert_eq!(server.sessions.last().unwrap().connection, id);
        client
    }

    fn first_snapshot(client: &UdpSocket, connection: u64) -> Arc<Decoded> {
        let mut bytes = [0; 2048];
        let mut conn = Connection::new();
        loop {
            let (n, _) = client.recv_from(&mut bytes).unwrap();
            let (kind, mut packet) = proto::peek(&bytes[..n]).unwrap();
            if kind != Kind::Snapshot {
                continue;
            }
            assert_eq!(packet.u64().unwrap(), connection);
            conn.receive(&mut packet).unwrap().unwrap();
            let seq = packet.u32().unwrap();
            assert_eq!((packet.u8().unwrap(), packet.u8().unwrap()), (0, 1));
            let snapshot = snapshot::Store::default().decode(packet.rest()).unwrap();
            assert_eq!(snapshot.header.seq, seq);
            return snapshot;
        }
    }

    fn lane(level: i8) -> LaneBuild {
        let (start, end) = ([64.0, 0.0], [64.0, 100.0]);
        LaneBuild {
            key: format!("test-{level}"),
            segment: format!("test-{level}"),
            street: "fixture".into(),
            highway: "residential".into(),
            role: LaneRole::Through,
            painted_through_mapped: false,
            width: 3.65,
            points: vec![start, end],
            start_node: start,
            end_node: end,
            max_speed: 14.0,
            control: ControlKind::None,
            outgoing: Some(vec![]),
            legal: None,
            tile: None,
            level,
        }
    }

    #[test]
    fn one_traffic_impact_corrects_the_driver_and_reaches_both_clients_on_the_right_floor() {
        impact_reaches_both_clients(None);
    }

    #[test]
    fn authoritative_impact_uses_the_drawn_model_chassis_and_wheels() {
        let pools = ["sedan", "taxi", "truck", "bus"].map(|kind| serde_json::json!({
            "kind": kind, "catalogue_models": ["compactHatch"]
        }));
        let profile = serde_json::json!({
            "avatar_height_m": 1.75,
            "vehicles": [{
                "model": "compactHatch",
                "scale": 1.0,
                "physical_chassis": {
                    "min_xyz_m": [-1.0, 0.19, -2.0],
                    "max_xyz_m": [1.0, 1.42, 2.0],
                    "wheels_xz_m": [[-0.84, 1.3], [0.84, 1.3], [-0.84, -1.3], [0.84, -1.3]],
                    "wheel_radius_m": 0.315
                }
            }],
            "simulation_footprints": pools
        });
        let report =
            eo_sim::vehicle_catalogue::ScaleReport::read(profile.to_string().as_bytes()).unwrap();
        impact_reaches_both_clients(Some(Arc::new(report)));
    }

    fn impact_reaches_both_clients(report: Option<Arc<eo_sim::vehicle_catalogue::ScaleReport>>) {
        let (base, source) = crate::load(false).unwrap();
        let measured = report.is_some();
        let source = match report {
            Some(report) => Arc::new(
                Arc::try_unwrap(source)
                    .ok()
                    .unwrap()
                    .with_model_footprints(report),
            ),
            None => source,
        };
        let game = Arc::new(GameWorld::from_parts(
            base.city.clone(),
            base.elevation.clone(),
            Arc::new(Flat),
            Arc::new(BuildingSet::empty()),
            false,
            None,
        ));
        let mut server = Server::start(
            ServerConfig {
                bind: "127.0.0.1:0".into(),
                player_threads: 1,
                sim_threads: 1,
                tile_threads: 1,
                traffic_contact: true,
                ..Default::default()
            },
            game,
            source,
        )
        .unwrap();
        let driver = join(&mut server, 10, [64.4, 42.0, 0.0]);
        let witness = join(&mut server, 11, [80.0, 45.0, 0.0]);

        let net = &mut server.regions.world.net;
        net.add(NetworkBuild {
            tiles: vec![eo_sim::network::TileKey::of(64.0, 42.0)],
            lanes: vec![lane(0), lane(1)],
            lane_surfaces: vec![
                (0, vec![[0.0, 0.0], [100.0, 0.0]]),
                (1, vec![[0.0, 8.0], [100.0, 8.0]]),
            ],
            ..Default::default()
        });
        let viewers: Vec<_> = server
            .sessions
            .iter()
            .map(|s| Viewer {
                player: s.player_id,
                x: s.pos.x,
                z: s.pos.z,
                yaw: 0.0,
            })
            .collect();
        server.regions.update(&viewers);
        let cell = server
            .regions
            .find(RegionKey::of(server.regions.zone, 64.0, 42.0))
            .unwrap();
        let world = &mut server.regions.world;
        for region in &mut world.regions {
            region.cfg.local_life = false;
            region.cfg.people = People::None;
            region.cfg.lod = false;
        }
        let region = &mut world.regions[cell];
        let net = &world.net;
        let s = &mut server.sessions[0];
        let car = &s.player.vehicles[0];
        let player_body = car.body;
        let player_length = car.spec.length;
        let player_z = car.datum(&s.cw).z;
        let mut rng = Mulberry32::new(1);
        for i in 0..2 {
            assert!(region.fleet.spawn(net, &[i], &mut rng, 1));
            let npc = &mut region.fleet.cars[i as usize];
            npc.arc = player_z + (player_length + npc.len) / 2.0 + 0.02;
            npc.speed = 0.0;
            region.fleet.write_pose(net, i as usize);
        }
        let ground = region.fleet.cars[0].id;
        let upper = region.fleet.cars[1].id;
        let start_z = region.fleet.z[0];
        let target = route_target(&server.game, net, &region.fleet, 0);
        eprintln!("traffic model {:?}, chassis {:?}", target.model, target.pose.chassis);
        if measured {
            assert_eq!(target.model, TrafficModel::Road(VehicleModel::Hatchback));
            assert!(matches!(target.pose.chassis, TrafficChassis::Mesh { .. }));
        }
        s.cw.physics.bodies[player_body].set_linvel([0.0, 0.0, 10.0].into(), true);
        assert!(
            target.approaching(car, &s.cw),
            "player={:?} {:?}, target={:?} at {:?}",
            car.datum(&s.cw),
            car.pose(&s.cw),
            target.pose.datum,
            target.pose.yaw
        );

        assert!(server.tick().snapshot_tick);
        let contacts = server.npc_contacts.as_ref().unwrap();
        if measured {
            let spec = &contacts.bodies[&ground].driver.car.spec;
            assert!((spec.height - 1.42).abs() < 1e-6);
            assert!((spec.wheelbase - 2.6).abs() < 1e-6);
            assert!((spec.wheel_radius - 0.315).abs() < 1e-6);
            assert!((spec.track_front - 1.68).abs() < 1e-6);
        }
        assert_eq!(
            server.sessions[0].stats.traffic_contact_ticks,
            1,
            "pose={:?}",
            contacts.pose(ground)
        );
        assert_eq!(server.sessions[1].stats.traffic_contact_ticks, 0);
        let driver_speed = server.sessions[0].cw.physics.bodies[player_body].linvel().z;
        let (datum, rotation, speed) = contacts.pose(ground).expect("ground-level car was hit");
        assert!(
            driver_speed < 9.5 && speed > 0.5 && datum.z > start_z,
            "impact: driver={driver_speed} m/s, traffic={speed} m/s, displacement={} m",
            datum.z - start_z
        );
        eprintln!(
            "driver slowed from 10 m/s to {driver_speed:.3} m/s, NPC reached {speed:.3} m/s and moved {:.3} m",
            datum.z - start_z
        );
        assert!(
            contacts.pose(upper).is_none(),
            "traffic on the upper deck was untouched"
        );

        let a = first_snapshot(&driver, 10);
        let b = first_snapshot(&witness, 11);
        let state = |snapshot: &Decoded, id| -> QState {
            snapshot
                .entities
                .iter()
                .find(|(key, _)| *key == snapshot::net_id(snapshot::CLASS_CAR, id))
                .unwrap()
                .1
        };
        assert_eq!(a.header.tick, b.header.tick);
        assert_eq!(state(&a, ground), state(&b, ground));
        let published = state(&a, ground);
        assert_ne!(published.flags & snapshot::TRAFFIC_PHYSICAL, 0);
        assert_eq!(
            published.pos(),
            datum
                .to_array()
                .map(|v| f64::from(snapshot::q_pos(v)) * snapshot::POS_UNIT)
        );
        let (yaw, pitch, roll) = crate::ypr(rotation);
        assert_eq!(published.yaw, snapshot::q_angle(yaw));
        assert_eq!(
            published.tilt,
            u32::from(snapshot::q_angle(pitch)) | u32::from(snapshot::q_angle(roll)) << 16
        );
        assert_eq!(published.speed, snapshot::q_speed(speed));
        assert_eq!(state(&a, upper).pos()[1], 8.0);
        assert_eq!(state(&b, upper).flags & snapshot::TRAFFIC_PHYSICAL, 0);
        let correction = a.header.correction.as_ref().unwrap();
        assert_eq!(
            read_player_state(&correction.state).unwrap().vehicles[0].linvel[2],
            driver_speed
        );
        assert!(b.header.correction.is_none());
    }

    /// The driver's sedan, 10 m/s up a lane into a fleet car stopped 2 cm ahead of it, a
    /// witness 16 m away; the server with `--car-damage` on or off. Returns the server, the
    /// two clients and the fleet car's id.
    fn damage_impact(car_damage: bool) -> (Server, UdpSocket, UdpSocket, u32) {
        let (base, source) = crate::load(false).unwrap();
        let game = Arc::new(GameWorld::from_parts(base.city.clone(), base.elevation.clone(), Arc::new(Flat), Arc::new(BuildingSet::empty()), false, None));
        let cfg = ServerConfig { bind: "127.0.0.1:0".into(), player_threads: 1, sim_threads: 1, tile_threads: 1, traffic_contact: true, car_damage, ..Default::default() };
        let mut server = Server::start(cfg, game, source).unwrap();
        let driver = join(&mut server, 10, [64.4, 42.0, 0.0]);
        let witness = join(&mut server, 11, [80.0, 45.0, 0.0]);
        lone_lane(&mut server);
        let (id, _) = stopped_car(&mut server, 0.02);
        let s = &mut server.sessions[0];
        let body = s.player.vehicles[0].body;
        s.cw.physics.bodies[body].set_linvel([0.0, 0.0, 10.0].into(), true);
        (server, driver, witness, id)
    }

    /// One lane along x 64 with nothing on it, and no other life in the city.
    pub(crate) fn lone_lane(server: &mut Server) {
        server.regions.world.net.add(NetworkBuild {
            tiles: vec![eo_sim::network::TileKey::of(64.0, 42.0)],
            lanes: vec![lane(0)],
            lane_surfaces: vec![(0, vec![[0.0, 0.0], [100.0, 0.0]])],
            ..Default::default()
        });
        let viewers: Vec<_> = server.sessions.iter().map(|s| Viewer { player: s.player_id, x: s.pos.x, z: s.pos.z, yaw: 0.0 }).collect();
        server.regions.update(&viewers);
        for region in &mut server.regions.world.regions {
            region.cfg.local_life = false;
            region.cfg.people = People::None;
            region.cfg.lod = false;
        }
    }

    /// A fleet car stopped on that lane, `gap` m ahead of the first player's car: its id, and
    /// what the traffic drives it to.
    pub(crate) fn stopped_car(server: &mut Server, gap: f64) -> (u32, TrafficTarget) {
        let cell = server.regions.find(RegionKey::of(server.regions.zone, 64.0, 42.0)).unwrap();
        let world = &mut server.regions.world;
        let (region, net) = (&mut world.regions[cell], &world.net);
        let s = &server.sessions[0];
        let car = &s.player.vehicles[0];
        let (length, z) = (car.spec.length, car.datum(&s.cw).z);
        assert!(region.fleet.spawn(net, &[0], &mut Mulberry32::new(1), 1));
        let npc = &mut region.fleet.cars[0];
        npc.arc = z + (length + npc.len) / 2.0 + gap;
        npc.speed = 0.0;
        region.fleet.write_pose(net, 0);
        (region.fleet.cars[0].id, route_target(&server.game, net, &region.fleet, 0))
    }

    /// Every reliable message a client has been sent so far, in order.
    fn reliables(client: &UdpSocket, connection: u64, conn: &mut Connection) -> Vec<Vec<u8>> {
        client.set_read_timeout(Some(Duration::from_millis(100))).unwrap();
        let (mut bytes, mut out) = ([0; 2048], vec![]);
        while let Ok((n, _)) = client.recv_from(&mut bytes) {
            let Some((Kind::Snapshot, mut packet)) = proto::peek(&bytes[..n]) else { continue };
            assert_eq!(packet.u64().unwrap(), connection);
            if let Some((_, msgs)) = conn.receive(&mut packet).unwrap() {
                out.extend(msgs);
            }
        }
        out
    }

    /// A client's copy of the records: each message as it arrives (net.rs `on_reliable`).
    fn client_book(msgs: &[Vec<u8>]) -> (DamageBook, usize) {
        let mut book = DamageBook::default();
        let mut n = 0;
        for (id, record) in msgs.iter().filter_map(|m| eo_net::car_damage::read(m)) {
            book.put(u64::from(id), record);
            n += 1;
        }
        (book, n)
    }

    #[test]
    fn car_damage_one_traffic_impact_reaches_both_clients_as_the_same_record() {
        let (mut server, driver, witness, fleet_id) = damage_impact(true);
        // Past the window of contact (60 steps) and the dents' settling.
        for _ in 0..150 {
            server.tick();
        }
        let traffic = crate::damage::traffic_car(fleet_id);
        let mine = crate::damage::player_car(server.sessions[0].player_id, 0).unwrap();
        let ids: Vec<u64> = server.damage.iter().map(|(k, _)| k).collect();
        assert_eq!(ids, [traffic, mine], "the server keeps both cars' records by network id");
        let (mut ca, mut cb) = (Connection::new(), Connection::new());
        let (a, na) = client_book(&reliables(&driver, 10, &mut ca));
        let (b, nb) = client_book(&reliables(&witness, 11, &mut cb));
        for key in [traffic, mine] {
            let held = server.damage.get(key).unwrap();
            let sent = eo_net::car_damage::read(&eo_net::car_damage::write(key as u32, held)).unwrap().1;
            assert_eq!(a.get(key), Some(&sent), "the driver holds the server's record of {key:#x}");
            assert_eq!(b.get(key), Some(&sent), "the witness holds the same record of {key:#x}");
            assert_eq!(held.hits.len(), 1, "one impact, one entry: {held:?}");
            let hit = held.hits[0];
            // Central, the impact would take (1 - e^2) mu v^2 / 2 at 10 m/s; off the centre
            // of mass it takes less.
            let mu = f64::from(held.mass_kg) * f64::from(hit.other_kg) / f64::from(held.mass_kg + hit.other_kg);
            let central = 0.5 * mu * 100.0 * (1.0 - 0.05_f64.powi(2));
            let ratio = f64::from(hit.energy_j) / central;
            println!(
                "{key:#x}: {:.0} J lost at {:.2} m/s closing ({ratio:.3} of the central {central:.0} J), {} dent(s) {:?} m deep, rev {}",
                hit.energy_j,
                hit.closing_mps,
                held.dents.len(),
                held.dents.iter().map(|d| (d.depth_m * 1000.0).round() / 1000.0).collect::<Vec<_>>(),
                held.rev
            );
            assert!((9.5..=10.05).contains(&hit.closing_mps), "closing {}", hit.closing_mps);
            assert!(ratio > 0.5 && ratio <= 1.0 + 1e-6, "{ratio}");
            assert!(!held.dents.is_empty(), "a 36 km/h impact dents both cars");
        }
        println!("driver: {na} record message(s), witness: {nb}");
    }

    #[test]
    fn car_damage_a_head_on_between_two_players_reaches_both_as_the_same_record() {
        let (base, source) = crate::load(false).unwrap();
        let game = Arc::new(GameWorld::from_parts(base.city.clone(), base.elevation.clone(), Arc::new(Flat), Arc::new(BuildingSet::empty()), false, None));
        let cfg = ServerConfig { bind: "127.0.0.1:0".into(), player_threads: 1, sim_threads: 1, tile_threads: 1, car_damage: true, ..Default::default() };
        let mut server = Server::start(cfg, game, source).unwrap();
        let a = join(&mut server, 10, [64.4, 42.0, 0.0]);
        let length = server.sessions[0].player.vehicles[0].spec.length;
        let b = join(&mut server, 11, [64.4, 42.0 + length + 0.02, std::f64::consts::PI]);
        for (k, v) in [(0, 7.0_f32), (1, -7.0)] {
            let s = &mut server.sessions[k];
            let body = s.player.vehicles[0].body;
            s.cw.physics.bodies[body].set_linvel([0.0, 0.0, v].into(), true);
        }
        for _ in 0..150 {
            server.tick();
        }
        assert_eq!(server.sessions[0].stats.vehicle_contact_ticks, 1, "one impact between the players");
        let keys = [0, 1].map(|k| crate::damage::player_car(server.sessions[k].player_id, 0).unwrap());
        let (ba, _) = client_book(&reliables(&a, 10, &mut Connection::new()));
        let (bb, _) = client_book(&reliables(&b, 11, &mut Connection::new()));
        for key in keys {
            let held = server.damage.get(key).expect("both cars have a record");
            let sent = eo_net::car_damage::read(&eo_net::car_damage::write(key as u32, held)).unwrap().1;
            assert_eq!((ba.get(key), bb.get(key)), (Some(&sent), Some(&sent)), "both players hold the record of {key:#x}");
            assert_eq!(held.hits.len(), 1);
            let hit = held.hits[0];
            let mu = f64::from(held.mass_kg) * f64::from(hit.other_kg) / f64::from(held.mass_kg + hit.other_kg);
            let central = 0.5 * mu * 14.0 * 14.0 * (1.0 - 0.05_f64.powi(2));
            println!("{key:#x}: {:.0} J at {:.2} m/s closing ({:.3} of the central {central:.0} J), {} dent(s)", hit.energy_j, hit.closing_mps, f64::from(hit.energy_j) / central, held.dents.len());
            assert!((hit.closing_mps - 14.0).abs() < 0.1 && f64::from(hit.energy_j) / central > 0.9 && f64::from(hit.energy_j) <= central * (1.0 + 1e-6));
            // The hit is on each car's own front (+z in its own frame), pushing it back.
            assert!(hit.point[2] > 1.5 && hit.dir[2] < -0.9, "{hit:?}");
        }
    }

    #[test]
    fn car_damage_a_players_wall_hit_is_kept_by_network_id_and_sent() {
        // The fixed world in a session's own world (a wall: eo-player `MovableBox`) is a
        // barrier: the player's car keeps a record under its network id, the world none.
        let (base, source) = crate::load(false).unwrap();
        let game = Arc::new(GameWorld::from_parts(base.city.clone(), base.elevation.clone(), Arc::new(Flat), Arc::new(BuildingSet::empty()), false, None));
        let cfg = ServerConfig { bind: "127.0.0.1:0".into(), player_threads: 1, sim_threads: 1, tile_threads: 1, car_damage: true, ..Default::default() };
        let mut server = Server::start(cfg, game, source).unwrap();
        let client = join(&mut server, 10, [64.4, 42.0, 0.0]);
        let s = &mut server.sessions[0];
        let car = &s.player.vehicles[0];
        let (body, datum, length) = (car.body, car.datum(&s.cw), car.spec.length);
        let face = datum.z + length / 2.0 + 0.05;
        let _wall = eo_player::world::MovableBox::new(&mut s.cw, DVec3::new(2.0, 1.2, 0.25), DVec3::new(datum.x, datum.y + 1.2, face + 0.25), 0.0);
        s.cw.physics.bodies[body].set_linvel([0.0, 0.0, (15.0 / 3.6) as f32].into(), true);
        // A session steps on its client's inputs: one step a tick, as an input packet would.
        for _ in 0..150 {
            let s = &mut server.sessions[0];
            s.player.fixed_step(&mut s.cw, &eo_player::StepInput::default());
            server.tick();
        }
        let mine = crate::damage::player_car(server.sessions[0].player_id, 0).unwrap();
        let ids: Vec<u64> = server.damage.iter().map(|(k, _)| k).collect();
        assert_eq!(ids, [mine], "only the player's car keeps a record");
        let held = server.damage.get(mine).unwrap();
        assert_eq!(held.hits.len(), 1, "one wall hit, one entry: {held:?}");
        let hit = held.hits[0];
        let central = 0.5 * f64::from(held.mass_kg) * (15.0_f64 / 3.6).powi(2) * (1.0 - 0.05_f64.powi(2));
        println!("wall: {:.0} J at {:.2} m/s ({:.3} of the central {central:.0} J), other {} kg, dents {:?}", hit.energy_j, hit.closing_mps, f64::from(hit.energy_j) / central, hit.other_kg, held.dents.iter().map(|d| d.depth_m).collect::<Vec<_>>());
        assert_eq!(hit.other_kg, 0.0, "the world has no finite mass");
        assert!(f64::from(hit.energy_j) / central > 0.9 && f64::from(hit.energy_j) <= central * 1.02);
        assert!(held.dents.first().is_some_and(|d| d.depth_m > 0.075 && d.depth_m < 0.125), "about the 0.1 m anchor: {:?}", held.dents);
        let (book, _) = client_book(&reliables(&client, 10, &mut Connection::new()));
        let sent = eo_net::car_damage::read(&eo_net::car_damage::write(mine as u32, held)).unwrap().1;
        assert_eq!(book.get(mine), Some(&sent), "the player holds the server's record");
    }

    #[test]
    fn car_damage_off_keeps_and_sends_nothing() {
        let (mut server, driver, witness, _) = damage_impact(false);
        for _ in 0..150 {
            server.tick();
        }
        assert!(server.damage.is_empty());
        assert_eq!(server.sessions[0].stats.traffic_contact_ticks, 1, "the impact still happened");
        for (client, id) in [(&driver, 10), (&witness, 11)] {
            let msgs = reliables(client, id, &mut Connection::new());
            assert!(msgs.iter().all(|m| m.first() != Some(&proto::msg::CAR_DAMAGE)));
        }
    }
}
