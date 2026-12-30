//! (`--crash-crumple`) Crashes played through the server and its predicting clients, with a set
//! delay each way, against the same crashes in one world (local play).

use crate::npc_contact::tests::{Flat, join, lone_lane, stopped_car};
use crate::{Server, ServerConfig};
use eo_net::conn::Connection;
use eo_net::game::{GameWorld, fold_cars, rebuild_player, spawn_configured_player, step_player_in_weather};
use eo_net::predict::{Predictor, STEP_S};
use eo_net::proto::{self, Kind};
use eo_net::snapshot::Store;
use eo_net::wire::{InputPacket, MAX_INPUTS, NetInput, read_player_state};
use eo_player::damage::{DamageBook, DamageMode, DamageRecord, PLAYER_KEY};
use eo_player::traffic_contact::TrafficDriver;
use eo_player::world::{CollisionWorld, MovableBox};
use eo_player::{BuildingSet, Player, StepInput};
use glam::DVec3;
use std::collections::VecDeque;
use std::f64::consts::PI;
use std::net::UdpSocket;
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

/// Where the first car stands, facing +z, and how far ahead of its nose the other thing is, m.
const AT: [f64; 3] = [64.4, 42.0, 0.0];
const AHEAD_M: f64 = 1.0;
/// A round trip of 100 ms.
const DELAY: u32 = 3;

/// A player as eo-app plays it (net.rs `NetSession`), a frame a tick.
struct Client {
    socket: UdpSocket,
    connection: u64,
    player_id: u32,
    pred: Predictor,
    conn: Connection,
    store: Store,
    /// What has come of a snapshot in more than one datagram.
    part: Vec<u8>,
    unsent: VecDeque<(u32, NetInput)>,
    ack: u32,
    book: DamageBook,
    from_server: VecDeque<(u32, Vec<u8>)>,
    to_server: VecDeque<(u32, Vec<u8>)>,
    /// What it holds down.
    input: StepInput,
    /// The crash records it was sent: how many, and their bytes.
    records: [usize; 2],
    /// Everything it was sent, bytes.
    bytes: usize,
    /// The car's place and speed after each tick, and how far off it is drawn, m.
    way: Vec<(DVec3, f64)>,
    offset: Vec<f64>,
}

impl Client {
    fn new(server: &Server, socket: UdpSocket, folds: bool) -> Self {
        let s = server.sessions.last().unwrap();
        let mut cw = server.game.collision_world(1);
        if s.accept.folds && folds {
            fold_cars(&mut cw);
        }
        let player = rebuild_player(&mut cw, &read_player_state(&s.accept.state).unwrap(), &s.accept.car_spawns);
        socket.set_nonblocking(false).unwrap();
        socket.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        Self {
            socket,
            connection: s.connection,
            player_id: s.player_id,
            pred: Predictor::with_weather(player, cw, s.accept.input_seq, s.accept.weather),
            conn: Connection::new(),
            store: Store::default(),
            part: vec![],
            unsent: VecDeque::new(),
            ack: 0,
            book: DamageBook::default(),
            from_server: VecDeque::new(),
            to_server: VecDeque::new(),
            input: StepInput::default(),
            records: [0; 2],
            bytes: 0,
            way: vec![],
            offset: vec![],
        }
    }

    /// The snapshot the server sent in this tick, all its datagrams.
    fn listen(&mut self, due: u32) {
        let mut data = [0; 2048];
        loop {
            let (n, _) = self.socket.recv_from(&mut data).unwrap();
            if let Some((Kind::Snapshot, mut r)) = proto::peek(&data[..n]) {
                self.bytes += n;
                self.from_server.push_back((due, data[..n].to_vec()));
                r.u64().unwrap();
                Connection::new().receive(&mut r).unwrap();
                r.u32().unwrap();
                if r.u8().unwrap() + 1 == r.u8().unwrap() {
                    return;
                }
            }
        }
    }

    fn read(&mut self, data: &[u8]) {
        let (_, mut r) = proto::peek(data).unwrap();
        assert_eq!(r.u64().unwrap(), self.connection);
        let (_, msgs) = self.conn.receive(&mut r).unwrap().unwrap();
        for m in msgs {
            let Some((id, record, folding)) = eo_net::car_damage::read_folding(&m) else { continue };
            self.records = [self.records[0] + 1, self.records[1] + m.len() + 4];
            for k in 0..self.pred.player.vehicles.len() {
                if crate::damage::player_car(self.player_id, k) == Some(u64::from(id)) {
                    self.pred.know_dents(k, record.dents[..record.dents.len() - folding].to_vec());
                }
            }
            self.book.put(u64::from(id), record);
        }
        let _seq = r.u32().unwrap();
        let (part, parts) = (r.u8().unwrap(), r.u8().unwrap());
        self.part.extend_from_slice(r.rest());
        if part + 1 < parts {
            return;
        }
        let shot = self.store.decode(&std::mem::take(&mut self.part)).unwrap();
        self.ack = shot.header.seq;
        if let Some(c) = &shot.header.correction {
            self.pred.correct(c);
        }
        self.pred.on_own(&shot.header.own);
        while self.unsent.front().is_some_and(|i| i.0 <= shot.header.own.ack_input) {
            self.unsent.pop_front();
        }
    }

    /// One frame: what has arrived, a step, and its input on the way.
    fn frame(&mut self, tick: u32, delay: u32) {
        while self.from_server.front().is_some_and(|p| p.0 <= tick) {
            let (_, data) = self.from_server.pop_front().unwrap();
            self.read(&data);
        }
        let mut out = vec![];
        let input = self.input;
        assert_eq!(self.pred.frame(&input, STEP_S, &mut out), 1);
        self.unsent.extend(out);
        let inputs: Vec<_> = self.unsent.iter().take(MAX_INPUTS).map(|i| i.1).collect();
        let packet = InputPacket { ack_snapshot: self.ack, correction_applied: self.pred.applied, check: self.pred.check(), first_seq: self.unsent[0].0, inputs, ping_ms: 0 };
        let mut data = vec![];
        proto::begin_connected(Kind::Input, self.connection, &mut data);
        self.conn.begin_packet(&mut data);
        packet.write(&mut data);
        self.to_server.push_back((tick + delay, data));
        let offset = self.pred.offset(STEP_S);
        let (car, cw) = (&self.pred.player.vehicles[0], &self.pred.cw);
        self.way.push((car.datum(cw) + offset, car.forward_speed(cw)));
        self.offset.push(offset.length());
    }
}

struct Net {
    server: Server,
    clients: Vec<Client>,
    delay: u32,
    /// Each car's place and speed on the server after each tick.
    way: Vec<Vec<(DVec3, f64)>>,
}

/// Flat ground without buildings, loaded once for every server here.
pub(super) fn game() -> (Arc<GameWorld>, Arc<eo_sim::native::NativeSource>) {
    static GAME: OnceLock<(Arc<GameWorld>, Arc<eo_sim::native::NativeSource>)> = OnceLock::new();
    GAME.get_or_init(|| {
        let (base, source) = crate::load(false).unwrap();
        (Arc::new(GameWorld::from_parts(base.city.clone(), base.elevation.clone(), Arc::new(Flat), Arc::new(BuildingSet::empty()), false, None)), source)
    })
    .clone()
}

fn config(folds: bool, traffic: bool) -> ServerConfig {
    ServerConfig { bind: "127.0.0.1:0".into(), player_threads: 1, sim_threads: 1, tile_threads: 1, car_damage: true, crash_crumple: folds, traffic_contact: traffic, ..Default::default() }
}

impl Net {
    /// A player's car at each of `spawns`, seen by its client `delay` ticks away. `told`: whether
    /// the clients know that the server's cars fold.
    fn new(cfg: ServerConfig, spawns: &[[f64; 3]], delay: u32, told: bool) -> Self {
        let (game, source) = game();
        let mut server = Server::start(cfg, game, source).unwrap();
        let mut clients = vec![];
        for (k, spawn) in spawns.iter().enumerate() {
            let socket = join(&mut server, 10 + k as u64, *spawn);
            clients.push(Client::new(&server, socket, told));
        }
        let way = vec![vec![]; spawns.len()];
        Self { server, clients, delay, way }
    }

    fn run(&mut self, ticks: u32) {
        for _ in 0..ticks {
            let tick = self.server.tick;
            for c in &mut self.clients {
                c.frame(tick, self.delay);
                while c.to_server.front().is_some_and(|p| p.0 <= tick) {
                    let (_, data) = c.to_server.pop_front().unwrap();
                    self.server.handle(&data, c.socket.local_addr().unwrap(), Instant::now());
                }
            }
            if self.server.tick().snapshot_tick {
                for c in &mut self.clients {
                    c.listen(tick + self.delay + 1);
                }
            }
            for (s, way) in self.server.sessions.iter().zip(&mut self.way) {
                way.push((s.player.vehicles[0].datum(&s.cw), s.player.vehicles[0].forward_speed(&s.cw)));
            }
        }
    }

    /// Set each car going at `kmh`, on its client and, at the same input, on the server; `other`
    /// what happens there just then.
    fn go<T>(&mut self, kmh: &[f64], other: impl FnOnce(&mut Server) -> T) -> T {
        for (c, v) in self.clients.iter_mut().zip(kmh) {
            go(&c.pred.player, &mut c.pred.cw, *v);
        }
        self.run(self.delay);
        for (s, v) in self.server.sessions.iter_mut().zip(kmh) {
            go(&s.player, &mut s.cw, *v);
        }
        self.way.iter_mut().for_each(Vec::clear);
        other(&mut self.server)
    }

    fn wall(&mut self) {
        for s in &mut self.server.sessions {
            wall(&s.player, &mut s.cw);
        }
        for c in &mut self.clients {
            wall(&c.pred.player, &mut c.pred.cw);
        }
    }

    fn record(&self, car: u64) -> &DamageRecord {
        self.server.damage.get(car).expect("a crash record")
    }

    fn player_car(&self, k: usize) -> u64 {
        crate::damage::player_car(self.server.sessions[k].player_id, 0).unwrap()
    }

    /// The largest and the summed corrections of client `k`, cm, and how many.
    fn corrections(&self, k: usize) -> (f64, f64, usize) {
        let c = &self.clients[k].pred.stats.correction_m;
        (c.iter().fold(0.0f64, |a, b| a.max(*b)) * 100.0, c.iter().sum::<f64>() * 100.0, c.len())
    }

    /// Every client holds the server's record of `car`.
    fn same_records(&self, car: u64) {
        let held = self.record(car);
        let sent = eo_net::car_damage::read(&eo_net::car_damage::write(car as u32, held)).unwrap().1;
        for c in &self.clients {
            assert_eq!(c.book.get(car), Some(&sent), "client {} of car {car:#x}", c.connection);
        }
    }
}

fn go(player: &Player, cw: &mut CollisionWorld, kmh: f64) {
    let car = &player.vehicles[0];
    let v = car.pose(cw).1 * DVec3::Z * (kmh / 3.6);
    cw.physics.bodies[car.body].set_linvel(v.as_vec3().to_array().into(), true);
}

/// A wall ahead of where the car was put.
fn wall(player: &Player, cw: &mut CollisionWorld) {
    let at = DVec3::new(AT[0], 1.5, AT[1] + length(player) / 2.0 + AHEAD_M + 0.5);
    MovableBox::new(cw, DVec3::new(6.0, 1.5, 0.5), at, 0.0);
}

/// What one crash did: how far the two went into each other, m, in how many steps the first car
/// stopped closing, the speeds it closed with and was given back, m/s, and each car's deepest dent.
#[derive(Debug)]
struct Stop {
    deep: f64,
    steps: usize,
    closing: f64,
    back: f64,
    dents: [f64; 2],
}

/// From each step's overlap, m, and closing speed, m/s.
fn stop(steps: &[(f64, f64)], dents: [f64; 2]) -> Stop {
    let hit = steps.iter().position(|s| s.0 > 0.0).expect("they meet");
    let closing = steps[hit.saturating_sub(1)].1;
    let over = steps[hit..].iter().position(|s| s.1 <= 0.0).expect("they stop");
    Stop { deep: steps.iter().fold(0.0, |a, s| s.0.max(a)), steps: over + 1, closing, back: -steps.iter().fold(0.0, |a: f64, s| a.min(s.1)), dents }
}

fn deepest(r: Option<&DamageRecord>) -> f64 {
    r.map_or(0.0, |r| r.dents.iter().map(|d| d.depth_m).fold(0.0, f64::max))
}

/// The crash online is one of those local play makes of it (`locals`; `phases` for two cars): in
/// as many steps, one more or less, and past the least and most of them by at most `slack` m in how
/// deep, 1.5 cm in the dents and a twentieth of the closing speed in what is given back.
fn alike(online: &Stop, locals: &[Stop], slack: f64) {
    let span = |of: &dyn Fn(&Stop) -> f64| locals.iter().map(of).fold([f64::INFINITY, f64::NEG_INFINITY], |[a, b], x| [a.min(x), b.max(x)]);
    println!("  online {online:.3?}");
    println!("  local  {:.3?} m deep, {:.3?} back, dents {:.3?} {:.3?}, {:?} steps", span(&|s| s.deep), span(&|s| s.back), span(&|s| s.dents[0]), span(&|s| s.dents[1]), span(&|s| s.steps as f64));
    let within = |of: &dyn Fn(&Stop) -> f64, slack: f64, what: &str| {
        let ([least, most], x) = (span(of), of(online));
        assert!(x > least - slack && x < most + slack, "{what} {x:.3}, {least:.3} to {most:.3} in local play");
    };
    within(&|s| s.deep, slack, "deep, m:");
    within(&|s| s.steps as f64, 1.5, "steps:");
    within(&|s| s.back, 0.05 * online.closing, "back, m/s:");
    within(&|s| s.dents[0], 0.015, "the first car's dent, m:");
    within(&|s| s.dents[1], 0.015, "the second car's dent, m:");
}

/// A crash of two cars in local play, 8 times over: by where in a step they meet it is up to 19 cm
/// deeper or less deep (eo-player crumple/tests.rs). `crash` is given how much later that is, m.
fn phases(closing_kmh: f64, crash: impl Fn(f64) -> Stop) -> Vec<Stop> {
    (0..8).map(|k| crash(closing_kmh / 3.6 * STEP_S * f64::from(k) / 8.0)).collect()
}

/// A client drives on until it hears that its car was hit, a box or not: how far off its car `k` is
/// drawn is the delay's doing. How long that is goes by when in the 3 ticks between two snapshots
/// they met, so each is run at all three, and the worst counts. Folding may add the way of one step
/// at the speed they closed with.
fn no_further_off(k: usize, closing_kmh: f64, folding: &[Net], rigid: &[Net]) {
    let [f, r] = [folding, rigid].map(|nets| nets.iter().map(|n| n.clients[k].offset.iter().fold(0.0f64, |a, b| a.max(*b)) * 100.0).collect::<Vec<_>>());
    println!("  player {k}: drawn {f:.1?} cm off, {r:.1?} cm as a box");
    let [f, r] = [f, r].map(|all| all.into_iter().fold(0.0, f64::max));
    assert!(f <= r + closing_kmh / 3.6 * STEP_S * 100.0, "drawn {f:.1} cm off, {r:.1} cm as a box");
}

/// The same player in one world, as local play has it.
fn local() -> (CollisionWorld, Player) {
    let mut cw = CollisionWorld::new(Arc::new(Flat), Arc::new(BuildingSet::empty()), 1);
    cw.damage.set_mode(DamageMode::Record);
    cw.damage.crumple.force = Some(true);
    let (player, _) = spawn_configured_player(&mut cw, AT[0], AT[1], AT[2], true, Default::default());
    (cw, player)
}

fn length(p: &Player) -> f64 {
    p.vehicles[0].spec.length
}

#[test]
fn a_car_folds_against_a_wall_online_as_in_local_play_and_nobody_is_corrected() {
    for kmh in [15.0, 40.0, 56.0] {
        let (mut cw, mut p) = local();
        wall(&p, &mut cw);
        go(&p, &mut cw, kmh);
        let face = AT[1] + length(&p) / 2.0 + AHEAD_M;
        let see = |z: f64, half: f64, v: f64| (z + half - face, v);
        let mut steps = vec![];
        for _ in 0..180 {
            p.fixed_step(&mut cw, &StepInput::default());
            steps.push(see(p.vehicles[0].datum(&cw).z, length(&p) / 2.0, p.vehicles[0].forward_speed(&cw)));
        }
        let local = stop(&steps, [deepest(cw.damage.book.get(PLAYER_KEY)), 0.0]);

        let mut net = Net::new(config(true, false), &[AT], DELAY, true);
        net.run(30);
        net.wall();
        net.go(&[kmh], |_| {});
        net.run(180);
        let car = net.player_car(0);
        let steps: Vec<_> = net.way[0].iter().map(|(at, v)| see(at.z, length(&p) / 2.0, *v)).collect();
        println!("a wall at {kmh} km/h");
        alike(&stop(&steps, [deepest(net.server.damage.get(car)), 0.0]), &[local], 0.015);
        net.same_records(car);
        let c = &net.clients[0];
        println!("  corrections {:?} cm; {} records, {} bytes", net.corrections(0), c.records[0], c.records[1]);
        assert_eq!(c.pred.stats.corrections, 0, "{kmh} km/h: the client folded another way than the server");
    }
}

/// Leaning on the wall with the throttle down, through the crash and after its dent has settled.
#[test]
fn a_car_held_against_a_wall_stands_where_its_client_has_it() {
    let mut net = Net::new(config(true, false), &[AT], DELAY, true);
    net.run(30);
    net.wall();
    net.clients[0].input.throttle = 1.0;
    net.go(&[50.0], |_| {});
    net.run(60);
    let dent = deepest(net.server.damage.get(net.player_car(0)));
    net.run(240);
    let car = net.player_car(0);
    let after = deepest(net.server.damage.get(car));
    let (most, sum, n) = net.corrections(0);
    println!("dent {dent:.3} m, then {after:.3} m; {n} corrections, the largest {most:.2} cm, {sum:.2} cm in all");
    assert!(dent > 0.3 && after < dent + 0.03, "it folds on under the throttle: {after:.3} m from {dent:.3} m");
    net.same_records(car);
    assert!(most < 1.0, "{most:.2} cm");
}

/// The second blow finds the front where the first left it, on both sides.
#[test]
fn a_folded_front_is_hit_again_online_as_in_local_play() {
    let again = |cw: &mut CollisionWorld, p: &Player| {
        let body = &mut cw.physics.bodies[p.vehicles[0].body];
        let at = body.translation();
        body.set_translation([at.x, at.y, AT[1] as f32].into(), true);
    };
    let (mut cw, mut p) = local();
    wall(&p, &mut cw);
    let mut net = Net::new(config(true, false), &[AT], DELAY, true);
    net.run(30);
    net.wall();
    let mut dents = vec![];
    for kmh in [40.0, 56.0] {
        again(&mut cw, &p);
        go(&p, &mut cw, kmh);
        for _ in 0..150 {
            p.fixed_step(&mut cw, &StepInput::default());
        }
        let c = &mut net.clients[0];
        again(&mut c.pred.cw, &c.pred.player);
        net.go(&[kmh], |server| {
            let s = &mut server.sessions[0];
            again(&mut s.cw, &s.player);
        });
        net.run(150);
        let online = deepest(net.server.damage.get(net.player_car(0)));
        dents.push([online, deepest(cw.damage.book.get(PLAYER_KEY))]);
    }
    println!("dents online and in local play: {dents:.3?}, corrections {:?} cm", net.corrections(0));
    assert!(dents[1][0] > dents[0][0] + 0.05, "the harder blow folds on");
    assert!(dents.iter().all(|[online, local]| (online - local).abs() < 0.015), "{dents:.3?}");
    // The second start is set a moment apart on the two: what the crash adds is under it.
    let (most, ..) = net.corrections(0);
    assert!(most < 1.0, "{most:.2} cm");
}

/// Two players' cars, the second facing `yaw`, `across` m to the side, at rest or coming.
#[test]
fn two_players_cars_fold_online_as_in_local_play() {
    for (what, kmh, yaw, across) in [("head on", [40.0, 40.0], PI, 0.0), ("into a standing car's back", [50.0, 0.0], 0.0, 0.0), ("half over half", [50.0, 50.0], PI, 0.9)] {
        let long = length(&local().1);
        let there = [AT[0] + across, AT[1] + long + AHEAD_M, yaw];
        let facing = yaw.cos();
        let see = |a: (DVec3, f64), b: (DVec3, f64)| (a.0.z - b.0.z + long, a.1 - b.1 * facing);
        let locals = phases(kmh[0] + kmh[1], |later| {
            let (mut cw, mut p) = local();
            let config = p.vehicles[0].spec.config;
            p.spawn_vehicle_with_config(&mut cw, config, DVec3::new(there[0], 0.0, there[1] + later), yaw);
            for _ in 0..60 {
                p.fixed_step(&mut cw, &StepInput::default());
            }
            for (car, v) in p.vehicles.iter().zip(kmh) {
                let v = car.pose(&cw).1 * DVec3::Z * (v / 3.6);
                cw.physics.bodies[car.body].set_linvel(v.as_vec3().to_array().into(), true);
            }
            let mut steps = vec![];
            for _ in 0..180 {
                p.fixed_step(&mut cw, &StepInput::default());
                let of = |k: usize| (p.vehicles[k].datum(&cw), p.vehicles[k].forward_speed(&cw));
                steps.push(see(of(0), of(1)));
            }
            stop(&steps, [0, 1].map(|k| deepest(cw.damage.book.get(PLAYER_KEY | k))))
        });

        let run = |folds: bool| [30, 31, 32].map(|rest| {
            let mut net = Net::new(config(folds, false), &[AT, there], DELAY, true);
            // Local play's other car stands with its brake on.
            net.clients[1].input.handbrake = true;
            net.run(rest);
            net.go(&kmh, |_| {});
            net.run(180);
            net
        });
        let (nets, rigid) = (run(true), run(false));
        let net = &nets[0];
        let steps: Vec<_> = net.way[0].iter().zip(&net.way[1]).map(|(a, b)| see(*a, *b)).collect();
        let cars = [0, 1].map(|k| net.player_car(k));
        println!("{what} at {kmh:?} km/h");
        alike(&stop(&steps, cars.map(|c| deepest(net.server.damage.get(c)))), &locals, 0.03);
        cars.iter().for_each(|c| net.same_records(*c));
        for k in [0, 1] {
            let (c, r) = (&net.clients[k], &rigid[0].clients[k]);
            println!("  player {k}: corrections {:.1?} cm, as a box {:.1?}; {} records, {} bytes ({} of {}); all {} bytes, {}", net.corrections(k), rigid[0].corrections(k), c.records[0], c.records[1], r.records[0], r.records[1], c.bytes, r.bytes);
            no_further_off(k, kmh[0] + kmh[1], &nets, &rigid);
            assert!(net.server.sessions[k].stats.mismatches == 0, "only the crash itself is news to a client");
        }
    }
}

#[test]
fn a_players_car_and_a_traffic_car_fold_online_as_in_local_play() {
    let kmh = 40.0;
    let run = |folds: bool, rest: u32| {
        let mut net = Net::new(config(folds, true), &[AT, [80.0, 45.0, 0.0]], DELAY, true);
        lone_lane(&mut net.server);
        net.run(rest);
        let (id, target) = net.go(&[kmh, 0.0], |server| stopped_car(server, AHEAD_M));
        let mut other = vec![];
        for _ in 0..180 {
            net.run(1);
            // The traffic moves after a tick's contacts: where it was in them is a step back.
            other.push(net.server.npc_contacts.as_ref().unwrap().pose(id).map(|(at, _, v)| (at.z - v * STEP_S, v)));
        }
        (net, id, target, other)
    };
    let (net, id, target, other) = run(true, 30);
    let far = {
        let (mut cw, p) = local();
        (length(&p) + TrafficDriver::spawn(&mut cw, target).car.spec.length) / 2.0
    };
    let locals = phases(kmh, |later| {
        let (mut cw, mut p) = local();
        let mut traffic = TrafficDriver::spawn(&mut cw, target);
        let body = &mut cw.physics.bodies[p.vehicles[0].body];
        let at = body.translation();
        body.set_translation([at.x, at.y, at.z - later as f32].into(), true);
        go(&p, &mut cw, kmh);
        let mut steps = vec![];
        for _ in 0..180 {
            cw.damage.name(&cw.physics, 7, &traffic.car, target.model);
            traffic.drive(&mut cw, &Default::default());
            p.fixed_step(&mut cw, &StepInput::default());
            steps.push((p.vehicles[0].datum(&cw).z - traffic.car.datum(&cw).z + far, p.vehicles[0].forward_speed(&cw) - traffic.car.forward_speed(&cw)));
        }
        stop(&steps, [PLAYER_KEY, 7].map(|k| deepest(cw.damage.book.get(k))))
    });
    let steps: Vec<_> = net.way[0].iter().zip(&other).filter_map(|(a, b)| b.map(|(z, v)| (a.0.z - z + far, a.1 - v))).collect();
    let cars = [net.player_car(0), crate::damage::traffic_car(id)];
    println!("a standing {:?} at {kmh} km/h", target.model);
    let rigid = [30, 31, 32].map(|rest| run(false, rest).0);
    let (c, r) = (&net.clients[0], &rigid[0].clients[0]);
    println!("  corrections {:.1?} cm, as a box {:.1?}; {} records, {} bytes ({} of {})", net.corrections(0), rigid[0].corrections(0), c.records[0], c.records[1], r.records[0], r.records[1]);
    alike(&stop(&steps, cars.map(|c| deepest(net.server.damage.get(c)))), &locals, 0.03);
    cars.iter().for_each(|c| net.same_records(*c));
    assert_eq!(net.clients[1].pred.stats.corrections, 0, "a witness's own car is left alone");
    no_further_off(0, kmh, &[net, run(true, 31).0, run(true, 32).0], &rigid);
}

/// Off, two players' cars take the one impulse they always did, and nothing on the wire tells.
#[test]
fn without_the_switch_two_players_cars_meet_as_before() {
    use eo_net::weather::RoadWeather;
    let there = [AT[0] + 0.4, AT[1] + length(&local().1) + AHEAD_M, PI];
    let mut net = Net::new(config(false, false), &[AT, there], 0, true);
    let mut alone = [AT, there].map(|at| {
        let mut cw = net.server.game.collision_world(1);
        let (player, _) = spawn_configured_player(&mut cw, at[0], at[1], at[2], true, Default::default());
        (cw, player, RoadWeather::new(net.server.sessions[0].accept.weather))
    });
    net.go(&[40.0, 40.0], |_| {});
    for (cw, p, _) in &mut alone {
        go(p, cw, 40.0);
    }
    let mut hits = 0;
    for k in 1..=120 {
        net.run(1);
        for ((cw, p, weather), c) in alone.iter_mut().zip(&net.clients) {
            step_player_in_weather(p, cw, &NetInput::quantize(&StepInput::default(), c.pred.player.yaw), k, weather);
        }
        let [(wa, a, _), (wb, b, _)] = &mut alone;
        hits += u32::from(eo_player::vehicle::resolve_peer_contact_hit(&a.vehicles[0], wa, &b.vehicles[0], wb).is_some());
        for ((cw, p, _), s) in alone.iter().zip(&net.server.sessions) {
            assert_eq!(p.state(cw), s.player.state(&s.cw), "step {k}");
        }
    }
    assert!(hits > 0, "they met");
    let car = net.player_car(0);
    let r = net.record(car);
    assert_eq!(eo_net::car_damage::write(car as u32, r), eo_net::car_damage::write_folding(car as u32, r, 0));
    let accept = |folds: bool| {
        let mut out = vec![];
        proto::Accept { folds, ..net.server.sessions[0].accept.clone() }.write(&mut out);
        out
    };
    assert!(!net.server.sessions[0].accept.folds);
    assert_eq!(accept(true), [&accept(false)[..], &[1]].concat(), "one byte more, and only when they fold");
}
