//! Earth Online's authoritative server (headless, no GPU).
//!
//! One fixed 60 Hz tick:
//!   1. datagrams in (handshakes, inputs, acks) from the I/O thread;
//!   2. every player's controller runs the inputs that arrived, in sequence
//!      (each player has its own Rapier world fed from one shared tile set,
//!      so players step in parallel on the worker pool);
//!   3. the region cells open, close, take their viewers and hand agents
//!      across borders (`regions.rs`), then every region steps (eo-sim's pool);
//!   4. every `TICK_HZ / snapshot_hz` ticks, each client gets a snapshot of
//!      what is near it (interest grid, delta against its acknowledged
//!      baseline, its bandwidth share), built and sent in parallel.
//!
//! Presence (`eo_net::presence`): the server owns the sky clock (hour, its
//! rate and the weather, in every snapshot header, so friends see the same
//! sunset), each player's emote (asked for on the reliable channel, held
//! until the player moves) and fast travel to the landmark viewpoints (a
//! request validated here: a known viewpoint, on foot, not too soon; the
//! server requests the destination ground, then announces a landing tick
//! at least half a second after the request). Joining players get the
//! roster of names; everyone hears of a join and a leave.
//!
//! The player's step is the client's step (`eo_net::game::step_player`):
//! the server runs exactly the inputs the client predicted with, in order,
//! so the two agree; the client's position check after each packet's
//! newest input is compared and a whole-state correction is sent only when
//! they differ (a lost input the server had to stand in for, or a world the
//! client does not have).

pub mod bots;
#[cfg(test)]
mod crash_tests;
mod damage;
mod npc_contact;
pub mod parking;
pub mod predict;
pub mod regions;
pub mod sys;
pub mod tiles;
#[cfg(test)]
mod travel_tests;

use eo_net::auth::{Account, Authenticator, DevTokens};
use eo_net::bits::{ByteReader, PutLe};
use eo_net::conn::Connection;
use eo_net::game::{ArrivalParking, GameWorld, check_of, spawn_configured_player, step_player_in_weather};
use eo_net::presence::{Emote, SkyClock, Viewpoint, flag, pack_anim};
use eo_net::interest::{Grid, Radii};
use eo_net::link::{Conditions, Link};
use eo_net::pool::Pool;
use eo_net::proto::{self, Accept, Challenge, DenyReason, Hello, Kind, MTU, Resume, TravelReply, TravelResult};
use eo_net::snapshot::{self, CLASS_CAR, CLASS_PLAYER, CLASS_PLAYER_CAR, CLASS_WALKER, Correction, Desired, Own, QState, Replicator, SnapHeader, net_id, q_angle, q_pos, q_speed};
use eo_net::wire::{Check, InputPacket, NetInput, write_player_state};
use eo_player::world::CollisionWorld;
use eo_player::{Mode, Player};
use glam::{DQuat, DVec3};
use regions::{Regions, Viewer};
use std::collections::{BTreeMap, HashMap};
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, channel};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub bind: String,
    pub snapshot_hz: u32,
    /// Each client's snapshot bytes per second at most (records past it wait).
    pub budget_bytes_per_s: usize,
    pub radii: Radii,
    pub conditions: Conditions,
    pub streets: bool,
    /// The grade-separated roads the world is loaded with (`--structures`,
    /// `--tunnels`; `load`). The handshake compares a client's against the
    /// loaded world's own (`GameWorld::structures`).
    pub structures: Option<eo_structures::StructureOptions>,
    /// Preview of authoritative contact between a player's vehicle and the traffic fleet.
    pub traffic_contact: bool,
    /// (`--car-damage`) keep each car's crash record and send it to the clients (damage.rs).
    pub car_damage: bool,
    /// (`--crash-crumple`; with `car_damage`) cars fold up against what they hit, and a client
    /// predicts its own car so (eo-player crumple.rs).
    pub crash_crumple: bool,
    pub max_players: usize,
    pub seed: u32,
    /// A dropped player keeps its body this long for a reconnect.
    pub resume_grace_s: f64,
    /// No packet for this long: the client is offline.
    pub timeout_s: f64,
    /// An input missing this long while later ones wait is stood in for.
    pub input_gap_s: f64,
    pub player_threads: usize,
    pub sim_threads: usize,
    pub tile_threads: usize,
    /// Where a player spawns when it gives no hint (the bench spawn on Folsom).
    pub default_spawn: [f64; 3],
    /// The sky clock at start: hour of the day, game hours per real hour,
    /// weather (`presence::weather_code`) and the weather schedule's seed.
    pub hour: f64,
    pub day_rate: f64,
    pub weather: u8,
    pub weather_seed: u32,
    pub weather_physics: bool,
    /// Weather simulation tick at server startup (independent of the sun clock).
    pub weather_start_tick: u32,
    /// Seconds between two fast-travel trips of one player.
    pub travel_cooldown_s: f64,
}

const ARRIVAL_SLOTS: u32 = 12;

impl ServerConfig {
    /// Whether cars fold: they do by the record they leave.
    pub fn folds(&self) -> bool {
        self.car_damage && self.crash_crumple
    }

    fn weather_epoch(&self, sky: SkyClock, tick: u32, seq: u32) -> eo_net::weather::WeatherEpoch {
        let mode = if self.weather_physics { sky.weather } else { 0 };
        eo_net::weather::WeatherEpoch::new(mode, sky.seed, self.weather_start_tick.wrapping_add(tick), seq)
    }
}

impl Default for ServerConfig {
    fn default() -> Self {
        let n = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        Self {
            bind: "127.0.0.1:47800".into(),
            snapshot_hz: 20,
            budget_bytes_per_s: 96_000,
            radii: Radii::default(),
            conditions: Conditions::NONE,
            streets: true,
            structures: None,
            traffic_contact: false,
            car_damage: false,
            crash_crumple: false,
            max_players: 512,
            seed: 1,
            resume_grace_s: 30.0,
            timeout_s: 3.0,
            input_gap_s: 0.25,
            player_threads: (n / 2).max(1),
            sim_threads: (n / 2).max(1),
            tile_threads: 4,
            // eo-app's bench spawn on Folsom near 4th (on the scaled plan, as eo-app's `bench::spawn()`).
            default_spawn: {
                let p = eo_data::groundscale::plan([1539.0, -366.0]);
                [p[0], p[1], 0.0]
            },
            // The game's default hour (eo-render's `DEFAULT_HOUR`), the real day's pace, clear.
            hour: 12.0,
            day_rate: 1.0,
            weather: 0,
            weather_seed: eo_net::weather::default_seed(),
            weather_physics: true,
            weather_start_tick: 0,
            travel_cooldown_s: 5.0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct SessionStats {
    pub inputs_run: u64,
    pub inputs_stood_in: u64,
    pub inputs_late: u64,
    pub corrections_sent: u64,
    pub vehicle_contact_ticks: u64,
    pub traffic_contact_ticks: u64,
    pub mismatches: u64,
    pub snapshots: u64,
    pub deferred: u64,
    /// Bytes on the wire to this client (UDP/IP headers included) in each whole second.
    pub bytes_per_s: Vec<u64>,
    sec_bytes: u64,
    sec_start: Option<Instant>,
    pub step_ns: u64,
    pub entities: usize,
    pub emotes: u64,
    pub arrivals: u64,
    pub travel_refused: u64,
}

/// One player (online, or offline within its grace period).
pub struct Session {
    pub region_visit: Option<eo_net::planet::Visit>,
    pub player_id: u32,
    pub account: Account,
    pub resume_key: u64,
    pub addr: SocketAddr,
    pub connection: u64,
    pub conn: Connection,
    pub online: bool,
    pub offline_since: Option<Instant>,
    pub player: Player,
    pub cw: CollisionWorld,
    pub last_seq: u32,
    pending: BTreeMap<u32, NetInput>,
    last_input: NetInput,
    gap_since: Option<Instant>,
    check: Option<Check>,
    client_applied: u16,
    corr_id: u16,
    correction: Option<Correction>,
    tokens: f64,
    pub rep: Replicator,
    accept: Accept,
    weather: eo_net::weather::RoadWeather,
    pub stats: SessionStats,
    pub pos: DVec3,
    /// Debug/test: teleport the player by this much on the next step (a server-side event the client cannot predict).
    pub nudge: Option<DVec3>,
    /// The newest input packet's timestamp and when it arrived (echoed for ping).
    ping_echo: Option<(u16, Instant)>,
    /// The emote held (shown to everyone), how many have started, and the tick a timed one ends.
    pub emote: Emote,
    emote_count: u8,
    emote_until: Option<u32>,
    /// Reliable messages from the client, handled once a tick.
    inbox: Vec<Vec<u8>>,
    /// A fast-travel trip under way: viewpoint, arrival (x, z, yaw), the tick it lands.
    pub travel: Option<(u16, [f64; 3], u32)>,
    preparing: Option<Destination>,
    bays: Option<Arc<parking::arrival::BayPlan>>,
    last_travel: Option<u32>,
    /// Ticks until which the player entity carries `flag::ARRIVED`.
    arrived_until: u32,
    /// (`--car-damage`) each car's record revision this client was sent (damage.rs).
    damage_sent: HashMap<u32, u16>,
    /// (`--crash-crumple`) the record revision its world knows each of its cars' dents by.
    dents_told: Vec<Option<u16>>,
    /// Steps run in this tick.
    ran: u32,
}

const PLAYER_BLOCK_CARS: u32 = 16;

#[derive(Clone, Copy)]
struct Destination {
    viewpoint: u16,
    at: [f64; 3],
    requested: u32,
}

impl Destination {
    /// A cold destination may take longer than the usual half-second.
    /// The first snapshot after that can carry both the reply and correction.
    fn landing(self, tick: u32) -> u32 {
        let remaining = (proto::TICK_HZ / 2).saturating_sub(tick.wrapping_sub(self.requested));
        tick.wrapping_add(remaining)
    }
}

impl Session {
    fn travelling(&self) -> bool {
        self.preparing.is_some() || self.travel.is_some()
    }

    fn prepare_arrival(&mut self, tick: u32) {
        let Some(destination) = self.preparing else { return };
        let Destination { viewpoint, at, .. } = destination;
        if !self.online {
            self.preparing = None;
            self.bays = None;
            return;
        }
        if let Some(result) = self.travel_blocker() {
            self.preparing = None;
            self.bays = None;
            self.refuse_travel(viewpoint, result);
            return;
        }
        // A preview can warm up the client immediately. The walking space
        // can still be occupied before landing, even on a warm trip.
        if tick == destination.requested {
            self.conn.send_reliable_twice(proto::TravelTarget { viewpoint, arrival: at.map(|v| v as f32) }.write());
        }
        // Keep serving the whole group until both the ground and the parking
        // survey are ready. Never run a cold map query on the acceptance tick.
        if !self.cw.prefetch_arrival(DVec3::new(at[0], 0., at[1]))
            || self.bays.as_ref().is_some_and(|plan| !plan.ready())
        {
            return;
        }
        self.preparing = None;
        let due = destination.landing(tick);
        self.travel = Some((viewpoint, at, due));
    }

    fn travel_blocker(&self) -> Option<TravelResult> {
        if matches!(self.player.mode, Mode::Driving(_)) {
            Some(TravelResult::Driving)
        } else if self.player.lift.is_some() {
            Some(TravelResult::Busy)
        } else {
            None
        }
    }

    fn refuse_travel(&mut self, viewpoint: u16, result: TravelResult) {
        self.stats.travel_refused += 1;
        self.conn.send_reliable(TravelReply { viewpoint, result, arrival: [0.0; 3], tick: 0 }.write());
    }

    fn view_yaw(&self) -> f64 {
        self.player.yaw
    }

    /// Run the inputs that arrived, in sequence (tokens limit a client to real time plus a burst).
    fn run(&mut self, now: Instant, gap_s: f64, tick: u32, weather_tick: u32, sky: SkyClock) {
        let t0 = Instant::now();
        self.tokens = (self.tokens + 1.0).min(30.0);
        let mut ran = 0;
        while self.tokens >= 1.0 {
            let next = self.last_seq.wrapping_add(1);
            let input = if let Some(i) = self.pending.remove(&next) {
                self.gap_since = None;
                i
            } else if !self.pending.is_empty() {
                let since = *self.gap_since.get_or_insert(now);
                if (now - since).as_secs_f64() < gap_s {
                    break;
                }
                // Stand in for the lost input: the last one, without its taps.
                self.gap_since = None;
                self.stats.inputs_stood_in += 1;
                let mut i = self.last_input;
                i.buttons &= !eo_net::wire::button::TAPS;
                i
            } else {
                break;
            };
            if let Some(d) = self.nudge.take() {
                let mut s = self.player.state(&self.cw);
                s.character.position = (DVec3::from_array(s.character.position) + d).to_array();
                for v in s.vehicles.iter_mut() {
                    v.translation = [v.translation[0] + d.x as f32, v.translation[1] + d.y as f32, v.translation[2] + d.z as f32];
                }
                self.player.set_state(&mut self.cw, &s);
            }
            if self.weather.epoch.needs_reanchor(next, weather_tick) {
                self.weather.epoch = eo_net::weather::WeatherEpoch::new(sky.weather, sky.seed, weather_tick, next);
                self.queue_state_correction();
            }
            step_player_in_weather(&mut self.player, &mut self.cw, &input, next, &mut self.weather);
            self.last_seq = next;
            self.last_input = input;
            self.tokens -= 1.0;
            self.stats.inputs_run += 1;
            ran += 1;
            // The client's check for this step: a mismatch earns a correction (once per id).
            if let Some(c) = self.check {
                if c.seq == next && self.client_applied == self.corr_id {
                    let mine = check_of(next, &self.player, &self.cw);
                    let off = (0..3).any(|k| (mine.pos_mm[k] - c.pos_mm[k]).abs() > 2) || mine.driving != c.driving;
                    if off {
                        self.stats.mismatches += 1;
                        self.queue_state_correction();
                    }
                }
            }
            if ran >= 12 {
                break;
            }
        }
        self.ran = ran;
        if ran > 0 {
            self.pos = self.player.position(&self.cw);
            self.cw.pump(self.pos);
        }
        // An emote ends when the player walks off, gets in a car, or its time is up.
        if self.emote != Emote::None && (self.player.ground_speed > 0.6 || matches!(self.player.mode, Mode::Driving(_)) || self.emote_until.is_some_and(|t| tick.wrapping_sub(t) < 0x8000_0000)) {
            self.emote = Emote::None;
            self.emote_until = None;
        }
        self.stats.step_ns = t0.elapsed().as_nanos() as u64;
    }

    /// Land a fast-travel trip: the arrival state (on the ground there, still,
    /// cars in verified spaces or at home), sent as a whole-state correction.
    fn arrive(&mut self, at: [f64; 3], tick: u32, parking: &mut ArrivalParking, map: Option<&eo_props::PropsWorld>) {
        let bays = self.bays.take();
        let s = parking::arrival::land(map.zip(bays.as_deref()), &self.player, &mut self.cw, at, parking);
        self.player.set_state(&mut self.cw, &s);
        self.travel = None;
        self.last_travel = Some(tick);
        self.arrived_until = tick.wrapping_add(30);
        self.emote = Emote::None;
        self.pos = self.player.position(&self.cw);
        self.queue_state_correction();
        self.stats.arrivals += 1;
    }

    fn queue_state_correction(&mut self) {
        self.corr_id = self.corr_id.wrapping_add(1).max(1);
        let mut state = Vec::with_capacity(512);
        write_player_state(&self.player.state(&self.cw), &mut state);
        self.correction = Some(Correction { weather: self.weather.epoch, id: self.corr_id, seq: self.last_seq, state });
        self.stats.corrections_sent += 1;
    }

    fn take_packet(&mut self, p: InputPacket, arrived: Instant) {
        self.ping_echo = Some((p.ping_ms, arrived));
        self.rep.ack(p.ack_snapshot);
        self.client_applied = p.correction_applied;
        if self.client_applied == self.corr_id {
            self.correction = None;
        }
        if let Some(c) = p.check {
            if self.check.is_none_or(|old| c.seq > old.seq) {
                self.check = Some(c);
            }
        }
        for (k, i) in p.inputs.iter().enumerate() {
            let seq = p.first_seq.wrapping_add(k as u32);
            if seq <= self.last_seq {
                continue;
            }
            if self.pending.len() >= 240 {
                self.stats.inputs_late += 1;
                break;
            }
            self.pending.entry(seq).or_insert(*i);
        }
    }

    fn count_bytes(&mut self, n: usize, now: Instant) {
        let start = *self.stats.sec_start.get_or_insert(now);
        if (now - start).as_secs_f64() >= 1.0 {
            self.stats.bytes_per_s.push(self.stats.sec_bytes);
            self.stats.sec_bytes = 0;
            self.stats.sec_start = Some(start + Duration::from_secs(1));
        }
        self.stats.sec_bytes += n as u64;
    }
}

struct Joining {
    vehicle: eo_player::vehicle::VehicleConfig,
    connection: u64,
    addr: SocketAddr,
    account: Account,
    spawn: [f64; 3],
    driving: bool,
    cw: CollisionWorld,
    since: Instant,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TickTiming {
    pub total_ms: f64,
    pub net_in_ms: f64,
    pub players_ms: f64,
    /// Summed over the pool's threads.
    pub players_cpu_ms: f64,
    pub regions_ms: f64,
    pub sim_ms: f64,
    pub sim_cpu_ms: f64,
    pub snapshot_ms: f64,
    pub snapshot_tick: bool,
}

#[derive(Default)]
pub struct ServerStats {
    pub ticks: Vec<TickTiming>,
    pub joined: u64,
    pub resumed: u64,
    pub left: u64,
    pub denied: u64,
    pub packets_in: u64,
    pub bad_packets: u64,
}

pub struct Server {
    planet: bool,
    package: Option<eo_net::planet::Package>,
    pub cfg: ServerConfig,
    pub link: Arc<Link>,
    /// Datagrams from the I/O thread, with when they arrived (ping excludes the wait for a tick).
    rx: Receiver<(Vec<u8>, SocketAddr, Instant)>,
    io_stop: Arc<AtomicBool>,
    io: Option<std::thread::JoinHandle<()>>,
    pub game: Arc<GameWorld>,
    parking_map: Option<Arc<eo_props::PropsWorld>>,
    pub tiles: Arc<tiles::SharedTiles>,
    /// The sky clock as last set, and the tick it was set at.
    sky0: SkyClock,
    sky_tick0: u32,
    /// The landmark viewpoints fast travel may go to, the frame that places
    /// them, and how many have arrived at each (their place on its ring).
    pub viewpoints: Vec<Viewpoint>,
    gf: eo_data::geo::GeoFrame,
    arrivals: Vec<u32>,
    auth: Box<dyn Authenticator>,
    secret: [u64; 2],
    pub sessions: Vec<Session>,
    by_conn: HashMap<u64, usize>,
    joining: Vec<Joining>,
    pub regions: Regions,
    npc_contacts: Option<npc_contact::NpcContacts>,
    /// (`--car-damage`) every car's crash record, by network id (damage.rs).
    pub damage: eo_player::damage::DamageBook,
    /// (`--crash-crumple`) the crashes between two players' cars.
    crashes: eo_player::crumple::Between,
    traffic_weather: eo_net::weather::RoadWeather,
    pool: Pool,
    pub tick: u32,
    next_player: u32,
    grid: Grid,
    pub stats: ServerStats,
    pub started: Instant,
}

fn keyed(secret: [u64; 2], parts: &[u64]) -> u64 {
    // SipHash would be the choice with a crate; this keyed mix is a
    // stateless cookie against blind spoofing, not a cryptographic MAC.
    let mut h = secret[0] ^ 0x243F_6A88_85A3_08D3;
    for &p in parts {
        h ^= p.wrapping_add(secret[1]);
        h = h.rotate_left(29).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        h ^= h >> 31;
    }
    h
}

fn addr_bits(a: &SocketAddr) -> u64 {
    match a {
        SocketAddr::V4(v) => (u32::from(*v.ip()) as u64) << 16 | v.port() as u64,
        SocketAddr::V6(v) => {
            let o = v.ip().octets();
            u64::from_le_bytes(o[..8].try_into().unwrap()) ^ u64::from_le_bytes(o[8..].try_into().unwrap()) ^ v.port() as u64
        }
    }
}

fn random_secret() -> [u64; 2] {
    use std::hash::{BuildHasher, Hasher};
    let s = std::collections::hash_map::RandomState::new();
    let mut a = s.build_hasher();
    a.write_u64(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(7));
    let mut b = s.build_hasher();
    b.write_u64(std::process::id() as u64);
    [a.finish(), b.finish()]
}

/// The live server and predicting clients' test host advance the same clock.
/// A late step retains its deadline. A long interruption resets the clock
/// rather than simulating an unbounded backlog on the next frame.
fn next_tick(previous: Instant, now: Instant) -> Instant {
    let due = previous + Duration::from_secs_f64(1.0 / proto::TICK_HZ as f64);
    if now.saturating_duration_since(due) > Duration::from_millis(250) { now } else { due }
}

fn wait_for_tick(previous: Instant) -> Instant {
    let now = Instant::now();
    let next = next_tick(previous, now);
    if next > now {
        let wait = next - now;
        if wait > Duration::from_micros(1500) {
            std::thread::sleep(wait - Duration::from_micros(1000));
        }
        while Instant::now() < next {
            std::hint::spin_loop();
        }
    }
    next
}

#[test]
fn cold_travel_lands_on_readiness_and_keeps_the_warm_deadline() {
    for start in [0, 1, u32::MAX - 15] {
        let trip = Destination { viewpoint: 0, at: [0.; 3], requested: start };
        let warm = start.wrapping_add(proto::TICK_HZ / 2);
        for elapsed in 0..proto::TICK_HZ / 2 {
            assert_eq!(trip.landing(start.wrapping_add(elapsed)), warm);
        }
        for elapsed in 30..=210 {
            let now = start.wrapping_add(elapsed);
            assert_eq!(trip.landing(now), now);
        }
    }
}

#[test]
fn travel_deadline_survives_a_short_stall_without_skipping_a_step() {
    let start = Instant::now();
    let interval = Duration::from_secs_f64(1. / proto::TICK_HZ as f64);
    let mut clock = start;
    for step in 1..=proto::TICK_HZ / 2 {
        let on_time = start + interval * step;
        clock = next_tick(clock, on_time.max(start + Duration::from_millis(115)));
        assert_eq!(clock, on_time);
    }
    let resume = start + Duration::from_secs(2);
    assert_eq!(next_tick(clock, resume), resume);
}

impl Server {
    pub fn start(cfg: ServerConfig, game: Arc<GameWorld>, source: Arc<eo_sim::native::NativeSource>) -> anyhow::Result<Self> {
        // Load the parking tables before starting any socket or worker threads.
        let parking_map = parking::arrival::load(&game)?.map(Arc::new);
        let link = Arc::new(Link::bind(&cfg.bind, cfg.conditions, cfg.seed as u64 ^ 0x5EED)?);
        let (tx, rx) = channel();
        let io_stop = Arc::new(AtomicBool::new(false));
        let io = {
            let (link, stop) = (link.clone(), io_stop.clone());
            std::thread::Builder::new()
                .name("eo-server-io".into())
                .spawn(move || {
                    let mut buf = vec![0u8; 2048];
                    while !stop.load(Ordering::Relaxed) {
                        if let Some((n, a)) = link.recv(&mut buf) {
                            if tx.send((buf[..n].to_vec(), a, Instant::now())).is_err() {
                                return;
                            }
                        }
                    }
                })?
        };
        let tiles = tiles::SharedTiles::start(game.ground.clone(), game.buildings.clone(), cfg.tile_threads);
        let regions = Regions::new(source, cfg.seed, cfg.sim_threads.saturating_sub(1));
        let npc_contacts = cfg.traffic_contact.then(|| npc_contact::NpcContacts::new(&game, tiles.clone(), &cfg));
        let mut damage = eo_player::damage::DamageBook::default();
        damage.show_as_it_folds(cfg.folds());
        let pool = Pool::new(cfg.player_threads.saturating_sub(1), "eo-server-work");
        let viewpoints = eo_net::presence::viewpoints()?;
        let gf = eo_data::geo::GeoFrame::of_city(&game.city.meta);
        let sky0 = SkyClock { hour: cfg.hour.rem_euclid(24.0), rate: cfg.day_rate.max(0.0), weather: cfg.weather, seed: cfg.weather_seed, epoch: 0 };
        let arrivals = vec![0; viewpoints.len()];
        Ok(Self {
            planet: false,
            package: None,
            sky0,
            sky_tick0: 0,
            viewpoints,
            gf,
            arrivals,
            cfg,
            link,
            rx,
            io_stop,
            io: Some(io),
            game,
            parking_map,
            tiles,
            auth: Box::new(DevTokens),
            secret: random_secret(),
            sessions: vec![],
            by_conn: HashMap::new(),
            joining: vec![],
            regions,
            npc_contacts,
            damage,
            crashes: Default::default(),
            traffic_weather: Default::default(),
            pool,
            tick: 0,
            next_player: 1,
            grid: Grid::default(),
            stats: ServerStats::default(),
            started: Instant::now(),
        })
    }

    /// Replace the development token check with an account system's.
    pub fn enable_planet(&mut self, package: Option<eo_net::planet::Package>) {
        self.planet = true;
        self.package = package;
        for s in &mut self.sessions { s.region_visit = None; }
    }

    pub fn set_authenticator(&mut self, a: Box<dyn Authenticator>) {
        self.auth = a;
    }

    pub fn addr(&self) -> SocketAddr {
        self.link.local_addr()
    }

    pub fn online(&self) -> usize {
        self.sessions.iter().filter(|s| s.online).count()
    }

    pub fn session(&self, player_id: u32) -> Option<&Session> {
        self.sessions.iter().find(|s| s.player_id == player_id)
    }

    pub fn session_mut(&mut self, player_id: u32) -> Option<&mut Session> {
        self.sessions.iter_mut().find(|s| s.player_id == player_id)
    }

    /// The sky clock now (the hour advanced at its rate since it was set).
    pub fn sky(&self) -> SkyClock {
        let secs = self.tick.wrapping_sub(self.sky_tick0) as f64 / proto::TICK_HZ as f64;
        SkyClock { hour: self.sky0.hour_after(secs), ..self.sky0 }
    }

    /// Set the sky clock (an admin or a capture): every client cuts to it.
    pub fn set_sky(&mut self, hour: f64, rate: f64, weather: u8, seed: u32) {
        let weather_changed = weather != self.sky0.weather || (weather == eo_net::presence::WEATHER_SCHEDULE && seed != self.sky0.seed);
        let epoch = self.sky0.epoch.wrapping_add(1);
        self.sky0 = SkyClock { hour: hour.rem_euclid(24.0), rate: rate.max(0.0), weather, seed, epoch };
        self.sky_tick0 = self.tick;
        if !weather_changed || !self.cfg.weather_physics { return; }
        for s in &mut self.sessions {
            s.weather.epoch = self.cfg.weather_epoch(self.sky0, self.tick, s.last_seq);
            s.queue_state_correction();
        }
    }

    /// A viewpoint can fill up before the first player finishes loading.
    /// Keep both promised destinations and the people already there clear.
    fn occupied_spaces(&self, traveller: Option<usize>) -> ArrivalParking {
        let mut occupied = ArrivalParking::default();
        for (i, s) in self.sessions.iter().enumerate() {
            if !s.online {
                continue;
            }
            if Some(i) == traveller {
                occupied.keep_cars_clear(&s.player, &s.cw);
                continue;
            }
            occupied.keep_player_clear(&s.player, &s.cw);
            let reserved = s.preparing.map(|d| d.at).or_else(|| s.travel.map(|(_, at, _)| at));
            if let Some([x, z, _]) = reserved {
                occupied.keep_walk_clear(x, z);
            }
        }
        occupied
    }

    fn next_arrival(&mut self, traveller: usize, viewpoint: usize) -> Option<[f64; 3]> {
        let occupied = self.occupied_spaces(Some(traveller));
        let next = &mut self.arrivals[viewpoint];
        for offset in 0..ARRIVAL_SLOTS {
            let slot = (*next + offset) % ARRIVAL_SLOTS;
            let at = self.viewpoints[viewpoint].arrival(&self.gf, slot);
            if occupied.can_stand(at[0], at[1]) {
                *next = (slot + 1) % ARRIVAL_SLOTS;
                return Some(at);
            }
        }
        None
    }

    /// The commands each client sent since the last tick: emotes, fast travel.
    fn commands(&mut self) {
        let tick = self.tick;
        let cooldown = (self.cfg.travel_cooldown_s * proto::TICK_HZ as f64) as u32;
        for i in 0..self.sessions.len() {
            let inbox = std::mem::take(&mut self.sessions[i].inbox);
            for m in inbox {
                let Some((&k, body)) = m.split_first() else { continue };
                match k {
                    proto::msg::EMOTE => {
                        let s = &mut self.sessions[i];
                        let e = Emote::from_u8(body.first().copied().unwrap_or(0));
                        if matches!(s.player.mode, Mode::Driving(_)) || s.travelling() {
                            continue;
                        }
                        s.emote = e;
                        s.emote_count = s.emote_count.wrapping_add(1) & 0x0F;
                        s.emote_until = (e.seconds() > 0.0).then(|| tick.wrapping_add((e.seconds() * proto::TICK_HZ as f64) as u32));
                        s.stats.emotes += 1;
                    }
                    proto::msg::TRAVEL => {
                        let vi = body.get(..2).map(|b| u16::from_le_bytes([b[0], b[1]])).unwrap_or(u16::MAX);
                        let s = &self.sessions[i];
                        let result = if vi as usize >= self.viewpoints.len() {
                            TravelResult::Unknown
                        } else if let Some(reason) = s.travel_blocker() {
                            reason
                        } else if s.travelling() {
                            TravelResult::Busy
                        } else if s.last_travel.is_some_and(|t| tick.wrapping_sub(t) < cooldown) {
                            TravelResult::Cooldown
                        } else {
                            TravelResult::Accepted
                        };
                        if result == TravelResult::Accepted {
                            let Some(at) = self.next_arrival(i, vi as usize) else {
                                self.sessions[i].refuse_travel(vi, TravelResult::Busy);
                                continue;
                            };
                            let s = &mut self.sessions[i];
                            s.preparing = Some(Destination { viewpoint: vi, at, requested: tick });
                            s.bays = self.parking_map.as_ref().map(|map| self.tiles.request_bays(map, at));
                            s.emote = Emote::None;
                        } else {
                            self.sessions[i].refuse_travel(vi, result);
                        }
                    }
                    _ => {}
                }
            }
            self.sessions[i].prepare_arrival(tick);
        }
    }

    /// All sessions about to land share one set of occupied spaces. Reserve
    /// their choices in session order before parallel prediction resumes.
    fn land_trips(&mut self) {
        let tick = self.tick;
        let due = |s: &Session| {
            s.online && s.travel.is_some_and(|(_, _, t)| tick.wrapping_sub(t) < 0x8000_0000)
        };
        if !self.sessions.iter().any(due) { return; }

        // A walker or a car may have crossed the reserved spot since the
        // request. Send exactly one final answer and never relocate a player
        // on a refusal. A refused session still occupies its current space.
        for i in 0..self.sessions.len() {
            let s = &self.sessions[i];
            if !due(s) { continue; }
            let (viewpoint, [x, z, _], _) = s.travel.unwrap();
            let blocked = s.travel_blocker().or_else(|| {
                (!self.occupied_spaces(Some(i)).can_stand(x, z)).then_some(TravelResult::Busy)
            });
            if let Some(reason) = blocked {
                let s = &mut self.sessions[i];
                s.travel = None;
                s.bays = None;
                s.refuse_travel(viewpoint, reason);
            }
        }
        let mut parking = ArrivalParking::default();
        // Reserve every original car before the first move. Someone due
        // in this very tick may need to leave their car where it is.
        for s in self.sessions.iter().filter(|s| s.online) {
            parking.keep_player_clear(&s.player, &s.cw);
            if let Some(viewpoint) = s.preparing.map(|d| d.viewpoint).or_else(|| s.travel.map(|t| t.0)) {
                for k in 0..ARRIVAL_SLOTS {
                    let [x, z, _] = self.viewpoints[viewpoint as usize].arrival(&self.gf, k);
                    parking.keep_walk_clear(x, z);
                }
            }
        }
        for s in self.sessions.iter_mut().filter(|s| due(s)) {
            let (viewpoint, at, _) = s.travel.unwrap();
            s.conn.send_before_payload(TravelReply {
                result: TravelResult::Accepted, viewpoint, arrival: at.map(|v| v as f32), tick,
            }.write());
            s.arrive(at, tick, &mut parking, self.parking_map.as_deref());
        }
    }

    /// Broad phase on the server tick, after every session has consumed its inputs.
    /// Clients receive the resulting velocities through the existing correction channel.
    fn vehicle_contacts(&mut self) {
        let folds = self.cfg.folds();
        if folds {
            self.crashes.begin();
        }
        if self.sessions.len() < 2 {
            return;
        }
        struct Chassis {
            session: usize,
            index: usize,
            centre: DVec3,
            radius: f64,
            driven: bool,
        }
        let mut cars = Vec::new();
        for (session, s) in self.sessions.iter().enumerate().filter(|(_, s)| s.online) {
            for (index, car) in s.player.vehicles.iter().enumerate() {
                let body = &s.cw.physics.bodies[car.body];
                if !body.is_enabled() { continue; }
                let size = car.spec.length.hypot(car.spec.width).hypot(car.spec.height);
                let motion = f64::from(body.linvel().length()) * eo_player::tuning::FIXED_STEP_S;
                cars.push(Chassis {
                    session,
                    index,
                    centre: car.pose(&s.cw).0,
                    radius: 0.5 * size + motion,
                    driven: s.player.mode == Mode::Driving(index),
                });
            }
        }
        let left = |c: &Chassis| c.centre.x - c.radius;
        cars.sort_by(|a, b| left(a).total_cmp(&left(b))
            .then_with(|| (a.session, a.index).cmp(&(b.session, b.index))));
        let mut changed = Vec::new();
        for (n, car) in cars.iter().enumerate() {
            for other in &cars[n + 1..] {
                if left(other) > car.centre.x + car.radius { break; }
                if car.session == other.session || !(car.driven || other.driven) { continue; }
                if car.centre.distance_squared(other.centre) > (car.radius + other.radius).powi(2) { continue; }
                let (a, b) = if car.session < other.session { (car, other) } else { (other, car) };
                let (first, second) = self.sessions.split_at_mut(b.session);
                let (sa, sb) = (&mut first[a.session], &mut second[0]);
                let hit = if folds {
                    damage::side(sa, a.index).zip(damage::side(sb, b.index)).and_then(|(a, b)| self.crashes.meet(a, b))
                } else {
                    eo_player::vehicle::resolve_peer_contact_hit(
                        &sa.player.vehicles[a.index], &mut sa.cw,
                        &sb.player.vehicles[b.index], &mut sb.cw,
                    )
                };
                if let Some(hit) = hit {
                    changed.extend([a.session, b.session]);
                    if self.cfg.car_damage {
                        damage::feed_players(&mut self.damage, self.tick, (sa, a.index), (sb, b.index), &hit);
                    }
                }
            }
        }
        changed.sort_unstable();
        changed.dedup();
        for i in changed {
            let s = &mut self.sessions[i];
            s.stats.vehicle_contact_ticks += 1;
            s.queue_state_correction();
        }
    }

    /// Run ticks at 60 Hz until `stop` (sleeping between them).
    pub fn run(&mut self, stop: &AtomicBool) {
        let mut next = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            self.tick();
            next = wait_for_tick(next);
        }
    }

    pub fn tick(&mut self) -> TickTiming {
        let t0 = Instant::now();
        while let Ok((d, a, at)) = self.rx.try_recv() {
            self.stats.packets_in += 1;
            self.handle(&d, a, at);
        }
        self.pump_joining();
        self.commands();
        self.land_trips();
        if self.cfg.folds() {
            damage::tell(&self.damage, &mut self.sessions);
        }
        let t1 = Instant::now();
        let gap = self.cfg.input_gap_s;
        let weather_tick = self.cfg.weather_start_tick.wrapping_add(self.tick);
        let sky = self.sky0;
        let tick = self.tick;
        // Players step on the pool; a network tile waiting to be admitted is
        // admitted beside them on its own thread (they share nothing).
        let pending = self.regions.take_build();
        let (pool, sessions, regions) = (&self.pool, &mut self.sessions, &mut self.regions);
        let step_players = |sessions: &mut Vec<Session>| {
            pool.for_each_mut(sessions, |_, s| {
                if s.online {
                    s.run(t1, gap, tick, weather_tick, sky);
                }
            })
        };
        match pending {
            Some(p) => std::thread::scope(|sc| {
                sc.spawn(move || regions.apply_build(p));
                step_players(sessions);
            }),
            None => step_players(sessions),
        }
        self.vehicle_contacts();
        if self.cfg.car_damage {
            damage::collect(&mut self.damage, &mut self.sessions, tick);
        }
        let players_cpu: u64 = self.sessions.iter().map(|s| if s.online { s.stats.step_ns } else { 0 }).sum();
        let t2 = Instant::now();
        let viewers: Vec<Viewer> = self.sessions.iter().map(|s| Viewer { player: s.player_id, x: s.pos.x, z: s.pos.z, yaw: s.view_yaw() }).collect();
        self.regions.update(&viewers);
        if self.planet {
            for s in self.sessions.iter_mut().filter(|s| s.online) {
                if let Some(p) = eo_data::planet::GeoPos::from_game(&self.gf, s.pos.to_array(), Some(&self.game.elevation), 0.) {
                    let v = eo_net::planet::Visit::at(tick, s.player_id, p, self.package.as_ref());
                    if s.region_visit.is_none_or(|old| old.cell != v.cell) {
                        s.conn.send_reliable(v.write());
                        s.region_visit = Some(v);
                    }
                }
            }
        }
        if let Some(contacts) = &mut self.npc_contacts {
            self.traffic_weather.epoch = self.cfg.weather_epoch(sky, tick, tick);
            let weather = self.traffic_weather.at(tick);
            let book = self.cfg.car_damage.then_some(&mut self.damage);
            contacts.step(&self.game, &mut self.sessions, &mut self.regions, &weather, book, tick);
        }
        if self.cfg.car_damage {
            self.damage.settle(tick);
        }
        let t3 = Instant::now();
        self.regions.step();
        let t4 = Instant::now();
        let div = (proto::TICK_HZ / self.cfg.snapshot_hz.max(1)).max(1);
        // A landing replaces the predicted world. Deliver the correction
        // immediately to that player, keeping every other client on cadence.
        let regular = self.tick % div == 0;
        let snap = regular || self.sessions.iter().any(|s| s.online && s.last_travel == Some(self.tick));
        if snap {
            self.replicate(regular);
        }
        let t5 = Instant::now();
        self.expire();
        if self.tick % 600 == 0 {
            self.tiles.evict(60.0);
        }
        self.tick = self.tick.wrapping_add(1);
        let ms = |a: Instant, b: Instant| (b - a).as_secs_f64() * 1e3;
        let t = TickTiming {
            total_ms: ms(t0, Instant::now()),
            net_in_ms: ms(t0, t1),
            players_ms: ms(t1, t2),
            players_cpu_ms: players_cpu as f64 / 1e6,
            regions_ms: ms(t2, t3),
            sim_ms: ms(t3, t4),
            sim_cpu_ms: self.regions.stats.step_cpu_ms,
            snapshot_ms: ms(t4, t5),
            snapshot_tick: snap,
        };
        if self.stats.ticks.len() < 1 << 20 {
            self.stats.ticks.push(t);
        }
        t
    }

    fn expire(&mut self) {
        let now = Instant::now();
        for s in self.sessions.iter_mut() {
            if s.online && (now - s.conn.last_recv).as_secs_f64() > self.cfg.timeout_s {
                s.online = false;
                s.offline_since = Some(now);
            }
        }
        let grace = self.cfg.resume_grace_s;
        let before = self.sessions.len();
        let gone: Vec<u32> = self.sessions.iter().filter(|s| !(s.online || s.offline_since.is_none_or(|t| (now - t).as_secs_f64() < grace))).map(|s| s.player_id).collect();
        self.sessions.retain(|s| s.online || s.offline_since.is_none_or(|t| (now - t).as_secs_f64() < grace));
        for id in &gone {
            for s in self.sessions.iter_mut().filter(|s| s.online) {
                s.conn.send_reliable(proto::roster_left(*id));
            }
        }
        if self.sessions.len() != before {
            self.stats.left += (before - self.sessions.len()) as u64;
            self.reindex();
        }
    }

    fn reindex(&mut self) {
        self.by_conn = self.sessions.iter().enumerate().filter(|(_, s)| s.online).map(|(i, s)| (s.connection, i)).collect();
    }

    fn handle(&mut self, data: &[u8], addr: SocketAddr, arrived: Instant) {
        let Some((kind, mut r)) = proto::peek(data) else {
            self.stats.bad_packets += 1;
            return;
        };
        match kind {
            Kind::Request => {
                if data.len() < proto::REQUEST_PAD {
                    return;
                }
                let Ok(h) = Hello::read(Kind::Request, &mut r) else { return };
                let mut out = Vec::with_capacity(40);
                if h.version != proto::PROTOCOL_VERSION {
                    proto::write_deny(h.client_salt, DenyReason::Version, &mut out);
                } else if h.ground != proto::ground_scale_ppm() {
                    // a client on another ground plan would desync.
                    proto::write_deny(h.client_salt, DenyReason::World, &mut out);
                    self.stats.denied += 1;
                } else if h.structures != proto::structures_code(self.game.structures) {
                    // a client with other grade-separated roads collides and drives on another world.
                    proto::write_deny_structures(h.client_salt, proto::structures_code(self.game.structures), &mut out);
                    self.stats.denied += 1;
                } else {
                    let server_salt = keyed(self.secret, &[addr_bits(&addr), h.client_salt, 1]) | 1;
                    let cookie = keyed(self.secret, &[addr_bits(&addr), h.client_salt, server_salt, 2]);
                    Challenge { client_salt: h.client_salt, server_salt, cookie }.write(&mut out);
                }
                self.link.send(&out, addr);
            }
            Kind::Response => {
                if data.len() < proto::REQUEST_PAD {
                    return;
                }
                let Ok(h) = Hello::read(Kind::Response, &mut r) else { return };
                if h.version != proto::PROTOCOL_VERSION || h.ground != proto::ground_scale_ppm() || h.structures != proto::structures_code(self.game.structures) {
                    return; // refused at its request
                }
                if h.cookie != keyed(self.secret, &[addr_bits(&addr), h.client_salt, h.server_salt, 2]) || h.server_salt != keyed(self.secret, &[addr_bits(&addr), h.client_salt, 1]) | 1 {
                    return;
                }
                let connection = h.client_salt ^ h.server_salt;
                if let Some(&i) = self.by_conn.get(&connection) {
                    let mut out = vec![];
                    self.sessions[i].accept.write(&mut out);
                    self.link.send(&out, addr);
                    return;
                }
                if self.joining.iter().any(|j| j.connection == connection) {
                    return;
                }
                let account = match self.auth.validate(&h.token) {
                    Ok(a) => a,
                    Err(_) => {
                        let mut out = vec![];
                        proto::write_deny(h.client_salt, DenyReason::Token, &mut out);
                        self.link.send(&out, addr);
                        self.stats.denied += 1;
                        return;
                    }
                };
                if let Some(rs) = h.resume {
                    if self.resume(rs, &account, connection, addr) {
                        return;
                    }
                }
                if self.sessions.len() + self.joining.len() >= self.cfg.max_players {
                    let mut out = vec![];
                    proto::write_deny(h.client_salt, DenyReason::Full, &mut out);
                    self.link.send(&out, addr);
                    return;
                }
                let (spawn, driving) = match h.spawn {
                    Some(s) if s.x.is_finite() && s.z.is_finite() && s.x.abs() < 20_000.0 && s.z.abs() < 20_000.0 => ([s.x as f64, s.z as f64, s.yaw as f64], s.driving),
                    _ => (self.cfg.default_spawn, false),
                };
                let cw = self.game.server_collision_world(self.tiles.clone());
                self.joining.push(Joining { vehicle: h.vehicle, connection, addr, account, spawn, driving, cw, since: Instant::now() });
            }
            Kind::Input | Kind::KeepAlive | Kind::Disconnect => {
                let Ok(connection) = r.u64() else { return };
                let Some(&i) = self.by_conn.get(&connection) else { return };
                let s = &mut self.sessions[i];
                if s.addr != addr {
                    return;
                }
                let Ok(Some((_, msgs))) = s.conn.receive(&mut r) else { return };
                if s.inbox.len() + msgs.len() <= 64 {
                    s.inbox.extend(msgs);
                }
                match kind {
                    Kind::Input => {
                        if let Ok(p) = InputPacket::read(r.rest()) {
                            s.take_packet(p, arrived);
                        }
                    }
                    Kind::Disconnect => {
                        s.online = false;
                        s.offline_since = Some(Instant::now() - Duration::from_secs_f64(self.cfg.resume_grace_s));
                        self.reindex();
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    fn resume(&mut self, rs: Resume, account: &Account, connection: u64, addr: SocketAddr) -> bool {
        let Some(i) = self.sessions.iter().position(|s| s.player_id == rs.player_id && s.resume_key == rs.key && s.account.id == account.id) else { return false };
        let s = &mut self.sessions[i];
        s.addr = addr;
        s.connection = connection;
        s.conn = Connection::new();
        s.online = true;
        s.region_visit = None;
        s.offline_since = None;
        s.rep.reset();
        s.damage_sent.clear();
        s.pending.clear();
        s.inbox.clear();
        s.preparing = None;
        s.travel = None;
        s.bays = None;
        s.check = None;
        s.correction = None;
        s.client_applied = 0;
        s.corr_id = 0;
        s.gap_since = None;
        let mut state = Vec::with_capacity(512);
        write_player_state(&s.player.state(&s.cw), &mut state);
        s.weather.epoch = self.cfg.weather_epoch(self.sky0, self.tick, s.last_seq);
        s.accept = Accept { weather: s.weather.epoch, connection, input_seq: s.last_seq, state, resumed: true, server_tick: self.tick, ..s.accept.clone() };
        let mut out = vec![];
        s.accept.write(&mut out);
        self.link.send(&out, addr);
        self.stats.resumed += 1;
        self.reindex();
        true
    }

    /// Joining players whose collision tiles are in: spawn and accept.
    fn pump_joining(&mut self) {
        let mut ready = vec![];
        for (k, j) in self.joining.iter_mut().enumerate() {
            let c = DVec3::new(j.spawn[0], 0.0, j.spawn[1]);
            j.cw.pump(c);
            // Every tile the spawn's blocking load wants (so spawning never waits on a cook).
            let all = j.cw.tiles_ready(c, eo_player::world::LOAD_RADIUS_M);
            if (all || j.since.elapsed().as_secs_f64() > 10.0) && ready.len() < 2 {
                ready.push(k); // at most two spawns a tick
            }
        }
        for k in ready.into_iter().rev() {
            let mut j = self.joining.swap_remove(k);
            j.cw.damage.set_mode(damage::mode(self.cfg.car_damage));
            j.cw.damage.crumple.force = Some(self.cfg.folds());
            j.cw.damage.crumple.late = if self.cfg.folds() { eo_net::game::DENTS_LATE_STEPS } else { 0 };
            let (mut player, mut cars) = spawn_configured_player(&mut j.cw, j.spawn[0], j.spawn[1], j.spawn[2], j.driving, j.vehicle);
            if !j.driving {
                let mut occupied = self.occupied_spaces(None);
                for other in &self.joining {
                    occupied.keep_walk_clear(other.spawn[0], other.spawn[1]);
                }
                parking::arrival::starter(self.parking_map.as_deref(), &mut player, &mut j.cw, &mut cars, &mut occupied);
            }
            let player_id = self.next_player;
            self.next_player += 1;
            let resume_key = keyed(self.secret, &[player_id as u64, j.connection, 3]);
            let mut state = Vec::with_capacity(512);
            write_player_state(&player.state(&j.cw), &mut state);
            let weather = self.cfg.weather_epoch(self.sky0, self.tick, 0);
            let accept = Accept { weather, connection: j.connection, player_id, resume_key, tick_hz: proto::TICK_HZ as u8, snapshot_hz: self.cfg.snapshot_hz as u8, server_tick: self.tick, input_seq: 0, state, car_spawns: cars, resumed: false, folds: self.cfg.folds() };
            let mut out = vec![];
            accept.write(&mut out);
            self.link.send(&out, j.addr);
            let pos = player.position(&j.cw);
            let mut conn = Connection::new();
            // The roster: this player first (its own name), then everyone already in; and they hear of it.
            conn.send_reliable(proto::roster_joined(player_id, &j.account.display_name));
            for o in self.sessions.iter_mut().filter(|o| o.online) {
                conn.send_reliable(proto::roster_joined(o.player_id, &o.account.display_name));
                o.conn.send_reliable(proto::roster_joined(player_id, &j.account.display_name));
            }
            self.sessions.push(Session {
                region_visit: None,
                player_id,
                account: j.account,
                resume_key,
                addr: j.addr,
                connection: j.connection,
                conn,
                online: true,
                offline_since: None,
                player,
                cw: j.cw,
                last_seq: 0,
                pending: BTreeMap::new(),
                last_input: NetInput::default(),
                gap_since: None,
                check: None,
                client_applied: 0,
                corr_id: 0,
                correction: None,
                tokens: 10.0,
                rep: Replicator::new(),
                weather: eo_net::weather::RoadWeather::new(weather),
                accept,
                stats: SessionStats::default(),
                pos,
                nudge: None,
                ping_echo: None,
                emote: Emote::None,
                emote_count: 0,
                emote_until: None,
                inbox: vec![],
                travel: None,
                preparing: None,
            bays: None,
                last_travel: None,
                arrived_until: 0,
                damage_sent: HashMap::new(),
                dents_told: vec![],
                ran: 0,
            });
            self.stats.joined += 1;
            self.reindex();
        }
    }

    /// Regular snapshots go to every online client. Between them only a
    /// player who just landed needs a new view and state correction.
    fn replicate(&mut self, regular: bool) {
        let mut ents: Vec<(u32, QState)> = Vec::with_capacity(4096);
        for r in &self.regions.world.regions {
            let [ox, oz] = r.out.origin;
            for a in &r.out.vehicles {
                let mut state = QState {
                    x: q_pos(ox + a.pos[0] as f64),
                    y: q_pos(a.vehicle_surface_y().unwrap_or(0.0)),
                    z: q_pos(oz + a.pos[2] as f64),
                    yaw: q_angle(a.heading as f64),
                    speed: q_speed(a.speed as f64),
                    anim: ((a.anim as f64).rem_euclid(16.0) * 16.0) as u8,
                    kind: a.kind as u8,
                    flags: a.flags,
                    ..Default::default()
                };
                if let Some((datum, rotation, speed)) = self.npc_contacts.as_ref().and_then(|contacts| contacts.pose(a.id)) {
                    (state.x, state.y, state.z) = (q_pos(datum.x), q_pos(datum.y), q_pos(datum.z));
                    let (yaw, pitch, roll) = ypr(rotation);
                    state.yaw = q_angle(yaw);
                    state.tilt = u32::from(q_angle(pitch)) | u32::from(q_angle(roll)) << 16;
                    state.speed = q_speed(speed);
                    state.flags |= snapshot::TRAFFIC_PHYSICAL | eo_sim::output::FLAG_SURFACE_Y;
                }
                ents.push((net_id(CLASS_CAR, a.id), state));
            }
            for a in &r.out.walkers {
                ents.push((
                    net_id(CLASS_WALKER, a.id),
                    QState {
                        x: q_pos(ox + a.pos[0] as f64),
                        y: 0,
                        z: q_pos(oz + a.pos[2] as f64),
                        yaw: q_angle(a.heading as f64),
                        speed: q_speed(a.speed as f64),
                        anim: ((a.anim as f64).rem_euclid(std::f64::consts::TAU) / std::f64::consts::TAU * 256.0) as u8,
                        kind: a.kind as u8,
                        flags: a.flags,
                        ..Default::default()
                    },
                ));
            }
        }
        for s in &self.sessions {
            player_entities(s, self.tick, &mut ents);
        }
        self.grid.rebuild(self.regions.zone, ents);
        let tick = self.tick;
        let sim_time = self.regions.world.time;
        let sky = self.sky();
        let budget = self.cfg.budget_bytes_per_s / self.cfg.snapshot_hz.max(1) as usize;
        let (grid, radii, link, book) = (&self.grid, self.cfg.radii, &self.link, &self.damage);
        let scratch: Mutex<Vec<Vec<Desired>>> = Mutex::new(vec![]);
        self.pool.for_each_mut(&mut self.sessions, |_, s| {
            if !s.online || (!regular && s.last_travel != Some(tick)) {
                return;
            }
            let mut desired = scratch.lock().unwrap().pop().unwrap_or_default();
            let you = net_id(CLASS_PLAYER, s.player_id);
            grid.query(s.pos.x, s.pos.z, &radii, |id| s.rep.holds(id), &mut desired, Some(you));
            let own = Own { ack_input: s.last_seq, check: check_of(s.last_seq, &s.player, &s.cw) };
            // Never send a new position ahead of the ordered confirmation.
            // The rest of the snapshot still reaches a player who is loading.
            let correction = if s.client_applied != s.corr_id && s.conn.payload_ready() {
                s.correction.clone()
            } else {
                None
            };
            let (echo_ms, hold_ms) = s.ping_echo.map(|(e, at)| (e, at.elapsed().as_millis().min(65535) as u16)).unwrap_or((0, 0));
            let header = SnapHeader { tick, sim_time, own, correction, you, echo_ms, hold_ms, sky, ..Default::default() };
            let (body, st) = s.rep.build(header, &desired, budget);
            scratch.lock().unwrap().push(desired);
            // (`--car-damage`) the records of the cars it now holds, on this snapshot's packets.
            damage::send(book, s);
            s.stats.snapshots += 1;
            s.stats.deferred += st.deferred as u64;
            s.stats.entities = st.entities;
            let room = MTU - 40;
            let count = body.len().div_ceil(room).max(1);
            let now = Instant::now();
            for (k, chunk) in body.chunks(room).enumerate() {
                let mut out = Vec::with_capacity(chunk.len() + 48);
                proto::begin_connected(Kind::Snapshot, s.connection, &mut out);
                s.conn.begin_packet(&mut out);
                out.put_u32(st.seq);
                out.put_u8(k as u8);
                out.put_u8(count as u8);
                out.extend_from_slice(chunk);
                s.count_bytes(out.len() + eo_net::link::UDP_IP_OVERHEAD as usize, now);
                link.send(&out, s.addr);
            }
        });
    }
}

/// A player's body and cars as entities.
/// A player's body and car paint (the entity's `kind`): from the account,
/// so a player keeps the same body every session and every client draws
/// the same one (not from the session's player id, which depends on the
/// order of joining).
pub fn look_of(a: &eo_net::auth::Account) -> u8 {
    (a.id % 251) as u8
}

fn player_entities(s: &Session, tick: u32, ents: &mut Vec<(u32, QState)>) {
    let p = &s.player;
    let driving = matches!(p.mode, Mode::Driving(_));
    let feet = p.character.feet();
    let mut more = 0u16;
    if p.ground_speed > eo_player::tuning::speed::WALK_MPS * 1.5 {
        more |= flag::SPRINT;
    }
    if !p.character.grounded && !driving {
        more |= flag::AIRBORNE;
    }
    if s.arrived_until.wrapping_sub(tick) < 0x8000_0000 && s.arrived_until != tick {
        more |= flag::ARRIVED;
    }
    ents.push((
        net_id(CLASS_PLAYER, s.player_id),
        QState {
            x: q_pos(feet.x),
            y: q_pos(feet.y),
            z: q_pos(feet.z),
            yaw: q_angle(p.facing_yaw),
            speed: q_speed(p.ground_speed),
            kind: look_of(&s.account),
            flags: driving as u16 | (p.character.crouched as u16) << 1 | (!s.online as u16) << 2 | more,
            anim: pack_anim(s.emote, s.emote_count),
            ..Default::default()
        },
    ));
    for (k, v) in p.vehicles.iter().enumerate().take(PLAYER_BLOCK_CARS as usize) {
        let (_, rot) = v.pose(&s.cw);
        let d = v.datum(&s.cw);
        let (yaw, pitch, roll) = ypr(rot);
        let steer = v.controller.wheels().first().map(|w| w.steering as f64).unwrap_or(0.0);
        let braking = v.controls.brake > 0.0 || v.controls.handbrake;
        let driven = p.mode == Mode::Driving(k);
        ents.push((
            net_id(CLASS_PLAYER_CAR, s.player_id * PLAYER_BLOCK_CARS + k as u32),
            QState {
                x: q_pos(d.x),
                y: q_pos(d.y),
                z: q_pos(d.z),
                yaw: q_angle(yaw),
                tilt: q_angle(pitch) as u32 | (q_angle(roll) as u32) << 16,
                speed: q_speed(v.forward_speed(&s.cw)),
                kind: look_of(&s.account),
                flags: braking as u16 | (driven as u16) << 1 | (v.spec.config.model as u16) << 2,
                steer: (steer / 0.6 * 127.0).round().clamp(-127.0, 127.0) as i8,
                ..Default::default()
            },
        ));
    }
}

/// Yaw (about y), pitch (about x), roll (about z) of a rotation, intrinsic Y-X-Z
/// (`compose_ypr` inverts it).
pub fn ypr(r: DQuat) -> (f64, f64, f64) {
    let f = r * DVec3::Z;
    let yaw = f.x.atan2(f.z);
    let pitch = (-f.y).clamp(-1.0, 1.0).asin();
    let q0 = DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(pitch);
    let u = q0.inverse() * (r * DVec3::Y);
    let roll = (-u.x).atan2(u.y);
    (yaw, pitch, roll)
}

pub fn compose_ypr(yaw: f64, pitch: f64, roll: f64) -> DQuat {
    DQuat::from_rotation_y(yaw) * DQuat::from_rotation_x(pitch) * DQuat::from_rotation_z(roll)
}

/// Snapshot class helpers for tools.
pub fn class_name(id: u32) -> &'static str {
    match snapshot::class_of(id) {
        CLASS_CAR => "car",
        CLASS_WALKER => "walker",
        CLASS_PLAYER => "player",
        _ => "player car",
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.io_stop.store(true, Ordering::Relaxed);
        if let Some(t) = self.io.take() {
            let _ = t.join();
        }
    }
}

/// Load what a server needs (the city physics world and the simulation source).
pub fn load(streets: bool) -> anyhow::Result<(Arc<GameWorld>, Arc<eo_sim::native::NativeSource>)> {
    load_with(streets, None)
}

/// As `load`, with the grade-separated roads (`ServerConfig::structures`) in
/// the world; the simulation's lanes then take their levels from them
/// (`GameWorld::way_levels`, as eo-app's own sim and `--connect local`
/// server do), so the cars on a deck are on its level. Without them the
/// table is empty and the source is as `load`'s.
pub fn load_with(streets: bool, structures: Option<eo_structures::StructureOptions>) -> anyhow::Result<(Arc<GameWorld>, Arc<eo_sim::native::NativeSource>)> {
    load_with_traffic_plan(streets, structures, false, false)
}

/// Load the server world with optional paved traffic geometry.
pub fn load_with_traffic_plan(
    streets: bool,
    structures: Option<eo_structures::StructureOptions>,
    traffic_street_plan: bool,
    traffic_passing: bool,
) -> anyhow::Result<(Arc<GameWorld>, Arc<eo_sim::native::NativeSource>)> {
    let paths = eo_data::DataPaths::discover()?;
    let (g, s) = std::thread::scope(|sc| {
        let p2 = paths.clone();
        let src = sc.spawn(move || eo_sim::native::load(&p2));
        let g = GameWorld::load_with(&paths, streets, structures);
        (g, src.join().expect("simulation source thread"))
    });
    let g = g?;
    let mut s = s?.with_levels(g.way_levels());
    if traffic_street_plan {
        s = s.with_traffic_plan(g.ground.traffic_plan()).with_passing(traffic_passing);
        if let Some(decks) = &g.decks {
            s = s.with_deck_surfaces(decks.traffic_surfaces());
        }
    }
    Ok((Arc::new(g), Arc::new(configure_traffic_previews(s)?)))
}

/// Apply the same traffic preview switches to the standalone and embedded simulations.
pub fn configure_traffic_previews(source: eo_sim::native::NativeSource) -> anyhow::Result<eo_sim::native::NativeSource> {
    let bend_braking = std::env::args_os()
        .filter(|arg| arg == "--traffic-bend-braking" || arg == "--no-traffic-bend-braking")
        .last().is_some_and(|arg| arg == "--traffic-bend-braking");
    configure_model_footprints(source.with_bend_braking(bend_braking))
}

/// Opt-in cooked chassis dimensions for the local and dedicated servers.
pub fn configure_model_footprints(source: eo_sim::native::NativeSource) -> anyhow::Result<eo_sim::native::NativeSource> {
    if std::env::args_os().any(|a| a == "--no-traffic-model-footprints") {
        return Ok(source);
    }
    let Some(path) = std::env::var_os("EO_TRAFFIC_MODEL_FOOTPRINTS").filter(|p| !p.is_empty()) else {
        return Ok(source);
    };
    let report = eo_sim::vehicle_catalogue::ScaleReport::load(std::path::Path::new(&path))?;
    report.require_vehicle_scale(eo_data::groundscale::vehicles() as f32)?;
    Ok(source.with_model_footprints(Arc::new(report)))
}

/// Make the reader for a packet (tests).
pub fn reader(data: &[u8]) -> ByteReader<'_> {
    ByteReader::new(data)
}
