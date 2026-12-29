//! Installed asset appearances driven by the native client feed and real UDP snapshots.

use super::{LocalServer, parse, push_online_walker};
use eo_agents::feed::{Feeder, Ground};
use eo_agents::library::Library;
use eo_agents::PortraitHair;
use eo_net::client::{ClientConfig, Event, NetClient, Phase};
use eo_net::game::GameWorld;
use eo_net::proto::SpawnHint;
use eo_net::snapshot::{
    CLASS_PLAYER, CLASS_WALKER, Decoded, Desired, QState, Replicator, SnapHeader, Store, class_of,
    interpolate, net_id, show,
};
use eo_server::ServerConfig;
use eo_sim::native::NativeSource;
use eo_sim::output::{AgentBuffer, AgentInstance, KIND_WALKER_BASE};
use eo_sim::world::Frame;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const RESIDENT_SEED: u32 = 17;
const MIN_COMMON: usize = 10;
const TICKS_TO_COMPARE: usize = 20;

fn wait_for<T>(operation: &str, mut poll: impl FnMut() -> Option<T>) -> T {
    let start = Instant::now();
    loop {
        if let Some(value) = poll() {
            return value;
        }
        assert!(
            start.elapsed() < Duration::from_secs(15),
            "timed out waiting for {operation}"
        );
        std::thread::sleep(Duration::from_millis(5));
    }
}

fn start_server(game: &Arc<GameWorld>, source: &Arc<NativeSource>, spawn: [f64; 3]) -> LocalServer {
    let ctl = Arc::new(Mutex::new(eo_server::predict::Ctl::default()));
    let config = ServerConfig {
        bind: "127.0.0.1:0".into(),
        default_spawn: spawn,
        seed: RESIDENT_SEED,
        resident_origins: true,
        player_threads: 2,
        sim_threads: 2,
        tile_threads: 2,
        ..Default::default()
    };
    let thread =
        eo_server::predict::spawn_server(config, game.clone(), source.clone(), ctl.clone());
    let addr = wait_for("server bind", || {
        assert!(!thread.is_finished(), "server stopped during startup");
        ctl.lock().unwrap().addr
    });
    LocalServer {
        ctl,
        thread: Some(thread),
        bots: None,
        addr,
    }
}

struct Peer {
    net: NetClient,
    feed: Feeder,
}

impl Peer {
    fn join(server: &LocalServer, name: &str, spawn: [f64; 3], library: Arc<Library>) -> Self {
        let mut config = ClientConfig::new(server.addr, &format!("dev:{name}"));
        config.timeout_s = 2.0;
        config.spawn = Some(SpawnHint {
            x: spawn[0] as f32,
            z: spawn[1] as f32,
            yaw: spawn[2] as f32,
            driving: false,
        });
        let net = NetClient::connect(config).unwrap();
        wait_for("the initial snapshot", || net.view(Instant::now()));
        let mut feed = Feeder::new(library, Ground::Flat, None, RESIDENT_SEED).unwrap();
        feed.context.cam_pos = [spawn[0] as f32, 1.65, spawn[1] as f32];
        Self { net, feed }
    }

    fn appearances(
        &mut self,
        snapshot: &Decoded,
        library: &Library,
    ) -> BTreeMap<u32, (u64, Appearance)> {
        let mut region = AgentBuffer::default();
        let mut wire = HashMap::new();
        for &(id, state) in snapshot.entities.iter() {
            if class_of(id) != CLASS_WALKER {
                continue;
            }
            let walker = show(id, &state);
            let birth = walker
                .walker_look
                .expect("resident snapshot omitted the birth key");
            push_online_walker(&mut region, &walker, walker.pos.map(|p| p as f32));
            let local = u64::from(region.walkers.last().unwrap().id);
            assert!(wire.insert(local, (birth, walker.cast_page)).is_none());
        }

        let frame = Frame {
            regions: vec![region],
            time: snapshot.header.sim_time,
            ..Default::default()
        };
        let mut instances = Vec::new();
        self.feed.build(&frame, &mut instances);
        let actor = library.meta.metahuman_actor.as_ref().unwrap();
        let residents = library.meta.metahuman_crowd.as_ref().unwrap();
        let mut drawn = BTreeMap::new();
        for slot in &self.feed.walker_slots {
            let (birth, cast_page) = wire[&slot.id];
            let body = instances[slot.index];
            let actor_slot = usize::from(birth as u16);
            let expected_actor = actor.models.get(actor_slot).filter(|_| cast_page);
            let (cast, slot_index) = if let Some(&model) = expected_actor {
                assert_eq!(body.model, model, "the named birth lost its assigned actor");
                (actor, actor_slot)
            } else {
                assert_ne!(
                    body.model, library.meta.player_model,
                    "an ambient walker took the lead"
                );
                let index = residents
                    .models
                    .iter()
                    .position(|&model| model == body.model)
                    .expect("walker model is outside the installed resident pack");
                assert!(
                    !residents.shares_face(index, actor),
                    "ambient walker took a variant of the lead"
                );
                (residents, index)
            };
            assert!(cast.source_head(slot_index).is_some());
            assert!(cast.fitted_head(slot_index).is_some());
            let appearance = Appearance {
                cast_page,
                model: body.model,
                outfit: body.color & 0x00ff_ffff,
                scale: body.scale.to_bits(),
            };
            assert!(
                drawn.insert(birth, (slot.id, appearance)).is_none(),
                "duplicate birth in one snapshot"
            );
        }
        assert_eq!(
            drawn.len(),
            wire.len(),
            "an issued adult walker did not reach the native feed"
        );
        drawn
    }

    fn blackout_and_resume(&self) -> u32 {
        let player = self.net.player_id();
        drop(self.net.take_events());
        self.net.set_blackout(true);
        wait_for("the client's reconnect state", || {
            (self.net.status().phase == Phase::Reconnecting).then_some(())
        });
        self.net.set_blackout(false);
        let accept = wait_for("the resumed connection", || {
            self.net
                .take_events()
                .into_iter()
                .find_map(|event| match event {
                    Event::Accepted(accept) => Some(accept),
                    _ => None,
                })
        });
        assert!(accept.resumed);
        assert_eq!(accept.player_id, player);
        assert_eq!(self.net.status().reconnects, 1);
        accept.server_tick
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Appearance {
    cast_page: bool,
    model: u32,
    outfit: u32,
    scale: u32,
}

fn population_batch(start: u32, block: u32) -> (Vec<Desired>, HashMap<u32, (u32, bool)>) {
    let mut expected = HashMap::new();
    let mut desired = Vec::new();
    for n in start..start + 100 {
        // A four by four cell neighbourhood, straddling the nonzero
        // origin wrap. Only the home page can own the named roles.
        let page = n % 16;
        let origin = 1 + (65535 - 512 + 255 * (page / 4) + page % 4) % 65535;
        let ordinal = n / 16;
        let local = (block + page) * eo_server::regions::ID_BLOCK + ordinal;
        let birth = (origin << 16) | ordinal;
        assert!(expected.insert(local, (birth, page == 0)).is_none());
        desired.push(Desired {
            id: net_id(CLASS_WALKER, local),
            state: QState {
                x: (n % 10) as i32 * 128,
                z: -((n / 10 % 10) as i32) * 128,
                kind: KIND_WALKER_BASE as u8,
                ..Default::default()
            }
            .with_walker_origin(origin as u16)
            .with_cast_page(page == 0),
            weight: 1.,
        });
    }
    desired.sort_unstable_by_key(|d| d.id);
    (desired, expected)
}

/// Recreate one session without loading a city or opening a socket. The
/// installed UDP test below covers real reconnects. Here a client receives
/// a bounded moving interest set, including changes against an acknowledged
/// baseline. Local and online birth keys belong to different namespaces.
fn replay_population(
    library: &Arc<Library>,
    transport_block: Option<u32>,
    reverse: bool,
) -> BTreeMap<u32, Appearance> {
    const BATCH: u32 = 100;
    const POPULATION: u32 = 10_000;
    let actor = library.meta.metahuman_actor.as_ref().unwrap();
    let crowd = library.meta.metahuman_crowd.as_ref().unwrap();
    let mut feed = Feeder::new(library.clone(), Ground::Flat, None, RESIDENT_SEED).unwrap();
    feed.context.cam_pos = [0., 1.65, if reverse { 32. } else { 0. }];
    if transport_block.is_none() {
        // The local simulation reserves the first sorted births at startup.
        feed.context.local_cast = Some((0..actor.models.len() as u64).collect());
    }
    let mut server = Replicator::new();
    let mut client = Store::default();
    let mut all = BTreeMap::new();
    for batch in 0..POPULATION / BATCH {
        let start = BATCH * if reverse { POPULATION / BATCH - 1 - batch } else { batch };
        let mut region = AgentBuffer::default();
        let mut expected;
        if let Some(block) = transport_block {
            let mut desired;
            (desired, expected) = population_batch(start, block);
            let tick = batch * 2 + 1;
            let (wire, stats) = server.build(SnapHeader { tick, ..Default::default() }, &desired, 4096);
            assert_eq!(stats.deferred, 0);
            let first = client.decode(&wire).unwrap();
            server.ack(first.header.seq);
            for d in &mut desired {
                d.state.x += 1;
            }
            let (wire, stats) = server.build(
                SnapHeader { tick: tick + 1, ..Default::default() }, &desired, 4096,
            );
            assert_eq!(stats.updated, BATCH as usize);
            let next = client.decode(&wire).unwrap();
            assert_eq!(next.header.baseline, first.header.seq);
            server.ack(next.header.seq);
            let mut shown = Vec::new();
            interpolate(&first, &next, f64::from(tick) + 0.5, 0., &mut shown);
            if reverse {
                shown.reverse();
            }
            for walker in shown {
                push_online_walker(&mut region, &walker, walker.pos.map(|p| p as f32));
            }
            assert_eq!(region.walker_looks.len(), BATCH as usize);
            for look in &region.walker_looks {
                assert_eq!((look.birth, look.cast_page), expected[&look.id]);
            }
        } else {
            expected = HashMap::new();
            for id in start..start + BATCH {
                expected.insert(id, (id, true));
                region.walkers.push(AgentInstance {
                    id,
                    kind: KIND_WALKER_BASE,
                    pos: [(id % 10) as f32, 0., -((id / 10 % 10) as f32)],
                    ..Default::default()
                });
            }
            if reverse {
                region.walkers.reverse();
            }
        }
        let mut instances = Vec::new();
        feed.build(
            &Frame { time: f64::from(batch), regions: vec![region], ..Default::default() },
            &mut instances,
        );
        assert_eq!(feed.walker_slots.len(), BATCH as usize);
        for slot in &feed.walker_slots {
            let (birth, cast_page) = expected[&(slot.id as u32)];
            let body = instances[slot.index];
            assert!(body.scale.is_finite() && body.scale > 0.);
            let named = actor.models.get(usize::from(birth as u16)).filter(|_| cast_page);
            if let Some(&model) = named {
                assert_eq!(body.model, model);
            } else {
                let index = crowd.models.iter().position(|&m| m == body.model).unwrap();
                assert!(!crowd.shares_face(index, actor));
            }
            let appearance = Appearance {
                cast_page,
                model: body.model,
                outfit: body.color & 0x00ff_ffff,
                scale: body.scale.to_bits(),
            };
            assert!(all.insert(birth, appearance).is_none(), "duplicate birth {birth:#x}");
        }
    }
    assert_eq!(all.len(), POPULATION as usize);
    all
}

fn report_population(label: &str, library: &Library, population: &BTreeMap<u32, Appearance>) {
    let models: HashSet<_> = population.values().map(|p| p.model).collect();
    let meshes: HashSet<_> = models.iter().map(|&m| library.models[m as usize].meshes[0]).collect();
    let dyes: HashSet<_> = population.values().map(|p| !p.outfit & 0x00ff_ffff)
        .filter(|&code| code != 0).collect();
    let mut sources = HashSet::new();
    let mut fits = HashSet::new();
    for &model in &models {
        let (cast, slot) = library.meta.metahuman_actor.iter().chain(&library.meta.metahuman_crowd)
            .find_map(|cast| cast.models.iter().position(|&m| m == model).map(|i| (cast, i)))
            .expect("unverified model");
        sources.insert(cast.source_head(slot).expect("missing source DNA"));
        fits.insert(cast.fitted_head(slot).expect("missing fitted head"));
    }
    assert!(models.len() > 1 && !dyes.is_empty());
    println!(
        "{label}: {} birth keys, {} source DNA heads, {} fitted heads, {} models, {} LOD0 meshes, {} nonzero wardrobe codes",
        population.len(), sources.len(), fits.len(), models.len(), meshes.len(), dyes.len()
    );
}

fn installed_library() -> Arc<Library> {
    use eo_data::external::{METAHUMAN_ACTOR, METAHUMAN_CROWD, METAHUMAN_FIT};
    let packs = [METAHUMAN_ACTOR, METAHUMAN_FIT, METAHUMAN_CROWD];
    let [actor, fit, crowd] = packs.map(|set| set.root().unwrap());
    let seed = u64::from(RESIDENT_SEED);
    Arc::new(Library::motion_only(seed)
        .with_styled_portrait(&actor, Some(&fit), true, PortraitHair::Source).unwrap()
        .with_resident_profiles(&crowd, PortraitHair::Source, seed).unwrap())
}

#[test]
fn installed_residents_keep_ten_thousand_births_across_local_and_wire_replays() {
    use eo_data::external::{METAHUMAN_ACTOR, METAHUMAN_CROWD, METAHUMAN_FIT};
    let packs = [METAHUMAN_ACTOR, METAHUMAN_FIT, METAHUMAN_CROWD];
    if !packs.iter().all(|set| set.from_env() || set.root().is_some_and(|p| p.is_dir())) {
        eprintln!("skipping the optional installed actor, fit and resident packs");
        return;
    }
    let library = installed_library();
    let local = replay_population(&library, None, false);
    let online = replay_population(&library, Some(2), false);
    let names = library.meta.model_names.clone();
    // A fresh cook must select the same fitted models. Drop the first library
    // before loading the second so the two sets of meshes never coexist.
    drop(library);
    let library = installed_library();
    assert_eq!(library.meta.model_names, names);
    for (before, block) in [(&local, None), (&online, Some(6007))] {
        let after = replay_population(&library, block, true);
        for (birth, appearance) in before {
            assert_eq!(after.get(birth), Some(appearance), "birth {birth:#x} changed after restart");
        }
    }
    report_population("local restart", &library, &local);
    report_population("wire replay with reassigned transport blocks", &library, &online);
}

fn shared_births(
    left: &mut Peer,
    right: &mut Peer,
    library: &Library,
    after: u32,
) -> BTreeMap<u32, Appearance> {
    let mut births = BTreeMap::new();
    let mut transport_births = HashMap::new();
    let mut last = after;
    let mut common_ticks = 0;
    let other_player = net_id(CLASS_PLAYER, right.net.player_id());
    wait_for("matching resident snapshots", || {
        let a = left.net.view(Instant::now())?.b;
        let tick = a.header.tick;
        if tick <= last || !a.entities.iter().any(|(id, _)| *id == other_player) {
            return None;
        }
        let view = right.net.view_at(f64::from(tick))?;
        let b = if view.a.header.tick == tick {
            view.a
        } else {
            view.b
        };
        if b.header.tick != tick {
            return None;
        }
        last = tick;
        common_ticks += 1;
        let left_drawn = left.appearances(&a, library);
        let right_drawn: HashMap<_, _> = right
            .appearances(&b, library)
            .into_iter()
            .map(|(birth, (transport, appearance))| (transport, (birth, appearance)))
            .collect();
        for (birth, (transport, appearance)) in left_drawn {
            if let Some(other) = right_drawn.get(&transport) {
                assert_eq!(
                    &(birth, appearance),
                    other,
                    "walker {transport:#x} differs at server tick {tick}"
                );
                if let Some(old) = transport_births.insert(transport, birth) {
                    assert_eq!(
                        old, birth,
                        "walker {transport:#x} changed birth inside one session"
                    );
                }
                if let Some(old) = births.insert(birth, appearance) {
                    assert_eq!(
                        old, appearance,
                        "birth {birth:#x} changed inside one session"
                    );
                }
            }
        }
        (common_ticks >= TICKS_TO_COMPARE && births.len() >= MIN_COMMON).then_some(())
    });
    let unique_models = births.values().map(|p| p.model).collect::<HashSet<_>>();
    assert!(
        unique_models.len() > 1,
        "the observed walkers did not exercise multiple loaded models"
    );
    println!(
        "{common_ticks} common ticks, {} shared births, {} models",
        births.len(),
        unique_models.len()
    );
    births
}

fn same_overlap(
    before: &BTreeMap<u32, Appearance>,
    after: &BTreeMap<u32, Appearance>,
    operation: &str,
) {
    let mut matched = 0;
    for (birth, appearance) in before {
        if let Some(new) = after.get(birth) {
            assert_eq!(
                appearance, new,
                "birth {birth:#x} changed after {operation}"
            );
            matched += 1;
        }
    }
    println!("{operation}: {matched} shared resident appearances");
    assert!(
        matched >= MIN_COMMON,
        "too few common identities after {operation}"
    );
}

#[test]
fn installed_resident_appearances_survive_udp_reconnect_and_reversed_restart() {
    use eo_data::external::{METAHUMAN_ACTOR, METAHUMAN_CROWD, METAHUMAN_FIT};
    if ![METAHUMAN_ACTOR, METAHUMAN_FIT, METAHUMAN_CROWD]
        .into_iter()
        .all(|set| set.from_env() || set.root().is_some_and(|directory| directory.is_dir()))
    {
        eprintln!("skipping the optional installed actor, fit and resident packs");
        return;
    }
    let mut raw = [
        "--connect",
        "local",
        "--metahuman-actor",
        "--metahuman-fit",
        "--metahuman-crowd",
        "--npc-hero",
        "--people-portrait",
        "--human-proportions",
        "--resident-variants",
        "--resident-seed",
    ]
    .map(String::from)
    .to_vec();
    raw.push(RESIDENT_SEED.to_string());
    let (args, _) = parse(&raw).unwrap();
    assert_eq!(args.npc.resident_seed, u64::from(RESIDENT_SEED));
    assert!(args.npc.resident_variants);
    let library = Arc::new(crate::agents::load_network_test_people(&args).unwrap());
    assert!(library.meta.resident_count() >= 2);
    assert!(
        library
            .meta
            .metahuman_actor
            .as_ref()
            .unwrap()
            .fit_sha256
            .is_some()
    );

    let (game, source) = eo_server::load(true).unwrap();
    let spawn = ServerConfig::default().default_spawn;
    let server = start_server(&game, &source, spawn);
    let mut a = Peer::join(&server, "resident-ada", spawn, library.clone());
    let mut b = Peer::join(&server, "resident-bo", spawn, library.clone());
    let before = shared_births(&mut a, &mut b, &library, 0);
    let resume_tick = b.blackout_and_resume();
    let resumed = shared_births(&mut a, &mut b, &library, resume_tick);
    same_overlap(&before, &resumed, "blackout reconnect");
    drop((a, b, server));

    let restarted = start_server(&game, &source, spawn);
    let mut b = Peer::join(&restarted, "resident-bo", spawn, library.clone());
    let mut a = Peer::join(&restarted, "resident-ada", spawn, library.clone());
    let after = shared_births(&mut b, &mut a, &library, 0);
    same_overlap(&before, &after, "server restart and reversed joins");
}

/// Exercise the complete eo-net client without loading a city. This peer
/// supplies deterministic interest sets, not gameplay or authentication.
mod loopback {
    use super::*;
    use eo_agents::wardrobe::Generator;
    use eo_net::conn::Connection;
    use eo_net::link::{Conditions, Link};
    use eo_net::proto::{self, Accept, Challenge, Hello, Kind, Resume};
    use eo_net::wire::InputPacket;

    const PLAYER: Resume = Resume { player_id: 123, key: 456 };

    fn accept(link: &Link, client: &NetClient, tick: u32, resumed: bool) -> u64 {
        let peer = client.link.local_addr();
        let mut packet = [0; 2048];
        let hello = wait_for("loopback request", || {
            let (size, from) = link.recv(&mut packet)?;
            let (kind, mut reader) = proto::peek(&packet[..size])?;
            (from == peer && kind == Kind::Request)
                .then(|| Hello::read(kind, &mut reader).unwrap())
        });
        assert_eq!(hello.version, proto::PROTOCOL_VERSION);
        assert_eq!(hello.resume, resumed.then_some(PLAYER));
        let challenge = Challenge {
            client_salt: hello.client_salt,
            server_salt: 5,
            cookie: 7,
        };
        let mut out = Vec::new();
        challenge.write(&mut out);
        link.send(&out, peer);
        let response = wait_for("loopback response", || {
            let (size, from) = link.recv(&mut packet)?;
            let (kind, mut reader) = proto::peek(&packet[..size])?;
            (from == peer && kind == Kind::Response)
                .then(|| Hello::read(kind, &mut reader).unwrap())
        });
        assert_eq!(response.client_salt, hello.client_salt);
        assert_eq!(response.server_salt, challenge.server_salt);
        assert_eq!(response.cookie, challenge.cookie);
        assert_eq!(response.resume, hello.resume);
        let connection = hello.client_salt ^ challenge.server_salt;
        out.clear();
        Accept {
            connection,
            player_id: PLAYER.player_id,
            resume_key: PLAYER.key,
            tick_hz: proto::TICK_HZ as u8,
            snapshot_hz: 20,
            server_tick: tick,
            input_seq: 0,
            weather: Default::default(),
            state: Vec::new(),
            car_spawns: Vec::new(),
            resumed,
            folds: false,
        }.write(&mut out);
        link.send(&out, peer);
        let accepted = wait_for("client acceptance", || {
            client.take_events().into_iter().find_map(|event| match event {
                Event::Accepted(accepted) => Some(accepted),
                _ => None,
            })
        });
        assert_eq!(accepted.resumed, resumed);
        assert_eq!(client.player_id(), PLAYER.player_id);
        connection
    }

    fn replay(mut visit: impl FnMut(usize, u32, &[eo_net::snapshot::Shown])) {
        let link = Link::bind("127.0.0.1:0", Conditions::NONE, 1).unwrap();
        let mut cfg = ClientConfig::new(link.local_addr(), "dev:resident-loopback");
        cfg.timeout_s = 1.;
        let client = NetClient::connect(cfg).unwrap();
        let peer = client.link.local_addr();
        assert!(peer.ip().is_loopback());
        let mut server = Replicator::new();
        let mut tick = 1;
        let mut packet = [0; 2048];
        let mut fragmented = 0;
        for (epoch, block) in [2, 6007].into_iter().enumerate() {
            let reverse = epoch == 1;
            if reverse {
                client.set_blackout(true);
                wait_for("client timeout", || {
                    (client.status().phase == Phase::Reconnecting).then_some(())
                });
                assert!(client.view_at(f64::from(tick)).is_none());
                server.reset();
                client.set_blackout(false);
            }
            let connection = accept(&link, &client, tick, reverse);
            let mut conn = Connection::new();
            for batch in 0..100 {
                let start = 100 * if reverse { 99 - batch } else { batch };
                let (mut desired, expected) = population_batch(start, block);
                for step in 0..2 {
                    if step == 1 {
                        for d in &mut desired {
                            d.state.x += 1;
                        }
                    }
                    let header = SnapHeader {
                        tick: tick + step,
                        sim_time: f64::from(tick + step) / f64::from(proto::TICK_HZ),
                        ..Default::default()
                    };
                    let (data, stats) = server.build(header, &desired, 4096);
                    assert_eq!(stats.full, batch == 0 && step == 0);
                    assert_eq!(stats.deferred, 0);
                    if step == 1 {
                        assert_eq!(stats.updated, 100);
                    }
                    // Match eo-server's snapshot envelope and reverse fragment
                    // arrival on resume. Replicator still requires sorted IDs.
                    let room = proto::MTU - 40;
                    let count = data.len().div_ceil(room);
                    fragmented += usize::from(count > 1);
                    for part in 0..count {
                        let index = if reverse { count - 1 - part } else { part };
                        let mut out = Vec::new();
                        proto::begin_connected(Kind::Snapshot, connection, &mut out);
                        conn.begin_packet(&mut out);
                        out.extend_from_slice(&stats.seq.to_le_bytes());
                        out.extend_from_slice(&[index as u8, count as u8]);
                        out.extend_from_slice(&data[index * room..data.len().min((index + 1) * room)]);
                        assert!(out.len() <= proto::MTU);
                        link.send(&out, peer);
                    }
                    wait_for("client snapshot acknowledgement", || {
                        let (size, from) = link.recv(&mut packet)?;
                        let (kind, mut reader) = proto::peek(&packet[..size])?;
                        if from != peer || kind != Kind::Input || reader.u64().ok()? != connection {
                            return None;
                        }
                        conn.receive(&mut reader).unwrap()?;
                        let input = InputPacket::read(reader.rest()).unwrap();
                        (input.ack_snapshot == stats.seq).then_some(())
                    });
                    server.ack(stats.seq);
                }
                let view = client.view_at(f64::from(tick) + 0.5).unwrap();
                assert_eq!(view.a.header.tick, tick);
                assert_eq!(view.b.header.tick, tick + 1);
                assert_eq!(view.b.header.baseline, view.a.header.seq);
                let mut shown = Vec::new();
                interpolate(&view.a, &view.b, view.tick, 0., &mut shown);
                if reverse {
                    shown.reverse();
                }
                assert_eq!(shown.len(), 100);
                for walker in &shown {
                    let local = walker.id & 0x3fff_ffff;
                    assert_eq!(class_of(walker.id), CLASS_WALKER);
                    assert_eq!((walker.walker_look.unwrap(), walker.cast_page), expected[&local]);
                }
                visit(epoch, tick, &shown);
                tick += 2;
            }
        }
        let status = client.status();
        assert_eq!(status.snapshots, 400);
        assert_eq!(status.snapshots_lost, 0);
        assert_eq!(status.reconnects, 1);
        assert!(fragmented >= 2);
        println!("UDP: {} snapshots, {fragmented} fragmented, {} reconnect, {} lost",
                 status.snapshots, status.reconnects, status.snapshots_lost);
    }

    #[test]
    fn resident_wardrobes_survive_udp_resume_and_reordered_records() {
        let seeds = [u64::from(RESIDENT_SEED), 42];
        let mut records = [BTreeMap::new(), BTreeMap::new()];
        replay(|epoch, _, shown| {
            for walker in shown {
                let birth = walker.walker_look.unwrap();
                let codes = seeds.map(|seed| !Generator::new(seed).network_walker(birth) & 0x00ff_ffff);
                assert!(records[epoch].insert(birth, (walker.cast_page, codes)).is_none());
            }
        });
        assert_eq!(records[0].len(), 10_000);
        assert_eq!(records[0], records[1]);
        for (i, seed) in seeds.into_iter().enumerate() {
            let codes: HashSet<_> = records[0].values().map(|(_, codes)| codes[i]).collect();
            assert_eq!(codes.len(), 10_000);
            assert!(!codes.contains(&0));
            println!("seed {seed}: {} birth keys, {} generated wardrobe codes before named roles",
                     records[0].len(), codes.len());
        }
        assert!(records[0].values().any(|(_, codes)| codes[0] != codes[1]));
    }

    #[test]
    fn installed_residents_survive_udp_resume_and_reordered_profiles() {
        use eo_data::external::{METAHUMAN_ACTOR, METAHUMAN_CROWD, METAHUMAN_FIT};
        let repo = eo_data::DataPaths::discover().unwrap().repo_root;
        let packs = [METAHUMAN_ACTOR, METAHUMAN_FIT, METAHUMAN_CROWD];
        if packs.iter().all(|set| set.installed(std::env::var_os(set.env), Some(&repo)).is_none()) {
            let library = Library::motion_only(u64::from(RESIDENT_SEED));
            assert_eq!(library.meta.resident_count(), 0);
            assert_eq!(library.meta.resident_pool(0), None);
            eprintln!("no optional cast installed, checking resident identities over UDP without meshes");
            return resident_wardrobes_survive_udp_resume_and_reordered_records();
        }
        let library = installed_library();
        let expected = replay_population(&library, Some(2), false);
        let mut feed = Feeder::new(library.clone(), Ground::Flat, None, RESIDENT_SEED).unwrap();
        feed.context.cam_pos = [0., 1.65, 0.];
        let mut records = [BTreeMap::new(), BTreeMap::new()];
        replay(|epoch, tick, shown| {
            let mut region = AgentBuffer::default();
            for walker in shown {
                push_online_walker(&mut region, walker, walker.pos.map(|p| p as f32));
            }
            let by_id: HashMap<_, _> = region.walker_looks.iter().map(|p| (p.id, *p)).collect();
            let mut instances = Vec::new();
            feed.build(&Frame {
                regions: vec![region],
                time: f64::from(tick) / f64::from(proto::TICK_HZ),
                ..Default::default()
            }, &mut instances);
            assert_eq!(feed.walker_slots.len(), 100);
            for slot in &feed.walker_slots {
                let look = by_id[&(slot.id as u32)];
                let body = instances[slot.index];
                let appearance = Appearance {
                    cast_page: look.cast_page,
                    model: body.model,
                    outfit: body.color & 0x00ff_ffff,
                    scale: body.scale.to_bits(),
                };
                assert_eq!(expected[&look.birth], appearance, "birth {:#x}", look.birth);
                assert!(records[epoch].insert(look.birth, appearance).is_none());
            }
        });
        for population in &records {
            assert_eq!(population, &expected);
        }
        report_population("UDP resume, seed 17", &library, &records[1]);
    }
}
