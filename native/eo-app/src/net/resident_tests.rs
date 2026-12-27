//! Installed asset appearances driven by the native client feed and real UDP snapshots.

use super::{LocalServer, parse, push_online_walker};
use eo_agents::feed::{Feeder, Ground};
use eo_agents::library::Library;
use eo_net::client::{ClientConfig, Event, NetClient, Phase};
use eo_net::game::GameWorld;
use eo_net::proto::SpawnHint;
use eo_net::snapshot::{CLASS_PLAYER, CLASS_WALKER, Decoded, class_of, net_id, show};
use eo_server::ServerConfig;
use eo_sim::native::NativeSource;
use eo_sim::output::AgentBuffer;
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
