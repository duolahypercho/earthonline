//! The crash record on a server (`--car-damage`, CM11; eo-player damage.rs). The server is
//! the authoritative side: one book for the city, keyed by network id. It is fed every
//! contact the server resolves between cars: player against player (`vehicle_contacts`),
//! player against traffic and traffic against traffic (npc_contact.rs), and a player's own
//! cars against each other (each session's world measures; `collect`); and each car's body
//! against the fixed world (walls, poles, props: each session's world for the player's cars,
//! the traffic world for the fleet's). A takeover of a fleet car is local play only: a server
//! has none, so no record changes key here. Each client gets a
//! car's record (`eo_net::car_damage`, reliable) when it holds the car or owns it and the
//! record changed since it was last sent, as it gets the pose. Off, nothing is measured,
//! kept or sent.

use crate::{PLAYER_BLOCK_CARS, Session};
use eo_net::snapshot::{CLASS_CAR, CLASS_PLAYER_CAR, net_id};
use eo_player::damage::{CarRef, DamageBook, DamageMode, MAX_CARS, PLAYER_KEY, WORLD_KEY, crush_for, peer_step};
use eo_player::traffic_contact::{TrafficDriver, TrafficModel};
use eo_player::vehicle::PeerHit;
use eo_player::world::CollisionWorld;

/// Records a client may have waiting on its reliable channel (each at most
/// `eo_net::car_damage::MAX_BYTES`, one per packet): the rest wait for a later snapshot.
const QUEUE: usize = 8;

/// The record's key of player `player_id`'s car `k`: its network id (none past the cars a
/// player's block of ids holds, which are not replicated either).
pub(crate) fn player_car(player_id: u32, k: usize) -> Option<u64> {
    (k < PLAYER_BLOCK_CARS as usize).then(|| u64::from(net_id(CLASS_PLAYER_CAR, player_id * PLAYER_BLOCK_CARS + k as u32)))
}

/// The record's key of fleet car `id`: its network id.
pub(crate) fn traffic_car(id: u32) -> u64 {
    u64::from(net_id(CLASS_CAR, id))
}

/// A world's damage mode on a server: measure only, the server keeps the book.
pub(crate) fn mode(on: bool) -> DamageMode {
    if on { DamageMode::Measure } else { DamageMode::Off }
}

fn player_ref(s: &Session, k: usize) -> Option<CarRef> {
    let car = s.player.vehicles.get(k)?;
    CarRef::of(&s.cw.physics, player_car(s.player_id, k)?, car, crush_for(TrafficModel::Road(car.spec.config.model)))
}

/// What each session's world measured between its own cars, and between them and the fixed
/// world, this tick.
pub(crate) fn collect(book: &mut DamageBook, sessions: &mut [Session], tick: u32) {
    for s in sessions {
        let id = s.player_id;
        let key = |own: u64| match own {
            WORLD_KEY => Some(WORLD_KEY),
            _ => player_car(id, (own & !PLAYER_KEY) as usize).filter(|_| own & PLAYER_KEY != 0),
        };
        for step in s.cw.damage.take_steps() {
            // (a session's world holds only the player's cars: anything else is not kept)
            if step.cars.iter().all(|c| key(c.key).is_some()) {
                book.feed(tick, &step.rekeyed(|own| key(own).unwrap_or(own)));
            }
        }
    }
}

/// A contact `vehicle_contacts` applied between car `ka` of `sa` and car `kb` of `sb`.
pub(crate) fn feed_players(book: &mut DamageBook, tick: u32, (sa, ka): (&Session, usize), (sb, kb): (&Session, usize), hit: &PeerHit) {
    let (Some(ra), Some(rb)) = (player_ref(sa, ka), player_ref(sb, kb)) else { return };
    let a = (&sa.player.vehicles[ka], &sa.cw.physics, ra);
    let b = (&sb.player.vehicles[kb], &sb.cw.physics, rb);
    if let Some(step) = peer_step(a, b, hit) {
        book.feed(tick, &step);
    }
}

/// A contact npc_contact.rs applied between car `k` of `s` and fleet car `id`.
pub(crate) fn feed_traffic(book: &mut DamageBook, tick: u32, (s, k): (&Session, usize), (id, driver, world): (u32, &TrafficDriver, &CollisionWorld), hit: &PeerHit) {
    let Some(ra) = player_ref(s, k) else { return };
    let Some(rb) = CarRef::of(&world.physics, traffic_car(id), &driver.car, crush_for(driver.target.model)) else { return };
    if let Some(step) = peer_step((&s.player.vehicles[k], &s.cw.physics, ra), (&driver.car, &world.physics, rb), hit) {
        book.feed(tick, &step);
    }
}

/// Queue the records `s`'s client should have and does not: each car it holds (or owns)
/// whose record changed since it was sent.
pub(crate) fn send(book: &DamageBook, s: &mut Session) {
    if book.is_empty() {
        return;
    }
    let own = |id: u64| (0..s.player.vehicles.len()).any(|k| player_car(s.player_id, k) == Some(id));
    let wanted: Vec<u64> = book
        .iter()
        .filter(|&(key, r)| s.damage_sent.get(&(key as u32)) != Some(&r.rev) && (s.rep.holds(key as u32) || own(key)))
        .map(|(key, _)| key)
        .collect();
    for key in wanted {
        if s.conn.reliable_pending() >= QUEUE {
            break;
        }
        let r = book.get(key).expect("listed above");
        s.conn.send_reliable(eo_net::car_damage::write(key as u32, r));
        s.damage_sent.insert(key as u32, r.rev);
    }
    if s.damage_sent.len() > 2 * MAX_CARS {
        s.damage_sent.retain(|&id, _| book.get(u64::from(id)).is_some());
    }
}
