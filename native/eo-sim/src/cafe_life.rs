//! (`--cafe-life`, `LifeSim::enable_cafe_life`; off by default) What guests do in a walk-in cafe
//! (`cafe.rs`) besides queueing and drinking, with the motions the people have already. Two friends
//! meet at one table, talk by turns and leave together. Whoever sits alone looks at a phone for a
//! while, with the cup on the table, then holds the cup and looks up. Those waiting for a cup watch
//! it being made, or look at a phone. Guest and barista look at each other at the till, and heads
//! turn to the door as it opens. A guest turns round before the chair, sits down, and rises again.
//!
//! How often people look at each other is measured: speakers look at listeners 20 to 65 % of the
//! time and listeners at speakers 30 to 80 % (Kendon, in Ho, Foulsham and Kingstone 2015,
//! PMC4550266), the middles here. The other shares and times are marked as estimates.

use crate::cafe::{Counter, DRINK_UP_S, SIP_EVERY_S, SIP_S, Work};
use crate::life::{Citizen, CitizenLeg, LifeSim, VenueStage};
use crate::output::{AUDIO_EVENT_CHAT_MURMUR, AUDIO_EVENT_LAUGH, HeldPropKind, SocialState};
use crate::rng::Key;
use crate::social::EmotionState;
use crate::venues::{SlotId, SmartObjectSlot, SmartSlotKind, Venue, VenueId};

/// Of the arrivals at the cafe, so many are of two friends who meet there.
/// estimate: no count found.
pub(crate) const FRIENDS: f64 = 0.35;
/// Of the time a guest sits alone, and of those who wait for a cup, so much with a phone.
/// estimate: no count found for people alone. Of 100 pairs watched in cafes, 29 had a phone out
/// within ten minutes (Misra and others 2014, Environment and Behavior); alone, more.
const PHONE_ALONE: f64 = 0.6;
const PHONE_WAITING: f64 = 0.5;
/// A guest does one thing for so long. estimate.
const SPELL_S: f64 = 50.0;
/// A friend who is not on a phone has a hand at the cup for so many of these spells. estimate.
const HAND_AT_CUP: f64 = 0.6;
/// Who speaks is drawn again after so long, and some of these turns are a laugh of both. estimate.
const TURN_TAKING_S: f64 = 2.5;
const LAUGHS: f64 = 0.05;
/// A look lasts so long, and so many of them are at the other.
const GLANCE_S: f64 = 3.0; // estimate
const SPEAKER_LOOKS: f64 = 0.43;
const LISTENER_LOOKS: f64 = 0.55;
/// Of the guests, so many look up when the door opens, for so long. estimate.
const LOOK_UP: f64 = 0.6;
const LOOK_UP_S: f64 = 2.0;
/// Somebody so near the middle of the door is coming in or going out: half a door and a step.
const DOORWAY_M: f64 = 0.8;

/// Turning round before the chair, sitting down on it, rising from it.
/// estimate: a drawn body turns 3.6 rad/s at most (eo-agents feed.rs), so half a turn takes 0.9 s; a
/// healthy adult needs one to two seconds to sit down or to rise.
pub(crate) const TURN_S: f64 = 0.9;
pub(crate) const SIT_S: f64 = 1.3;
const RISE_S: f64 = 1.1;
/// The last step to the chair (m/s): a walker stops a little short of where they go.
/// estimate: a third of a walk.
const LAST_STEP_MPS: f64 = 0.5;
/// The other friend gets up so much later. estimate.
const FOLLOW_S: f64 = 0.6;

/// The seat the baked poses sit on (m; eo-agents pose_edit.rs `Edit::SitBench`). On a seat well over
/// it, a bar stool, the feet are up on its rung.
const POSE_SEAT_M: f64 = 0.455;
const STOOL_M: f64 = 0.6;
/// A standing and a seated adult's eyes over the floor (m): 1.62 as elsewhere in the simulation;
/// 0.76 over the seat, between a woman's 0.74 and a man's 0.79 (the US Army's 1988 body survey).
const EYES_M: f64 = 1.62;
const SEATED_EYES_M: f64 = POSE_SEAT_M + 0.76;
/// Where a guest puts the cup down: ahead of the middle of the seat and to the right of it, on
/// every table of the cafe (`a_cup_stands_on_its_table`), and the cup's middle over its foot (m;
/// eo-agents props.rs).
const CUP_AHEAD_M: f64 = 0.45;
const CUP_RIGHT_M: f64 = 0.08;
const CUP_HALF_M: f64 = 0.075;

/// How far through a one-shot motion somebody is (`NpcRichState::hint_progress`) and where their
/// cup stands (`NpcRichState::set_down`, world), both NaN where there is none.
pub(crate) const NO_MANNER: (f32, [f64; 3]) = (f32::NAN, [f64::NAN; 3]);

/// Whether `leg` is a guest's on a chair: no walker's encounter (`social.rs`) is theirs.
pub(crate) fn on_a_chair(leg: &CitizenLeg) -> bool {
    matches!(leg, CitizenLeg::InVenue { stage: VenueStage::CafeSitDown | VenueStage::CafeSeated | VenueStage::CafeStandUp, .. })
}

/// Somebody who sits gets up, to leave. False for whoever does not sit.
pub(crate) fn rise(leg: &mut CitizenLeg) -> bool {
    match leg {
        CitizenLeg::InVenue { stage: stage @ VenueStage::CafeSeated, dwell_s, .. } => {
            (*stage, *dwell_s) = (VenueStage::CafeStandUp, RISE_S);
            true
        }
        CitizenLeg::InVenue { stage: VenueStage::CafeStandUp, .. } => true,
        _ => false,
    }
}

/// A draw that stays the same for `id` while `n` does.
fn draw(id: u32, what: &str, n: f64) -> f64 {
    Key::new().int(id as u64).str("-cafe-life-").str(what).sep().int(n.max(0.0) as u64).draw()
}

/// `ids` who come together, two by two; the rest come alone.
pub(crate) fn friends(ids: &[u32]) -> Vec<[u32; 2]> {
    let (mut out, mut i) = (Vec::new(), 0);
    while i + 1 < ids.len() {
        if draw(ids[i], "friends", 0.0) < FRIENDS {
            out.push([ids[i], ids[i + 1]]);
            i += 1;
        }
        i += 1;
    }
    out
}

/// The table `id` has a seat at.
fn table_with(v: &Venue, id: u32) -> Option<u16> {
    v.slots.iter().find(|s| s.kind == SmartSlotKind::CafeSeat && s.occupant == id).map(|s| s.group)
}

/// A seat for `id`: at their friend's table, else at a table with nobody at it, else beside a
/// stranger who waits for no friend.
pub(crate) fn claim_seat(v: &mut Venue, id: u32, n: usize) -> Option<SlotId> {
    let friend = |v: &Venue, of: u32| v.counter.as_ref().and_then(|c| c.friend_of(of));
    let theirs = friend(v, id).and_then(|f| table_with(v, f));
    if let Some(at) = theirs.and_then(|t| v.claim_in_group(SmartSlotKind::CafeSeat, t, id)) {
        return Some(at);
    }
    let seats: Vec<&SmartObjectSlot> = v.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat).collect();
    let at_table = |t: u16| seats.iter().filter(move |s| s.group == t && !s.is_free());
    let waits = |t: u16| at_table(t).any(|s| friend(v, s.occupant).is_some_and(|f| table_with(v, f).is_none()));
    let free = |ok: &dyn Fn(u16) -> bool| -> Vec<SlotId> { seats.iter().filter(|s| s.is_free() && ok(s.group)).map(|s| s.id).collect() };
    let mut open = free(&|t| at_table(t).next().is_none());
    if open.is_empty() {
        open = free(&|t| !waits(t));
    }
    let at = *open.get(n % open.len().max(1))?;
    v.slots[at as usize].occupant = id;
    Some(at)
}

/// How high the feet of a guest on `seat` are over the floor (m).
fn rung(v: &Venue, seat: SlotId) -> f64 {
    let n = v.slots.iter().take(seat as usize).filter(|s| s.kind == SmartSlotKind::CafeSeat).count();
    let high = v.cafe.as_ref().and_then(|c| c.seats.get(n)).map_or(0.0, |s| s[3]);
    if high > STOOL_M { high - POSE_SEAT_M } else { 0.0 }
}

/// How far through a sip a guest with `left` seconds to sit is; None between two.
fn sip(id: u32, left: f64) -> Option<f64> {
    let phase = (left + id as f64 * 7.3).rem_euclid(SIP_EVERY_S);
    (phase < SIP_S).then(|| 1.0 - phase / SIP_S)
}

/// Whether `id` looks up now at whoever comes in.
fn looks_up(counter: &Counter, id: u32) -> bool {
    // a fifth to seven tenths of a second to notice: estimate
    let since = counter.clock - counter.door_at - 0.2 - 0.5 * draw(id, "notices", counter.door_at);
    (0.0..LOOK_UP_S).contains(&since) && draw(id, "looks-up", counter.door_at) < LOOK_UP
}

fn look(c: &mut Citizen, at: [f64; 3], weight: f32) {
    (c.last_social.look_at_world, c.last_social.look_at_weight) = (at, weight);
}

/// Speaks, listens or laughs: the face and the sound.
fn talk(c: &mut Citizen, how: SocialState) {
    c.last_social.expression = EmotionState::default().expression_intent(how);
    c.audio_events |= match how {
        SocialState::ChatTalk => AUDIO_EVENT_CHAT_MURMUR,
        SocialState::Laugh => AUDIO_EVENT_LAUGH,
        _ => 0,
    };
}

/// Where somebody standing in the cafe looks, and what they have in their hand meanwhile.
pub(crate) fn stand(c: &mut Citizen, v: &Venue, stage: VenueStage) {
    let Some(counter) = v.counter.as_ref().filter(|_| c.last_social.state == SocialState::None) else { return };
    c.last_social = Default::default();
    let face = |kind, group: u16| v.slots.iter().find(|s| s.kind == kind && s.group == group).map(|s| [s.pos[0], v.floor_y + EYES_M, s.pos[2]]);
    let barista = face(SmartSlotKind::CafeCounter, counter.work as u16);
    let asks = (counter.clock / TURN_TAKING_S) as u64 % 2 == 0;
    let at_till = counter.work == Work::Order && counter.at_till.is_some();
    let at = match stage {
        VenueStage::CheckoutRegister => {
            if at_till {
                talk(c, if asks { SocialState::ChatListen } else { SocialState::ChatTalk });
            }
            barista
        }
        VenueStage::CafeWork if at_till => {
            talk(c, if asks { SocialState::ChatTalk } else { SocialState::ChatListen });
            face(SmartSlotKind::CheckoutRegisterShopper, 0)
        }
        VenueStage::CafeWait => {
            let phone = !counter.is_ready(c.id) && draw(c.id, "phone-waiting", counter.served as f64 / 8.0) < PHONE_WAITING;
            c.held_prop = if phone { HeldPropKind::Phone } else { HeldPropKind::None };
            if looks_up(counter, c.id) {
                Some([v.entrance_inside[0], v.floor_y + EYES_M, v.entrance_inside[2]])
            } else {
                barista.filter(|_| !phone)
            }
        }
        _ => None,
    };
    if let Some(at) = at {
        look(c, at, 0.85);
    }
}

/// A guest on a chair, with `left` seconds to sit. `friend`: who sits at the table with them, and
/// where their eyes are. `table`: there is one before them to put a cup on.
fn sit(c: &mut Citizen, v: &Venue, left: f64, friend: Option<(u32, [f64; 3])>, table: bool) {
    let Some(counter) = &v.counter else { return };
    let (id, clock) = (c.id, counter.clock);
    let sips = sip(id, left).is_some();
    let spell = clock / SPELL_S + draw(id, "spell", 0.0);
    let phone = !sips && friend.is_none() && draw(id, "phone", spell) < PHONE_ALONE;
    let hand_at_cup = table && !phone && (friend.is_none() || draw(id, "cup", spell) < HAND_AT_CUP);
    c.held_prop = match (sips || hand_at_cup, phone) {
        (true, _) => HeldPropKind::CoffeeCup,
        (_, true) => HeldPropKind::Phone,
        _ => HeldPropKind::None,
    };
    c.last_social = Default::default();
    if let Some((other, eyes)) = friend {
        let (first, turn) = (id.min(other), clock / TURN_TAKING_S);
        let speaks = (draw(first, "turn", turn) < 0.5) == (id == first);
        let how = if draw(first, "laugh", turn) < LAUGHS {
            SocialState::Laugh
        } else if speaks && !sips {
            SocialState::ChatTalk
        } else {
            SocialState::ChatListen
        };
        talk(c, how);
        c.last_social.partner_id = other;
        let looks = if speaks { SPEAKER_LOOKS } else { LISTENER_LOOKS };
        if how == SocialState::Laugh || draw(id, "looks", clock / GLANCE_S) < looks {
            look(c, eyes, 0.9);
        }
    }
    if looks_up(counter, id) {
        look(c, [v.entrance_inside[0], v.floor_y + EYES_M, v.entrance_inside[2]], 0.85);
    }
}

impl Counter {
    /// `dt` seconds more; `somebody`: one stands in the doorway.
    pub(crate) fn hear_door(&mut self, somebody: bool, dt: f64) {
        self.clock += dt;
        if somebody && !self.in_doorway {
            self.door_at = self.clock;
        }
        self.in_doorway = somebody;
    }

    pub(crate) fn friend_of(&self, id: u32) -> Option<u32> {
        self.friends.iter().find(|p| p.contains(&id)).map(|p| p[usize::from(p[0] == id)])
    }

    /// `pairs` come together from now on, whoever they came with before.
    pub(crate) fn befriend(&mut self, pairs: Vec<[u32; 2]>) {
        self.friends.retain(|old| !pairs.iter().flatten().any(|id| old.contains(id)));
        self.friends.extend(pairs);
    }
}

impl LifeSim {
    /// Tells the cafe's counter of the time and of whoever is in its doorway, the player too.
    pub(crate) fn hear_door(&mut self, vid: VenueId, dt: f64) {
        let Some(door) = self.venues.get(vid).filter(|v| v.counter.is_some()).map(|v| v.door_center) else { return };
        let near = |x: f64, z: f64| (x - door[0]).hypot(z - door[2]) < DOORWAY_M;
        let somebody = self.player_pos.is_some_and(|p| near(p[0], p[2])) || self.citizens.iter().any(|c| c.materialized && near(c.pos[0], c.pos[1]));
        if let Some(counter) = self.venues.get_mut(vid).and_then(|v| v.counter.as_mut()) {
            counter.hear_door(somebody, dt);
        }
    }

    /// The friend of guest `id` who sits at the same table: who, and where their eyes are.
    fn friend_at_table(&self, vid: VenueId, id: u32) -> Option<(u32, [f64; 3])> {
        let v = self.venues.get(vid)?;
        let friend = v.counter.as_ref()?.friend_of(id)?;
        if table_with(v, id) != table_with(v, friend) {
            return None;
        }
        let c = self.citizens.iter().find(|c| c.id == friend)?;
        matches!(c.leg, CitizenLeg::InVenue { venue_id, stage: VenueStage::CafeSeated, .. } if venue_id == vid)
            .then_some((friend, [c.pos[0], c.y + SEATED_EYES_M, c.pos[1]]))
    }

    /// One step of a guest at their chair: turning and sitting down, sitting, rising, off home.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_seat(
        &mut self,
        idx: usize,
        dt: f64,
        vid: VenueId,
        stage: &mut VenueStage,
        nav_path: &mut Vec<[f64; 3]>,
        nav_idx: &mut usize,
        slot_id: &mut Option<SlotId>,
        dwell_s: &mut f64,
    ) {
        let friend = self.friend_at_table(vid, self.citizens[idx].id);
        let c = &mut self.citizens[idx];
        let id = c.id;
        let v = self.venues.get_mut(vid).unwrap();
        let (rung, seat) = slot_id.map_or((0.0, c.pos), |s| (rung(v, s), [v.slots[s as usize].pos[0], v.slots[s as usize].pos[2]]));
        *dwell_s -= dt;
        let over = *dwell_s <= 0.0;
        // the time the friend has left from now on
        let mut friends_time = None;
        match *stage {
            VenueStage::CafeSitDown => {
                let left = (seat[0] - c.pos[0]).hypot(seat[1] - c.pos[1]);
                // before the chair by the time they sit, however far off somebody in the way stopped them
                let turning = (*dwell_s - SIT_S).max(0.0) + dt;
                let step = left.min((LAST_STEP_MPS * dt).max(left * dt / turning));
                if left > 0.0 {
                    c.pos = std::array::from_fn(|k| c.pos[k] + (seat[k] - c.pos[k]) * step / left);
                    c.speed = step / dt.max(1e-4);
                }
                c.y = v.floor_y + rung * (1.0 - *dwell_s / SIT_S).clamp(0.0, 1.0);
                if over {
                    let open = v.counter.as_ref().is_some_and(|c| c.day == crate::cafe::Day::Open);
                    let [least, most] = v.cafe.as_ref().map_or([1.0; 2], |c| c.sit_minutes);
                    let served = v.counter.as_ref().map_or(0, |c| c.served) as f64;
                    let long = draw(id, "long", served);
                    (*stage, *dwell_s) = (VenueStage::CafeSeated, if open { 60.0 * (least + long * (most - least)) } else { DRINK_UP_S * long });
                    friends_time = Some(*dwell_s);
                }
            }
            VenueStage::CafeStandUp => {
                c.y = v.floor_y + rung * (*dwell_s / RISE_S).clamp(0.0, 1.0);
                c.held_prop = HeldPropKind::None;
                if over {
                    if let Some(seat) = slot_id.take() {
                        v.release_slot(seat, id);
                    }
                    if let Some(counter) = &mut v.counter {
                        counter.forget(id);
                    }
                    *stage = VenueStage::ExitVenue;
                    (*nav_path, *nav_idx) = (v.find_path([c.pos[0], v.floor_y, c.pos[1]], v.entrance_outside), 0);
                }
            }
            _ => {
                c.y = v.floor_y + rung;
                let table = slot_id.is_some_and(|s| table_of(v, s).is_some());
                sit(c, v, *dwell_s, friend, table);
                if over {
                    c.held_prop = HeldPropKind::None;
                    (*stage, *dwell_s) = (VenueStage::CafeStandUp, RISE_S);
                    friends_time = Some(FOLLOW_S);
                }
            }
        }
        let friend = friends_time.and(friend).and_then(|(f, _)| self.citizens.iter_mut().find(|c| c.id == f));
        if let (Some(left), Some(CitizenLeg::InVenue { dwell_s, .. })) = (friends_time, friend.map(|c| &mut c.leg)) {
            *dwell_s = left;
        }
    }

    /// What of a guest's motion and cup the drawing needs beside the hint (`NO_MANNER`).
    pub(crate) fn manner(&self, c: &Citizen) -> (f32, [f64; 3]) {
        let CitizenLeg::InVenue { venue_id, stage, slot_id: Some(seat), dwell_s, .. } = c.leg else { return NO_MANNER };
        let Some(v) = self.venues.get(venue_id) else { return NO_MANNER };
        let cup = c.held_prop == HeldPropKind::CoffeeCup;
        let progress = match stage {
            VenueStage::CafeSitDown => 1.0 - dwell_s / SIT_S,
            VenueStage::CafeStandUp => 1.0 - dwell_s / RISE_S,
            // between two sips the hand stays at the cup on the table: the sip's first frames, there
            // and back with the breath
            VenueStage::CafeSeated if cup => sip(c.id, dwell_s).unwrap_or(0.04 + 0.04 * (std::f64::consts::TAU * dwell_s / 4.0).sin()),
            _ => f64::NAN,
        };
        let put_down = matches!(stage, VenueStage::CafeSeated | VenueStage::CafeStandUp) && !cup;
        let at = put_down.then(|| cup_on_table(v, seat)).flatten();
        (progress.clamp(0.0, 1.0) as f32, at.unwrap_or([f64::NAN; 3]))
    }
}

/// The table before `seat` (x, z, radius, height; the record's own frame); none before a stool at the bar.
fn table_of(v: &Venue, seat: SlotId) -> Option<[f64; 4]> {
    v.cafe.as_ref()?.tables.get(v.slots.get(seat as usize)?.group as usize).copied()
}

/// The middle of the cup that the guest on `seat` has put down.
fn cup_on_table(v: &Venue, seat: SlotId) -> Option<[f64; 3]> {
    let s = &v.slots[seat as usize];
    let (sin, cos) = s.heading.sin_cos();
    let high = table_of(v, seat)?[3];
    Some([s.pos[0] + sin * CUP_AHEAD_M - cos * CUP_RIGHT_M, v.floor_y + high + CUP_HALF_M, s.pos[2] + cos * CUP_AHEAD_M + sin * CUP_RIGHT_M])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cafe::tests::{record, town};
    use crate::cafe::{CafeRecord, Placing};
    use crate::output::{AgentBuffer, NpcActivityHint};
    use crate::vehicles::Fleet;
    use std::collections::{BTreeMap, HashMap, HashSet};

    #[test]
    fn a_cup_stands_on_its_table() {
        let r: CafeRecord = record();
        for mirrored in [false, true] {
            let at = Placing { origin: [4.0, 2.0, -7.0], into: [0.6, 0.8], mirrored };
            let mut venues = crate::venues::VenueRegistry::new();
            let vid = venues.register(r.layout("b", "cafe", &at));
            let v = venues.get(vid).unwrap();
            let mut cups: Vec<[f64; 3]> = Vec::new();
            for s in v.slots.iter().filter(|s| s.kind == SmartSlotKind::CafeSeat) {
                let Some(t) = r.tables.get(s.group as usize) else {
                    assert!(cup_on_table(v, s.id).is_none() && rung(v, s.id) > 0.2, "a stool at the bar");
                    continue;
                };
                assert_eq!(rung(v, s.id), 0.0);
                let (cup, middle) = (cup_on_table(v, s.id).unwrap(), at.point(t[0], t[1]));
                let off = (cup[0] - middle[0]).hypot(cup[2] - middle[2]);
                assert!(off + 0.04 < t[2], "the cup of seat {} is {off:.2} m from the middle of a table of {} m", s.id, t[2]);
                assert!((cup[1] - 2.0 - t[3] - CUP_HALF_M).abs() < 1e-9);
                assert!(cups.iter().all(|c| (c[0] - cup[0]).hypot(c[2] - cup[2]) > 0.1), "two cups in one place");
                cups.push(cup);
            }
            assert_eq!(cups.len(), 8);
        }
    }

    /// An hour in the cafe: friends sit at one table, only one of them speaks at a time, they look at
    /// each other as often as people do, and go together; people alone look at phones and at the
    /// door; nobody sits down or rises without the motion for it, and nobody jumps.
    #[test]
    fn friends_talk_and_leave_together_and_the_rest_pass_the_time() {
        let (net, mut life, vid, _) = town(9.0);
        life.enable_cafe_life = true;
        let fleet = Fleet::default();
        let dt = 0.1;
        let mut out = AgentBuffer::default();
        let mut last: HashMap<u32, (VenueStage, [f64; 2], f32)> = HashMap::new();
        let mut rose: BTreeMap<u32, f64> = BTreeMap::new();
        let mut met: HashSet<[u32; 2]> = HashSet::new();
        let (mut sat, mut looked, mut spoke, mut apart) = (0u32, 0u32, HashSet::new(), Vec::new());
        let (mut phones, mut waiting_phones, mut looks_at_door, mut sips, mut cups_down) = (0, 0, 0, 0, 0);
        for i in 0..36_000 {
            let time = i as f64 * dt;
            life.step(&net, &fleet, [0.0, 0.0], 9.0 + time / 3600.0, time, dt, &[]);
            let v = life.venues.get(vid).unwrap();
            let counter = v.counter.as_ref().unwrap();
            let stage = |id: u32| {
                life.citizens.iter().find(|c| c.id == id).and_then(|c| match c.leg {
                    CitizenLeg::InVenue { stage, slot_id, .. } => Some((c, stage, slot_id)),
                    _ => None,
                })
            };
            for p in &counter.friends {
                let (Some((a, VenueStage::CafeSeated, Some(sa))), Some((b, VenueStage::CafeSeated, Some(sb)))) = (stage(p[0]), stage(p[1])) else { continue };
                if v.slots[sa as usize].group != v.slots[sb as usize].group {
                    continue; // no table was empty
                }
                met.insert(*p);
                let speaks = |c: &Citizen| c.last_social.expression.speaking > 0.6;
                assert!(!(speaks(a) && speaks(b)), "both speak at once");
                for (c, other) in [(a, b), (b, a)] {
                    sat += 1;
                    let at = c.last_social.look_at_world;
                    looked += u32::from((at[0] - other.pos[0]).hypot(at[2] - other.pos[1]) < 0.01);
                    if speaks(c) {
                        spoke.insert(c.id);
                    }
                }
            }
            out = AgentBuffer::default();
            life.write_output(&mut out, [0.0; 2]);
            for r in &out.npc_rich {
                let Some((c, stage, slot)) = stage(r.citizen_id) else {
                    last.remove(&r.citizen_id);
                    continue;
                };
                if let Some(&(before, at, progress)) = last.get(&c.id) {
                    let went = (at[0] - c.pos[0]).hypot(at[1] - c.pos[1]);
                    assert!(went < 0.4, "{} jumped {went:.2} m in {stage:?}", c.id);
                    match stage {
                        VenueStage::CafeSeated => assert!(matches!(before, VenueStage::CafeSitDown | VenueStage::CafeSeated), "sat at once after {before:?}"),
                        VenueStage::CafeSitDown | VenueStage::CafeStandUp if before == stage => assert!(r.hint_progress >= progress, "back up again"),
                        VenueStage::ExitVenue => assert_ne!(before, VenueStage::CafeSeated, "rose at once"),
                        VenueStage::CafeStandUp if before == VenueStage::CafeSeated => {
                            rose.insert(c.id, time);
                            if let Some(friend) = counter.friend_of(c.id) && let Some(&t) = rose.get(&friend) && time - t < 60.0 {
                                apart.push(time - t);
                            }
                        }
                        _ => {}
                    }
                }
                last.insert(c.id, (stage, c.pos, r.hint_progress));
                match r.activity_hint {
                    NpcActivityHint::SitPhone => {
                        assert!(r.set_down[0].is_finite() || c.y > v.floor_y + 0.2, "the cup is gone");
                        phones += 1;
                    }
                    NpcActivityHint::WaitPhone => waiting_phones += 1,
                    NpcActivityHint::SitDrink => {
                        assert!(r.hint_progress.is_finite() && r.set_down[0].is_nan(), "one cup in the hand, one on the table");
                        sips += usize::from(r.hint_progress > 0.3);
                    }
                    _ => {}
                }
                cups_down += usize::from(r.set_down[0].is_finite());
                if stage == VenueStage::CafeSeated {
                    let seat = v.slots[slot.unwrap() as usize].pos;
                    assert!((seat[0] - c.pos[0]).hypot(seat[2] - c.pos[1]) < 0.02, "{} sits beside the chair", c.id);
                    let at = c.last_social.look_at_world;
                    looks_at_door += usize::from((at[0] - v.entrance_inside[0]).hypot(at[2] - v.entrance_inside[2]) < 0.01);
                }
            }
        }
        let share = f64::from(looked) / f64::from(sat.max(1));
        println!("{} pairs met, looked at each other {share:.2} of the time, rose {apart:?} s apart; phones {phones}, waiting {waiting_phones}, looks at the door {looks_at_door}, sips {sips}, cups put down {cups_down}", met.len());
        assert!(!out.npc_rich.is_empty() && !met.is_empty(), "no friends met");
        assert!((0.38..0.62).contains(&share), "looked at each other {share:.2} of the time");
        assert!(spoke.len() >= 2, "one of them never spoke");
        assert!(apart.iter().all(|&s| s < 2.0), "friends rose {apart:?} s apart");
        assert!(phones > 0 && waiting_phones > 0 && looks_at_door > 0 && sips > 0 && cups_down > 0);
    }
}
