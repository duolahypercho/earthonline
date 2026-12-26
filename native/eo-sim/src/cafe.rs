//! (`--npc-life`, where a cafe has a walk-in room) A cafe's working day, on the venues' own slots
//! and lines (`venues.rs`): guests queue, order at the till, wait for their cup, sit and drink it or
//! take it along; a barista takes each order, grinds, brews, steams the milk and hands it over, in
//! that order and one cup at a time, and wipes and fills up between guests. Guests and barista are
//! residents (`life.rs`) with a home they come from and go back to. At closing nobody new is let in,
//! the guests finish and go, and the barista cleans up, leaves and locks (`Day`).
//!
//! A cafe is a data record (`public/data/interiors/`), good for any building on any map: `Placing`
//! puts it behind a shopfront. With no cafe registered nothing here runs.

use std::collections::{BTreeMap, VecDeque};

use eo_data::places::PlaceKind;
use serde::Deserialize;

pub(crate) mod decision;
pub use decision::{CafeCandidates, CafeDecision, CafeDiagnostics, CafeIntent, CafeOutcome, MenuItem};
use crate::geom::{self, P2};
use crate::life::{AgeGroup, Citizen, CitizenLeg, CitizenProfile, LifeSim, RESIDENT_WALKER_ID_BASE, ScheduleBlock, VenueStage, WalkPurpose};
use crate::network::Network;
use crate::output::{AVATAR_DEFAULT, HeldPropKind, ID_NONE};
use crate::rng::Key;
use crate::social::Personality;
use crate::venues::{InteriorNavNode, SlotId, SlotSpec, SmartSlotKind, VenueId, VenueKind, VenueLayout};

/// What the barista does at one place. The discriminant is the place's slot `group`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Work {
    Order,
    Grind,
    Brew,
    Steam,
    Serve,
    Wipe,
    Stock,
}

impl Work {
    pub const ALL: [Work; 7] = [Work::Order, Work::Grind, Work::Brew, Work::Steam, Work::Serve, Work::Wipe, Work::Stock];

    pub fn name(self) -> &'static str {
        ["order", "grind", "brew", "steam", "serve", "wipe", "stock"][self as usize]
    }

    /// Seconds at the place. A shot runs 20 to 30 s (the Specialty Coffee Association's espresso);
    /// the others are choices.
    pub fn seconds(self) -> f64 {
        [18.0, 9.0, 26.0, 20.0, 4.0, 12.0, 14.0][self as usize]
    }

    /// Between guests: dropped at once when one comes to the till.
    pub fn idle(self) -> bool {
        matches!(self, Work::Wipe | Work::Stock)
    }
}

/// See `public/data/interiors/cafe-01.json` for the frame and the units.
#[derive(Clone, Debug, Deserialize)]
pub struct CafeRecord {
    pub id: String,
    pub size: [f64; 3],
    pub door: [f64; 2],
    pub till: [f64; 2],
    pub queue: Vec<[f64; 2]>,
    pub waiting: Vec<[f64; 3]>,
    pub pickup: [f64; 2],
    pub work: BTreeMap<String, [f64; 3]>,
    /// x, z, heading, seat height, table.
    pub seats: Vec<[f64; 5]>,
    /// Active, verified placements in the order of the seat records.
    #[serde(skip)]
    pub seat_support: Vec<crate::interaction::SeatSupport>,
    /// Contact surfaces measured from the loaded, placed furnishings.
    #[serde(skip)]
    pub counter_geometry: Option<crate::interaction::CounterGeometry>,
    /// x, z, radius, height.
    pub tables: Vec<[f64; 4]>,
    /// x from, x to, z from, z to, height.
    pub solid: Vec<[f64; 5]>,
    pub paths: Vec<Vec<[f64; 2]>>,
    pub hours: [f64; 2],
    pub sit_minutes: [f64; 2],
    pub to_go: f64,
    pub busy: Vec<f64>,
}

/// Where a record stands: the middle of its glass at floor height, the unit direction into the room,
/// and whether left and right are swapped.
#[derive(Clone, Copy, Debug)]
pub struct Placing {
    pub origin: [f64; 3],
    pub into: [f64; 2],
    pub mirrored: bool,
}

impl Placing {
    pub fn point(&self, x: f64, z: f64) -> [f64; 3] {
        let x = if self.mirrored { -x } else { x };
        let [ix, iz] = self.into;
        [self.origin[0] - iz * x + ix * z, self.origin[1], self.origin[2] + ix * x + iz * z]
    }

    pub fn heading(&self, degrees: f64) -> f64 {
        let (s, c) = degrees.to_radians().sin_cos();
        let s = if self.mirrored { -s } else { s };
        let [ix, iz] = self.into;
        (ix * c - iz * s).atan2(iz * c + ix * s)
    }
}

pub use crate::cafe_life::{claim_seat, footrest_height};

impl CafeRecord {
    pub fn parse(text: &str) -> Result<Self, String> {
        let r: Self = serde_json::from_str(text).map_err(|e| e.to_string())?;
        if let Some(w) = Work::ALL.iter().find(|w| !r.work.contains_key(w.name())) {
            return Err(format!("cafe {}: no place to {}", r.id, w.name()));
        }
        if r.busy.len() != 24 || r.seats.is_empty() || r.queue.is_empty() || r.waiting.is_empty() || r.paths.is_empty() {
            return Err(format!("cafe {}: needs seats, a line, waiting places, paths and 24 hours of `busy`", r.id));
        }
        Ok(r)
    }

    pub fn open_at(&self, hour: f64) -> bool {
        PlaceKind::is_open_hours([self.hours[0] as f32, self.hours[1] as f32], hour)
    }

    /// The venue residents walk into, standing at `at` in `building_id`.
    pub fn layout(&self, building_id: &str, name: &str, at: &Placing) -> VenueLayout {
        let mut slots = Vec::new();
        let mut slot = |kind, x: f64, z: f64, degrees: f64, group: usize, queue_order: usize, duration_s: f64| {
            slots.push(SlotSpec {
                kind,
                pos: at.point(x, z),
                heading: at.heading(degrees),
                group: group as u16,
                queue_order: queue_order as u8,
                duration_s,
            });
        };
        for w in Work::ALL {
            let [x, z, h] = self.work[w.name()];
            slot(SmartSlotKind::CafeCounter, x, z, h, w as usize, 0, w.seconds());
        }
        // the till is a checkout lane with one place to stand and a line behind it
        let [x, z, h] = self.work[Work::Order.name()];
        slot(SmartSlotKind::CheckoutRegisterCashier, x, z, h, 0, 0, 0.0);
        slot(SmartSlotKind::CheckoutRegisterShopper, self.till[0], self.till[1], 0.0, 0, 0, 0.0);
        let mut ahead = self.till;
        for (i, &[x, z]) in self.queue.iter().enumerate() {
            slot(SmartSlotKind::CheckoutQueueSlot, x, z, (ahead[0] - x).atan2(ahead[1] - z).to_degrees(), 0, i, 0.0);
            ahead = [x, z];
        }
        slot(SmartSlotKind::CafePickup, self.pickup[0], self.pickup[1], 0.0, 0, 0, 1.2);
        for &[x, z, h] in &self.waiting {
            slot(SmartSlotKind::CafePickup, x, z, h, 1, 0, 0.0);
        }
        for &[x, z, h, _, table] in &self.seats {
            slot(SmartSlotKind::CafeSeat, x, z, h, table as usize, 0, self.sit_minutes[0] * 60.0);
        }
        let mut nav_nodes: Vec<InteriorNavNode> = Vec::new();
        let mut nav_edges = Vec::new();
        for path in &self.paths {
            let mut last = None;
            for &[x, z] in path {
                let p = at.point(x, z);
                let i = nav_nodes.iter().position(|n| (n.pos[0] - p[0]).hypot(n.pos[2] - p[2]) < 1e-3).unwrap_or_else(|| {
                    nav_nodes.push(InteriorNavNode { pos: p });
                    nav_nodes.len() - 1
                });
                if let Some(l) = last {
                    nav_edges.push((l, i));
                }
                last = Some(i);
            }
        }
        VenueLayout {
            building_id: building_id.into(),
            name: name.into(),
            kind: VenueKind::Cafe,
            floor_y: at.origin[1],
            entrance_outside: at.point(self.door[0], self.door[1] - 1.2),
            entrance_inside: at.point(self.door[0], self.door[1] + 0.55),
            door_center: at.point(self.door[0], self.door[1]),
            door_normal: [-at.into[0], -at.into[1]],
            radius_m: self.size[0].hypot(self.size[2]),
            slots,
            nav_nodes,
            nav_edges,
            cafe: Some(std::sync::Arc::new(self.clone())),
        }
    }
}

/// One cup, from the till to the counter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cup {
    pub guest: u32,
    pub milk: bool,
}

/// Where a cafe is in its day. Its lamps are on and its door is unlocked unless it is `Shut`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Day {
    /// Not come upon yet: the hour says what goes on inside.
    #[default]
    Unseen,
    Open,
    /// Past its hours: nobody new is let in. With the last guest gone the barista cleans for so many
    /// seconds more, then goes home.
    Closing(f64),
    Shut,
}

/// The counter of one cafe: what is ordered, what is being made, what stands ready, and what the
/// barista is at.
#[derive(Clone, Debug)]
pub struct Counter {
    pub barista: u32,
    pub work: Work,
    /// Seconds left of `work`, counted only while the barista stands at its place.
    pub left: f64,
    pub ordered: VecDeque<Cup>,
    pub making: Option<Cup>,
    pub ready: Vec<Cup>,
    pub served: u64,
    pub day: Day,
    /// The guest standing at the till, not yet asked.
    pub(crate) at_till: Option<u32>,
    turn: u32,
    /// (`cafe_life.rs`) Seconds the barista has been in, those at which somebody last came to the door,
    /// and whether somebody is in the doorway; the guests who are friends.
    pub(crate) clock: f64,
    pub(crate) door_at: f64,
    pub(crate) in_doorway: bool,
    pub(crate) friends: Vec<[u32; 2]>,
}

impl Default for Counter {
    fn default() -> Self {
        Self {
            barista: ID_NONE,
            work: Work::Wipe,
            left: Work::Wipe.seconds(),
            ordered: VecDeque::new(),
            making: None,
            ready: Vec::new(),
            served: 0,
            day: Day::Unseen,
            at_till: None,
            turn: 0,
            clock: 0.0,
            door_at: f64::NEG_INFINITY,
            in_doorway: false,
            friends: Vec::new(),
        }
    }
}

impl Counter {
    /// A guest stands at the till. True once their order is taken.
    pub fn order(&mut self, guest: u32) -> bool {
        if self.ordered.iter().chain(&self.making).chain(&self.ready).any(|c| c.guest == guest) {
            return true;
        }
        self.at_till = Some(guest);
        false
    }

    pub fn is_ready(&self, guest: u32) -> bool {
        self.ready.iter().any(|c| c.guest == guest)
    }

    /// The guest picks their own cup up.
    pub fn take(&mut self, guest: u32) -> bool {
        let n = self.ready.len();
        self.ready.retain(|c| c.guest != guest);
        n != self.ready.len()
    }

    /// A guest has gone: nothing is made for them any more.
    pub fn forget(&mut self, guest: u32) {
        self.at_till = self.at_till.filter(|&g| g != guest);
        self.friends.retain(|p| !p.contains(&guest));
        self.ordered.retain(|c| c.guest != guest);
        self.ready.retain(|c| c.guest != guest);
        if let Some(c) = self.making.as_mut().filter(|c| c.guest == guest) {
            c.guest = ID_NONE;
        }
    }

    /// `dt` seconds of the barista standing at the place of `work`. True when they are to go to another.
    pub fn step(&mut self, dt: f64) -> bool {
        if self.work.idle() && (self.at_till.is_some() || !self.ordered.is_empty()) {
            self.left = 0.0;
        }
        self.left -= dt;
        if self.left > 0.0 {
            return false;
        }
        let before = self.work;
        match self.work {
            Work::Order => {
                if let Some(guest) = self.at_till.take() {
                    // one in three drinks it black: a choice
                    let milk = Key::new().str("-cafe-milk-").int(guest as u64).draw() < 0.67;
                    self.ordered.push_back(Cup { guest, milk });
                }
            }
            Work::Serve => {
                if let Some(cup) = self.making.take().filter(|c| c.guest != ID_NONE) {
                    self.ready.push(cup);
                    self.served += 1;
                }
            }
            _ => {}
        }
        self.work = match (self.making, self.work) {
            (Some(_), Work::Grind) => Work::Brew,
            (Some(c), Work::Brew) if c.milk => Work::Steam,
            (Some(_), Work::Brew | Work::Steam) => Work::Serve,
            // a cup in hand is finished before anything else; then the till, unless three wait already
            _ if self.at_till.is_some() && self.ordered.len() < 3 => Work::Order,
            _ => match self.ordered.pop_front() {
                Some(cup) => {
                    self.making = Some(cup);
                    Work::Grind
                }
                None => {
                    self.turn += 1;
                    if self.turn % 3 == 0 { Work::Stock } else { Work::Wipe }
                }
            },
        };
        self.left = self.work.seconds();
        self.work != before
    }
}

/// How near a cafe is to the focus for its staff and guests to be there.
const TEND_M: f64 = 240.0;
/// How far off somebody in the street is seen to vanish.
/// estimate: the distance at which new residents are kept out of sight (life.rs `populate_near`).
const SEEN_M: f64 = 75.0;
/// Seconds between one guest setting out and the next.
const ARRIVAL_S: f64 = 12.0;
/// A seated guest drinks for so long, so often.
pub(crate) const SIP_S: f64 = 5.0;
pub(crate) const SIP_EVERY_S: f64 = 38.0;
/// The staff come in this long before the first guest.
/// estimate: enough to walk in, switch on and fill up; a real opening shift starts 30 to 60 minutes ahead.
const SET_UP_H: f64 = 0.25;
/// Guests still sitting at closing time drink up and go within this, each at a moment of their own.
/// estimate: the ten minutes a cafe usually gives its last guests.
pub(crate) const DRINK_UP_S: f64 = 600.0;
/// The barista's cleaning after the last guest.
/// estimate: a small cafe's closing list takes one person 20 to 40 minutes.
const CLEAN_S: f64 = 1200.0;
/// From here a guest reads that the cafe is shut and turns round.
/// estimate: the hours are lettered some 2 cm high on the door.
const READS_SIGN_M: f64 = 3.0;

impl LifeSim {
    /// Keep the walk-in cafes near `focus` staffed while they are open, and send residents who are at
    /// home or at work over as the hour asks (`CafeRecord::busy`). Somebody is chosen, walks there from
    /// that door and back to it; only a cafe first come upon already has guests in it, most of them
    /// sitting and the last two just come in.
    pub(crate) fn tend_cafes(&mut self, net: &Network, focus: P2, hour: f64, time: f64, dt: f64) {
        if self.enable_cafe_life {
            return self.tend_autonomous_cafes(net, focus, hour, time, dt);
        }
        for vid in 0..self.venues.len() as VenueId {
            let v = self.venues.get(vid).unwrap();
            let (Some(counter), Some(day)) = (&v.counter, v.cafe.clone()) else { continue };
            let at = [v.door_center[0], v.door_center[2]];
            let near = geom::hypot(at[0] - focus[0], at[1] - focus[1]) <= TEND_M;
            let (barista, now) = (counter.barista, counter.day);
            let Some(&place) = self.places.by_building(&v.building_id).first() else { continue };
            let open = day.open_at(hour);
            if !(open || day.open_at(hour + SET_UP_H)) {
                self.close_cafe(net, vid, place, at, (hour - day.hours[1]).rem_euclid(24.0) * 3600.0, dt);
                continue;
            }
            if !near {
                if now == Day::Shut {
                    // it opens with nobody there to see it
                    self.counter_mut(vid).day = Day::Unseen;
                }
                continue;
            }
            let first = now == Day::Unseen;
            if first {
                self.open_shift(vid, place, at);
            } else if !self.citizens.iter().any(|c| c.id == barista && in_venue(c, vid)) {
                // the barista comes in to work, and nobody before them
                self.turn_round(net, place, at, barista);
                match self.citizens.iter().position(|c| c.id == barista) {
                    Some(i) if matches!(self.citizens[i].leg, CitizenLeg::InsidePortal { macro_dest: None, .. }) => {
                        self.set_out(net, i, place, at);
                    }
                    Some(_) => {}
                    None => self.open_shift(vid, place, at),
                }
                continue;
            } else if now != Day::Open {
                self.counter_mut(vid).day = Day::Open;
            }
            if !open {
                continue;
            }
            // (those already on their way as it is first come upon are not in it)
            let inside = if first { 0 } else { self.citizens.iter().filter(|c| c.id != barista && (in_venue(c, vid) || bound_for(c, place))).count() };
            let seats = day.seats.len() as f64;
            let want = (day.busy[hour.rem_euclid(24.0) as usize % 24] * seats).round() as usize;
            if inside >= want {
                continue;
            }
            // one at a time once the cafe runs; all at once as it is first come upon
            let slot = (time / ARRIVAL_S).floor();
            if !first && slot == ((time - dt) / ARRIVAL_S).floor() {
                continue;
            }
            let draw = |c: &Citizen| Key::new().int(self.seed as u64).str("-cafe-").int(c.id as u64).sep().int(slot as u64).draw();
            // (draw, who, the place they are in and its door)
            let mut near: Vec<(f64, usize, u32, PlaceKind, P2)> = self
                .citizens
                .iter()
                .enumerate()
                .filter(|(_, c)| c.profile.age_group == AgeGroup::Adult)
                .filter_map(|(i, c)| match c.leg {
                    CitizenLeg::InsidePortal { place_id, place_kind: kind @ (PlaceKind::Home | PlaceKind::Workplace), macro_dest: None, .. } => {
                        let door = self.places.get(place_id).map_or(c.pos, |p| p.door.pos);
                        Some((draw(c), i, place_id, kind, door))
                    }
                    // on the way there, and nobody sees that they are there already
                    _ if first && bound_for(c, place) && !self.is_near_in_view(net, focus, c.pos, SEEN_M) => {
                        Some((draw(c), i, c.home_place, PlaceKind::Home, c.pos))
                    }
                    _ => None,
                })
                .filter(|n| first || geom::hypot(n.4[0] - at[0], n.4[1] - at[1]) <= 450.0)
                .collect();
            let walks = |n: usize| bound_for(&self.citizens[n], place);
            near.sort_by(|a, b| walks(b.1).cmp(&walks(a.1)).then(a.0.total_cmp(&b.0)));
            near.truncate(if first { want } else { 1 });
            let sitting = near.len() - (near.len() / 2).min(2);
            for (n, (draw, i, from, kind, door)) in near.into_iter().enumerate() {
                if kind == PlaceKind::Workplace {
                    self.after_exit.insert(self.citizens[i].id, (from, kind, door));
                }
                if first && n < sitting {
                    self.seat_guest(vid, place, i, draw);
                    continue;
                }
                if first {
                    let v = self.venues.get(vid).unwrap();
                    let come_in = if n == sitting { v.entrance_inside } else { v.entrance_outside };
                    let c = &mut self.citizens[i];
                    (c.pos, c.y, c.materialized, c.speed) = ([come_in[0], come_in[2]], f64::NAN, true, 0.0);
                    c.leg = in_cafe(vid, place, VenueStage::CafeEnter, None, 0.0);
                } else {
                    self.set_out(net, i, place, at);
                }
            }
        }
    }

    /// A cafe `since_s` seconds past its hours: the guests inside are served and finish, then the
    /// barista cleans, goes home and locks. One nobody has looked at is as the hour has it.
    fn close_cafe(&mut self, net: &Network, vid: VenueId, place: u32, at: P2, since_s: f64, dt: f64) {
        let counter = self.counter_mut(vid);
        let barista = counter.barista;
        match counter.day {
            Day::Shut => {}
            Day::Unseen if since_s >= CLEAN_S => counter.day = Day::Shut,
            Day::Unseen => {
                self.open_shift(vid, place, at);
                self.counter_mut(vid).day = Day::Closing(CLEAN_S - since_s);
            }
            Day::Open => {
                counter.day = Day::Closing(CLEAN_S);
                for c in &mut self.citizens {
                    if let CitizenLeg::InVenue { venue_id, stage: VenueStage::CafeSeated, dwell_s, .. } = &mut c.leg
                        && *venue_id == vid
                    {
                        *dwell_s = dwell_s.min(DRINK_UP_S * Key::new().int(c.id as u64).str("-cafe-last-").draw());
                    }
                }
            }
            Day::Closing(left) => {
                let on_shift = self.citizens.iter().position(|c| c.id == barista && in_venue(c, vid));
                if self.citizens.iter().any(|c| c.id != barista && in_venue(c, vid)) {
                    // the last guests
                } else if let Some(i) = on_shift {
                    self.counter_mut(vid).day = Day::Closing((left - dt).max(0.0));
                    if left <= 0.0 && matches!(self.citizens[i].leg, CitizenLeg::InVenue { stage: VenueStage::CafeWork, .. }) {
                        self.go_home(net, i);
                    }
                } else {
                    self.counter_mut(vid).day = Day::Shut;
                }
            }
        }
        self.turn_round(net, place, at, barista);
    }

    /// Whoever comes to the door of a cafe that is not open goes back to where they came from.
    fn turn_round(&mut self, net: &Network, place: u32, at: P2, barista: u32) {
        for i in 0..self.citizens.len() {
            let c = &self.citizens[i];
            if c.id == barista || !bound_for(c, place) || geom::hypot(c.pos[0] - at[0], c.pos[1] - at[1]) > READS_SIGN_M {
                continue;
            }
            match self.after_exit.remove(&self.citizens[i].id) {
                Some((back, kind, pos)) => self.begin_trip_to(net, i, back, kind, pos),
                None => self.go_home(net, i),
            }
        }
    }

    fn counter_mut(&mut self, vid: VenueId) -> &mut Counter {
        self.venues.get_mut(vid).unwrap().counter.as_mut().unwrap()
    }

    /// Resident `i`, indoors, leaves by that door for the cafe.
    fn set_out(&mut self, net: &Network, i: usize, place: u32, at: P2) {
        let door = match self.citizens[i].leg {
            CitizenLeg::InsidePortal { place_id, .. } => self.places.get(place_id).map(|p| p.door.pos),
            _ => None,
        };
        let c = &mut self.citizens[i];
        (c.pos, c.y, c.materialized) = (door.unwrap_or(c.pos), f64::NAN, true);
        self.begin_trip_to(net, i, place, PlaceKind::Cafe, at);
    }

    fn go_home(&mut self, net: &Network, i: usize) {
        let home = self.citizens[i].home_place;
        let pos = self.places.get(home).map_or(self.citizens[i].pos, |p| p.door.pos);
        self.begin_trip_to(net, i, home, PlaceKind::Home, pos);
    }

    /// A resident with this cafe for a workplace, at the counter.
    fn open_shift(&mut self, vid: VenueId, place: u32, at: P2) {
        let id = self.citizens.len() as u32;
        let v = self.venues.get_mut(vid).unwrap();
        let counter = v.counter.as_mut().unwrap();
        *counter = Counter { barista: id, served: counter.served, day: Day::Open, ..Default::default() };
        let Some(s) = v.slots.iter().find(|s| s.kind == SmartSlotKind::CafeCounter && s.group == Work::Wipe as u16) else { return };
        let (pos, y, yaw) = ([s.pos[0], s.pos[2]], s.pos[1], s.heading);
        for lane in 0..v.checkout_lanes.len() {
            v.assign_cashier(lane, id);
        }
        let home = self.places.nearest_of_kind(PlaceKind::Home, at[0], at[1], 600.0).unwrap_or(ID_NONE);
        self.citizens.push(Citizen {
            id,
            walker_id: RESIDENT_WALKER_ID_BASE + id,
            home_place: home,
            work_place: place,
            favorite_supermarket: ID_NONE,
            favorite_cafe: place,
            profile: CitizenProfile::default(),
            dog: None,
            avatar_override: AVATAR_DEFAULT,
            hero_candidate: false,
            personality: Personality::for_citizen(id, self.seed),
            cruise_speed: 1.25,
            schedule: vec![ScheduleBlock { start_hour: 0.0, place_id: home, place_kind: PlaceKind::Home, is_cashier_shift: false, is_dog_walk: false }],
            active_block: 0,
            owned_car: None,
            leg: in_cafe(vid, place, VenueStage::CafeWork, None, 0.0),
            materialized: true,
            pos,
            y,
            yaw,
            speed: 0.0,
            gait: 0.0,
            held_prop: HeldPropKind::None,
            last_social: Default::default(),
            audio_events: 0,
            car_audio_events: 0,
        });
    }

    // Preserve the legacy choice by index, among seats that leave the
    // service line usable for a guest arriving later in the day.
    fn choose_seat(v: &mut crate::venues::Venue, id: u32, n: usize) -> Option<SlotId> {
        let free: Vec<_> = v.slots.iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat && s.is_free() && crate::cafe_life::clear_of_service(v, s))
            .map(|s| s.id)
            .collect();
        let seat = *free.get(n % free.len().max(1))?;
        v.slots[seat as usize].occupant = id;
        Some(seat)
    }

    /// Someone already sitting there, part of their time gone.
    fn seat_guest(&mut self, vid: VenueId, place: u32, i: usize, draw: f64) {
        let id = self.citizens[i].id;
        let v = self.venues.get_mut(vid).unwrap();
        let n = (draw * 997.0) as usize;
        let seat = Self::choose_seat(v, id, n);
        let Some(sid) = seat else { return };
        let s = &v.slots[sid as usize];
        // a friend already there leaves when they do
        let friend = v.counter.as_ref().and_then(|c| c.friend_of(id));
        let left = self.citizens.iter().find(|c| Some(c.id) == friend).and_then(|c| match c.leg {
            CitizenLeg::InVenue { stage: VenueStage::CafeSeated, dwell_s, .. } => Some(dwell_s),
            _ => None,
        });
        let c = &mut self.citizens[i];
        (c.pos, c.y, c.yaw, c.speed, c.materialized) = ([s.pos[0], s.pos[2]], s.pos[1], s.heading, 0.0, true);
        c.leg = in_cafe(vid, place, VenueStage::CafeSeated, Some(sid), left.unwrap_or(s.duration_s * (0.2 + draw)));
    }

    /// One step of a guest or the barista standing where they were going (`step_in_venue`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn step_cafe(
        &mut self,
        idx: usize,
        dt: f64,
        vid: VenueId,
        stage: &mut VenueStage,
        nav_path: &mut Vec<[f64; 3]>,
        nav_idx: &mut usize,
        slot_id: &mut Option<SlotId>,
        dwell_s: &mut f64,
        checkout_lane: &mut Option<u16>,
    ) {
        let life = self.enable_cafe_life;
        if matches!(*stage, VenueStage::CafeSitDown | VenueStage::CafeStandUp) || life && *stage == VenueStage::CafeSeated {
            self.step_seat(idx, dt, vid, stage, nav_path, nav_idx, slot_id, dwell_s);
            return;
        }
        if life {
            return self.decide_cafe_action(idx, dt, vid, stage, nav_path, nav_idx, slot_id, dwell_s, checkout_lane);
        }
        let c = &mut self.citizens[idx];
        let id = c.id;
        let v = self.venues.get_mut(vid).unwrap();
        let from = [c.pos[0], v.floor_y, c.pos[1]];
        let served = v.counter.as_ref().map_or(0, |c| c.served);
        let open = v.counter.as_ref().is_some_and(|c| c.day == Day::Open);
        let draw = |salt: &str| Key::new().int(id as u64).str("-cafe-").str(salt).sep().int(served).draw();
        // the place next gone to: `None` is the door
        let mut go: Option<Option<SlotId>> = None;
        match *stage {
            VenueStage::CafeEnter if v.counter.as_ref().is_some_and(|c| c.barista == id) => {
                // in for the day
                *v.counter.as_mut().unwrap() = Counter { barista: id, served, day: Day::Open, ..Default::default() };
                let wipe = v.slots.iter().find(|s| s.kind == SmartSlotKind::CafeCounter && s.group == Work::Wipe as u16);
                (*stage, go) = (VenueStage::CafeWork, wipe.map(|s| Some(s.id)));
            }
            VenueStage::CafeEnter if !open => (*stage, go) = (VenueStage::ExitVenue, Some(None)),
            VenueStage::CafeEnter => match v.join_checkout_queue(id, 1, 40.0 + 80.0 * c.personality.patience as f64) {
                Some((lane, q)) => {
                    (*stage, *checkout_lane, go) = (VenueStage::CheckoutQueue, Some(lane), Some(Some(q)));
                }
                // a line out of the door: not today
                None => (*stage, go) = (VenueStage::ExitVenue, Some(None)),
            },
            VenueStage::CheckoutRegister => {
                if v.counter.as_mut().unwrap().order(id) {
                    *stage = VenueStage::CafeWait;
                    if let Some(wait) = decision::reserve_waiting_spot(v, id, false) {
                        *slot_id = Some(wait);
                        go = Some(Some(wait));
                    }
                }
            }
            VenueStage::CafeWait => {
                let free = v.slots.iter().find(|s| s.kind == SmartSlotKind::CafePickup && s.group == 0 && s.is_free()).map(|s| s.id);
                if v.counter.as_ref().unwrap().is_ready(id) && let Some(at) = free {
                    if checkout_lane.take().is_some() {
                        v.leave_checkout(id);
                    }
                    if let Some(old) = slot_id.take() {
                        v.release_slot(old, id);
                    }
                    v.slots[at as usize].occupant = id;
                    (*stage, *dwell_s, go) = (VenueStage::CafePickup, v.slots[at as usize].duration_s, Some(Some(at)));
                }
            }
            VenueStage::CafePickup => {
                *dwell_s -= dt;
                if *dwell_s <= 0.0 {
                    v.counter.as_mut().unwrap().take(id);
                    c.held_prop = HeldPropKind::CoffeeCup;
                    if let Some(old) = slot_id.take() {
                        v.release_slot(old, id);
                    }
                    let day = v.cafe.clone().unwrap();
                    let meets = v.counter.as_ref().is_some_and(|c| c.friend_of(id).is_some());
                    let stay = open && (meets || draw("stay") >= day.to_go);
                    let (n, minutes) = ((draw("seat") * 997.0) as usize, day.sit_minutes[0] + draw("long") * (day.sit_minutes[1] - day.sit_minutes[0]));
                    let seat = if stay { Self::choose_seat(v, id, n) } else { None };
                    match seat {
                        Some(seat) => (*stage, *dwell_s, go) = (VenueStage::CafeSeated, minutes * 60.0, Some(Some(seat))),
                        None => (*stage, go) = (VenueStage::ExitVenue, Some(None)),
                    }
                }
            }
            VenueStage::CafeSeated => {
                *dwell_s -= dt;
                // the cup stands on the table between sips
                let phase = (*dwell_s + id as f64 * 7.3).rem_euclid(SIP_EVERY_S);
                c.held_prop = if phase < SIP_S { HeldPropKind::CoffeeCup } else { HeldPropKind::None };
                if *dwell_s <= 0.0 {
                    c.held_prop = HeldPropKind::None;
                    if let Some(old) = slot_id.take() {
                        v.release_slot(old, id);
                    }
                    (*stage, go) = (VenueStage::ExitVenue, Some(None));
                }
            }
            VenueStage::CafeWork => {
                let counter = v.counter.as_mut().unwrap();
                if counter.step(dt) {
                    let work = counter.work as u16;
                    go = v.slots.iter().find(|s| s.kind == SmartSlotKind::CafeCounter && s.group == work).map(|s| Some(s.id));
                }
            }
            _ => {}
        }
        if let Some(to) = go {
            *slot_id = to;
            let goal = to.map_or(v.entrance_outside, |s| v.slots[s as usize].pos);
            *nav_path = v.find_path(from, goal);
            // The legacy seated stage has no separate sitting transition.
            // Finish the checked bench transfer on the route itself.
            if *stage == VenueStage::CafeSeated
                && let Some(last) = nav_path.last()
                && *last != goal && v.bench_heading([last[0], last[2]], [goal[0], goal[2]]).is_some()
            {
                nav_path.push(goal);
            }
            *nav_idx = 0;
        }
    }
}

fn in_cafe(venue_id: VenueId, place_id: u32, stage: VenueStage, slot_id: Option<SlotId>, dwell_s: f64) -> CitizenLeg {
    CitizenLeg::InVenue { venue_id, place_id, stage, nav_path: Vec::new(), nav_idx: 0, slot_id, dwell_s, shelves_left: 0, checkout_lane: None }
}

fn in_venue(c: &Citizen, vid: VenueId) -> bool {
    matches!(c.leg, CitizenLeg::InVenue { venue_id, .. } if venue_id == vid)
}

fn bound_for(c: &Citizen, place: u32) -> bool {
    matches!(c.leg, CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(p), .. } if p == place)
}

#[cfg(test)]
mod field_tests;
#[cfg(test)]
mod placement_tests;

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use crate::{SignalTiming, Standards, navigation::WalkMap, vehicles::Fleet, venues::VenueRegistry};
    use eo_data::places::{DoorAnchor, Place, PlaceIndex};
    use std::collections::HashMap;
    use std::sync::Arc;

    const RECORD: &str = include_str!("../../../public/data/interiors/cafe-01.json");

    pub(crate) fn record() -> CafeRecord {
        CafeRecord::parse(RECORD).unwrap()
    }

    /// Everywhere a guest or the barista goes is clear of the bar, the bench and the tables, and
    /// within the walls.
    #[test]
    fn every_way_and_place_in_the_cafe_is_clear_of_its_furniture() {
        let r = record();
        let half = r.size[0] / 2.0;
        let clear = |x: f64, z: f64, pad: f64, what: &str| {
            assert!(x.abs() < half - 0.2 && z < r.size[2] - 0.2, "{what} ({x:.2}, {z:.2}) is in a wall");
            for b in &r.solid {
                assert!(x < b[0] - pad || x > b[1] + pad || z < b[2] - pad || z > b[3] + pad, "{what} ({x:.2}, {z:.2}) is in {b:?}");
            }
            for t in &r.tables {
                assert!((x - t[0]).hypot(z - t[1]) > t[2] + pad, "{what} ({x:.2}, {z:.2}) is in the table {t:?}");
            }
        };
        for path in &r.paths {
            for w in path.windows(2) {
                for i in 0..=20 {
                    let t = i as f64 / 20.0;
                    clear(w[0][0] + (w[1][0] - w[0][0]) * t, w[0][1] + (w[1][1] - w[0][1]) * t, 0.2, "a way");
                }
            }
        }
        for p in r.queue.iter().chain([&r.till, &r.pickup]) {
            clear(p[0], p[1], 0.25, "a guest");
        }
        for (k, p) in &r.work {
            clear(p[0], p[1], 0.25, k);
        }
        for p in &r.waiting {
            clear(p[0], p[1], 0.25, "a waiting place");
        }
        for (i, a) in r.queue.iter().enumerate() {
            for b in &r.queue[i + 1..] {
                assert!((a[0] - b[0]).hypot(a[1] - b[1]) > 0.55, "the line is too tight");
            }
        }
    }

    #[test]
    fn a_placed_cafe_faces_the_street_it_stands_on_mirrored_or_not() {
        let north = Placing { origin: [10.0, 2.0, 20.0], into: [0.0, -1.0], mirrored: false };
        assert_eq!(north.point(1.0, 3.0), [11.0, 2.0, 17.0]);
        assert!((north.heading(90.0) - std::f64::consts::FRAC_PI_2).abs() < 1e-9);
        assert!((north.heading(0.0).abs() - std::f64::consts::PI).abs() < 1e-9);
        let turned = Placing { mirrored: true, ..north };
        assert_eq!(turned.point(1.0, 3.0), [9.0, 2.0, 17.0]);
        assert!((turned.heading(90.0) + std::f64::consts::FRAC_PI_2).abs() < 1e-9);
    }

    #[test]
    fn the_barista_makes_each_cup_in_order_and_drops_the_cloth_for_a_guest() {
        let mut c = Counter::default();
        assert!(c.work.idle());
        assert!(!c.order(7));
        assert!(c.step(0.1), "a guest at the till ends the wiping");
        assert_eq!(c.work, Work::Order);
        let mut seen = vec![c.work];
        let mut waiting = vec![8, 9];
        for _ in 0..4000 {
            if c.order(7) && let Some(&g) = waiting.first() && c.order(g) {
                waiting.remove(0);
            }
            if c.step(0.1) || c.work != *seen.last().unwrap() {
                seen.push(c.work);
            }
        }
        assert_eq!(c.ready.iter().map(|c| c.guest).collect::<Vec<_>>(), [7, 8, 9]);
        assert_eq!(c.served, 3);
        for w in seen.windows(2) {
            let ok = match w[0] {
                Work::Grind => w[1] == Work::Brew,
                Work::Brew => matches!(w[1], Work::Steam | Work::Serve),
                Work::Steam => w[1] == Work::Serve,
                _ => true,
            };
            assert!(ok, "{:?} after {:?}", w[1], w[0]);
        }
        c.forget(8);
        assert!(!c.is_ready(8) && c.is_ready(9));
        assert!(c.take(9) && !c.take(9));
    }

    /// The cafe with forty neighbours and an office across the street, as its door faces it.
    pub(crate) fn town(hour: f64) -> (Network, LifeSim, VenueId, Placing) {
        town_seed(hour, 5)
    }

    pub(crate) fn town_seed(hour: f64, seed: u32) -> (Network, LifeSim, VenueId, Placing) {
        let paths = eo_data::DataPaths::discover().unwrap();
        let mut net = Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        net.walk_map = Some(Arc::new(WalkMap::default()));
        let at = Placing { origin: [0.0, 1.5, 0.0], into: [0.0, -1.0], mirrored: false };
        let place = |id: u32, building: &str, kind, pos: P2| Place {
            id,
            building_id: building.into(),
            name: building.into(),
            kind,
            door: DoorAnchor { pos, normal: [0.0, 1.0] },
            centroid: pos,
            residential_units: 1,
            storeys: 2,
            open_hours: [0.0, 24.0],
        };
        let mut places = vec![place(0, "cafe", PlaceKind::Cafe, [0.4, 1.0])];
        for i in 0..40u32 {
            places.push(place(1 + i, &format!("home{i}"), PlaceKind::Home, [-60.0 + 3.0 * i as f64, 14.0]));
        }
        places.push(place(41, "office", PlaceKind::Workplace, [20.0, 14.0]));
        let mut venues = VenueRegistry::new();
        let vid = venues.register(record().layout("cafe", "Corner cafe", &at));
        let stalls = crate::stalls::StallRegistry::new(crate::stalls::ParkingDims::bundled().unwrap());
        let mut life = LifeSim::new(seed, Arc::new(PlaceIndex::from_places(places)), stalls, venues);
        life.enable_vehicles = false;
        life.enable_social = false;
        life.populate_near(&net, [0.0, 0.0], 300.0, 40, hour);
        (net, life, vid, at)
    }

    /// Two hours of a cafe with forty neighbours: people come, order, get their own cup, sit apart,
    /// and leave; nobody jumps, and the barista is at the till for every order.
    #[test]
    fn a_morning_in_the_cafe() {
        let (net, mut life, vid, at) = town(9.0);
        let fleet = Fleet::default();
        let (mut ordered, mut cups, mut sips, mut left) = (HashMap::new(), 0, 0, 0);
        let mut from_work = 0;
        let mut works = std::collections::HashSet::new();
        let mut last: HashMap<u32, (P2, bool)> = HashMap::new();
        let dt = 0.1;
        for i in 0..72_000 {
            let time = i as f64 * dt;
            life.step(&net, &fleet, [0.0, 0.0], 9.0 + time / 3600.0, time, dt, &[]);
            let v = life.venues.get(vid).unwrap();
            let counter = v.counter.as_ref().unwrap();
            works.insert(counter.work);
            let mut seats = HashMap::new();
            for c in life.citizens.iter().filter(|c| c.materialized) {
                let CitizenLeg::InVenue { stage, slot_id, .. } = &c.leg else {
                    if last.remove(&c.id).is_some() {
                        left += 1;
                    }
                    continue;
                };
                if let Some((p, true)) = last.get(&c.id) {
                    assert!(geom::hypot(p[0] - c.pos[0], p[1] - c.pos[1]) < 0.4, "{} jumped in {stage:?}", c.id);
                }
                last.insert(c.id, (c.pos, true));
                match stage {
                    VenueStage::CafeWait if ordered.insert(c.id, ()).is_none() => {
                        let b = life.citizens.iter().find(|b| b.id == counter.barista).unwrap();
                        let till = at.point(1.2, 5.62);
                        assert!(geom::hypot(b.pos[0] - till[0], b.pos[1] - till[2]) < 1.2, "an order taken from {:?}", b.pos);
                    }
                    VenueStage::CafePickup => assert!(counter.is_ready(c.id) || c.held_prop == HeldPropKind::CoffeeCup),
                    VenueStage::CafeSeated => {
                        assert_eq!(seats.insert(slot_id.unwrap(), c.id), None, "two in one seat");
                        sips += usize::from(c.held_prop == HeldPropKind::CoffeeCup);
                    }
                    _ => {}
                }
            }
            cups = counter.served;
            from_work = from_work.max(life.after_exit.len());
            if i == 1200 {
                assert!(!ordered.is_empty() && cups > 0, "nobody was served in the first two minutes");
            }
        }
        println!("orders {}, cups {cups}, seconds of sipping {:.0}, gone home {left}", ordered.len(), sips as f64 * dt);
        assert!(from_work > 0, "nobody came over from work");
        assert!(ordered.len() >= 10 && cups >= 10 && sips > 100 && left >= 8);
        assert_eq!(works.len(), Work::ALL.len(), "the barista never got to all of it: {works:?}");
    }

    /// From two minutes before closing: nobody new comes in, the last guests finish and go, the
    /// barista cleans and goes last, and the door is locked and the lamps are off until the barista
    /// is back in the morning, before the first guest.
    #[test]
    fn a_cafe_closes_after_its_last_guest_and_its_barista() {
        let (net, mut life, vid, _) = town(16.96);
        let fleet = Fleet::default();
        let dt = 0.1;
        let shut_at = record().hours[1];
        let inside = |life: &LifeSim| -> (Vec<u32>, bool) {
            let barista = life.venues.get(vid).unwrap().counter.as_ref().unwrap().barista;
            let all: Vec<u32> = life.citizens.iter().filter(|c| in_venue(c, vid)).map(|c| c.id).collect();
            (all.iter().copied().filter(|&c| c != barista).collect(), all.contains(&barista))
        };
        let day = |life: &LifeSim| life.venues.get(vid).unwrap().counter.as_ref().unwrap().day;
        let mut at_closing: Option<Vec<u32>> = None;
        let (mut last_guest, mut barista_out) = (0.0, 0.0);
        for i in 0..36_000 {
            let time = i as f64 * dt;
            let hour = 16.96 + time / 3600.0;
            life.step(&net, &fleet, [0.0, 0.0], hour, time, dt, &[]);
            let (guests, barista) = inside(&life);
            if hour < shut_at {
                assert!(barista && day(&life) == Day::Open);
                continue;
            }
            let known = at_closing.get_or_insert_with(|| guests.clone());
            for g in &guests {
                let turned_away = life.citizens.iter().any(|c| c.id == *g && matches!(c.leg, CitizenLeg::InVenue { stage: VenueStage::CafeEnter | VenueStage::ExitVenue, .. }));
                assert!(known.contains(g) || turned_away, "{g} was let in after closing");
            }
            if !guests.is_empty() {
                assert!(barista, "the barista left a guest behind");
                last_guest = time;
            }
            if barista {
                assert_ne!(day(&life), Day::Shut);
                barista_out = time;
            } else if day(&life) == Day::Shut {
                break;
            }
        }
        assert!(at_closing.is_some_and(|g| !g.is_empty()), "nobody was in at closing time");
        assert_eq!(day(&life), Day::Shut, "still not shut an hour later");
        println!("the last guest left {:.0} s and the barista {:.0} s after closing", last_guest - 144.0, barista_out - 144.0);
        assert!(barista_out - last_guest > CLEAN_S * 0.9, "the barista hardly cleaned");
        // a day later
        let mut back = None;
        for i in 0..15_000 {
            let time = 40_000.0 + i as f64 * dt;
            let hour = 6.2 + i as f64 * dt / 3600.0;
            life.step(&net, &fleet, [0.0, 0.0], hour, time, dt, &[]);
            let (guests, barista) = inside(&life);
            assert!(back.is_some() || guests.is_empty(), "a guest was in before the barista");
            if barista && back.is_none() {
                back = Some(hour);
            }
        }
        assert!(back.is_some_and(|h| h > 6.25 && h < 6.5), "the barista came in at {back:?}");
        assert_eq!(day(&life), Day::Open);
        assert!(!inside(&life).0.is_empty(), "nobody came for breakfast");
    }

    /// Come upon at night it is dark and empty; come upon as it closes, the barista is at it.
    #[test]
    fn a_cafe_come_upon_after_hours_is_shut() {
        for (hour, day, people) in [(20.5, Day::Shut, 0..=0), (17.1, Day::Closing(CLEAN_S - 360.0), 1..=1), (9.0, Day::Open, 2..=11)] {
            let (net, mut life, vid, _) = town(hour);
            life.step(&net, &Fleet::default(), [0.0, 0.0], hour, 0.0, 0.1, &[]);
            let got = life.venues.get(vid).unwrap().counter.as_ref().unwrap().day;
            let same = match (got, day) {
                (Day::Closing(a), Day::Closing(b)) => (a - b).abs() < 1.0,
                (a, b) => a == b,
            };
            assert!(same, "at {hour}: {got:?}, not {day:?}");
            let inside = life.citizens.iter().filter(|c| in_venue(c, vid)).count();
            assert!(people.contains(&inside), "{inside} people inside at {hour}");
        }
    }
}
