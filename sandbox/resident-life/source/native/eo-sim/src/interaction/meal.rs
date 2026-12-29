//! A seated meal emits hand targets. The pose solver determines actual
//! contact. The caller owns the sandwich and supplies its grip centre in
//! world metres. No renderer or simulation clock is needed here.
use crate::{
    LifeSim,
    interaction::{Claim, Contact, Interactions, Use, fixture},
    life::{CitizenLeg, VenueStage},
    output::{HeldPropKind, ID_NONE},
    rng::Key,
    venues::{SmartSlotKind, VenueKind},
};
use serde::Serialize;
use serde_json::{Value, json};

mod tables;
pub use tables::Tables;

const PORTIONS: u8 = 3;
const HUNGER: [f64; 4] = [0.82, 0.60, 0.38, 0.16];
const PORTION_KG: f64 = 0.06;
const GRIP_RADIUS_M: f64 = 0.032;
const REACH_M: f64 = 0.75;
const REACH_S: f64 = 1.15;
const LIFT_START_S: f64 = 2.05;
const LIFT_END_S: f64 = 3.35;
const BITE_PERIOD_S: f64 = 3.35;
const BITE_APPROACH_S: f64 = 0.85;
const BITE_DWELL_S: f64 = 0.50;
const BITE_RETREAT_S: f64 = 0.85;
const RELEASE_S: f64 =
    LIFT_END_S + 2. * BITE_PERIOD_S + BITE_APPROACH_S + BITE_DWELL_S + BITE_RETREAT_S;
const RELEASE_DURATION_S: f64 = 0.9;
const MOUTHFULS_PER_PORTION: u8 = 5;
const MOUTHFULS: u8 = PORTIONS * MOUTHFULS_PER_PORTION;
const MOUTHFUL_HUNGER: f64 = (HUNGER[0] - HUNGER[1]) / MOUTHFULS_PER_PORTION as f64;
const LIFT_S: f64 = LIFT_END_S - LIFT_START_S;
const CONTACT_S: f64 = LIFT_S + BITE_APPROACH_S + BITE_DWELL_S * 0.5;
const LOWER_S: f64 = LIFT_S + BITE_APPROACH_S + BITE_DWELL_S + BITE_RETREAT_S;

/// A hand target in world metres. The pose solver resolves bite contact.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Reach {
    pub point: [f64; 3],
    pub normal: [f64; 3],
    pub left: bool,
    pub weight: f64,
    pub action: &'static str,
    pub object: u64,
    pub bite: f64,
    pub mass_kg: f64,
    pub radius_m: f64,
}

/// A paid serving can be interrupted before completion. An unavailable
/// serving has no hand target and never charges or reduces hunger.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Cue {
    pub served: bool,
    pub held: bool,
    pub done: bool,
    pub eaten: u8,
    /// Completed mouth contacts. Only a whole portion increments `eaten`.
    pub mouthfuls: u8,
    pub total_mouthfuls: u8,
    /// The bite has made contact and the next lift has not yet begun.
    pub chewing: bool,
    pub hunger: Option<f64>,
    pub hand: Option<Reach>,
    /// Home service draws a household serving instead of charging the wallet.
    pub home: bool,
    pub paid: bool,
    pub unavailable: bool,
    pub object: u64,
}

/// One owned serving for the native feed. The point uses the same
/// region-local XZ and absolute Y convention as the hand target.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Serving {
    pub citizen_id: u32,
    pub object_id: u64,
    pub portions: u8,
    pub held: bool,
    pub point: [f32; 3],
}

/// A resident keeps a light grip on the sandwich while it rests on the plate.
/// Choose the cadence once, independently of the order diners are stepped.
struct Pace {
    lifts: [f64; MOUTHFULS as usize],
}

impl Pace {
    fn new(citizen: u32, seed: u32) -> Self {
        let key = Key::new()
            .str("table-meal")
            .int(citizen.into())
            .sep()
            .int(seed.into());
        let period = 17. + 9. * key.str("pace").draw();
        let mut next = LIFT_START_S + 2. * key.str("first").draw();
        let lifts = std::array::from_fn(|i| {
            let start = next;
            next += period + 2. * key.str("pause").int(i as u64).draw();
            start
        });
        Self { lifts }
    }

    fn release_s(&self) -> f64 {
        self.lifts[self.lifts.len() - 1] + LOWER_S + LIFT_S
    }

    fn mouthfuls(&self, t: f64) -> u8 {
        let (prior, age) = self.cycle(t);
        prior + u8::from(age >= CONTACT_S)
    }

    /// Completed earlier cycles and age of the current lift. Before the
    /// first lift, the age is negative and all motion weights clamp to zero.
    fn cycle(&self, t: f64) -> (u8, f64) {
        let index = self
            .lifts
            .partition_point(|&start| start <= t)
            .saturating_sub(1);
        (index as u8, t - self.lifts[index])
    }

    fn mass_kg(&self, t: f64, prior: u8, age: f64) -> f64 {
        // Transfer the load smoothly after contact. Food already consumed
        // stays consumed while the hand lowers and through the next lift.
        let grip = smooth((t - REACH_S) / (self.lifts[0] - REACH_S));
        let transfer = smooth((age - CONTACT_S) / (BITE_DWELL_S * 0.5));
        let taken = f64::from(prior) + transfer;
        (f64::from(MOUTHFULS) - taken) * (PORTION_KG / f64::from(MOUTHFULS_PER_PORTION)) * grip
    }
}

impl Cue {
    /// Only convert a current, accepted table service. Historical cues
    /// and a reach on its own cannot supply a new sandwich.
    pub fn serving(self, citizen_id: u32, origin: [f64; 2]) -> Option<Serving> {
        let hand = self.hand?;
        if citizen_id == ID_NONE
            || self.object == 0
            || self.object != hand.object
            || !self.served
            || self.done
            || self.unavailable
            || !(self.paid || self.home)
            || hand.left
            || !matches!(hand.action, "Reach" | "Grip")
            || (self.held && (hand.action != "Grip" || hand.weight <= 0.))
            || !(0. ..=1.).contains(&hand.weight)
            || !(0. ..=1.).contains(&hand.bite)
            || self.eaten > PORTIONS
        {
            return None;
        }
        // A paced meal counts the last mouthful halfway through contact.
        // The same final portion remains in the grip until withdrawal.
        let portions = if self.eaten < PORTIONS {
            self.eaten
        } else if self.held
            && self.chewing
            && self.total_mouthfuls > PORTIONS
            && self.mouthfuls == self.total_mouthfuls
            && hand.bite == 1.
        {
            PORTIONS - 1
        } else {
            return None;
        };
        let point = [
            (hand.point[0] - origin[0]) as f32,
            hand.point[1] as f32,
            (hand.point[2] - origin[1]) as f32,
        ];
        point.into_iter().all(f32::is_finite).then_some(Serving {
            citizen_id,
            object_id: self.object,
            portions,
            held: self.held,
            point,
        })
    }

    fn legacy_json(self) -> Value {
        json!({
            "served":self.served, "held":self.held, "done":self.done,
            "eaten":self.eaten, "hunger":self.hunger, "hand":self.hand
        })
    }
}

#[derive(Clone, Copy, PartialEq)]
struct Seat {
    seed: u32,
    walker: u32,
    venue: u32,
    slot: u32,
    origin: [f64; 3],
    facing: [f64; 2],
    registered: bool,
}

impl Seat {
    fn within_reach(self, plate: [f64; 3]) -> bool {
        let dx = plate[0] - self.origin[0];
        let dz = plate[2] - self.origin[2];
        let [sin, cos] = self.facing;
        let forward = dx * sin + dz * cos;
        let right = dz * sin - dx * cos;
        let height = plate[1] - self.origin[1];
        (0.20..=0.72).contains(&forward)
            && (-0.15..=0.42).contains(&right)
            && (0.55..=1.0).contains(&height)
    }

    fn normal(self) -> [f64; 3] {
        [-self.facing[0], 0., -self.facing[1]].map(|n| if n == 0. { 0. } else { n })
    }

    fn right_hand(self, forward: f64, height: f64, lateral: f64) -> [f64; 3] {
        let [x, y, z] = self.origin;
        let [dx, dz] = self.facing;
        [
            x + forward * dx - lateral * dz,
            y + height,
            z + forward * dz + lateral * dx,
        ]
    }
}

/// One sandwich, one diner, one occupied chair. Before the diner sits,
/// the controller waits. A lost chair or conflicting claim ends service
/// without counting the remaining portions.
pub struct TableMeal {
    citizen: u32,
    place: u32,
    object: u64,
    plate: [f64; 3],
    seat: Option<Seat>,
    elapsed_s: f64,
    eaten: u8,
    pace: Option<Pace>,
    home: bool,
    cancelled: bool,
    // An unregistered meal is private to this controller. Use the same
    // reservation and reach checks as other portable objects without
    // modifying the read-only simulation or its venue's other claims.
    contacts: Interactions,
}

fn smooth(t: f64) -> f64 {
    let t = t.clamp(0., 1.);
    t * t * (3. - 2. * t)
}

impl TableMeal {
    pub fn new(citizen: u32, place: u32, object: u64, plate: [f64; 3]) -> Self {
        Self {
            citizen,
            place,
            object,
            plate,
            seat: None,
            elapsed_s: 0.,
            eaten: 0,
            pace: None,
            home: false,
            cancelled: false,
            contacts: Interactions::default(),
        }
    }

    /// Opt in before service. A running meal keeps its original timing.
    pub(crate) fn paced(mut self, seed: u32) -> Self {
        if self.seat.is_none() && !self.cancelled {
            self.pace = Some(Pace::new(self.citizen, seed));
        }
        self
    }

    fn mouthfuls(&self) -> u8 {
        self.pace
            .as_ref()
            .map_or(self.eaten, |pace| pace.mouthfuls(self.elapsed_s))
    }

    fn release_s(&self) -> f64 {
        self.pace.as_ref().map_or(RELEASE_S, Pace::release_s)
    }

    fn seated(&self, life: &LifeSim) -> Option<Seat> {
        if self.citizen == ID_NONE || !self.plate.iter().all(|x| x.is_finite()) {
            return None;
        }
        let c = life.citizens.iter().find(|c| c.id == self.citizen)?;
        let CitizenLeg::InVenue {
            venue_id,
            place_id,
            stage: VenueStage::CafeSeated,
            slot_id: Some(slot),
            nav_idx,
            nav_path,
            ..
        } = &c.leg
        else {
            return None;
        };
        let place = life.places.get(self.place)?;
        let venue = life.venues.get(*venue_id)?;
        let chair = venue.slots.get(*slot as usize)?;
        let alignment = (c.yaw - chair.heading).cos();
        let valid_room = if self.home {
            venue.kind == VenueKind::House
                && place.kind == eo_data::places::PlaceKind::Home
                && c.home_place == self.place
        } else {
            venue.kind == VenueKind::Cafe
        };
        if !c.materialized
            || *place_id != self.place
            || *nav_idx < nav_path.len()
            || !valid_room
            || life.venues.by_building(&place.building_id) != Some(*venue_id)
            || (!self.home && life.dining_tenant(*venue_id) != Some(self.place))
            || chair.kind != SmartSlotKind::CafeSeat
            || chair.occupant != c.id
            || c.held_prop != HeldPropKind::None
            || life.resident_interrupted(c.id)
            || !c.y.is_finite()
            || !c.pos.iter().all(|v| v.is_finite())
            || !c.speed.is_finite()
            || c.speed.abs() > 0.08
            || (c.pos[0] - chair.pos[0]).hypot(c.pos[1] - chair.pos[2]) > 0.08
            || !alignment.is_finite()
            || alignment < 0.98
        {
            return None;
        }
        if let Some(contact) = life.interactions.get(fixture(*venue_id, *slot))
            && (contact.action != Use::Sit || contact.occupant != Some(c.id) || contact.suspended)
        {
            return None;
        }
        let (sin, cos) = chair.heading.sin_cos();
        let facing = [sin, cos].map(|v| if v.abs() < 1e-12 { 0. } else { v });
        let contact = life.interactions.get(self.object);
        let seat = Seat {
            seed: life.seed,
            walker: c.walker_id,
            venue: *venue_id,
            slot: *slot,
            origin: [chair.pos[0], venue.floor_y, chair.pos[2]],
            facing,
            registered: contact.is_some(),
        };
        // Keep the food on the diner's side of the table and within the
        // seated shoulder envelope. A seat reservation alone is insufficient.
        if !seat.within_reach(self.plate) {
            return None;
        }
        let shoulder = [
            c.pos[0] - 0.18 * cos,
            venue.floor_y + 1.03,
            c.pos[1] + 0.18 * sin,
        ];
        let reach = self.contact(seat);
        if !reach.reachable(shoulder) {
            return None;
        }
        if let Some(item) = contact
            && (item.venue != *venue_id
                || item.action != Use::Carry
                || item.owner != Some(c.id)
                || item.occupant != Some(c.id)
                || item.reserved.is_some_and(|id| id != c.id)
                || item.suspended
                || !item.reachable(shoulder))
        {
            return None;
        }
        Some(seat)
    }

    fn contact(&self, seat: Seat) -> Contact {
        let mut contact = Contact::new(
            self.object,
            seat.venue,
            Use::Carry,
            self.plate,
            seat.normal(),
            GRIP_RADIUS_M as f32,
            REACH_M as f32,
        );
        contact.owner = Some(self.citizen);
        contact
    }

    fn reserve(&mut self, seat: Seat) -> bool {
        seat.registered
            || (self.contacts.advertise(self.contact(seat))
                && self.contacts.request(self.citizen, self.object, Use::Carry) == Claim::Ready)
    }

    fn hand(&self, seat: Seat) -> Option<Reach> {
        let t = self.elapsed_s;
        let release = self.release_s();
        let end = release + RELEASE_DURATION_S;
        if t >= end {
            return None;
        }
        let (lift, age, mass) = if let Some(pace) = &self.pace {
            let (prior, age) = pace.cycle(t);
            let lift = smooth(age / LIFT_S) * (1. - smooth((age - LOWER_S) / LIFT_S));
            (lift, age - LIFT_S, pace.mass_kg(t, prior, age))
        } else {
            let lift = smooth((t - LIFT_START_S) / LIFT_S);
            let age = (t - LIFT_END_S) % BITE_PERIOD_S;
            let mass = if t >= LIFT_START_S {
                f64::from(PORTIONS - self.eaten) * PORTION_KG
            } else {
                0.
            };
            (lift, age, mass)
        };
        let hover = seat.right_hand(0.29, 1.04, 0.16);
        let mut point: [f64; 3] =
            std::array::from_fn(|i| self.plate[i] + lift * (hover[i] - self.plate[i]));
        // Rise clear of the plate before drawing the elbow back.
        point[1] += 0.065 * 4. * lift * (1. - lift);
        let bite = if (LIFT_END_S..release).contains(&t) {
            let approach = smooth(age / BITE_APPROACH_S);
            let retreat = smooth((age - BITE_APPROACH_S - BITE_DWELL_S) / BITE_RETREAT_S);
            approach * (1. - retreat)
        } else {
            0.
        };
        let (action, weight) = if t < REACH_S {
            ("Reach", smooth(t / REACH_S))
        } else if t < release {
            ("Grip", 1.)
        } else {
            ("Release", 1. - smooth((t - release) / (end - release)))
        };
        Some(Reach {
            point,
            normal: seat.normal(),
            left: false,
            weight,
            action,
            object: self.object,
            bite,
            mass_kg: mass,
            radius_m: GRIP_RADIUS_M,
        })
    }

    /// Apply portions to the same drives used for daily choices. The
    /// observational API below can also be used by a read-only pose preview.
    pub fn advance(&mut self, life: &mut LifeSim, dt: f64) -> Value {
        self.advance_cue(life, dt).legacy_json()
    }

    pub fn advance_cue(&mut self, life: &mut LifeSim, dt: f64) -> Cue {
        let before = self.mouthfuls();
        let mut cue = self.step_cue(life, dt);
        let hunger = if cue.mouthfuls > before {
            let amount = if self.pace.is_some() {
                // The last reference mouthful starts at 0.204 and ends at
                // 0.16. Below that threshold each contact relieves a smaller
                // amount, using today's hunger even if it changed mid-meal.
                let threshold = HUNGER[3] + MOUTHFUL_HUNGER;
                let response = life.daily_drives(self.citizen).map_or(1., |drives| {
                    (f64::from(drives.hunger) / threshold).clamp(0., 1.)
                });
                MOUTHFUL_HUNGER * response
            } else {
                HUNGER[before as usize] - HUNGER[cue.eaten as usize]
            };
            life.behavior.ate_portion(self.citizen, amount as f32)
        } else {
            if let Some(drives) = life.behavior.drives_of(self.citizen) {
                drives.hunger
            } else if life.citizens.iter().any(|c| c.id == self.citizen) {
                life.behavior.meal_hunger(self.citizen)
            } else {
                cue.hunger = None;
                return cue;
            }
        };
        cue.hunger = Some(f64::from(hunger));
        cue
    }

    /// Advance by simulation seconds. Hunger is local to the meal and
    /// changes only at bite milestones. The pose consumer resolves the
    /// mouth relative to the current face, using the emitted bite weight.
    pub fn step(&mut self, life: &LifeSim, dt: f64) -> Value {
        self.step_cue(life, dt).legacy_json()
    }

    pub fn step_cue(&mut self, life: &LifeSim, dt: f64) -> Cue {
        let release = self.release_s();
        let end = release + RELEASE_DURATION_S;
        let pickup_s = self
            .pace
            .as_ref()
            .map_or(LIFT_START_S, |pace| pace.lifts[0]);
        if !self.cancelled && self.elapsed_s < end && dt.is_finite() && dt > 0. {
            let seat = self.seated(life);
            if self.seat.is_none()
                && let Some(s) = seat
                && self.reserve(s)
            {
                self.seat = Some(s);
            }
            if let Some(s) = self.seat {
                let next = (self.elapsed_s + dt.min(0.1)).min(end);
                let pickup = self.elapsed_s < pickup_s && next >= pickup_s;
                if seat != Some(s)
                    || pickup
                        && !s.registered
                        && self.contacts.engage(
                            self.citizen,
                            self.object,
                            s.right_hand(0., 1.03, 0.18),
                        ) != Claim::Ready
                {
                    self.cancelled = true;
                    self.contacts.cancel(self.citizen);
                } else {
                    self.elapsed_s = next;
                    if let Some(pace) = &self.pace {
                        self.eaten = pace.mouthfuls(next) / MOUTHFULS_PER_PORTION;
                        if next >= end {
                            self.contacts.cancel(self.citizen);
                        }
                    } else {
                        let milestone = LIFT_END_S
                            + f64::from(self.eaten) * BITE_PERIOD_S
                            + BITE_APPROACH_S
                            + BITE_DWELL_S * 0.5;
                        if self.eaten < PORTIONS && next >= milestone {
                            self.eaten += 1;
                            if self.eaten == PORTIONS {
                                self.contacts.cancel(self.citizen);
                            }
                        }
                    }
                }
            }
        }
        let served = self.seat.is_some() && !self.cancelled;
        let gripping = if self.pace.is_some() {
            self.elapsed_s < release
        } else {
            self.eaten < PORTIONS
        };
        let held = served && self.elapsed_s >= pickup_s && gripping;
        let hand = self.seat.filter(|_| served).and_then(|s| self.hand(s));
        let mouthfuls = self.mouthfuls();
        let hunger = if self.pace.is_some() {
            HUNGER[0] - f64::from(mouthfuls) * MOUTHFUL_HUNGER
        } else {
            HUNGER[self.eaten as usize]
        };
        Cue {
            served,
            held,
            done: self.elapsed_s >= end,
            eaten: self.eaten,
            mouthfuls,
            total_mouthfuls: if self.pace.is_some() {
                MOUTHFULS
            } else {
                PORTIONS
            },
            chewing: held
                && self
                    .pace
                    .as_ref()
                    .is_some_and(|p| p.cycle(self.elapsed_s).1 >= CONTACT_S),
            hunger: Some(hunger),
            hand,
            home: self.home,
            paid: false,
            unavailable: false,
            object: self.object,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::FRAC_PI_2;

    const ITEM: u64 = 0x7f00_0000_0000_0008;
    const PLATE: [f64; 3] = [35.57, 0.788, -2.68];

    fn dinner() -> (LifeSim, TableMeal, u32, u32) {
        let (_, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let id = life.citizens[0].id;
        let venue = life.venues.get_mut(vid).unwrap();
        let chair = venue
            .slots
            .iter_mut()
            .find(|s| s.kind == SmartSlotKind::CafeSeat)
            .unwrap();
        venue.floor_y = 0.;
        chair.pos = [35., 0., -2.80];
        chair.heading = FRAC_PI_2;
        chair.occupant = id;
        let slot = chair.id;
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.pos = [35., -2.80];
        c.y = 0.;
        c.yaw = FRAC_PI_2;
        c.speed = 0.;
        c.held_prop = HeldPropKind::None;
        c.leg = CitizenLeg::InVenue {
            venue_id: vid,
            place_id: 0,
            stage: VenueStage::CafeSeated,
            nav_path: vec![chair.pos],
            nav_idx: 1,
            slot_id: Some(slot),
            dwell_s: 300.,
            shelves_left: 0,
            checkout_lane: None,
        };
        (life, TableMeal::new(id, 0, ITEM, PLATE), vid, slot)
    }

    fn registered(balance: u32) -> (LifeSim, u32, u32, u32) {
        let (mut life, meal, venue, slot) = dinner();
        assert!(life.tables.is_empty());
        life.enable_cafe_life = true;
        assert!(life.set_cafe_balance(meal.citizen, balance));
        life.register_table_meal(venue, slot, PLATE, 450).unwrap();
        life.interactions
            .sync_venue(life.venues.get(venue).unwrap());
        (life, meal.citizen, venue, slot)
    }

    fn daily_dinner(hunger: f32) -> (LifeSim, u32, u32, u32) {
        let (mut life, id, venue, slot) = registered(900);
        life.citizens[0].home_place = 1;
        life.citizens[0].work_place = 41;
        life.set_daily_residents(&[id]).unwrap();
        life.behavior.restore_drives(
            id,
            crate::behavior::CitizenDrives { hunger, ..Default::default() },
        );
        (life, id, venue, slot)
    }

    #[test]
    fn meal_contact_requires_the_same_cafe_tenant_after_a_qualified_room_load() {
        let (mut life, meal, venue, _) = dinner();
        life.venues.get_mut(venue).unwrap().building_id = "sf-building-cafe".into();
        assert!(meal.seated(&life).is_some());
        let mut places = life.places.all().to_vec();
        let mut other = places[0].clone();
        other.building_id = "sf-building-cafe".into();
        places.push(other);
        life.places = std::sync::Arc::new(eo_data::places::PlaceIndex::from_places(places));
        assert!(meal.seated(&life).is_none());
    }

    #[test]
    fn serving_follows_the_owned_plate_and_grip_and_stops_on_interruption() {
        let (mut life, id, _, _) = registered(1000);
        let origin = [35., -3.];
        life.update_table_meals(0., 0.1);
        let first = life.table_meal(id).unwrap();
        let pose = life.interaction_pose(&life.citizens[0], origin).unwrap();
        let serving = pose.serving.unwrap();
        assert_eq!(serving, first.serving(id, origin).unwrap());
        assert_eq!(serving.object_id, pose.hand.unwrap().object_id);
        assert_eq!(serving.point, [0.57, 0.788, 0.32]);
        assert_eq!(serving.portions, 0);
        assert!(!serving.held);
        for tick in 1..=25 {
            life.update_table_meals(f64::from(tick) * 0.1, 0.1);
        }
        let pose = life.interaction_pose(&life.citizens[0], origin).unwrap();
        let lifted = pose.serving.unwrap();
        assert!(lifted.held);
        assert_eq!(lifted.object_id, serving.object_id);
        assert_eq!(lifted.point, pose.hand.unwrap().point);
        assert_ne!(lifted.point, serving.point);
        life.interactions.interrupt(id);
        assert!(life.interaction_pose(&life.citizens[0], origin).and_then(|p| p.serving).is_none());
    }

    #[test]
    fn serving_keeps_the_last_portion_only_during_owned_mouth_contact() {
        let (mut life, id, _, _) = registered(1000);
        life.update_table_meals(0., 0.1);
        let mut cue = life.table_meal(id).unwrap();
        cue.eaten = PORTIONS;
        cue.mouthfuls = MOUTHFULS;
        cue.total_mouthfuls = MOUTHFULS;
        cue.held = true;
        cue.chewing = true;
        let hand = cue.hand.as_mut().unwrap();
        hand.action = "Grip";
        hand.weight = 1.;
        hand.bite = 1.;
        let origin = [0.; 2];
        let last = cue.serving(id, origin).unwrap();
        assert_eq!(last.object_id, cue.object);
        assert_eq!(last.portions, 2);
        assert!(last.held);
        let mut moving = cue;
        moving.hand.as_mut().unwrap().bite = 0.999;
        assert!(moving.serving(id, origin).is_none());
        assert!(Cue { held: false, ..cue }.serving(id, origin).is_none());
        assert!(Cue { done: true, ..cue }.serving(id, origin).is_none());
        assert!(Cue { unavailable: true, ..cue }.serving(id, origin).is_none());
        assert!(Cue { paid: false, ..cue }.serving(id, origin).is_none());
        assert!(Cue { object: cue.object + 1, ..cue }.serving(id, origin).is_none());
        assert!(cue.serving(ID_NONE, origin).is_none());
        assert!(cue.serving(id, [f64::NAN, 0.]).is_none());
    }

    #[test]
    fn daily_mouthfuls_preserve_appetite_differences_and_the_reference_meal() {
        for (initial, expected) in [
            (0.47, 0.02319709),
            (0.52, 0.03067171),
            (0.82, 0.16),
            (0.94, 0.28),
        ] {
            let (mut life, id, _, _) = daily_dinner(initial);
            let mut prior = initial;
            let mut contacts = 0;
            for tick in 0..=4200 {
                life.update_table_meals(f64::from(tick) * 0.1, 0.1);
                let cue = life.table_meal(id).unwrap();
                let actual = life.daily_drives(id).unwrap().hunger;
                assert_eq!(cue.hunger, Some(f64::from(actual)));
                if cue.mouthfuls != contacts {
                    assert_eq!(cue.mouthfuls, contacts + 1);
                    assert_eq!(cue.hand.unwrap().bite, 1.);
                    assert!(actual < prior);
                    contacts += 1;
                } else {
                    assert_eq!(actual, prior);
                }
                prior = actual;
                if cue.done {
                    assert_eq!(cue.eaten, PORTIONS);
                    assert!(cue.paid && !cue.held);
                    break;
                }
            }
            assert_eq!(contacts, MOUTHFULS);
            assert!(life.table_meal(id).unwrap().done);
            assert!((prior - expected).abs() < 1e-6);
            assert_eq!(life.resident_balance_cents(id), Some(450));
        }
    }

    #[test]
    fn daily_contact_uses_current_hunger_and_stops_on_interruption() {
        let (mut life, id, _, _) = daily_dinner(0.52);
        let mut tick = 0;
        for contact in 1..=2 {
            while tick < 4200 {
                life.update_table_meals(f64::from(tick) * 0.1, 0.1);
                tick += 1;
                if life.table_meal(id).unwrap().mouthfuls == contact {
                    break;
                }
            }
            assert_eq!(life.table_meal(id).unwrap().mouthfuls, contact);
            if contact == 1 {
                // An intervening change must affect the next mouthful.
                let before = life.daily_drives(id).unwrap().hunger;
                assert!((before - 0.476).abs() < 1e-6);
                life.behavior.ate_portion(id, before - 0.102);
            }
        }
        let after = life.daily_drives(id).unwrap().hunger;
        assert!((after - 0.08).abs() < 1e-6);
        let item = life.table_meal(id).unwrap().object;
        life.interactions.interrupt(id);
        life.update_table_meals(f64::from(tick) * 0.1, 0.1);
        life.interactions.resume(id);
        life.update_table_meals(f64::from(tick + 1) * 0.1, 0.1);
        assert!(life.interactions.get(item).is_none());
        assert!(!life.meal_in_progress(id));
        assert_eq!(life.daily_drives(id).unwrap().hunger, after);
        assert_eq!(life.resident_balance_cents(id), Some(450));
    }

    #[test]
    fn daily_meal_checkpoint_preserves_last_contact_without_replaying_it() {
        let (mut life, id, venue, slot) = daily_dinner(0.47);
        let path = std::env::temp_dir().join(format!(
            "eo-meal-{}-{:?}.json", std::process::id(), std::thread::current().id()
        ));
        let config = || crate::world_mind::WorldMindConfig::with_endpoint(
            "http://127.0.0.1:17838/v1/chat/completions",
        );
        life.enable_planner(config()).unwrap();
        life.set_outing_residents(&[id]).unwrap();
        life.update_table_meals(0., 0.1);
        assert!(life.meal_in_progress(id));
        assert!(life.save_resident_memory(&path).is_err());
        for tick in 1..=4200 {
            life.update_table_meals(f64::from(tick) * 0.1, 0.1);
            if life.table_meal(id).unwrap().done {
                break;
            }
        }
        assert!(life.table_meal(id).unwrap().done);
        let settled = life.daily_drives(id).unwrap();
        let room = life.venues.get_mut(venue).unwrap();
        room.release_slot(slot, id);
        life.interactions.sync_venue(room);
        life.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: 1,
            place_kind: eo_data::places::PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.,
        };
        life.update_table_meals(421., 0.1);
        life.save_resident_memory(&path).unwrap();

        let (mut fresh, _, new_venue, new_slot) = dinner();
        fresh.citizens[0].home_place = 1;
        fresh.citizens[0].work_place = 41;
        fresh.enable_planner(config()).unwrap();
        // The fixture starts with a different meal still in progress. A
        // settled snapshot must never overwrite that chair or its owner.
        let err = fresh.begin_resident_day(&[id], Some(&path), 0.).unwrap_err();
        assert!(err.to_string().contains("unfinished transaction or meal"), "{err}");
        let room = fresh.venues.get_mut(new_venue).unwrap();
        assert_eq!(room.slots[new_slot as usize].occupant, id);
        room.release_slot(new_slot, id);
        fresh.interactions.sync_venue(room);
        fresh.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: 1,
            place_kind: eo_data::places::PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.,
        };
        fresh.begin_resident_day(&[id], Some(&path), 0.).unwrap();
        std::fs::remove_file(path).unwrap();
        assert_eq!(fresh.daily_drives(id), Some(settled));
        assert_eq!(fresh.resident_balance_cents(id), Some(450));
        assert!(fresh.table_meal(id).is_none());
        assert_eq!(fresh.recent_table_meals().count(), 0);
    }

    fn home_table(stocked: bool) -> (LifeSim, u32, u32, u32, [f64; 3]) {
        let (mut life, meal, _, _) = dinner();
        let id = meal.citizen;
        let c = &mut life.citizens[0];
        c.profile.age_group = crate::life::AgeGroup::Adult;
        c.home_place = 1;
        c.work_place = 41;
        let home = life.places.get(c.home_place).unwrap();
        let venue = life.venues.register(crate::venues::house_layout(
            &home.building_id,
            "Home",
            home.door.pos,
            home.door.normal,
            0.,
        ));
        let room = life.venues.get_mut(venue).unwrap();
        let slot = room
            .claim_free_slot(SmartSlotKind::CafeSeat, id, 0)
            .unwrap();
        let chair = &room.slots[slot as usize];
        c.pos = [chair.pos[0], chair.pos[2]];
        c.y = room.floor_y;
        c.yaw = chair.heading;
        c.leg = CitizenLeg::InVenue {
            venue_id: venue,
            place_id: c.home_place,
            stage: VenueStage::CafeSeated,
            nav_path: vec![],
            nav_idx: 0,
            slot_id: Some(slot),
            dwell_s: 600.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let plate = [
            c.pos[0] + 0.5 * c.yaw.sin(),
            c.y + 0.79,
            c.pos[1] + 0.5 * c.yaw.cos(),
        ];
        // Restore a balanced household ledger, including a delivered basket
        // only in the stocked case. Both cases use the real serving hook.
        let baskets = u32::from(stocked);
        let saved = serde_json::from_value(json!({
            "id": id, "walker": c.walker_id, "household": c.profile.household_id,
            "home": c.home_place, "work": c.work_place,
            "wage_cents_per_hour": 1800, "basket_cents": 500,
            "pantry": 2 * baskets, "carrying": false, "earned_cents": 0,
            "purchases": baskets, "deliveries": baskets, "consumed": 0, "remainder": 0.
        }))
        .unwrap();
        life.enable_cafe_life = true;
        life.set_daily_residents(&[id]).unwrap();
        life.check_household(id, Some(saved)).unwrap();
        life.restore_household(0, saved);
        assert!(life.set_cafe_balance(id, 0));
        life.interactions
            .sync_venue(life.venues.get(venue).unwrap());
        (life, id, venue, slot, plate)
    }

    #[test]
    fn home_service_requires_the_registered_resident_and_a_free_hand() {
        let (mut life, id, venue, slot, plate) = home_table(true);
        assert!(life.register_home_meal(0, slot, plate).is_err());
        assert!(life.register_table_meal(venue, slot, plate, 400).is_err());
        assert!(life.register_home_meal(venue, 0, plate).is_err());
        assert!(
            life.register_home_meal(venue, slot, [0., f64::NAN, 0.])
                .is_err()
        );
        life.update_table_meals(1., 0.1);
        assert!(life.table_meal(id).is_none());
        life.register_home_meal(venue, slot, plate).unwrap();
        assert!(life.register_home_meal(venue, slot, plate).is_err());
        assert_eq!(life.posted_meal(1), None);
        life.citizens[0].home_place = 2;
        life.update_table_meals(2., 0.1);
        assert!(life.table_meal(id).is_none());
        life.citizens[0].home_place = 1;
        life.citizens[0].held_prop = HeldPropKind::GroceryBag;
        life.update_table_meals(3., 0.1);
        assert!(life.table_meal(id).is_none());
        life.citizens[0].held_prop = HeldPropKind::None;
        life.interactions.interrupt(id);
        life.update_table_meals(4., 0.1);
        assert!(life.table_meal(id).is_none());
        assert_eq!(life.household(id).unwrap().pantry, 2);
        life.interactions.resume(id);
        life.update_table_meals(5., 0.1);
        let cue = life.table_meal(id).unwrap();
        assert!(cue.home && cue.served && !cue.paid && !cue.unavailable);
        assert_eq!(cue.total_mouthfuls, MOUTHFULS);
        assert!(life.meal_in_progress(id));
        assert_eq!(
            life.interactions.get(cue.object).unwrap().occupant,
            Some(id)
        );
        assert_eq!(life.household(id).unwrap().pantry, 1);
        let event = life.household_events().next().unwrap();
        assert_eq!(
            (event.kind, event.s, event.amount_cents),
            ("serving", 5., 0)
        );
        let pose = life.interaction_pose(&life.citizens[0], [0., 0.]).unwrap();
        assert!(pose.seat.is_some());
        assert_eq!(pose.hand.unwrap().object_id, cue.object);
        for tick in 1..=4200 {
            life.update_table_meals(5. + f64::from(tick) * 0.1, 0.1);
            if life.table_meal(id).unwrap().done {
                break;
            }
        }
        let done = life.table_meal(id).unwrap();
        assert!(done.home && done.done && !done.paid && done.hand.is_none());
        assert_eq!(done.eaten, PORTIONS);
        assert!(!life.meal_in_progress(id));
        assert!(life.interactions.get(cue.object).is_none());
        assert_eq!(
            life.interactions
                .get(fixture(venue, slot))
                .unwrap()
                .occupant,
            Some(id)
        );
        assert_eq!(life.resident_balance_cents(id), Some(0));
        assert_eq!(life.household(id).unwrap().consumed, 1);
        assert_eq!(life.household_events().count(), 1);
        assert_eq!(life.recent_table_meals().next().unwrap().2, done);
    }

    #[test]
    fn home_failure_or_interruption_is_terminal_for_the_sitting() {
        for stocked in [false, true] {
            let (mut life, id, venue, slot, plate) = home_table(stocked);
            life.register_home_meal(venue, slot, plate).unwrap();
            life.update_table_meals(1., 0.1);
            let first = life.table_meal(id).unwrap();
            assert!(first.home && !first.paid);
            if stocked {
                assert!(first.served);
                life.interactions.interrupt(id);
                life.update_table_meals(2., 0.1);
                life.interactions.resume(id);
            } else {
                assert!(first.unavailable && !first.served);
                assert_eq!(first.object, 0);
            }
            let stopped = life.table_meal(id).unwrap();
            assert!(stopped.home && !stopped.paid && !stopped.served && !stopped.done);
            assert_eq!(stopped.eaten, 0);
            assert!(stopped.hand.is_none() && !life.meal_in_progress(id));
            assert!(!life.interactions.contacts().any(|c| c.action == Use::Carry));
            life.update_table_meals(3., 0.1);
            assert_eq!(life.table_meal(id), Some(stopped));
            assert_eq!(life.recent_table_meals().count(), 1);
            assert_eq!(life.household(id).unwrap().consumed, u32::from(stocked));
            assert_eq!(life.resident_balance_cents(id), Some(0));
        }
    }

    #[test]
    fn paced_meals_are_replayable_and_vary_by_diner_and_seed() {
        let pace = Pace::new(8, 11);
        assert_eq!(pace.lifts, Pace::new(8, 11).lifts);
        assert_ne!(pace.lifts, Pace::new(8, 12).lifts);
        assert_ne!(pace.lifts, Pace::new(9, 11).lifts);
        for seed in 0..128 {
            let pace = Pace::new(8, seed);
            assert!((240. ..=420.).contains(&(pace.release_s() + RELEASE_DURATION_S)));
            for pair in pace.lifts.windows(2) {
                assert!((17. ..=28.).contains(&(pair[1] - pair[0])));
            }
        }
    }

    #[test]
    fn paced_meals_lower_between_mouthfuls_and_release_smoothly() {
        for hz in [30, 60, 120] {
            let (mut life, meal, _, _) = dinner();
            let mut meal = meal.paced(32);
            let dt = 1. / f64::from(hz);
            let mut previous = meal.advance_cue(&mut life, dt);
            let initial_hunger = previous.hunger.unwrap();
            let mut returns = 0;
            let mut at_plate = true;
            for _ in 1..=420 * hz {
                let cue = meal.advance_cue(&mut life, dt);
                assert!(cue.served);
                assert_eq!(cue.total_mouthfuls, MOUTHFULS);
                assert_eq!(cue.eaten, cue.mouthfuls / MOUTHFULS_PER_PORTION);
                assert!(
                    cue.mouthfuls == previous.mouthfuls || cue.mouthfuls == previous.mouthfuls + 1
                );
                let prior = previous.hand.unwrap();
                if cue.done {
                    assert_eq!(cue.mouthfuls, MOUTHFULS);
                    assert_eq!(returns, MOUTHFULS);
                    assert!(!cue.held && !cue.chewing && cue.hand.is_none());
                    assert_eq!(prior.action, "Release");
                    assert!(prior.weight < 0.01);
                    assert!((240. ..=420.).contains(&meal.elapsed_s));
                    assert!((cue.hunger.unwrap() - (initial_hunger - 0.66).max(0.)).abs() < 1e-5);
                    assert_eq!(cue, meal.advance_cue(&mut life, dt));
                    break;
                }
                let hand = cue.hand.unwrap();
                assert_eq!(hand.object, ITEM);
                assert!((hand.weight - prior.weight).abs() < 2. * dt);
                assert!((hand.bite - prior.bite).abs() < 2. * dt);
                assert!((hand.mass_kg - prior.mass_kg).abs() < 0.31 * dt);
                assert!((0. ..=0.18).contains(&hand.mass_kg));
                for i in 0..3 {
                    assert!((hand.point[i] - prior.point[i]).abs() < 0.6 * dt);
                }
                if cue.mouthfuls != previous.mouthfuls {
                    assert_eq!(hand.bite, 1.);
                    assert!(cue.held && cue.chewing);
                    assert!(cue.hunger <= previous.hunger);
                } else {
                    assert_eq!(cue.hunger, previous.hunger);
                }
                if hand.point == PLATE && !at_plate {
                    returns += 1;
                    assert_eq!(returns, cue.mouthfuls);
                    let remaining = f64::from(MOUTHFULS - returns) * 0.012;
                    assert!((hand.mass_kg - remaining).abs() < 1e-9);
                }
                at_plate = hand.point == PLATE;
                previous = cue;
            }
            assert!(meal.step_cue(&life, 0.).done);
        }
    }

    #[test]
    fn paced_hunger_is_applied_only_at_contact_and_stops_on_lost_ownership() {
        let (mut life, meal, venue, _) = dinner();
        let id = meal.citizen;
        let item = meal.contact(meal.seated(&life).unwrap());
        assert!(life.interactions.advertise(item));
        assert_eq!(
            life.interactions.request(id, ITEM, Use::Carry),
            Claim::Ready
        );
        // Reservation alone is insufficient. Engage using the seated shoulder.
        assert!(meal.seated(&life).is_none());
        assert_eq!(
            life.interactions.engage(id, ITEM, [35., 1.03, -2.62]),
            Claim::Ready
        );
        let mut meal = meal.paced(91);
        let start = life.behavior.meal_hunger(id);
        let mut last = start;
        for _ in 0..1000 {
            let cue = meal.advance_cue(&mut life, 0.1);
            let hunger = life.behavior.drives_of(id).unwrap().hunger;
            let expected = (start - f32::from(cue.mouthfuls) * 0.044).max(0.);
            assert!((hunger - expected).abs() < 1e-5);
            if hunger != last {
                assert_eq!(cue.hand.unwrap().bite, 1.);
            }
            if cue.mouthfuls == 2 {
                break;
            }
            last = hunger;
        }
        assert_eq!(meal.mouthfuls(), 2);
        let item = life.interactions.objects.get_mut(&ITEM).unwrap();
        assert_eq!(item.venue, venue);
        item.owner = Some(id + 1);
        let stopped = meal.advance_cue(&mut life, 0.1);
        assert!(!stopped.served && !stopped.held && !stopped.chewing && !stopped.done);
        assert_eq!(stopped.mouthfuls, 2);
        assert_eq!(stopped.eaten, 0);
        assert!(stopped.hand.is_none());
        life.interactions.objects.get_mut(&ITEM).unwrap().owner = Some(id);
        assert_eq!(meal.advance_cue(&mut life, 0.1), stopped);
        assert_eq!(life.interactions.get(ITEM).unwrap().owner, Some(id));
    }

    #[test]
    fn disabled_service_never_charges_and_an_interruption_cannot_rebill() {
        let (mut life, id, _, _) = registered(900);
        life.enable_cafe_life = false;
        life.update_table_meals(0., 0.1);
        assert_eq!(life.resident_balance_cents(id), Some(900));
        assert!(life.table_meal(id).is_none());
        life.enable_cafe_life = true;
        life.update_table_meals(0.1, 0.1);
        let item = life.table_meal(id).unwrap().object;
        life.enable_cafe_life = false;
        life.update_table_meals(0.2, 0.1);
        assert!(!life.meal_in_progress(id));
        assert!(life.interactions.get(item).is_none());
        life.enable_cafe_life = true;
        life.update_table_meals(0.3, 0.1);
        let canceled = life.table_meal(id).unwrap();
        assert!(canceled.paid && !canceled.done && !canceled.served);
        assert_eq!(life.resident_balance_cents(id), Some(450));
    }

    #[test]
    fn one_sitting_pays_once_and_releases_the_serving_without_releasing_the_chair() {
        let (mut life, id, venue, slot) = registered(1500);
        assert!(life.register_table_meal(venue, slot, PLATE, 450).is_err());
        let dt = 1. / 60.;
        life.update_table_meals(0., dt);
        let first = life.table_meal(id).unwrap();
        assert!(first.paid && first.served && !first.done && !first.unavailable);
        assert!(life.meal_in_progress(id));
        assert_eq!(life.interactions.get(first.object).unwrap().owner, Some(id));
        assert_eq!(life.resident_balance_cents(id), Some(1050));
        for i in 1..=1200 {
            life.update_table_meals(f64::from(i) * dt, dt);
        }
        let done = life.table_meal(id).unwrap();
        assert!(done.done && done.paid && !done.held && done.hand.is_none());
        assert_eq!(done.eaten, PORTIONS);
        assert!(!life.meal_in_progress(id));
        assert_eq!(life.resident_balance_cents(id), Some(1050));
        assert!(life.interactions.get(first.object).is_none());
        assert_eq!(
            life.interactions
                .get(fixture(venue, slot))
                .unwrap()
                .occupant,
            Some(id)
        );
        assert_eq!(life.recent_table_meals().count(), 1);
        life.update_table_meals(90., dt);
        assert_eq!(life.recent_table_meals().count(), 0);
        assert_eq!(life.resident_balance_cents(id), Some(1050));
        life.venues.get_mut(venue).unwrap().slots[slot as usize].occupant = ID_NONE;
        life.update_table_meals(91., dt);
        assert!(life.table_meal(id).is_none());
        life.venues.get_mut(venue).unwrap().slots[slot as usize].occupant = id;
        life.update_table_meals(92., dt);
        assert_ne!(life.table_meal(id).unwrap().object, first.object);
        assert_eq!(life.resident_balance_cents(id), Some(600));
    }

    #[test]
    fn no_service_without_seat_and_free_hands_or_with_insufficient_funds() {
        let (mut life, id, venue, slot) = registered(449);
        let chair = fixture(venue, slot);
        life.interactions.interrupt(id);
        life.update_table_meals(0., 0.1);
        assert!(life.table_meal(id).is_none());
        life.interactions.resume(id);
        life.citizens[0].held_prop = HeldPropKind::CoffeeCup;
        life.update_table_meals(0.1, 0.1);
        assert!(life.table_meal(id).is_none());
        life.citizens[0].held_prop = HeldPropKind::None;
        let mut other = Contact::new(ITEM, venue, Use::Carry, PLATE, [-1., 0., 0.], 0.032, 0.75);
        other.owner = Some(id);
        assert!(life.interactions.advertise(other));
        life.update_table_meals(0.2, 0.1);
        assert!(life.table_meal(id).is_none());
        life.interactions.objects.remove(&ITEM);
        life.update_table_meals(0.3, 0.1);
        let refused = life.table_meal(id).unwrap();
        assert!(refused.unavailable && !refused.paid && !refused.served);
        assert_eq!(refused.eaten, 0);
        assert!(refused.hand.is_none());
        assert_eq!(life.resident_balance_cents(id), Some(449));
        assert!(!life.meal_in_progress(id));
        assert_eq!(life.interactions.get(chair).unwrap().occupant, Some(id));
        assert_eq!(life.recent_table_meals().count(), 1);
        life.set_cafe_balance(id, 900);
        life.update_table_meals(0.4, 0.1);
        assert_eq!(life.table_meal(id), Some(refused));
        assert_eq!(life.resident_balance_cents(id), Some(900));
    }

    #[test]
    fn transferring_a_seat_cancels_the_old_serving_and_never_reuses_its_object() {
        let (mut life, id, venue, slot) = registered(900);
        life.update_table_meals(0., 0.1);
        let old = life.table_meal(id).unwrap();
        let mut next = life.citizens[0].clone();
        next.id = life.citizens[1].id;
        next.walker_id = life.citizens[1].walker_id;
        let other = next.id;
        life.citizens[1] = next;
        life.set_cafe_balance(other, 900);
        life.venues.get_mut(venue).unwrap().slots[slot as usize].occupant = other;
        life.interactions
            .sync_venue(life.venues.get(venue).unwrap());
        assert!(!life.meal_in_progress(id));
        life.update_table_meals(0.1, 0.1);
        assert!(life.table_meal(id).is_none());
        assert!(life.interactions.get(old.object).is_none());
        life.update_table_meals(0.2, 0.1);
        let serving = life.table_meal(other).unwrap();
        assert!(serving.paid && serving.served);
        assert_ne!(serving.object, old.object);
        assert_eq!(life.resident_balance_cents(id), Some(450));
        assert_eq!(life.resident_balance_cents(other), Some(450));
    }

    #[test]
    fn seat_and_reach_are_checked_before_registering() {
        let (mut life, _, venue, slot) = dinner();
        assert!(life.register_table_meal(venue, slot, PLATE, 0).is_err());
        assert!(
            life.register_table_meal(venue, slot, [f64::NAN, 0., 0.], 450)
                .is_err()
        );
        assert!(
            life.register_table_meal(venue, slot, [36.4, 0.788, -2.68], 450)
                .is_err()
        );
        assert!(
            life.register_table_meal(venue, u32::MAX, PLATE, 450)
                .is_err()
        );
        assert!(life.tables.is_empty());
    }

    #[test]
    fn portions_reach_the_resident_drives_and_do_not_repeat() {
        let (mut life, mut meal, _, _) = dinner();
        let id = meal.citizen;
        for _ in 0..200 {
            meal.advance(&mut life, 1. / 60.);
        }
        let before = life.behavior.drives_of(id).unwrap_or_default().hunger;
        for _ in 0..100 {
            meal.advance(&mut life, 1. / 60.);
        }
        let after = life.behavior.drives_of(id).unwrap().hunger;
        assert!((after - (before - 0.22).max(0.)).abs() < 1e-5);
        for _ in 0..1000 {
            meal.advance(&mut life, 1. / 60.);
        }
        assert_eq!(meal.eaten, 3);
        let end = life.behavior.drives_of(id).unwrap().hunger;
        assert!((end - (before - 0.66).max(0.)).abs() < 1e-5);
    }

    #[test]
    fn three_bites_have_separate_holds_and_one_release_at_each_rate() {
        for hz in [30, 60, 120] {
            let (life, mut meal, _, _) = dinner();
            let dt = 1. / f64::from(hz);
            let mut rises = 0;
            let mut high = false;
            let mut prior = 0;
            let mut lifted = 0;
            let mut last_y = PLATE[1];
            let mut done = false;
            for frame in 1..=15 * hz {
                let cue = meal.step(&life, dt);
                let eaten = cue["eaten"].as_u64().unwrap() as usize;
                assert!(eaten == prior || eaten == prior + 1);
                assert_eq!(cue["hunger"], [0.82, 0.6, 0.38, 0.16][eaten]);
                assert_eq!(cue["served"], true);
                if cue["done"] == true {
                    assert!((11. ..=15.).contains(&(f64::from(frame) * dt)));
                    assert_eq!(eaten, 3);
                    assert_eq!(cue["held"], false);
                    assert!(cue["hand"].is_null());
                    assert_eq!(meal.step(&life, dt), cue);
                    done = true;
                    break;
                }
                let h = &cue["hand"];
                assert_eq!(h["object"], ITEM);
                assert_eq!(h["left"], false);
                assert_eq!(h["normal"], json!([-1., 0., 0.]));
                let y = h["point"][1].as_f64().unwrap();
                let bite = h["bite"].as_f64().unwrap();
                assert!((0. ..=1.).contains(&bite));
                if bite == 1. && !high {
                    rises += 1;
                    high = true;
                } else if bite == 0. {
                    high = false;
                }
                if bite > 0. {
                    assert_eq!(h["action"], "Grip");
                }
                if eaten != prior {
                    assert_eq!(bite, 1.);
                }
                if cue["held"] == true {
                    assert_eq!(h["action"], "Grip");
                    assert!(
                        (h["mass_kg"].as_f64().unwrap() - (3 - eaten) as f64 * 0.06).abs() < 1e-9
                    );
                }
                if eaten == 3 {
                    assert_eq!(cue["held"], false);
                    assert_eq!(h["mass_kg"], 0.);
                }
                if y > last_y && y < 1.04 {
                    lifted += 1;
                }
                if eaten > 0 && eaten < 3 {
                    assert!(y > 0.98, "sandwich returned to the plate between bites");
                }
                last_y = y;
                prior = eaten;
            }
            assert!(done && rises == 3);
            assert!(lifted * 60 >= 55 * hz);
        }
    }

    #[test]
    fn a_reservation_or_turned_away_body_cannot_start_a_meal() {
        let (mut life, mut meal, vid, slot) = dinner();
        let id = life.citizens[0].id;
        let dt = 1. / 60.;
        life.venues.get_mut(vid).unwrap().slots[slot as usize].occupant = ID_NONE;
        assert_eq!(meal.step(&life, dt)["served"], false);
        life.venues.get_mut(vid).unwrap().slots[slot as usize].occupant = id;
        life.citizens[0].yaw = -FRAC_PI_2;
        assert!(meal.step(&life, dt)["hand"].is_null());
        life.citizens[0].yaw = FRAC_PI_2;
        life.citizens[0].pos[0] += 0.12;
        assert_eq!(meal.step(&life, dt)["served"], false);
        life.citizens[0].pos[0] -= 0.12;
        let CitizenLeg::InVenue { nav_idx, .. } = &mut life.citizens[0].leg else {
            unreachable!()
        };
        *nav_idx = 0;
        assert_eq!(meal.step(&life, dt)["served"], false);
        let CitizenLeg::InVenue { nav_idx, .. } = &mut life.citizens[0].leg else {
            unreachable!()
        };
        *nav_idx = 1;
        let mut remote = TableMeal::new(id, 0, ITEM, [36.4, 0.788, -2.68]);
        assert_eq!(remote.step(&life, dt)["served"], false);
        assert_eq!(meal.step(&life, dt)["served"], true);
    }

    #[test]
    fn losing_the_seat_or_object_stops_consumption_without_reassigning_it() {
        let (mut life, mut meal, vid, slot) = dinner();
        let id = life.citizens[0].id;
        for _ in 0..300 {
            meal.step(&life, 1. / 60.);
        }
        assert_eq!(meal.step(&life, 0.)["eaten"], 1);
        life.venues.get_mut(vid).unwrap().slots[slot as usize].occupant = ID_NONE;
        let stopped = meal.step(&life, 1. / 60.);
        assert!(stopped["hand"].is_null());
        assert_eq!(stopped["held"], false);
        assert_eq!(stopped["done"], false);
        life.venues.get_mut(vid).unwrap().slots[slot as usize].occupant = id;
        assert_eq!(meal.step(&life, 1. / 60.), stopped);

        let mut contact = Contact::new(ITEM, vid, Use::Carry, PLATE, [-1., 0., 0.], 0.032, 0.75);
        contact.owner = Some(id + 1);
        assert!(life.interactions.advertise(contact));
        let mut duplicate = TableMeal::new(id, 0, ITEM, PLATE);
        assert_eq!(duplicate.step(&life, 1. / 60.)["served"], false);
        assert_eq!(life.interactions.get(ITEM).unwrap().owner, Some(id + 1));
    }
}
