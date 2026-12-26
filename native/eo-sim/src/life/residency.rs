//! Streamed households keep their identity while outside the simulation bubble.
//! Only idle portal residents can use a different slot next time. A living trip,
//! occupied venue, explicit pin, vehicle in motion or external visit keeps its slot.
use super::*;

// Local residents use small sequential IDs. A streamed household beyond the
// original roster uses a separate range below the 0x0800_0000 activity IDs.
const FIRST: u32 = 0x0100_0000;
const END: u32 = 0x0800_0000;
const CELL: usize = 24;
const RETRY_STEPS: u8 = 15;
// Bound the spatial index built on archive, even for a distant destination.
const MAX_TRIP_SEGMENTS: usize = 64;

/// Hold the current portal and the clock it was last observed at. Advance
/// only when the district or a direct identity lookup needs this resident.
struct Dormant {
    citizen: Citizen,
    since: f64,
    cells: Box<[(i32, i32)]>,
}

struct Trip {
    block: usize,
    from: PlaceId,
    pos: P2,
    progress: f64,
}

impl Dormant {
    fn trip(&self, places: &PlaceIndex, clock: f64) -> Option<Trip> {
        let c = &self.citizen;
        if c.schedule.len() < 2 {
            return None;
        }
        let block = active_schedule_block(&c.schedule, clock);
        let target = c.schedule.get(block)?;
        let elapsed_h = (clock - target.start_hour).rem_euclid(24.);
        // The resident may have arrived at an alternative destination before
        // going to sleep. Keep it unless a scheduled departure has occurred.
        if elapsed_h > clock - self.since + 1e-6 || clock <= self.since {
            return None;
        }
        let CitizenLeg::InsidePortal { place_id, .. } = c.leg else { return None };
        let prev = c.schedule[(block + c.schedule.len() - 1) % c.schedule.len()];
        let previous_start = (target.start_hour - prev.start_hour).rem_euclid(24.);
        let from = if elapsed_h + previous_start > clock - self.since {
            place_id
        } else {
            prev.place_id
        };
        let start = places.get(from)?.door.pos;
        let end = places.get(target.place_id)?.door.pos;
        let length = geom::hypot(end[0] - start[0], end[1] - start[1]);
        let speed = if c.owned_car.is_some() { 9. } else { c.cruise_speed };
        let progress = if length < 1e-6 { 1. } else { (elapsed_h * 3600. * speed / length).min(1.) };
        let pos = std::array::from_fn(|i| start[i] + (end[i] - start[i]) * progress);
        Some(Trip { block, from, pos, progress })
    }

    fn position(&self, places: &PlaceIndex, clock: f64) -> P2 {
        self.trip(places, clock).map_or(self.citizen.pos, |t| t.pos)
    }
}

#[derive(Default)]
pub(super) struct Roster {
    next_id: CitizenId,
    // Hash table growth moves handles, not whole citizen records.
    asleep: HashMap<CitizenId, Box<Dormant>>,
    clock: f64,
    next_scan: f64,
    by_cell: HashMap<(i32, i32), Vec<CitizenId>>,
    focus: Option<P2>,
    /// Only the local residents who did not fit on the first pass. A pinned
    /// actor can leave or a commuter can arrive while the camera stays still.
    pending: Vec<CitizenId>,
    retry_in: u8,
}

impl Roster {
    /// Reserve a complete household batch, including possible children.
    pub(super) fn reserve(&mut self, count: usize) -> Option<CitizenId> {
        let base = self.next_id.max(FIRST);
        let end = base.checked_add(u32::try_from(count).ok()?)?;
        if end > END {
            return None;
        }
        self.next_id = end;
        Some(base)
    }

    /// Extended IDs remain in use once issued, including when all their
    /// owners happen to be awake or the café director has been disabled.
    pub(super) fn has_streamed_households(&self) -> bool {
        self.next_id > FIRST
    }

    pub(super) fn observe_hour(&mut self, hour: f64) {
        if hour.is_finite() {
            let delta = (hour - self.clock).rem_euclid(24.);
            if delta < 24. - 1e-9 {
                self.clock += delta;
            }
        }
    }

    pub(super) fn get(&self, cid: CitizenId) -> Option<&Citizen> {
        self.asleep.get(&cid).map(|d| &d.citizen)
    }

    pub(super) fn position(&self, cid: CitizenId, places: &PlaceIndex) -> Option<P2> {
        self.asleep.get(&cid).map(|d| d.position(places, self.clock))
    }

    fn index_trip(cells: &mut Vec<(i32, i32)>, from: P2, to: P2) {
        // Dormant::trip interpolates along this segment. The restore scan
        // checks the surrounding cells, so a sample per cell width suffices.
        let length = geom::hypot(to[0] - from[0], to[1] - from[1]);
        let steps = ((length / DISTRICT_CELL_M).ceil() as usize).min(MAX_TRIP_SEGMENTS);
        for step in 1..steps {
            let t = step as f64 / steps as f64;
            cells.push(district_cell(std::array::from_fn(|i| from[i] + (to[i] - from[i]) * t)));
        }
    }

    fn store(&mut self, citizen: Citizen, places: &PlaceIndex) {
        let id = citizen.id;
        let schedule = &citizen.schedule;
        let mut cells = vec![district_cell(citizen.pos)];
        for (i, block) in schedule.iter().enumerate() {
            let Some(place) = places.get(block.place_id) else { continue };
            cells.push(district_cell(place.door.pos));
            if schedule.len() < 2 {
                continue;
            }
            let next = schedule[(i + 1) % schedule.len()];
            if let Some(to) = places.get(next.place_id) {
                Self::index_trip(&mut cells, place.door.pos, to.door.pos);
                // An alternative errand may have ended at a different door
                // from the scheduled one before the resident went to sleep.
                if i == active_schedule_block(schedule, self.clock)
                    && let CitizenLeg::InsidePortal { place_id, .. } = citizen.leg
                    && place_id != block.place_id
                    && let Some(actual) = places.get(place_id)
                {
                    Self::index_trip(&mut cells, actual.door.pos, to.door.pos);
                }
            }
        }
        cells.sort_unstable();
        cells.dedup();
        for &cell in &cells {
            self.by_cell.entry(cell).or_default().push(id);
        }
        // Repeated legs can cover the same cells. Keep only the final
        // unique route index for as long as the household is away.
        self.asleep.insert(id, Box::new(Dormant {
            citizen,
            since: self.clock,
            cells: cells.into_boxed_slice(),
        }));
    }

    fn take(&mut self, cid: CitizenId, places: &PlaceIndex) -> Option<Citizen> {
        let dormant = self.asleep.remove(&cid)?;
        for cell in &dormant.cells {
            if let Some(ids) = self.by_cell.get_mut(cell) {
                ids.retain(|&id| id != cid);
                if ids.is_empty() {
                    self.by_cell.remove(cell);
                }
            }
        }
        let trip = dormant.trip(places, self.clock);
        let mut c = dormant.citizen;
        if let Some(t) = trip {
            let target = c.schedule[t.block];
            let travelling = t.progress < 1.;
            c.active_block = t.block;
            c.pos = t.pos;
            c.y = f64::NAN;
            c.speed = 0.;
            c.leg = CitizenLeg::InsidePortal {
                place_id: if travelling { t.from } else { target.place_id },
                place_kind: target.place_kind,
                macro_dest: travelling.then_some(target.place_id),
                macro_progress: if travelling { t.progress } else { 0. },
            };
            if let Some(dog) = &mut c.dog {
                dog.active = target.is_dog_walk || target.place_kind == PlaceKind::ParkPlaza;
                dog.pos = [c.pos[0] + 0.55, c.pos[1] + 0.55];
                dog.speed = 0.;
            }
        }
        Some(c)
    }
}

impl LifeSim {
    /// Older, externally indexed residents stay in the original vector.
    /// Reuse a streamed slot only after the person has reached an indoor
    /// destination. No route, live interaction, follow or vehicle is dropped.
    pub(super) fn reusable_slots(&self, focus: P2, district_change: bool, limit: usize) -> Vec<usize> {
        let mut slots = Vec::new();
        for (idx, c) in self.citizens.iter().enumerate().rev() {
            if !(FIRST..END).contains(&c.id)
                || c.materialized && !district_change
                || !matches!(
                    c.leg,
                    CitizenLeg::InsidePortal {
                        macro_dest: None,
                        ..
                    }
                )
                || self.pinned_citizens.contains(&c.id)
                || self.followed_citizen() == Some(c.id)
                || self.resident_interrupted(c.id)
                || self.cafe_speaking(c.id)
                || self.cafe_decisions.has_active_visit(c.id)
                || self.after_exit.contains_key(&c.id)
                || self.boarding.values().any(|id| *id == Some(c.id))
                || self.last_crime_directives.contains_key(&c.id)
                || self.last_story_directives.contains_key(&c.id)
                || c.owned_car.as_ref().is_some_and(|car| {
                    !car.parked
                        || geom::hypot(car.pos[0] - focus[0], car.pos[1] - focus[1])
                            <= DEMATERIALIZE_RADIUS_M
                })
                || geom::hypot(c.pos[0] - focus[0], c.pos[1] - focus[1]) <= DEMATERIALIZE_RADIUS_M
            {
                continue;
            }
            slots.push(idx);
            if slots.len() == limit {
                break;
            }
        }
        slots
    }

    pub(super) fn fill_resident_slot(&mut self, idx: usize, citizen: Citizen) {
        if idx == self.citizens.len() {
            self.citizens.push(citizen);
        } else {
            // Physical slots are reused, never an identity. A citizen's schedules,
            // wardrobe, car, household and state travel with the original ID.
            let mut old = std::mem::replace(&mut self.citizens[idx], citizen);
            old.materialized = false;
            self.cafe_decisions.archive_resident(old.id);
            self.roster.store(old, &self.places);
        }
    }

    pub(super) fn activate_citizen(&mut self, cid: CitizenId) -> Option<usize> {
        if let Some(idx) = self.citizens.iter().position(|c| c.id == cid) {
            return Some(idx);
        }
        let focus = self.roster.position(cid, &self.places)?;
        let idx = self
            .reusable_slots(focus, false, CELL)
            .pop()
            .unwrap_or(self.citizens.len());
        self.restore_resident(cid, idx)?;
        Some(idx)
    }

    fn restore_resident(&mut self, cid: CitizenId, idx: usize) -> Option<()> {
        let mut citizen = self.roster.take(cid, &self.places)?;
        self.cafe_decisions.restore_resident(&mut citizen, idx, self.enable_cafe_life);
        self.fill_resident_slot(idx, citizen);
        Some(())
    }

    /// Consult adjoining spatial buckets after moving or when a commuter may arrive. Retry incomplete
    /// restores from the cached list, without repeatedly searching the district.
    pub(super) fn restore_nearby(&mut self, focus: P2) {
        let cell = district_cell(focus);
        let stationary = self.roster.clock < self.roster.next_scan && self.roster.focus.is_some_and(|p| {
            district_cell(p) == cell && geom::hypot(p[0] - focus[0], p[1] - focus[1]) < 24.0
        });
        if stationary {
            if self.roster.retry_in != 0 {
                self.roster.retry_in -= 1;
                return;
            }
        } else {
            self.roster.focus = Some(focus);
            // A stationary camera can still see a commuter arrive.
            self.roster.next_scan = self.roster.clock + 1. / 60.;
            self.roster.pending.clear();
            self.roster.retry_in = 0;
            let mut nearby = Vec::new();
            for x in cell.0 - 1..=cell.0 + 1 {
                for z in cell.1 - 1..=cell.1 + 1 {
                    let Some(ids) = self.roster.by_cell.get(&(x, z)) else {
                        continue;
                    };
                    for &id in ids {
                        let pos = self.roster.asleep[&id].position(&self.places, self.roster.clock);
                        let d = geom::hypot(pos[0] - focus[0], pos[1] - focus[1]);
                        if d <= MATERIALIZE_RADIUS_M {
                            nearby.push((d, id));
                        }
                    }
                }
            }
            nearby.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
            nearby.dedup_by_key(|entry| entry.1);
            self.roster
                .pending
                .extend(nearby.into_iter().rev().map(|(_, id)| id));
        }
        if self.roster.pending.is_empty() {
            return;
        }
        let mut slots = self.reusable_slots(focus, true, CELL);
        for _ in 0..CELL {
            let Some(&cid) = self.roster.pending.last() else {
                break;
            };
            // A direct follow or dispatch may already have woken this resident.
            if self.roster.get(cid).is_none() {
                self.roster.pending.pop();
                continue;
            }
            let idx = if let Some(idx) = slots.pop() {
                idx
            } else if self.citizens.len() < MAX_RETAINED_CITIZENS + MAX_STREAMED_CITIZENS {
                self.citizens.len()
            } else {
                self.roster.retry_in = RETRY_STEPS;
                return;
            };
            self.roster.pending.pop();
            self.restore_resident(cid, idx);
        }
    }

    pub(crate) fn dormant_citizen(&self, cid: CitizenId) -> Option<&Citizen> {
        self.roster.get(cid)
    }

    /// Count of distinct persistent residents, including quiet districts.
    pub fn resident_count(&self) -> usize {
        self.roster.asleep.len()
            + self
                .citizens
                .iter()
                .filter(|c| !crate::activities::is_visiting(c))
                .count()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resident_roster_restores_obligations_while_cafe_life_is_off() {
        use crate::social::{RelationKind, RelationshipEdge};

        let (net, mut life, _, _) = crate::cafe::tests::town_seed(23., 5);
        life.enable_cafe_life = true;
        life.enable_district_streaming = true;
        life.enable_behavior = true;
        life.enable_social = true;
        life.sync_cafe_mode(0.);
        life.roster.observe_hour(23.);
        let home = life.places.get(1).unwrap().door.pos;
        let work = life.places.get(41).unwrap().door.pos;
        let (id, other) = (life.roster.reserve(2).unwrap(), life.roster.next_id - 1);
        life.citizens.truncate(1);
        let c = &mut life.citizens[0];
        c.id = id;
        c.walker_id = RESIDENT_WALKER_ID_BASE + id;
        c.home_place = 1;
        c.work_place = 41;
        c.owned_car = None;
        c.materialized = false;
        c.cruise_speed = 1.;
        c.pos = home;
        c.held_prop = HeldPropKind::GroceryBag;
        c.active_block = 1;
        c.schedule = vec![
            ScheduleBlock { start_hour: 0., place_id: 41, place_kind: PlaceKind::Workplace,
                is_cashier_shift: false, is_dog_walk: false },
            ScheduleBlock { start_hour: 22., place_id: 1, place_kind: PlaceKind::Home,
                is_cashier_shift: false, is_dog_walk: false },
        ];
        c.leg = CitizenLeg::InsidePortal {
            place_id: 1, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        let mut replacement = c.clone();
        replacement.id = other;
        replacement.walker_id = RESIDENT_WALKER_ID_BASE + other;
        replacement.pos = [900., 0.];
        replacement.held_prop = HeldPropKind::Briefcase;
        replacement.schedule = vec![c.schedule[1]];
        replacement.active_block = 0;

        assert!(life.set_cafe_balance(id, 1_749));
        let memory = MemoryEntry {
            time: 0., actor_id: PLAYER_ACTOR_ID, kind: MemoryKind::FriendlyGreeting,
            place_id: 1, salience: 0.8, valence: 0.6, confidence: 1.,
        };
        life.inject_citizen_memory(id, memory);
        life.social.graph.set_edge(id, 7, RelationshipEdge {
            kind: RelationKind::Friend, familiarity: 0.8, affinity: 0.9,
            grievance: 0.15, last_interaction_s: 0.,
        });
        life.fill_resident_slot(0, replacement);
        assert!(life.set_cafe_balance(other, 363));
        assert_eq!(life.cafe_decision(id).unwrap().actor_index, usize::MAX);
        assert!(life.citizen_memories(other).is_empty());
        assert!(life.social.graph.get(other, 7).is_none());

        // Both doors are in a previously populated cell. The local scan
        // must still advance the sleeping commuter before its early return.
        life.enable_cafe_life = false;
        let fleet = Fleet::default();
        life.step(&net, &fleet, work, 0.1, 0.1, 0.1, &[]);
        let c = &life.citizens[0];
        assert_eq!(c.id, id);
        assert!(c.materialized && !life.pinned_citizens.contains(&id));
        assert_eq!(c.pos, work);
        assert_eq!(c.active_block, 0);
        assert!(matches!(c.leg, CitizenLeg::InsidePortal { place_id: 41, macro_dest: None, .. }));
        assert_eq!(c.held_prop, HeldPropKind::GroceryBag);
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1_749);
        assert_eq!(life.cafe_decision(id).unwrap().actor_index, 0);
        assert!(life.citizen_memories(id).contains(&memory));
        let edge = life.social.graph.get(id, 7).unwrap();
        assert_eq!(edge.kind, RelationKind::Friend);
        assert!(edge.grievance > 0.);
        assert_eq!(life.dormant_citizen(other).unwrap().held_prop, HeldPropKind::Briefcase);
        assert_eq!(life.cafe_decision(other).unwrap().balance_cents, 363);
        assert_eq!(life.resident_count(), 2);
    }

    #[test]
    fn archived_commuter_wakes_between_distant_districts() {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(23., 5);
        life.enable_cafe_life = true;
        life.roster.observe_hour(23.);
        let mut places = life.places.all().to_vec();
        let home = places[1].door.pos;
        let work = [home[0] + 3_600., home[1] + 2_700.];
        places[41].door.pos = work;
        places[41].centroid = work;
        life.places = Arc::new(PlaceIndex::from_places(places));
        let mut actor = life.citizens[0].clone();
        let id = life.roster.reserve(1).unwrap();
        actor.id = id;
        actor.walker_id = RESIDENT_WALKER_ID_BASE + id;
        actor.owned_car = None;
        actor.materialized = false;
        actor.cruise_speed = 1.;
        actor.pos = home;
        actor.active_block = 1;
        actor.schedule = vec![
            ScheduleBlock { start_hour: 0., place_id: 41, place_kind: PlaceKind::Workplace,
                is_cashier_shift: false, is_dog_walk: false },
            ScheduleBlock { start_hour: 22., place_id: 1, place_kind: PlaceKind::Home,
                is_cashier_shift: false, is_dog_walk: false },
        ];
        actor.leg = CitizenLeg::InsidePortal {
            place_id: 1, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        life.roster.store(actor, &life.places);
        assert!(life.set_cafe_balance(id, 1_749));
        let count = life.resident_count();
        life.roster.observe_hour(0.625);
        let midpoint = [home[0] + 1_800., home[1] + 1_350.];
        assert_eq!(life.roster.position(id, &life.places), Some(midpoint));
        life.restore_nearby(midpoint);
        let c = life.citizens.iter().find(|c| c.id == id).unwrap();
        assert_eq!(c.pos, midpoint);
        assert_eq!(c.active_block, 0);
        assert!(matches!(c.leg, CitizenLeg::InsidePortal {
            place_id: 1, macro_dest: Some(41), macro_progress: 0.5, ..
        }));
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1_749);
        assert_eq!(life.resident_count(), count);
        assert!(!life.roster.by_cell.values().any(|ids| ids.contains(&id)));
    }

    #[test]
    fn resident_roster_tracks_a_dormant_trip_across_midnight() {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(23., 5);
        life.enable_cafe_life = true;
        life.roster.observe_hour(23.);
        let home = life.places.get(1).unwrap().door.pos;
        let work = life.places.get(41).unwrap().door.pos;
        let mut actor = life.citizens[0].clone();
        actor.owned_car = None;
        actor.materialized = false;
        actor.cruise_speed = 1.;
        actor.pos = home;
        actor.y = f64::NAN;
        actor.active_block = 1;
        actor.schedule = vec![
            ScheduleBlock { start_hour: 0., place_id: 41, place_kind: PlaceKind::Workplace,
                is_cashier_shift: false, is_dog_walk: false },
            ScheduleBlock { start_hour: 22., place_id: 1, place_kind: PlaceKind::Home,
                is_cashier_shift: false, is_dog_walk: false },
        ];
        actor.leg = CitizenLeg::InsidePortal {
            place_id: 1, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        let id = life.roster.reserve(2).unwrap();
        actor.id = id;
        actor.walker_id = RESIDENT_WALKER_ID_BASE + id;
        life.roster.store(actor.clone(), &life.places);
        actor.id += 1;
        actor.walker_id += 1;
        life.roster.store(actor, &life.places);
        assert!(life.set_cafe_balance(id, 1_749));
        let count = life.resident_count();

        life.roster.observe_hour(0.01);
        let halfway = life.citizen_pos(id).unwrap();
        assert!((halfway[0] - (home[0] + 36.)).abs() < 1e-5);
        assert!(life.follow_citizen(Some(id)));
        let followed = life.followed_activity().unwrap();
        assert_eq!(followed.position, halfway);
        assert_eq!(followed.destination, Some(41));
        assert_eq!(followed.purpose, "commuting");
        assert_eq!(followed.active_block, 0);
        assert_eq!(life.cafe_decision(id).unwrap().balance_cents, 1_749);

        life.roster.observe_hour(0.1);
        assert_eq!(life.citizen_pos(id + 1), Some([work[0], 0., work[1]]));
        life.restore_nearby(work);
        let arrived = life.citizens.iter().find(|c| c.id == id + 1).unwrap();
        assert_eq!(arrived.pos, work);
        assert!(matches!(arrived.leg, CitizenLeg::InsidePortal {
            place_id: 41, macro_dest: None, ..
        }));
        assert_eq!(life.resident_count(), count);
        assert_eq!(life.followed_citizen(), Some(id));
    }
}
