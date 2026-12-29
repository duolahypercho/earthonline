//! Private front leaves follow admitted residences and an actual grasp.
//! No address, nearby pedestrian or player action grants a resident entry.
use crate::kit_doors::{KitDoors, PrivateLeaf};
use eo_sim::{
    LifeSim,
    interaction::{DoorRequest, fixture},
    life::{Citizen, CitizenLeg, VenueStage, residence::{LoadedResidence, ResidenceAdmission}},
    venues::VenueKind,
};
use std::{collections::{BTreeMap, BTreeSet}, sync::{Mutex, atomic::{AtomicBool, Ordering}}};

#[derive(Default)]
struct Frame {
    serial: u64,
    leaves: Vec<PrivateLeaf>,
    grants: BTreeSet<u64>,
    consumed: BTreeSet<u64>,
    // Persist a gap until the simulator has seen the first resumed frame.
    resumed_at: u64,
}

impl Frame {
    fn accept(&mut self, sample: PrivateLeaf) -> Option<u64> {
        let shell = sample.shell;
        let accepted = self.grants.remove(&shell) && !sample.leaf.locked && !sample.leaf.blocked;
        if accepted { self.consumed.insert(shell); }
        self.leaves.push(sample);
        accepted.then_some(shell)
    }
}

#[derive(Default)]
pub(super) struct Feed {
    frame: Mutex<Frame>,
    interrupted: AtomicBool,
}

impl Feed {
    /// No current physics sample (e.g. the player switched to a vehicle).
    /// A missed mutex must also revoke access. The next observed frame
    /// discards any pending grant before it can reach the physical leaf.
    pub(super) fn withdraw(&self) {
        self.interrupted.store(true, Ordering::Release);
        if let Ok(mut frame) = self.frame.try_lock() {
            frame.leaves.clear();
            frame.grants.clear();
            frame.consumed.clear();
        }
    }

    /// The render thread never waits for the simulator. An unconsumed grant
    /// expires at the next observation, even when its shell is still open.
    pub(super) fn observe(&self, doors: &mut KitDoors) {
        let Ok(mut frame) = self.frame.try_lock() else {
            self.interrupted.store(true, Ordering::Release);
            doors.exchange_private_doors(|_| None);
            return;
        };
        let Some(next) = frame.serial.checked_add(1) else {
            self.interrupted.store(true, Ordering::Release);
            doors.exchange_private_doors(|_| None);
            return;
        };
        if self.interrupted.swap(false, Ordering::AcqRel) {
            frame.grants.clear();
            frame.resumed_at = next;
        }
        frame.serial = next;
        frame.leaves.clear();
        frame.consumed.clear();
        doors.exchange_private_doors(|sample| frame.accept(sample));
        frame.grants.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use eo_sim::interaction::DoorLeaf;

    fn sample(shell: u64) -> PrivateLeaf {
        PrivateLeaf {
            shell, building: 4, id: "sf-building-7".into(),
            mouth: [3., 4.], normal: [0., 1.], floor: 2.,
            leaf: DoorLeaf {
                latch: [3., 3., 4.], closed_latch: [3., 3., 4.], normal: [0., 0., 1.],
                clearance: 0., pulls_out: false, locked: false, blocked: false,
            },
        }
    }

    #[test]
    fn private_leaf_grant_is_single_use_and_never_overrides_manual_lock_or_obstruction() {
        let mut frame = Frame::default();
        frame.grants.insert(7);
        assert_eq!(frame.accept(sample(8)), None);
        assert_eq!(frame.accept(sample(7)), Some(7));
        assert_eq!(frame.accept(sample(7)), None);
        frame.grants.insert(7);
        let mut locked = sample(7);
        locked.leaf.locked = true;
        assert_eq!(frame.accept(locked), None);
        assert_eq!(frame.accept(sample(7)), None);
        frame.grants.insert(7);
        let mut blocked = sample(7);
        blocked.leaf.blocked = true;
        assert_eq!(frame.accept(blocked), None);
        assert_eq!(frame.accept(sample(7)), None);
    }

    #[test]
    fn private_leaf_hold_requires_a_real_grip_and_a_consumed_sample() {
        let mut bound = Bound::default();
        let passage = Passage {
            binding: Binding { shell: 7, revision: 7, venue: 4, actor: 9, walker: 19, household: 3 },
            place: 5, egress: true, target: [3., 2., 4.6],
        };
        let release = DoorRequest::default();
        let grip = DoorRequest { actor: Some(9), open: true, egress: true, staff: false };
        assert!(!bound.grant(passage, release, 0., false));
        assert!(!bound.grant(passage, DoorRequest { actor: Some(10), ..grip }, 0., false));
        assert!(!bound.grant(passage, DoorRequest { egress: false, ..grip }, 0., false));
        assert!(bound.grant(passage, grip, 1., false));
        assert!(bound.grant(passage, release, 1.3, true));
        assert!(bound.grant(passage, release, 2., true));
        assert!(!bound.grant(passage, release, 2.1, false));
        assert!(!bound.grant(passage, release, 2.2, true));
        assert!(bound.grant(passage, grip, 3., false));
        assert!(!bound.grant(Passage { egress: false, ..passage }, release, 3.1, true));
        assert!(!bound.grant(passage, release, 3.2, true));
        assert!(bound.grant(passage, grip, 4., false));
        assert!(bound.grant(passage, grip, 11.99, true));
        assert!(!bound.grant(passage, grip, 12., true));
        assert!(!bound.grant(passage, grip, 12.1, true));
        assert!(!bound.grant(passage, release, 12.2, true));
        assert!(bound.grant(passage, grip, 13., false));
        let changed = Passage { binding: Binding { household: 4, ..passage.binding }, ..passage };
        assert!(!bound.grant(changed, release, 13.2, true));
    }

    #[test]
    fn private_leaf_loss_removes_live_latch_and_stale_reloads_cannot_restore_it() {
        use eo_data::places::{DoorAnchor, Place, PlaceIndex, PlaceKind};
        use eo_sim::{Network, SignalTiming, Standards, life::AgeGroup,
            stalls::{ParkingDims, StallRegistry}, venues::{VenueRegistry, house_layout}};
        use std::sync::Arc;
        let paths = eo_data::DataPaths::discover().unwrap();
        let net = Network::new(SignalTiming::from_standards(&Standards::load(&paths).unwrap()).unwrap());
        let homes = (0..40).map(|i| Place {
            id: i, building_id: i.to_string(), name: String::new(), kind: PlaceKind::Home,
            door: DoorAnchor { pos: [i as f64 * 4., 4.], normal: [0., 1.] },
            centroid: [i as f64 * 4., 2.], residential_units: 1, storeys: 1, open_hours: [0., 24.],
        }).collect();
        let mut life = LifeSim::new(5, Arc::new(PlaceIndex::from_places(homes)),
            StallRegistry::new(ParkingDims::bundled().unwrap()), VenueRegistry::new());
        life.populate_near(&net, [0., 0.], 300., 40, 9.);
        life.citizens.retain(|c| c.profile.age_group == AgeGroup::Adult && !c.profile.is_unhoused);
        life.citizens.truncate(1);
        let actor = life.citizens[0].id;
        let place = life.citizens[0].home_place;
        life.set_daily_residents(&[actor]).unwrap();
        let home = life.places.get(place).unwrap();
        let mut observed = sample(7);
        observed.id = format!("sf-building-{}", home.building_id);
        observed.mouth = home.door.pos;
        observed.leaf.latch[0] = observed.mouth[0];
        observed.leaf.closed_latch = observed.leaf.latch;
        let receipt = LoadedResidence {
            building_id: observed.id.clone(), units: 1, door: observed.mouth,
            outside: [observed.mouth[0], 4.6], normal: observed.normal,
            floor_y: observed.floor, level: 0, revision: observed.shell,
        };
        let mut layout = house_layout(&receipt.building_id, "home", observed.mouth, observed.normal, observed.floor);
        layout.entrance_outside = [receipt.outside[0], observed.floor, receipt.outside[1]];
        layout.slots.clear();
        assert_eq!(life.register_residence(receipt.clone(), &[actor]).unwrap(), place);
        let venue = life.register_home_passage(place, &receipt, layout).unwrap();
        let citizen = &mut life.citizens[0];
        citizen.materialized = true;
        citizen.pos = receipt.outside;
        citizen.y = receipt.floor_y;
        citizen.speed = 0.;
        citizen.leg = CitizenLeg::EnterBuilding {
            place_id: place, place_kind: PlaceKind::Home, door_normal: receipt.normal, timer_s: 0.,
        };
        let active = BTreeMap::from([(observed.id.clone(), (place, receipt))]);
        let mut bound = Bound::default();
        let mut feed = Feed::default();
        feed.frame.get_mut().unwrap().serial = 1;
        feed.frame.get_mut().unwrap().leaves.push(observed.clone());
        bound.sync(&mut life, &feed, &active, 0.);
        assert!(life.interactions.door_leaf(venue).is_some());
        assert!(feed.frame.get_mut().unwrap().grants.is_empty());
        // Re-reading the same physically open sample cannot extend its life.
        feed.frame.get_mut().unwrap().leaves[0].leaf.clearance = 0.8;
        bound.sync(&mut life, &feed, &active, 0.19);
        assert!(life.interactions.door_leaf(venue).unwrap().passable());
        bound.sync(&mut life, &feed, &active, 0.20);
        assert!(life.interactions.door_leaf(venue).is_none());
        bound.sync(&mut life, &feed, &active, 0.21);
        assert!(life.interactions.door_leaf(venue).is_none());
        feed.frame.get_mut().unwrap().serial += 1;
        feed.frame.get_mut().unwrap().leaves[0] = observed.clone();
        bound.sync(&mut life, &feed, &active, 0.22);
        assert!(!life.interactions.door_leaf(venue).unwrap().passable());
        feed.withdraw();
        bound.sync(&mut life, &feed, &active, 0.23);
        assert!(life.interactions.door_leaf(venue).is_none());
        feed.observe(&mut KitDoors::default());
        feed.frame.get_mut().unwrap().leaves.push(observed.clone());
        bound.sync(&mut life, &feed, &active, 0.24);
        assert!(life.interactions.door_leaf(venue).is_some());
        assert!(feed.frame.get_mut().unwrap().grants.is_empty());
        assert!(life.begin_home_passage(0, place, false));
        let binding = bound.bindings[&place];
        let current = |life: &LifeSim| active_passage(life, 0, &life.citizens[0], place, binding, &observed);
        let entering = current(&life).unwrap();
        let grip = DoorRequest { actor: Some(actor), open: true, ..Default::default() };
        assert!(bound.grant(entering, grip, 0.24, false));
        for (i, [x,z]) in [[0.83, 0.38], [0.48, 0.44], [0., 0.48], [0., -0.6]].into_iter().enumerate() {
            life.citizens[0].pos = [observed.mouth[0]+x, observed.mouth[1]+z];
            assert!(bound.grant(current(&life).unwrap(), DoorRequest::default(), 0.25*(i+1) as f64, true));
        }
        life.citizens[0].pos = [entering.target[0], entering.target[2]];
        life.interactions.present_door(venue, Some(DoorLeaf { clearance: 0.8, ..observed.leaf }));
        assert!(life.finish_home_passage(0, place, venue, false));
        assert!(current(&life).is_none());
        feed.frame.get_mut().unwrap().serial += 1;
        bound.sync(&mut life, &feed, &active, 1.);
        assert!(bound.holds.is_empty());
        feed.frame.get_mut().unwrap().leaves.clear();
        feed.frame.get_mut().unwrap().serial += 1;
        bound.sync(&mut life, &feed, &active, 1.);
        assert!(life.interactions.door_leaf(venue).is_none());
        observed.shell += 1;
        feed.frame.get_mut().unwrap().leaves.push(observed);
        feed.frame.get_mut().unwrap().serial += 1;
        bound.sync(&mut life, &feed, &active, 2.);
        assert!(life.interactions.door_leaf(venue).is_none());
        feed.frame.get_mut().unwrap().leaves[0].shell = 7;
        feed.frame.get_mut().unwrap().serial += 1;
        life.citizens[0].profile.household_id ^= 1;
        bound.sync(&mut life, &feed, &active, 3.);
        assert!(life.interactions.door_leaf(venue).is_none());
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Binding {
    shell: u64,
    revision: u64,
    venue: u32,
    actor: u32,
    walker: u32,
    household: u32,
}

const MAX_HOLD_S: f64 = 8.;
// At 60 Hz this tolerates twelve simulation steps without a rendered
// observation. Repeated simulator polls must never extend that deadline.
const MAX_LEAF_AGE_S: f64 = 0.20;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Passage {
    binding: Binding,
    place: u32,
    egress: bool,
    target: [f64; 3],
}

#[derive(Clone, Copy, Debug)]
struct Hold {
    passage: Passage,
    started: f64,
}

#[derive(Default)]
pub(super) struct Bound {
    // Retain the last identity after unload. An identical address at a
    // newly opened shell still needs a fresh residence receipt.
    bindings: BTreeMap<u32, Binding>,
    installed: BTreeSet<u32>,
    holds: BTreeMap<u32, Hold>,
    // An expired grip cannot restart the timer by remaining pressed.
    expired: BTreeSet<u64>,
    last_sample: u64,
    sampled_at: Option<f64>,
}

fn active_passage(
    life: &LifeSim, index: usize, c: &Citizen, place: u32, binding: Binding, sample: &PrivateLeaf,
) -> Option<Passage> {
    let CitizenLeg::InVenue { place_id, venue_id, stage, slot_id: None, checkout_lane: None, .. } = c.leg
        else { return None };
    let egress = match stage {
        VenueStage::EnterVestibule => false,
        VenueStage::ExitVenue => true,
        _ => return None,
    };
    if !c.materialized || place_id != place || venue_id != binding.venue
        || life.home_passage(place) != Some(venue_id)
        || egress && !life.residence_egress(c, place)
        || sample.leaf.locked || sample.leaf.blocked
        || !(c.y - sample.floor).abs().is_finite() || (c.y - sample.floor).abs() > 0.03
    {
        return None;
    }
    let latch = life.interactions.get(fixture(venue_id, u32::MAX))?;
    if latch.suspended || latch.occupant.is_some_and(|owner| owner != c.id)
        || latch.reserved.is_some_and(|owner| owner != c.id)
    {
        return None;
    }
    let target = life.passage_mark(index, place, egress)?;
    // A pull can put the owner off-centre, with the hand no longer
    // reachable. Use the measured threshold corridor, not latch distance.
    let [x, z] = [c.pos[0] - sample.mouth[0], c.pos[1] - sample.mouth[1]];
    let [nx, nz] = sample.normal;
    if !((x * nz - z * nx).abs() <= 1.45 && (x * nx + z * nz).abs() <= 2.5) {
        return None;
    }
    Some(Passage { binding, place, egress, target })
}

fn same_shell(sample: &PrivateLeaf, receipt: &LoadedResidence) -> bool {
    sample.shell != 0 && sample.shell == receipt.revision
        && sample.id == receipt.building_id && receipt.level == 0
        && receipt.units == 1 && sample.mouth == receipt.door
        && sample.normal == receipt.normal && sample.floor == receipt.floor_y
}

impl Bound {
    fn retire(&mut self, life: &mut LifeSim) {
        for venue in std::mem::take(&mut self.installed) {
            life.interactions.present_door(venue, None);
        }
        self.holds.clear();
        self.expired.clear();
        self.sampled_at = None;
    }

    fn grant(&mut self, passage: Passage, request: DoorRequest, now: f64, consumed: bool) -> bool {
        let shell = passage.binding.shell;
        let genuine = request.open && request.actor == Some(passage.binding.actor)
            && !request.staff && request.egress == passage.egress;
        if !now.is_finite() || request.staff || request.actor.is_some_and(|actor| {
            actor != passage.binding.actor || request.egress != passage.egress
        }) {
            self.holds.remove(&passage.place);
            return false;
        }
        if let Some(hold) = self.holds.get(&passage.place) {
            if hold.passage != passage || !consumed || !(0.0..MAX_HOLD_S).contains(&(now - hold.started)) {
                self.holds.remove(&passage.place);
                if genuine { self.expired.insert(shell); }
                return false;
            }
            return true;
        }
        if !genuine {
            self.expired.remove(&shell);
            return false;
        }
        if self.expired.contains(&shell) { return false; }
        self.holds.insert(passage.place, Hold { passage, started: now });
        true
    }

    pub(super) fn sync(
        &mut self, life: &mut LifeSim, feed: &Feed,
        active: &BTreeMap<String, (u32, LoadedResidence)>,
        now: f64,
    ) {
        let Ok(mut frame) = feed.frame.try_lock() else {
            if feed.interrupted.load(Ordering::Acquire)
                || !self.sampled_at.is_some_and(|at| (0.0..MAX_LEAF_AGE_S).contains(&(now-at)))
            {
                feed.interrupted.store(true, Ordering::Release);
                self.retire(life);
            }
            return;
        };
        let serial = frame.serial;
        let fresh = serial > self.last_sample;
        let valid_clock = now.is_finite() && self.sampled_at.is_none_or(|at| now >= at);
        let expired = self.sampled_at.is_some_and(|at| now - at >= MAX_LEAF_AGE_S);
        let interrupted = feed.interrupted.load(Ordering::Acquire);
        let resumed = frame.resumed_at > self.last_sample;
        if interrupted || !valid_clock || expired || resumed {
            frame.grants.clear();
            frame.consumed.clear();
            self.retire(life);
        }
        if interrupted || !valid_clock || !fresh && self.sampled_at.is_none() {
            self.last_sample = self.last_sample.max(serial);
            return;
        }
        if fresh { self.sampled_at = Some(now); }
        let leaves = frame.leaves.clone();
        let consumed = frame.consumed.clone();
        let adjacent = self.last_sample.checked_add(1) == Some(serial);
        drop(frame);

        let mut installed = BTreeSet::new();
        let mut grants = BTreeSet::new();
        for sample in &leaves {
            let Some((place, receipt)) = active.get(&sample.id) else { continue };
            if !same_shell(sample, receipt) || life.residence_receipt(*place) != Some(receipt)
                || leaves.iter().any(|other| !std::ptr::eq(other, sample)
                    && (other.id == sample.id || other.shell == sample.shell || other.building == sample.building))
            {
                continue;
            }
            let Some(venue) = life.venues.by_building(&sample.id) else { continue };
            let Some(room) = life.venues.get(venue) else { continue };
            let bare = |id: &str| id.strip_prefix("sf-building-").unwrap_or(id).to_owned();
            if room.id != venue || room.kind != VenueKind::House || room.floor_y != sample.floor
                || bare(&room.building_id) != bare(&sample.id)
                || room.door_center != [sample.mouth[0], sample.floor, sample.mouth[1]]
                || room.door_normal != sample.normal
                || room.entrance_outside.iter().zip([receipt.outside[0], sample.floor, receipt.outside[1]])
                    .any(|(&a, b)| !a.is_finite() || (a - b).abs() > 1e-6)
                || life.venues.all().iter().any(|other| other.id != venue
                    && bare(&other.building_id) == bare(&sample.id))
            {
                continue;
            }
            let Some((index, c)) = life.citizens.iter().enumerate().find(|(_, c)| c.home_place == *place
                && life.residence_admission(c, *place) == ResidenceAdmission::Owner)
                else { continue };
            let binding = Binding {
                shell: sample.shell, revision: receipt.revision, venue, actor: c.id,
                walker: c.walker_id, household: c.profile.household_id,
            };
            if self.bindings.get(place).is_some_and(|old| old.actor != binding.actor
                || old.household != binding.household || old.walker != binding.walker
                || old.revision > binding.revision
                || old.revision == binding.revision && *old != binding)
            {
                continue;
            }
            if self.bindings.insert(*place, binding) != Some(binding) {
                // A new physical leaf must never inherit an old grasp timer.
                life.interactions.present_door(venue, None);
            }
            let request = life.interactions.present_door(venue, Some(sample.leaf));
            if life.interactions.door_leaf(venue).is_none() { continue; }
            installed.insert(venue);
            let Some(passage) = active_passage(life, index, c, *place, binding, sample) else {
                self.holds.remove(place);
                continue;
            };
            if !fresh {
                // Rechecking a frame can revoke an outstanding grant but
                // never mint another one, even if a grip matured meanwhile.
                if self.holds.get(place).is_some_and(|h| h.passage == passage
                    && (0.0..MAX_HOLD_S).contains(&(now - h.started))
                    && !request.staff && request.actor.is_none_or(|a| a == c.id && request.egress == passage.egress))
                {
                    grants.insert(sample.shell);
                } else {
                    if self.holds.remove(place).is_some() && request.open { self.expired.insert(sample.shell); }
                }
                continue;
            }
            if self.grant(passage, request, now, adjacent && consumed.contains(&sample.shell)) {
                grants.insert(sample.shell);
            }
        }
        for &venue in self.installed.difference(&installed) {
            life.interactions.present_door(venue, None);
        }
        self.installed = installed;
        self.holds.retain(|_, hold| grants.contains(&hold.passage.binding.shell));
        self.expired.retain(|shell| leaves.iter().any(|s| s.shell == *shell));
        self.last_sample = self.last_sample.max(serial);
        if let Ok(mut frame) = feed.frame.try_lock() && frame.serial == serial
            && !feed.interrupted.load(Ordering::Acquire)
        {
            if fresh { frame.grants = grants; }
            else { frame.grants.retain(|shell| grants.contains(shell)); }
        }
    }
}
