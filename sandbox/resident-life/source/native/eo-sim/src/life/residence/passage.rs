//! An observed, owner-only vestibule. The portal beyond it is abstract.
use super::*;
use crate::venues::{Venue, VenueLayout};

const MARK_TOLERANCE: f64 = 0.02;
const FLOOR_TOLERANCE: f64 = 0.03;

pub(super) struct Passage {
    receipt: LoadedResidence,
    owner: Owner,
    venue: VenueId,
    inside: [f64; 3],
    active: Option<bool>,
    hidden: bool,
}

fn at(p: P2, mark: [f64; 3]) -> bool {
    (p[0] - mark[0]).hypot(p[1] - mark[2]) <= MARK_TOLERANCE
}

fn xyz(p: P2, y: f64) -> [f64; 3] {
    [p[0], y, p[1]]
}

fn stage(egress: bool) -> VenueStage {
    if egress {
        VenueStage::ExitVenue
    } else {
        VenueStage::EnterVestibule
    }
}

impl Passage {
    fn matches(&self, venue: &Venue) -> bool {
        let r = &self.receipt;
        venue.id == self.venue
            && venue.kind == VenueKind::House
            && key(&venue.building_id) == key(&r.building_id)
            && venue.floor_y == r.floor_y
            && venue.door_normal == r.normal
            && venue.door_center == xyz(r.door, r.floor_y)
            && venue.entrance_outside == xyz(r.outside, r.floor_y)
            && venue.entrance_inside == self.inside
            && venue.slots.is_empty()
            && venue.checkout_lanes.is_empty()
            && venue.cafe.is_none()
            && venue.counter.is_none()
    }

    fn target(&self, egress: bool) -> [f64; 3] {
        if egress {
            xyz(self.receipt.outside, self.receipt.floor_y)
        } else {
            self.inside
        }
    }
}

impl LifeSim {
    /// Install only a measured entrance from the same loaded shell. Repeating
    /// an observation preserves the live venue and any current owner crossing.
    pub fn register_home_passage(
        &mut self,
        place: PlaceId,
        receipt: &LoadedResidence,
        layout: VenueLayout,
    ) -> Result<VenueId> {
        ensure!(
            self.residence_receipt(place) == Some(receipt),
            "stale residential passage"
        );
        let binding = &self.residences.homes[&place];
        let owner = binding.owner;
        let [x, y, z] = layout.entrance_inside;
        let [dx, dz] = [x - receipt.door[0], z - receipt.door[1]];
        let [nx, nz] = receipt.normal;
        ensure!(
            layout.kind == VenueKind::House
                && layout.building_id == receipt.building_id
                && layout.floor_y == receipt.floor_y
                && layout.door_normal == receipt.normal
                && layout.door_center == xyz(receipt.door, receipt.floor_y)
                && layout.entrance_outside == xyz(receipt.outside, receipt.floor_y)
                && y == receipt.floor_y
                && (0.30..=2.).contains(&(-dx * nx - dz * nz))
                && (dx * nz - dz * nx).abs() <= 0.10
                && layout.radius_m.is_finite()
                && layout.radius_m >= dx.hypot(dz)
                && layout.slots.is_empty()
                && layout.cafe.is_none(),
            "invalid owner vestibule"
        );
        let key_id = key(&receipt.building_id);
        let existing = self.residences.passages.get(&place);
        ensure!(self.venues.all().iter().all(|v| key(&v.building_id) != key_id
            || existing.is_some_and(|p| p.venue == v.id)), "existing venue at residential address");
        if let Some(p) = existing {
            ensure!(
                p.owner == owner
                    && self.venues.get(p.venue).is_some_and(|v| p.matches(v))
                    && self.venues.by_building(key_id) == Some(p.venue)
                    && p.inside == layout.entrance_inside
                    && p.receipt.door == receipt.door
                    && p.receipt.normal == receipt.normal
                    && p.receipt.floor_y == receipt.floor_y
                    && p.receipt.outside == receipt.outside
                    && p.receipt.revision <= receipt.revision,
                "residential geometry changed"
            );
            let venue = p.venue;
            if p.receipt != *receipt {
                ensure!(
                    p.receipt.revision < receipt.revision,
                    "conflicting shell observation"
                );
                self.interactions.present_door(venue, None);
                self.residences.passages.get_mut(&place).unwrap().receipt = receipt.clone();
            }
            return Ok(venue);
        }
        ensure!(
            self.venues.by_building(key_id).is_none(),
            "conflicting residential key"
        );
        let inside = layout.entrance_inside;
        let venue = self.venues.register(layout);
        self.residences.passages.insert(
            place,
            Passage {
                receipt: receipt.clone(),
                owner,
                venue,
                inside,
                active: None,
                hidden: false,
            },
        );
        Ok(venue)
    }

    /// Keep the address managed even while its physical authority is stale.
    /// A missing leaf must never select the ordinary timer-based entrance.
    pub fn home_passage(&self, place: PlaceId) -> Option<VenueId> {
        self.residences.passages.get(&place).map(|p| p.venue)
    }

    fn passage_for(&self, idx: usize, place: PlaceId, egress: bool) -> Option<&Passage> {
        let p = self.residences.passages.get(&place)?;
        let b = self.residences.homes.get(&place)?;
        let c = self.citizens.get(idx)?;
        if !c.materialized
            || !p.owner.matches(c)
            || p.owner != b.owner
            || p.receipt != b.receipt
            || p.receipt.address(&self.places).ok() != Some(place)
            || self.residence_owner(p.owner).is_none()
            || self.venues.by_building(&p.receipt.building_id) != Some(p.venue)
            || !self.venues.get(p.venue).is_some_and(|v| p.matches(v))
            || self.citizens.iter().any(|other| {
                other.id != c.id
                    && matches!(other.leg,
                CitizenLeg::InVenue { venue_id, .. } if venue_id == p.venue)
            })
        {
            return None;
        }
        // An already visible occupant can finish a physical exit after an
        // unload, but only while its matching leaf is still being observed.
        if !b.loaded && !(egress && p.active == Some(true)) {
            return None;
        }
        let leaf = self.interactions.door_leaf(p.venue)?;
        let [x, y, z] = leaf.closed_latch;
        let [dx, dz] = [x - p.receipt.door[0], z - p.receipt.door[1]];
        if leaf.locked
            || leaf.blocked
            || !((0.45..=1.65).contains(&(y - p.receipt.floor_y)))
            || dx.hypot(dz) > 1.1
            || (dx * p.receipt.normal[0] + dz * p.receipt.normal[1]).abs() > 0.30
        {
            return None;
        }
        Some(p)
    }

    /// A closed, unlocked leaf can be approached and grasped. Motion through
    /// the doorway still needs the separate live clearance check.
    pub fn begin_home_passage(&mut self, idx: usize, place: PlaceId, egress: bool) -> bool {
        let Some(p) = self.passage_for(idx, place, egress) else {
            return false;
        };
        let c = &self.citizens[idx];
        if p.active.is_some() || c.speed.abs() > 0.1 || !c.speed.is_finite() {
            return false;
        }
        if egress {
            if !matches!(c.leg, CitizenLeg::InsidePortal {
                place_id, place_kind: PlaceKind::Home, macro_dest: None, ..
            } if place_id == place)
            {
                return false;
            }
            if p.hidden {
                if !at(c.pos, p.inside)
                    || !(c.y - p.inside[1]).abs().is_finite()
                    || (c.y - p.inside[1]).abs() > FLOOR_TOLERANCE
                {
                    return false;
                }
            } else if !self
                .places
                .get(place)
                .is_some_and(|home| c.pos == home.door.pos)
            {
                return false;
            }
        } else if p.hidden
            || !at(c.pos, xyz(p.receipt.outside, p.receipt.floor_y))
            || !c.y.is_finite()
            || (c.y - p.receipt.floor_y).abs() > FLOOR_TOLERANCE
            || !matches!(c.leg,
                CitizenLeg::Walking { purpose: WalkPurpose::ToPlace(id), .. }
                | CitizenLeg::EnterBuilding { place_id: id, .. } if id == place)
        {
            return false;
        }
        let (venue_id, target, inside) = (p.venue, p.target(egress), p.inside);
        let initial_portal = egress && !p.hidden;
        let c = &mut self.citizens[idx];
        // The sole placement is a previously hidden abstract resident at
        // startup. A visible body or an already walked portal never snaps.
        if initial_portal {
            c.pos = [inside[0], inside[2]];
            c.y = inside[1];
        }
        c.speed = 0.;
        c.leg = CitizenLeg::InVenue {
            venue_id,
            place_id: place,
            stage: stage(egress),
            nav_path: vec![target],
            nav_idx: 0,
            slot_id: None,
            dwell_s: 0.,
            shelves_left: 0,
            checkout_lane: None,
        };
        let p = self.residences.passages.get_mut(&place).unwrap();
        p.active = Some(egress);
        p.hidden = false;
        true
    }

    pub fn passage_mark(&self, idx: usize, place: PlaceId, egress: bool) -> Option<[f64; 3]> {
        let p = self.passage_for(idx, place, egress)?;
        (p.active == Some(egress)).then(|| p.target(egress))
    }

    pub fn passage_clear(&self, idx: usize, place: PlaceId, venue: VenueId, egress: bool) -> bool {
        self.home_passage(place) == Some(venue)
            && self.passage_mark(idx, place, egress).is_some()
            && self
                .interactions
                .door_leaf(venue)
                .is_some_and(|leaf| leaf.passable())
    }

    /// Only the original, stopped owner at the actual mark may finish.
    /// Egress leaves the street handoff to the caller without moving feet.
    pub fn finish_home_passage(
        &mut self,
        idx: usize,
        place: PlaceId,
        venue: VenueId,
        egress: bool,
    ) -> bool {
        if !self.passage_clear(idx, place, venue, egress) {
            return false;
        }
        let mark = self.residences.passages[&place].target(egress);
        let c = &mut self.citizens[idx];
        if !at(c.pos, mark)
            || !c.y.is_finite()
            || (c.y - mark[1]).abs() > FLOOR_TOLERANCE
            || c.speed != 0.
            || !matches!(&c.leg, CitizenLeg::InVenue {
                place_id, venue_id, stage: current, nav_path, slot_id: None, checkout_lane: None, ..
            } if *venue_id == venue && *place_id == place && *current == stage(egress)
                && nav_path.as_slice() == [mark])
        {
            return false;
        }
        let p = self.residences.passages.get_mut(&place).unwrap();
        p.active = None;
        p.hidden = !egress;
        self.interactions.release_table_door(venue, c.id);
        if !egress {
            c.leg = CitizenLeg::InsidePortal {
                place_id: place,
                place_kind: PlaceKind::Home,
                macro_dest: None,
                macro_progress: 0.,
            };
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{cafe::tests::town_seed, interaction::DoorLeaf, venues::InteriorNavNode};

    fn fixture() -> (LifeSim, LoadedResidence, PlaceId) {
        let (_, mut life, _, _) = town_seed(0., 5);
        let mut homes = HashSet::new();
        life.citizens.retain(|c| {
            c.profile.age_group == AgeGroup::Adult
                && !c.profile.is_unhoused
                && homes.insert(c.home_place)
        });
        life.citizens.truncate(2);
        let ids = [life.citizens[0].id, life.citizens[1].id];
        life.set_daily_residents(&ids).unwrap();
        let home = life.places.get(life.citizens[0].home_place).unwrap();
        let receipt = LoadedResidence {
            building_id: home.building_id.clone(),
            units: 1,
            door: home.door.pos,
            normal: home.door.normal,
            outside: [home.door.pos[0], home.door.pos[1] + 0.6],
            level: 0,
            floor_y: 2.,
            revision: 7,
        };
        let place = life.register_residence(receipt.clone(), &ids).unwrap();
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.pos = receipt.outside;
        c.y = receipt.floor_y;
        c.leg = CitizenLeg::EnterBuilding {
            place_id: place,
            place_kind: PlaceKind::Home,
            door_normal: receipt.normal,
            timer_s: 0.,
        };
        (life, receipt, place)
    }

    fn layout(r: &LoadedResidence) -> VenueLayout {
        let outside = xyz(r.outside, r.floor_y);
        let inside = [r.door[0], r.floor_y, r.door[1] - 0.8];
        VenueLayout {
            building_id: r.building_id.clone(),
            name: "vestibule".into(),
            kind: VenueKind::House,
            floor_y: r.floor_y,
            door_normal: r.normal,
            door_center: xyz(r.door, r.floor_y),
            entrance_inside: inside,
            entrance_outside: outside,
            radius_m: 1.,
            slots: Vec::new(),
            cafe: None,
            nav_nodes: vec![
                InteriorNavNode { pos: outside },
                InteriorNavNode { pos: inside },
            ],
            nav_edges: vec![(0, 1)],
        }
    }

    fn leaf(r: &LoadedResidence) -> DoorLeaf {
        let latch = xyz(r.door, r.floor_y + 1.);
        DoorLeaf {
            latch,
            closed_latch: latch,
            normal: [0., 0., 1.],
            clearance: 0.75,
            pulls_out: false,
            blocked: false,
            locked: false,
        }
    }

    #[test]
    fn private_mark_is_never_a_timer_or_a_visitor_grant() {
        let (mut life, r, place) = fixture();
        let vid = life.register_home_passage(place, &r, layout(&r)).unwrap();
        assert!(!life.begin_home_passage(0, place, false));
        let mut door = leaf(&r);
        door.locked = true;
        life.interactions.present_door(vid, Some(door));
        assert!(!life.begin_home_passage(0, place, false));
        door.locked = false;
        door.clearance = 0.;
        life.interactions.present_door(vid, Some(door));
        life.citizens[1].pos = r.outside;
        life.citizens[1].y = r.floor_y;
        life.citizens[1].materialized = true;
        life.citizens[1].leg = life.citizens[0].leg.clone();
        assert!(!life.begin_home_passage(1, place, false));
        assert!(life.begin_home_passage(0, place, false));
        assert!(!life.passage_clear(0, place, vid, false));
        assert!(life.passage_mark(1, place, false).is_none());
        life.interactions.present_door(vid, Some(leaf(&r)));
        assert!(life.passage_clear(0, place, vid, false));
        assert!(!life.finish_home_passage(0, place, vid, false));
        let [x, _, z] = life.passage_mark(0, place, false).unwrap();
        life.citizens[0].pos = [x, z];
        life.citizens[0].speed = 0.5;
        assert!(!life.finish_home_passage(0, place, vid, false));
        life.citizens[0].speed = 0.;
        life.interactions.present_door(vid, None);
        assert!(!life.finish_home_passage(0, place, vid, false));
        life.interactions.present_door(vid, Some(leaf(&r)));
        assert!(life.finish_home_passage(0, place, vid, false));
        assert!(matches!(life.citizens[0].leg, CitizenLeg::InsidePortal {
            place_id, place_kind: PlaceKind::Home, macro_dest: None, ..
        } if place_id == place));
        assert_eq!(life.citizens[0].pos, [x, z]);
        assert!(life.begin_home_passage(0, place, true));
        assert_eq!(life.citizens[0].pos, [x, z]);
        assert!(!life.finish_home_passage(0, place, vid, true));
        life.citizens[0].pos = r.outside;
        assert!(life.finish_home_passage(0, place, vid, true));
        assert_eq!(life.citizens[0].pos, r.outside);
    }

    #[test]
    fn stale_leaf_and_new_revision_cannot_bypass_a_private_exit() {
        let (mut life, r, place) = fixture();
        let vid = life.register_home_passage(place, &r, layout(&r)).unwrap();
        let c = &mut life.citizens[0];
        c.pos = r.door;
        c.y = f64::NAN;
        c.leg = CitizenLeg::InsidePortal {
            place_id: place,
            place_kind: PlaceKind::Home,
            macro_dest: None,
            macro_progress: 0.,
        };
        life.interactions.present_door(vid, Some(leaf(&r)));
        assert!(life.begin_home_passage(0, place, true));
        let inside = layout(&r).entrance_inside;
        assert_eq!(xyz(life.citizens[0].pos, life.citizens[0].y), inside);
        assert!(life.unload_residence(place, r.revision));
        assert!(life.passage_clear(0, place, vid, true));
        life.interactions.present_door(vid, None);
        assert!(!life.passage_clear(0, place, vid, true));
        let fresh = LoadedResidence {
            revision: r.revision + 1,
            ..r.clone()
        };
        let id = life.citizens[0].id;
        life.register_residence(fresh.clone(), &[id]).unwrap();
        assert!(life.register_home_passage(place, &r, layout(&r)).is_err());
        life.interactions.present_door(vid, Some(leaf(&r)));
        assert!(!life.passage_clear(0, place, vid, true));
        assert_eq!(
            life.register_home_passage(place, &fresh, layout(&fresh))
                .unwrap(),
            vid
        );
        assert!(life.interactions.door_leaf(vid).is_none());
        assert!(!life.passage_clear(0, place, vid, true));
        let mut blocked = leaf(&fresh);
        blocked.blocked = true;
        life.interactions.present_door(vid, Some(blocked));
        assert!(!life.passage_clear(0, place, vid, true));
        life.interactions.present_door(vid, Some(leaf(&fresh)));
        assert!(life.passage_clear(0, place, vid, true));
        assert_eq!(xyz(life.citizens[0].pos, life.citizens[0].y), inside);
    }

    #[test]
    fn private_observed_before_measurement_has_no_portal_timer_or_unobserved_exit() {
        let (net, _, _, _) = town_seed(0., 5);
        let (mut life, r, place) = fixture();
        life.enable_cafe_life = true;
        let other = life.citizens[1].home_place;
        let job = life.citizens[0].work_place;
        let workplace = life.places.get(job).unwrap().clone();
        let cid = life.citizens[0].id;
        life.set_loaded_private_homes(&[place, other, job, other]);
        assert_eq!(life.residence_admission(&life.citizens[1], other), ResidenceAdmission::Denied);
        assert_eq!(life.residence_admission(&life.citizens[0], job), ResidenceAdmission::Unmanaged);
        let before = life.stats.trips_completed;
        for _ in 0..90 {
            assert!(life.residence_blocked(&net, 0, place));
            assert_eq!(life.citizens[0].pos, r.outside);
            assert!(matches!(life.citizens[0].leg, CitizenLeg::Walking { .. }));
        }
        assert_eq!(life.stats.trips_completed, before);
        life.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: place, place_kind: PlaceKind::Home, macro_dest: None, macro_progress: 0.,
        };
        life.begin_trip_to(&net, 0, job, workplace.kind, workplace.door.pos);
        for _ in 0..90 {
            assert!(life.step_home_door(&net, 0, &[], 1. / 60.));
            assert!(matches!(life.citizens[0].leg, CitizenLeg::InsidePortal { .. }));
        }
        assert_eq!(life.residences.departures[&cid].0, job);
        // A proximity coincidence at the outside point is not a completed exit.
        let venue = life.register_home_passage(place, &r, layout(&r)).unwrap();
        life.begin_trip_to(&net, 0, job, workplace.kind, workplace.door.pos);
        assert_eq!(life.home_passage(place), Some(venue));
        assert!(matches!(life.citizens[0].leg, CitizenLeg::InsidePortal { .. }));
        assert_eq!(life.residences.departures[&cid].0, job);
        life.set_loaded_private_homes(&[]);
        assert_eq!(life.residence_admission(&life.citizens[1], other), ResidenceAdmission::Unmanaged);
        assert_eq!(life.stats.trips_completed, before);
    }

    #[test]
    fn private_controller_waits_for_a_real_grasp_then_recovers_the_original_trip() {
        let (net, _, _, _) = town_seed(0., 5);
        let (mut life, r, place) = fixture();
        life.enable_cafe_life = true;
        let id = life.citizens[0].id;
        life.citizens[0].held_prop = HeldPropKind::None;
        let [x,z] = r.door;
        let mut room = layout(&r);
        let inside = [x, r.floor_y, z - 1.42];
        room.entrance_inside = inside;
        room.radius_m = 2.;
        room.nav_nodes = [room.entrance_outside, room.door_center, inside, [x, r.floor_y, z + 0.43],
            [x+0.75, r.floor_y, z - 1.42], [x+0.75, r.floor_y, z - 0.38]]
            .map(|pos| InteriorNavNode { pos }).to_vec();
        room.nav_edges = vec![(0,1),(1,2),(0,3),(2,4),(4,5)];
        let vid = life.register_home_passage(place, &r, room).unwrap();
        let mut door = leaf(&r);
        door.latch[0] += 0.37;
        door.closed_latch = door.latch;
        door.clearance = 0.;
        door.locked = true;
        life.interactions.present_door(vid, Some(door));
        let dt = 1./60.;
        let prior = life.stats.trips_completed;
        for _ in 0..150 {
            assert!(life.step_home_door(&net, 0, &[], dt));
            life.sync_interactions(dt);
        }
        assert_eq!(life.citizens[0].pos, r.outside);
        assert_eq!(life.stats.trips_completed, prior);
        assert!(!life.interactions.door_request(vid).is_some_and(|request|request.open));
        let job = life.citizens[0].work_place;
        let workplace = life.places.get(job).unwrap();
        let dest = (workplace.kind, workplace.door.pos);
        door.locked = false;
        for exit in [false, true] {
            door.clearance = 0.;
            life.interactions.present_door(vid, Some(door));
            if exit {
                life.begin_trip_to(&net,0,job,dest.0,dest.1);
            }
            let mut command = None;
            let mut corner = false;
            let mut reached = false;
            let mut seen_hand = false;
            for tick in 0..900 {
                let before = life.citizens[0].pos;
                assert!(life.step_home_door(&net, 0, &[], dt), "exit {exit}, tick {tick}");
                life.sync_interactions(dt);
                let c = &life.citizens[0];
                let travel = (c.pos[0]-before[0]).hypot(c.pos[1]-before[1]);
                assert!(travel <= 0.035, "jumped {travel} on {tick}");
                if (c.pos[0]-x).abs() > 0.73 { corner = true; }
                if life.interaction_pose(c, [0.; 2]).and_then(|p|p.hand)
                    .is_some_and(|h| crate::interaction::is_door_handle(h.object_id)) {
                    seen_hand = true;
                }
                if life.interactions.door_request(vid).is_some_and(|d|d.open && d.actor == Some(id) && d.egress == exit) {
                    command.get_or_insert(tick);
                }
                if let Some(start) = command {
                    door.clearance = (0.03_f64 * f64::from(tick-start)).min(0.85);
                    life.interactions.present_door(vid,Some(door));
                } else {
                    assert!((c.pos[1] < z) == exit, "passed a closed leaf");
                }
                if exit && matches!(c.leg,CitizenLeg::Walking {purpose: WalkPurpose::ToPlace(p),..} if p==job)
                    || !exit && matches!(c.leg,CitizenLeg::InsidePortal{place_id,..} if place_id==place)
                {
                    reached = true; break;
                }
            }
            assert!(seen_hand && command.is_some() && reached && (!exit || corner),
                "exit {exit} hand {seen_hand} command {command:?} at {:?}, leg {:?}",life.citizens[0].pos,life.citizens[0].leg);
            assert_eq!(life.stats.trips_completed, prior+1);
        }
    }

    #[test]
    fn existing_house_and_unverified_geometry_survive_failed_install() {
        let (mut life, r, place) = fixture();
        let mut wrong = layout(&r);
        wrong.entrance_inside = wrong.entrance_outside;
        assert!(life.register_home_passage(place, &r, wrong).is_err());
        let original =
            crate::venues::house_layout(&r.building_id, "home", r.door, r.normal, r.floor_y);
        let vid = life.venues.register(original.clone());
        assert!(life.register_home_passage(place, &r, original).is_err());
        assert!(life.register_home_passage(place, &r, layout(&r)).is_err());
        assert_eq!(life.venues.get(vid).unwrap().slots.len(), 4);
        assert!(life.home_passage(place).is_none());
    }
}
