//! Registration has the venue but no street network. Nominate a room
//! here and bind it only on a simulation step with the live walk graph.
use super::*;
use crate::interaction::{Use, fixture};
use crate::venues::{Venue, VenueId};

#[derive(Clone, Copy)]
pub(super) struct Candidate {
    venue: VenueId,
    place: PlaceId,
    nearest: f64,
}

fn eligible(life: &LifeSim, o: &Outings) -> bool {
    // The neighborhood setup creates the live room registry even when
    // there are no meals. Opening an archive alone does not enable it.
    life.enable_cafe_life
        && o.archive.is_some()
        && o.meal_refresh.is_some()
        && Arc::ptr_eq(&o.catalog, &life.places)
        && o.gathering.destination.is_none()
        && o.gathering.calendar.is_empty()
        && o.gathering.discussing.is_none()
        && o.gathering.queue.is_empty()
        && o.gathering.audience.is_empty()
}

fn address(life: &LifeSim, room: &Venue) -> Option<PlaceId> {
    if room.building_id.is_empty()
        || room.kind != VenueKind::Cafe
        || room.counter.is_some()
        || life.venues.by_building(&room.building_id) != Some(room.id)
        || !room.floor_y.is_finite()
        || ![
            room.door_center,
            room.entrance_inside,
            room.entrance_outside,
        ]
        .into_iter()
        .flatten()
        .all(f64::is_finite)
        || room
            .nav_nodes
            .iter()
            .any(|node| !node.pos.into_iter().all(f64::is_finite))
    {
        return None;
    }
    // The venue registry aliases the two spellings. PlaceIndex prioritizes
    // an exact key, so querying only the room's spelling can hide a tenant.
    // A qualified lookup can also fall back to the same bare ID.
    let bare = room
        .building_id
        .strip_prefix("sf-building-")
        .unwrap_or(&room.building_id);
    if bare.is_empty() || bare.trim() != bare || bare.starts_with("sf-building-") {
        return None;
    }
    let qualified = format!("sf-building-{bare}");
    let mut ids = life
        .places
        .by_building(bare)
        .iter()
        .chain(life.places.by_building(&qualified))
        .copied();
    let id = ids.next()?;
    let bar = life.places.get(id)?;
    if ids.any(|other| other != id)
        || bar.id != id
        || bar.kind != PlaceKind::Bar
        || bar.building_id != room.building_id
        || !bar.open_hours.into_iter().all(f32::is_finite)
        || ![room.door_center, room.entrance_outside]
            .iter()
            .any(|mark| distance(bar.door.pos, [mark[0], mark[2]]) <= 0.35)
    {
        return None;
    }
    Some(bar.id)
}

fn valid_address(life: &LifeSim, dest: PlaceId) -> bool {
    life.places
        .get(dest)
        .and_then(|place| life.venues.by_building(&place.building_id))
        .and_then(|id| life.venues.get(id))
        .is_some_and(|room| address(life, room) == Some(dest))
}

fn has_pair(life: &LifeSim, room: &Venue) -> bool {
    let path = |from, to| {
        let points = room.find_path(from, to);
        !points.is_empty() && points.iter().flatten().all(|x| x.is_finite())
    };
    let mut reachable = Vec::new();
    for (i, seat) in room.slots.iter().enumerate() {
        if seat.kind != SmartSlotKind::CafeSeat
            || seat.id as usize != i
            || !seat.is_free()
            || !seat.heading.is_finite()
            || !seat.pos.into_iter().all(f64::is_finite)
            || !crate::cafe_life::clear_of_service(room, seat)
            || life
                .interactions
                .get(fixture(room.id, seat.id))
                .is_some_and(|claim| {
                    claim.action != Use::Sit
                        || claim.suspended
                        || claim.occupant.is_some()
                        || claim.reserved.is_some()
                })
            || !path(room.entrance_inside, seat.pos)
            || !path(seat.pos, room.entrance_outside)
        {
            continue;
        }
        let at = [seat.pos[0], seat.pos[2]];
        if reachable
            .iter()
            .any(|&other| (0.54..3.).contains(&distance(other, at)))
        {
            return true;
        }
        reachable.push(at);
    }
    false
}

fn adults<'a>(
    life: &'a LifeSim,
    o: &'a Outings,
    place: PlaceId,
) -> impl Iterator<Item = (&'a Citizen, f64)> {
    o.residents.iter().filter_map(move |r| {
        let c = life.citizens.get(r.index).filter(|c| r.matches(c))?;
        let home = life.places.get(c.home_place)?;
        if c.profile.age_group != AgeGroup::Adult
            || home.kind != PlaceKind::Home
            || life.residence_admission(c, c.home_place)
                == crate::life::residence::ResidenceAdmission::Denied
            || !life.behavior.follows_daily_needs(c)
            || life.household(c.id).is_none()
            || life.places.get(c.work_place)?.kind != PlaceKind::Workplace
        {
            return None;
        }
        let meters = distance(home.door.pos, life.places.get(place)?.door.pos);
        (meters <= 500.).then_some((c, meters))
    })
}

fn candidate(life: &LifeSim, o: &Outings, venue: VenueId) -> Option<Candidate> {
    let room = life.venues.get(venue)?;
    let place = address(life, room)?;
    if room.id != venue || o.gathering.pending_seats().any(|d| d.destination != place) {
        return None;
    }
    let mut nearby = adults(life, o, place).map(|(_, meters)| meters);
    let first = nearby.next()?;
    let second = nearby.next()?;
    let nearest = nearby.fold(first.min(second), f64::min);
    has_pair(life, room).then_some(Candidate {
        venue,
        place,
        nearest,
    })
}

fn reachable_pair(life: &LifeSim, net: &Network, o: &Outings, place: PlaceId) -> bool {
    let mut arrived = Vec::<&Citizen>::new();
    for (person, _) in adults(life, o, place) {
        if !usable(life, net, person.home_place)
            || discovery::walk(life, net, person, place).is_none()
        {
            continue;
        }
        if arrived.iter().any(|first| {
            first.id != person.id
                && first.walker_id != person.walker_id
                && first.home_place != person.home_place
                && first.profile.household_id != person.profile.household_id
        }) {
            return true;
        }
        arrived.push(person);
    }
    false
}

impl LifeSim {
    /// A public room and a private address can share a building token.
    /// Never use that alias alone to seat someone at an unrelated tenant.
    pub(crate) fn exact_resident_lounge(&self, place:PlaceId) -> Option<&Venue> {
        let p=self.places.get(place)?;
        if p.kind!=PlaceKind::Bar { return None; }
        let room=self.venues.get(self.venues.by_building(&p.building_id)?)?;
        (address(self,room)==Some(place)).then_some(room)
    }

    pub(crate) fn public_room_matches(&self, room:&Venue, place:PlaceId)->bool {
        if room.kind!=VenueKind::Cafe || room.counter.is_some() {return true;}
        let Some(p)=self.places.get(place) else {return false};
        if p.kind==PlaceKind::Bar {return address(self,room)==Some(place);}
        if matches!(p.kind,PlaceKind::Home|PlaceKind::Workplace|PlaceKind::School){return false;}
        let bare=room.building_id.strip_prefix("sf-building-").unwrap_or(&room.building_id);
        !self.places.by_building(bare).iter()
            .chain(self.places.by_building(&format!("sf-building-{bare}")))
            .any(|&other|self.places.get(other).is_some_and(|p|p.kind==PlaceKind::Bar))
    }

    /// Call once after a changed residential binding or a new walk graph.
    /// Returns the number of freshly queued rooms, not accepted invitations.
    /// Existing nominations, destinations and bookings still own their turns.
    pub fn refresh_resident_lounges(&mut self) -> usize {
        let Some(o) = self.planner.as_ref().and_then(|p| p.outings.as_ref()) else {
            return 0;
        };
        if !eligible(self, o) {
            return 0;
        }
        let mut added = 0;
        for index in 0..self.venues.len() {
            if self.refresh_resident_lounge(index as VenueId) {
                added += 1;
            }
        }
        added
    }

    /// True for a new nomination. The next gathering step checks actual
    /// pavement and round trips before exposing a destination.
    pub fn refresh_resident_lounge(&mut self, venue: VenueId) -> bool {
        let Some(o) = self.planner.as_ref().and_then(|p| p.outings.as_ref()) else {
            return false;
        };
        if !eligible(self, o) || o.gathering.streamed.iter().any(|c| c.venue == venue) {
            return false;
        }
        let Some(room) = candidate(self, o, venue) else {
            return false;
        };
        let g = &mut self
            .planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .gathering;
        g.streamed.push(room);
        g.streamed.sort_by(|a, b| {
            a.nearest
                .total_cmp(&b.nearest)
                .then_with(|| a.place.cmp(&b.place))
        });
        // Bound an unusually large streaming batch without depending on
        // registration order. A later notification can retry a missed room.
        g.streamed.truncate(LIMIT);
        g.streamed.iter().any(|c| c.venue == venue)
    }

    pub fn resident_lounge(&self) -> Option<u32> {
        let o = self.planner.as_ref()?.outings.as_ref()?;
        if !Arc::ptr_eq(&o.catalog, &self.places) {
            return None;
        }
        let dest = o.gathering.destination?;
        valid_address(self, dest).then_some(dest)
    }
}

pub(super) fn admit(life: &LifeSim, net: &Network, o: &mut Outings) {
    // Startup discovery picks by place before the first gathering step.
    // Apply the same address check once before that choice can start a
    // ballot. A staged booking still goes through its normal recheck.
    let g = &mut o.gathering;
    if g.date.is_none()
        && g.calendar.is_empty()
        && g.queue.is_empty()
        && g.discussing.is_none()
        && g.audience.is_empty()
        && g.destination.is_some_and(|dest| !valid_address(life, dest))
    {
        g.destination = None;
        g.drafts = false;
        g.reply_drafts = false;
    }
    if o.gathering.streamed.is_empty() {
        return;
    }
    let candidates = std::mem::take(&mut o.gathering.streamed);
    if !eligible(life, o)
        || !net
            .walk_map
            .as_ref()
            .and_then(|map| map.places.as_ref())
            .is_some_and(|catalog| Arc::ptr_eq(catalog, &life.places))
    {
        return;
    }
    for c in candidates {
        if !candidate(life, o, c.venue).is_some_and(|current| current.place == c.place)
            || !usable(life, net, c.place)
            || !reachable_pair(life, net, o, c.place)
        {
            continue;
        }
        let g = &mut o.gathering;
        g.destination = Some(c.place);
        g.drafts = true;
        g.reply_drafts = true;
        return;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::residence::LoadedResidence;
    use crate::venues::house_layout;
    use crate::world_mind::DEFAULT_LLM_ENDPOINT_URL;
    use eo_data::places::PlaceIndex;
    use std::path::PathBuf;

    fn world(ambiguous: bool) -> (LifeSim, Network, PathBuf) {
        world_with(|places| {
            if ambiguous {
                places[4].building_id = places[0].building_id.clone();
            }
        })
    }

    fn world_with(edit: impl FnOnce(&mut [eo_data::places::Place])) -> (LifeSim, Network, PathBuf) {
        let (mut life, mut net, roster) = discovery::tests::district();
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Bar;
        places[4].kind = PlaceKind::Bar;
        places[4].door.pos = [30., 0.];
        places[4].door.normal = [0., 1.];
        places[4].open_hours = [16., 23.];
        edit(&mut places);
        life.places = Arc::new(PlaceIndex::from_places(places));
        Arc::get_mut(net.walk_map.as_mut().unwrap()).unwrap().places = Some(life.places.clone());
        life.enable_behavior = true;
        life.enable_cafe_life = true;
        for c in &mut life.citizens {
            c.profile.is_unhoused = false;
        }
        life.enable_planner(WorldMindConfig::with_endpoint(DEFAULT_LLM_ENDPOINT_URL))
            .unwrap();
        life.planner.as_mut().unwrap().worker.hold_jobs();
        let ids: Vec<_> = roster.iter().map(|r| r.cid).collect();
        let path = std::env::temp_dir().join(format!(
            "eo-streamed-lounge-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        life.open_resident_archive(&path, &ids, 0., 60.).unwrap();
        life.connect_resident_neighborhood(&net, false).unwrap();
        assert_eq!(life.resident_lounge(), None);
        life.step_gatherings(&net, 9., 0., 1.);
        (life, net, path)
    }

    fn register(life: &mut LifeSim, place: PlaceId) -> VenueId {
        let p = life.places.get(place).unwrap();
        let mut layout = house_layout(&p.building_id, "Lounge", p.door.pos, [0., 1.], 0.);
        layout.kind = VenueKind::Cafe;
        layout.slots[2].kind = SmartSlotKind::CafeSeat;
        let id = life.venues.register(layout);
        life.interactions.sync_venue(life.venues.get(id).unwrap());
        id
    }

    fn close(mut life: LifeSim, path: PathBuf) {
        life.discard_resident_archive();
        std::fs::remove_file(path.with_extension("json.lock")).unwrap();
    }

    fn observe_home(life: &mut LifeSim, place: PlaceId, revision: u64) {
        let home = life.places.get(place).unwrap();
        let door = home.door.pos;
        let normal = home.door.normal;
        let receipt = LoadedResidence {
            building_id: home.building_id.clone(),
            units: 1,
            door,
            outside: std::array::from_fn(|i| door[i] + 1.2 * normal[i]),
            normal,
            floor_y: 0.,
            level: 0,
            revision,
        };
        assert_eq!(life.register_residence(receipt, &[]).unwrap(), place);
    }

    #[test]
    fn streamed_lounge_rejects_mixed_tenants_across_both_building_spellings() {
        for (bar, other) in [
            ("cafe", "cafe"),
            ("sf-building-cafe", "cafe"),
            ("cafe", "sf-building-cafe"),
            ("sf-building-cafe", "sf-building-cafe"),
        ] {
            for kind in [
                PlaceKind::Home,
                PlaceKind::Workplace,
                PlaceKind::Cafe,
                PlaceKind::Bar,
            ] {
                let (mut life, net, path) = world_with(|places| {
                    places[0].building_id = bar.into();
                    places[5].building_id = other.into();
                    places[5].kind = kind;
                });
                let venue = register(&mut life, 0);
                assert!(!life.refresh_resident_lounge(venue));
                assert_eq!(life.refresh_resident_lounges(), 0);
                life.step_gatherings(&net, 9., 1., 1.);
                assert_eq!(life.resident_lounge(), None);
                close(life, path);
            }
        }
    }

    #[test]
    fn streamed_lounge_rechecks_late_home_bindings_in_either_order() {
        for first_home in [false, true] {
            let (mut life, net, path) = world(false);
            for place in [1, 2] {
                observe_home(&mut life, place, 1);
                assert!(life.unload_residence(place, 1));
            }
            if first_home {
                observe_home(&mut life, 1, 2);
                observe_home(&mut life, 2, 2);
            }
            let venue = register(&mut life, 0);
            assert_eq!(life.refresh_resident_lounge(venue), first_home);
            if !first_home {
                observe_home(&mut life, 1, 2);
                assert_eq!(life.refresh_resident_lounges(), 1);
                assert!(life.unload_residence(1, 2));
                life.step_gatherings(&net, 9., 1., 1.);
                assert_eq!(life.resident_lounge(), None);
                observe_home(&mut life, 1, 3);
                observe_home(&mut life, 2, 2);
                assert_eq!(life.refresh_resident_lounges(), 1);
            }
            assert_eq!(life.refresh_resident_lounges(), 0);
            life.step_gatherings(&net, 9., 2., 1.);
            assert_eq!(life.resident_lounge(), Some(0));
            assert_eq!(life.refresh_resident_lounges(), 0);
            close(life, path);
        }
    }

    #[test]
    fn streamed_lounge_retries_when_the_walk_graph_arrives() {
        let (mut life, mut net, path) = world(false);
        let venue = register(&mut life, 0);
        let map = net.walk_map.take().unwrap();
        assert!(life.refresh_resident_lounge(venue));
        life.step_gatherings(&net, 9., 1., 1.);
        assert_eq!(life.resident_lounge(), None);
        net.walk_map = Some(map);
        assert_eq!(life.refresh_resident_lounges(), 1);
        assert_eq!(life.refresh_resident_lounges(), 0);
        life.step_gatherings(&net, 9., 2., 1.);
        assert_eq!(life.resident_lounge(), Some(0));
        assert_eq!(life.refresh_resident_lounges(), 0);
        close(life, path);
    }

    #[test]
    fn streamed_lounge_checks_the_startup_choice_and_the_queued_room_again() {
        let (mut life, net, path) = world_with(|places| {
            places[5].building_id = "sf-building-cafe".into();
        });
        register(&mut life, 0);
        life.set_gathering_place(0).unwrap();
        assert_eq!(life.resident_lounge(), None);
        life.step_gatherings(&net, 9., 1., 1.);
        assert!(
            life.planner
                .as_ref()
                .unwrap()
                .lounge()
                .unwrap()
                .destination
                .is_none()
        );
        close(life, path);

        let (mut life, net, path) = world(false);
        let venue = register(&mut life, 0);
        assert!(life.refresh_resident_lounge(venue));
        life.venues.get_mut(venue).unwrap().building_id = "sf-building-cafe".into();
        life.step_gatherings(&net, 9., 1., 1.);
        assert_eq!(life.resident_lounge(), None);
        assert_eq!(life.refresh_resident_lounges(), 0);
        close(life, path);
    }

    #[test]
    fn streamed_lounge_is_bound_once_in_distance_order_after_live_walk_checks() {
        for reversed in [false, true] {
            let (mut life, net, path) = world(false);
            let mut places = [0, 4];
            if reversed {
                places.reverse();
            }
            for place in places {
                let venue = register(&mut life, place);
                assert!(life.refresh_resident_lounge(venue));
                assert!(!life.refresh_resident_lounge(venue));
            }
            assert_eq!(life.resident_lounge(), None);
            life.step_gatherings(&net, 9., 1., 1.);
            assert_eq!(life.resident_lounge(), Some(4));
            let lounge = life.planner.as_ref().unwrap().lounge().unwrap();
            assert!(lounge.drafts && lounge.reply_drafts);
            assert!(lounge.calendar.is_empty() && lounge.queue.is_empty());
            assert!(!life.refresh_resident_lounge(life.venues.by_building("cafe").unwrap()));
            assert!(life.set_gathering_place(0).is_err());
            close(life, path);
        }
    }

    #[test]
    fn streamed_lounge_rejects_ambiguous_rooms_unusable_chairs_and_mismatched_catalogs() {
        let (mut life, _, path) = world(true);
        let venue = register(&mut life, 0);
        assert!(!life.refresh_resident_lounge(venue));
        close(life, path);
        let (mut life, net, path) = world(false);
        let home = register(&mut life, 5);
        assert!(!life.refresh_resident_lounge(home));
        let venue = register(&mut life, 0);
        let room = life.venues.get_mut(venue).unwrap();
        room.door_center[0] += 4.;
        assert!(!life.refresh_resident_lounge(venue));
        let venue = register(&mut life, 0);
        let room = life.venues.get_mut(venue).unwrap();
        room.counter = Some(crate::cafe::Counter::default());
        assert!(!life.refresh_resident_lounge(venue));
        let room = life.venues.get_mut(venue).unwrap();
        room.counter = None;
        room.slots[2].occupant = life.citizens[0].id;
        assert!(!life.refresh_resident_lounge(venue));
        let venue = register(&mut life, 0);
        assert!(life.refresh_resident_lounge(venue));
        life.venues.get_mut(venue).unwrap().slots[2].pos[0] = f64::NAN;
        life.step_gatherings(&net, 9., 1., 1.);
        assert_eq!(life.resident_lounge(), None);
        let venue = register(&mut life, 0);
        life.places = Arc::new(PlaceIndex::from_places(life.places.all().to_vec()));
        assert!(!life.refresh_resident_lounge(venue));
        close(life, path);
    }

    #[test]
    fn streamed_lounge_cannot_admit_without_two_round_trips_or_a_connected_archive() {
        let (mut life, mut net, path) = world(false);
        let venue = register(&mut life, 0);
        assert!(life.refresh_resident_lounge(venue));
        let map = net.walk_map.take().unwrap();
        life.step_gatherings(&net, 9., 1., 1.);
        assert_eq!(life.resident_lounge(), None);
        net.walk_map = Some(map);
        life.citizens[1].profile.age_group = AgeGroup::Child;
        life.citizens[2].profile.age_group = AgeGroup::Child;
        assert!(!life.refresh_resident_lounge(venue));
        life.citizens[1].profile.age_group = AgeGroup::Adult;
        life.citizens[2].profile.age_group = AgeGroup::Adult;
        life.citizens[1].cruise_speed = 0.;
        life.citizens[2].cruise_speed = 0.;
        assert!(life.refresh_resident_lounge(venue));
        life.step_gatherings(&net, 9., 2., 1.);
        assert_eq!(life.resident_lounge(), None);
        life.discard_resident_archive();
        assert!(!life.refresh_resident_lounge(venue));
        std::fs::remove_file(path.with_extension("json.lock")).unwrap();
    }

    #[test]
    fn streamed_lounge_cannot_redirect_a_restored_booking() {
        let (old, _, _) = attendance_tests::accepted();
        let plans = old
            .planner
            .as_ref()
            .unwrap()
            .lounge()
            .unwrap()
            .save_plans(true)
            .unwrap();
        let (mut life, net, path) = world(false);
        let venue = register(&mut life, 4);
        let g = &mut life
            .planner
            .as_mut()
            .unwrap()
            .outings
            .as_mut()
            .unwrap()
            .gathering;
        g.stage_plans(plans);
        assert!(!life.refresh_resident_lounge(venue));
        let g = life.planner.as_ref().unwrap().lounge().unwrap();
        assert_eq!(g.pending_seats().next().unwrap().destination, 0);
        let original = register(&mut life, 0);
        assert!(life.refresh_resident_lounge(original));
        life.step_gatherings(&net, 9. + 301. / 3600., 301., 1.);
        assert_eq!(life.resident_lounge(), Some(0));
        let g = life.planner.as_ref().unwrap().lounge().unwrap();
        assert_eq!(g.calendar.len(), 1);
        assert!(!life.refresh_resident_lounge(venue));
        close(life, path);
    }
}
