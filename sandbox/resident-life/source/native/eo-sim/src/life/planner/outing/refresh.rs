//! An archive can outlive the initial load of an interior. Remember only
//! which addresses have a registered dining room. Its current service, price,
//! available chairs, stock and affordability are checked on each real offer.
use super::*;
use crate::venues::VenueId;
use std::collections::BTreeMap;

pub(super) struct DiningRefresh {
    rooms: BTreeMap<PlaceId, VenueId>,
}

/// A coffee counter or an unstaffed social lounge is not table service.
/// A room must resolve to one public dining address in the bound catalog.
fn address(life: &LifeSim, venue: VenueId) -> Option<PlaceId> {
    let room = life.venues.get(venue)?;
    if room.id != venue
        || room.kind != VenueKind::Cafe
        || room.counter.is_some() && !life.has_table_service(venue)
        || room.building_id.is_empty()
        || life.venues.by_building(&room.building_id) != Some(venue)
        || !room.slots.iter().any(|s| s.kind == SmartSlotKind::CafeSeat)
    {
        return None;
    }
    life.dining_tenant(venue)
}

impl DiningRefresh {
    pub(super) fn new(life: &LifeSim) -> Self {
        let rooms = life
            .venues
            .all()
            .iter()
            .filter_map(|v| address(life, v.id).map(|place| (place, v.id)))
            .collect();
        Self { rooms }
    }

    fn quote(&self, life: &LifeSim, place: PlaceId) -> Option<(u32, usize)> {
        let &venue = self.rooms.get(&place)?;
        if address(life, venue) != Some(place) {
            return None;
        }
        life.posted_meal(place)
    }
}

impl Outings {
    pub(super) fn meal_available(&self, life: &LifeSim, diner: &Citizen, place: PlaceId) -> bool {
        let Some(refresh) = &self.meal_refresh else {
            return true;
        };
        Arc::ptr_eq(&self.catalog, &life.places)
            && self.archive.is_some()
            && self.dining.is_some()
            && life.daily_resident(diner.id)
            && life
                .household(diner.id)
                .is_some_and(|house| !house.carrying)
            && refresh.quote(life, place).is_some_and(|(price, _)| {
                life.resident_balance_cents(diner.id)
                    .is_some_and(|cash| cash >= price)
            })
    }

    /// Current quotes are sampled only for explicit diagnostics. They are
    /// not a promise of opening hours, a reserved chair or a completed meal.
    pub(super) fn refresh_status(&self, life: &LifeSim) -> Option<Value> {
        let refresh = self.meal_refresh.as_ref()?;
        if !Arc::ptr_eq(&self.catalog, &life.places) {
            return None;
        }
        let posted: Vec<_> = refresh
            .rooms
            .keys()
            .filter_map(|&place| {
                let (price, seats) = refresh.quote(life, place)?;
                Some(json!({"place":place,"price_cents":price,"seats":seats}))
            })
            .collect();
        Some(json!({"registered_rooms":refresh.rooms.len(),"posted":posted}))
    }
}

impl LifeSim {
    /// Call on a completed venue insertion or when its last meal mark lands.
    /// This never resets a resident, replaces a plan or reopens a ballot.
    /// The result is whether this address currently has a posted meal.
    pub fn refresh_resident_meal_venue(&mut self, venue: VenueId) -> bool {
        let Some(outings) = self.planner.as_ref().and_then(|p| p.outings.as_ref()) else {
            return false;
        };
        if outings.archive.is_none()
            || outings.meal_refresh.is_none()
            || !Arc::ptr_eq(&outings.catalog, &self.places)
        {
            return false;
        }
        let Some(place) = address(self, venue) else {
            return false;
        };
        let posted = self.posted_meal(place).is_some();
        let outings = self.planner.as_mut().unwrap().outings.as_mut().unwrap();
        let refresh = outings.meal_refresh.as_mut().unwrap();
        if refresh.rooms.insert(place, venue) != Some(venue) {
            outings.next_scan = 0.;
        }
        posted
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{life::AgeGroup, navigation::WalkMap, venues::house_layout};
    use eo_data::places::PlaceIndex;

    fn open() -> (LifeSim, Network, std::path::PathBuf) {
        let (mut net, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        for x in [32., 44.] {
            let mut lunch = places[0].clone();
            lunch.kind = PlaceKind::Restaurant;
            lunch.building_id = format!("table-{x}");
            lunch.door.pos = [x, 14.];
            lunch.centroid = lunch.door.pos;
            places.push(lunch);
        }
        life.places = Arc::new(PlaceIndex::from_places(places));
        let mut map = WalkMap::default();
        map.places = Some(life.places.clone());
        map.pavement = Some(Arc::new(|_| true));
        map.sidewalk = Some(Arc::new(|_| true));
        map.blocked = Some(Arc::new(|_| false));
        map.elevation = Some(Arc::new(|_| 0.));
        net.walk_map = Some(Arc::new(map));
        life.enable_cafe_life = true;
        life.enable_behavior = true;
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.home_place = 1;
        c.work_place = 41;
        c.cruise_speed = 1.;
        c.materialized = false;
        c.active_block = 0;
        c.pos = [20., 14.];
        c.leg = CitizenLeg::InsidePortal {
            place_id: 41,
            place_kind: PlaceKind::Workplace,
            macro_dest: None,
            macro_progress: 0.,
        };
        let block = |start_hour, place_id, place_kind| ScheduleBlock {
            start_hour,
            place_id,
            place_kind,
            is_cashier_shift: false,
            is_dog_walk: false,
        };
        c.schedule = vec![
            block(8., 41, PlaceKind::Workplace),
            block(12., 0, PlaceKind::Cafe),
            block(13., 41, PlaceKind::Workplace),
        ];
        let id = c.id;
        life.enable_planner(WorldMindConfig::with_endpoint(
            crate::world_mind::DEFAULT_LLM_ENDPOINT_URL,
        ))
        .unwrap();
        life.planner.as_mut().unwrap().worker.hold_jobs();
        let path = std::env::temp_dir().join(format!(
            "eo-refresh-{}-{:?}.json",
            std::process::id(),
            std::thread::current().id()
        ));
        life.open_resident_archive(&path, &[id], 0., 60.).unwrap();
        life.connect_resident_neighborhood(&net, false).unwrap();
        assert!(life.set_cafe_balance(id, 900));
        (life, net, path)
    }

    fn close(mut life: LifeSim, path: std::path::PathBuf) {
        life.discard_resident_archive();
        std::fs::remove_file(path.with_extension("json.lock")).unwrap();
    }

    fn insert(life: &mut LifeSim, place: PlaceId) -> VenueId {
        let p = life.places.get(place).unwrap();
        let mut layout = house_layout(&p.building_id, "Table", p.door.pos, p.door.normal, 0.);
        layout.kind = VenueKind::Cafe;
        life.venues.register(layout)
    }

    fn post(life: &mut LifeSim, venue: VenueId, price: u32) {
        let seat = &life.venues.get(venue).unwrap().slots[1];
        let plate = [
            seat.pos[0] + 0.42 * seat.heading.sin(),
            0.79,
            seat.pos[2] + 0.42 * seat.heading.cos(),
        ];
        life.register_table_meal(venue, seat.id, plate, price)
            .unwrap();
    }

    fn offered(life: &LifeSim, net: &Network) -> Option<Offer> {
        life.outing_memory()
            .unwrap()
            .offer(life, net, &life.citizens[0], 11.5, 41400.)
    }

    #[test]
    fn actual_registration_adds_only_priced_tables_and_keeps_the_original_schedule() {
        let (mut life, net, path) = open();
        let coffee = life.venues.by_building("cafe").unwrap();
        assert!(!life.refresh_resident_meal_venue(coffee));
        assert!(!life.refresh_resident_meal_venue(u32::MAX));
        assert!(offered(&life, &net).is_none());
        let first = insert(&mut life, 42);
        assert!(!life.refresh_resident_meal_venue(first));
        post(&mut life, first, 450);
        assert!(life.refresh_resident_meal_venue(first));
        assert!(offered(&life, &net).is_none());
        let second = insert(&mut life, 43);
        post(&mut life, second, 600);
        assert!(life.refresh_resident_meal_venue(second));
        let offer = offered(&life, &net).unwrap();
        assert_eq!(offer.usual, 0);
        assert_eq!(
            offer.options.iter().map(|p| p.place).collect::<Vec<_>>(),
            [42, 43]
        );
        let state = life.outing_memory().unwrap().refresh_status(&life).unwrap();
        assert_eq!(state["registered_rooms"], 2);
        assert_eq!(
            state["posted"][0],
            json!({"place":42,"price_cents":450,"seats":1})
        );
        assert!(life.refresh_resident_meal_venue(second));
        assert_eq!(
            state,
            life.outing_memory().unwrap().refresh_status(&life).unwrap()
        );
        assert_eq!(life.citizens[0].schedule[1].place_id, 0);
        close(life, path);
    }

    #[test]
    fn a_late_room_does_not_change_history_or_bypass_live_service_checks() {
        let (mut life, net, path) = open();
        let first = insert(&mut life, 42);
        post(&mut life, first, 450);
        assert!(life.refresh_resident_meal_venue(first));
        let id = life.citizens[0].id;
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.started = true;
        o.residents[0].asked = Some(0);
        o.residents[0]
            .visits
            .push_back(Visit { day: -1, place: 42 });
        let second = insert(&mut life, 43);
        post(&mut life, second, 600);
        assert!(life.refresh_resident_meal_venue(second));
        let o = life.outing_memory().unwrap();
        assert_eq!(o.residents[0].asked, Some(0));
        assert_eq!(o.residents[0].visits.front().unwrap().place, 42);
        assert!(offered(&life, &net).is_some());
        life.set_lunch_closed(43, true).unwrap();
        assert!(offered(&life, &net).is_none());
        life.set_lunch_closed(43, false).unwrap();
        assert!(life.set_cafe_balance(id, 599));
        assert!(offered(&life, &net).is_none());
        assert!(life.set_cafe_balance(id, 900));
        life.venues.get_mut(second).unwrap().slots[1].occupant = id;
        assert!(offered(&life, &net).is_none());
        life.venues.get_mut(second).unwrap().slots[1].occupant = crate::output::ID_NONE;
        assert!(offered(&life, &net).is_some());
        life.places = Arc::new(PlaceIndex::from_places(life.places.all().to_vec()));
        assert!(!life.refresh_resident_meal_venue(second));
        assert!(
            life.planner
                .as_ref()
                .unwrap()
                .outings
                .as_ref()
                .unwrap()
                .refresh_status(&life)
                .is_none()
        );
        close(life, path);
    }
}
