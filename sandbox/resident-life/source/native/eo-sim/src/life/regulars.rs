//! Keeping a regular venue is optional. The ordinary route search still owns every
//! departure, including a map that changes between the choice and the threshold.
use super::*;

impl LifeSim {
    /// Honor an existing address when its fitted entrance is usable. Disable to
    /// keep the nearest-open errand policy. Explicit worker shifts are independent.
    pub fn prefer_scheduled_venues(&mut self, enabled: bool) {
        self.keep_regular_venues = enabled;
    }

    /// Resolve the same live address for an optional plan and the ordinary
    /// departure. The planner cannot choose a different set of shops.
    pub(super) fn usual_destination(
        &self,
        net: &Network,
        c: &Citizen,
        block: ScheduleBlock,
        hour: f64,
    ) -> PlaceId {
        let mut target_place = self.resolve_weather_place(block.place_id, block.place_kind);
        if let Some(map) = &net.walk_map
            && !block.is_cashier_shift
            && let Some(place) = self.places.get(target_place)
            && matches!(
                place.kind,
                PlaceKind::Supermarket
                    | PlaceKind::Convenience
                    | PlaceKind::Cafe
                    | PlaceKind::Restaurant
                    | PlaceKind::Bar
            )
        {
            let from = c.pos;
            if target_place != block.place_id
                || !self.regular_venue_open(net, target_place, block.place_kind, from, hour)
            {
                target_place = map
                    .open_destination(place.kind, from, hour)
                    .unwrap_or(c.home_place);
            }
        }
        target_place
    }

    pub(super) fn regular_venue_open(
        &self,
        net: &Network,
        id: PlaceId,
        kind: PlaceKind,
        from: P2,
        hour: f64,
    ) -> bool {
        if !self.keep_regular_venues {
            return false;
        }
        let Some(map) = &net.walk_map else {
            return false;
        };
        let Some(p) = self.places.get(id) else {
            return false;
        };
        let door = p.door.pos;
        if p.kind != kind
            || !p.is_open(hour)
            || !map
                .places
                .as_ref()
                .is_some_and(|index| Arc::ptr_eq(index, &self.places))
            || !from.into_iter().chain(door).all(f64::is_finite)
            || geom::hypot(door[0] - from[0], door[1] - from[1]) > 1500.
            || !map.clear(door, door)
        {
            return false;
        }
        let Some(venue) = self
            .venues
            .by_building(&p.building_id)
            .and_then(|v| self.venues.get(v))
        else {
            return false;
        };
        if !matches!(
            (kind, venue.kind),
            (
                PlaceKind::Supermarket | PlaceKind::Convenience,
                VenueKind::Supermarket
            ) | (
                PlaceKind::Cafe | PlaceKind::Restaurant | PlaceKind::Bar,
                VenueKind::Cafe
            )
        ) {
            return false;
        }
        // Door anchors can be at the exterior landing or the sill.
        if ![venue.entrance_outside, venue.door_center]
            .iter()
            .any(|a| geom::hypot(door[0] - a[0], door[1] - a[2]) <= 0.35)
        {
            return false;
        }
        if net.footways.is_empty() {
            return map.pavement.is_none();
        }
        crate::routing::offer_footway(net, door, 5.)
            .is_some_and(|anchor| map.clear(anchor.pos, door))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::navigation::WalkMap;

    #[test]
    fn regulars_need_their_own_catalog_a_matching_door_and_open_shift_hours() {
        let (mut net, mut life, vid, _) = crate::cafe::tests::town_seed(9., 5);
        let sill = life.venues.get(vid).unwrap().door_center;
        let door = [sill[0], sill[2]];
        let mut rows = life.places.all().to_vec();
        rows[0].door.pos = door;
        rows[0].open_hours = [8., 14.];
        life.places = Arc::new(PlaceIndex::from_places(rows.clone()));
        let ok = |life: &LifeSim, net: &Network, h| {
            life.regular_venue_open(net, 0, PlaceKind::Cafe, [3., 1.], h)
        };
        let mut map = WalkMap::default();
        map.places = Some(life.places.clone());
        net.walk_map = Some(Arc::new(map));
        assert!(!ok(&life, &net, 9.));
        life.prefer_scheduled_venues(true);
        assert!(ok(&life, &net, 9.));
        assert!(!ok(&life, &net, 15.));
        assert!(!life.regular_venue_open(&net, 0, PlaceKind::Restaurant, [3., 1.], 9.));
        assert!(!life.regular_venue_open(&net, 0, PlaceKind::Cafe, [3200., 0.], 9.));
        let mut changed = WalkMap::default();
        changed.places = Some(Arc::new(PlaceIndex::from_places(rows.clone())));
        net.walk_map = Some(Arc::new(changed));
        assert!(!ok(&life, &net, 9.));
        let mut blocked = WalkMap::default();
        blocked.places = Some(life.places.clone());
        let [x, z] = door;
        blocked.add_barrier(
            &[
                [x - 1., z - 1.],
                [x + 1., z - 1.],
                [x + 1., z + 1.],
                [x - 1., z + 1.],
            ],
            0.2,
        );
        net.walk_map = Some(Arc::new(blocked));
        assert!(!ok(&life, &net, 9.));
        rows[0].door.pos = [30., 30.];
        life.places = Arc::new(PlaceIndex::from_places(rows));
        let mut changed = WalkMap::default();
        changed.places = Some(life.places.clone());
        net.walk_map = Some(Arc::new(changed));
        assert!(!ok(&life, &net, 9.));
    }
}
