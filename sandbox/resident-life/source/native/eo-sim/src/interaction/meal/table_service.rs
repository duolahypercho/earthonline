//! Publish the dining room's one price and its matching places together.
//! Placement can fail late (for example against a different venue's food),
//! so the planner must only see the room once the last seat is verified.
use super::*;

impl LifeSim {
    pub fn register_table_service(
        &mut self,
        venue: u32,
        settings: &[(u32, [f64; 3])],
        cents: u32,
    ) -> Result<()> {
        ensure!(
            !settings.is_empty() && cents > 0,
            "empty service or invalid price"
        );
        let room = self
            .venues
            .get(venue)
            .context("missing table service venue")?;
        let chairs = room
            .slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat);
        ensure!(
            chairs.clone().all(|s| s.is_free()) && chairs.count() == settings.len(),
            "incomplete or occupied dining room"
        );
        let tenant = self.dining_tenant(venue).context("ambiguous dining address")?;
        self.install_places(venue, settings, cents, tenant)?;
        self.refresh_resident_meal_venue(venue);
        Ok(())
    }

    /// Commission measured places in the dining area of a working café.
    /// A stool or a chair overlapping the counter queue is never advertised.
    pub fn register_staffed_table_service(
        &mut self,
        venue: u32,
        settings: &[(u32, [f64; 3])],
        cents: u32,
    ) -> Result<usize> {
        ensure!(
            cents > 0
                && !settings.is_empty()
                && !self.has_table_service(venue)
                && !self.lunch_uses_pickup(venue)
                && !self.tables.marks.keys().any(|&(v, _)| v == venue),
            "duplicate or invalid table menu"
        );
        let room = self.venues.get(venue).context("no staffed venue")?;
        let tenant = self.staffed_tenant(venue).context("no matching fitted café")?;
        ensure!(
            room.id == venue
                && room.kind == VenueKind::Cafe
                && room.counter.is_some()
                && room.cafe.is_some()
                && !room.checkout_lanes.is_empty()
                && self.venues.by_building(&room.building_id) == Some(venue)
                && self.fitted_cafe(tenant).is_some_and(|v| v.id == venue),
            "no matching fitted café"
        );
        let mut seen = std::collections::BTreeSet::new();
        let mut eligible = Vec::with_capacity(settings.len().min(room.slots.len()));
        for &(slot, plate) in settings {
            let seat = room.slots.get(slot as usize).context("missing seat")?;
            ensure!(
                plate.into_iter().all(f64::is_finite)
                    && seen.insert(slot)
                    && slot == seat.id
                    && seat.kind == SmartSlotKind::CafeSeat
                    && seat.is_free()
                    && seat.group != u16::MAX,
                "invalid, duplicate or occupied dining place"
            );
            if crate::cafe_life::clear_of_service(room, seat) {
                eligible.push((slot, plate));
            }
        }
        ensure!(
            !eligible.is_empty(),
            "no dining seats clear of coffee service"
        );
        self.install_places(venue, &eligible, cents, tenant)?;
        self.publish_tables(
            venue,
            eligible.iter().map(|(slot, _)| *slot).collect(),
            cents,
        );
        self.refresh_resident_meal_venue(venue);
        Ok(eligible.len())
    }

    fn install_places(
        &mut self,
        venue: u32,
        settings: &[(u32, [f64; 3])],
        cents: u32,
        tenant: u32,
    ) -> Result<()> {
        for (i, &(slot, plate)) in settings.iter().enumerate() {
            if let Err(e) = self.register_serving(venue, slot, plate, Service::Cafe(cents), Some(tenant)) {
                // Every earlier entry was empty before this operation.
                // Never remove the failed mark or any pre-existing serving.
                for &(done, _) in &settings[..i] {
                    self.tables.marks.remove(&(venue, done));
                }
                return Err(e);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_menu_binds_only_the_unique_cafe_in_a_mixed_building() {
        use eo_data::places::PlaceIndex;
        use std::sync::Arc;
        let (_, mut life, venue, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_cafe_life = true;
        let mut places = life.places.all().to_vec();
        let mut tenant = places[0].clone();
        tenant.kind = PlaceKind::Home;
        places.push(tenant.clone());
        tenant.kind = PlaceKind::Restaurant;
        tenant.building_id = "sf-building-cafe".into();
        places.push(tenant.clone());
        life.places = Arc::new(PlaceIndex::from_places(places.clone()));
        let room = life.venues.get_mut(venue).unwrap();
        room.building_id = tenant.building_id.clone();
        let seat = room.slots.iter().find(|s| s.kind == SmartSlotKind::CafeSeat
            && s.group != u16::MAX && crate::cafe_life::clear_of_service(room, s)).unwrap();
        let (sin, cos) = seat.heading.sin_cos();
        let setting = (seat.id, [
            seat.pos[0] + 0.42 * sin, room.floor_y + 0.79, seat.pos[2] + 0.42 * cos,
        ]);
        assert_eq!(life.dining_tenant(venue), None);
        assert_eq!(life.register_staffed_table_service(venue, &[setting], 450).unwrap(), 1);
        assert_eq!(life.dining_tenant(venue), Some(0));
        assert!(life.posted_meal(0).is_none(), "no live staff");
        tenant.kind = PlaceKind::Cafe;
        places.push(tenant);
        life.places = Arc::new(PlaceIndex::from_places(places.clone()));
        assert_eq!(life.dining_tenant(venue), None);
        places[0].kind = PlaceKind::Home;
        life.places = Arc::new(PlaceIndex::from_places(places));
        let replacement = life.dining_tenant(venue).unwrap();
        assert_ne!(replacement, 0);
        assert!(!life.table_duty(venue, replacement));
    }

    #[test]
    fn counterless_room_cannot_choose_between_two_food_tenants() {
        let (_, mut life, venue, _) = crate::cafe::tests::town_seed(9., 5);
        let mut places = life.places.all().to_vec();
        let mut other = places[0].clone();
        other.kind = PlaceKind::Restaurant;
        other.building_id = "sf-building-cafe".into();
        places.push(other);
        life.places = std::sync::Arc::new(eo_data::places::PlaceIndex::from_places(places));
        life.venues.get_mut(venue).unwrap().counter = None;
        assert_eq!(life.dining_tenant(venue), None);
    }

    #[test]
    fn table_service_commissions_one_room_or_preserves_every_previous_mark() {
        let (_, mut life, venue, _) = crate::cafe::tests::town_seed(9., 5);
        life.enable_cafe_life = true;
        let room = life.venues.get(venue).unwrap();
        let seats = room
            .slots
            .iter()
            .filter(|s| s.kind == SmartSlotKind::CafeSeat)
            .map(|s| {
                let (sin, cos) = s.heading.sin_cos();
                (
                    s.id,
                    [
                        s.pos[0] + 0.42 * sin,
                        room.floor_y + 0.79,
                        s.pos[2] + 0.42 * cos,
                    ],
                )
            })
            .collect::<Vec<_>>();
        assert!(seats.len() > 1);
        let last = seats.len() - 1;
        let mut broken = seats.clone();
        broken[last].1[1] += 1.0;
        assert!(life.register_table_service(venue, &broken, 450).is_err());
        assert!(life.tables.is_empty());
        broken[last] = seats[0];
        assert!(life.register_table_service(venue, &broken, 450).is_err());
        assert!(life.tables.is_empty());
        assert!(
            life.register_table_service(venue, &seats[..last], 450)
                .is_err()
        );
        assert!(life.register_table_service(venue, &seats, 0).is_err());
        assert!(life.tables.is_empty());
        life.register_table_meal(venue, seats[last].0, seats[last].1, 465)
            .unwrap();
        assert!(life.register_table_service(venue, &seats, 450).is_err());
        assert_eq!(life.tables.marks.len(), 1);
        let prev = life.tables.marks.remove(&(venue, seats[last].0)).unwrap();
        assert!(matches!(prev.service, Service::Cafe(465)));
        life.register_table_service(venue, &seats, 450).unwrap();
        assert_eq!(life.posted_meal(0), Some((450, seats.len())));
        assert!(life.register_table_service(venue, &seats, 600).is_err());
        assert_eq!(life.posted_meal(0), Some((450, seats.len())));
    }
}
