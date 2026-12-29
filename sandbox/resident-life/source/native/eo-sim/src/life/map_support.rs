//! On-demand evidence for an enrolled resident. A venue registration proves
//! neither the route to its entrance nor the state of a streamed mesh.
use super::*;
use crate::venues::Venue;
use serde_json::{Value, json};

impl LifeSim {
    /// Report the requested daily roster only. Null means that no current
    /// observation establishes the binding, not that the equipment is absent.
    pub fn resident_map_support(&self, ids: &[u32]) -> Value {
        let mut seen = HashSet::new();
        let mut rows = Vec::new();
        for &id in ids {
            if !seen.insert(id) {
                continue;
            }
            // Most initial residents have a direct index. A compacted
            // active roster may instead hold a sparse ID in a reused slot.
            let Some(c) = self.daily_resident(id).then(|| {
                self.citizens.get(id as usize).filter(|c| c.id == id)
                    .or_else(|| self.citizens.iter().find(|c| c.id == id))
            }).flatten()
            else {
                rows.push(json!({"id":id, "enrolled":false}));
                continue;
            };
            let household = self.household(id).map(|h| json!({
                "pantry":h.pantry, "carrying":h.carrying
            }));
            let mut shifts = HashSet::new();
            let cafes: Vec<_> = c.schedule.iter()
                .filter(|b| b.is_cashier_shift && b.place_kind == PlaceKind::Cafe
                    && shifts.insert(b.place_id))
                .map(|b| self.map_room(c, b.place_id, PlaceKind::Cafe))
                .collect();
            rows.push(json!({
                "id":id, "enrolled":true, "materialized":c.materialized,
                "home":self.map_room(c, c.home_place, PlaceKind::Home),
                "work":self.map_room(c, c.work_place, PlaceKind::Workplace),
                "school":c.profile.school_place.map(|p| self.map_room(c, p, PlaceKind::School)),
                "cafe_shifts":cafes, "household":household
            }));
        }
        json!({"residents":rows})
    }

    fn map_room(&self, c: &Citizen, place: PlaceId, expected: PlaceKind) -> Value {
        let mut row = json!({"place":place, "building":null, "venue":null, "traversable":null});
        let Some(p) = self.places.get(place) else {
            row["status"] = json!("missing_place");
            return row;
        };
        row["building"] = json!(p.building_id);
        let key = p.building_id.trim_start_matches("sf-building-");
        let kind = match expected {
            PlaceKind::Home => VenueKind::House,
            PlaceKind::Workplace | PlaceKind::School => VenueKind::Office,
            PlaceKind::Cafe => VenueKind::Cafe,
            _ => unreachable!("only resident stations are queried"),
        };
        // Match the registry's bare and qualified keys. One building token
        // is not enough to select a tenant or an apartment in a shared shell.
        let result = if p.kind != expected {
            Err("wrong_place_kind")
        } else if key.is_empty() {
            Err("missing_building")
        // A qualified lookup can fall back to the bare key. The same
        // place in both results is still one tenant.
        } else if self.places.by_building(key).iter()
            .chain(self.places.by_building(&format!("sf-building-{key}")))
            .any(|&id| id != place)
        {
            Err("ambiguous_building")
        } else {
            self.venues.by_building(key)
                .and_then(|id| self.venues.get(id))
                .ok_or("missing_room")
                .and_then(|v| {
                    if v.kind != kind || v.building_id.trim_start_matches("sf-building-") != key {
                        Err("wrong_room")
                    } else {
                        Ok(v)
                    }
                })
        };
        let v = match result {
            Ok(v) => v,
            Err(reason) => {
                row["status"] = json!(reason);
                return row;
            }
        };
        row["status"] = json!("registered");
        row["venue"] = json!(v.id);
        match expected {
            PlaceKind::Home => {
                let bed = self.saved_bed(c).filter(|b| b.mark().0 == place);
                row["bed"] = self.map_slots(c, v, SmartSlotKind::HomeBed, bed.map(|b| b.mark().1));
                row["bed"]["active"] = json!(self.resident_bed(c, [0.; 2]).is_some()
                    && household::station(self, c, place, kind, SmartSlotKind::HomeBed).is_some());
                row["kitchen"] = json!(self.has_household_kitchen(v.id));
                row["stored_servings"] = json!(self.household(c.id)
                    .and_then(|h| self.serving_carton(c, v.id, h.pantry))
                    .and_then(|pack| pack.servings));
            }
            PlaceKind::Workplace => {
                let desk = household::station(self, c, place, kind, SmartSlotKind::OfficeDesk)
                    .and_then(|(_, slot)| self.office_work(c.id)
                        .filter(|work| work.venue == v.id && work.slot == slot))
                    .map(|work| work.slot);
                row["desk"] = self.map_slots(c, v, SmartSlotKind::OfficeDesk, desk);
                row["desk"]["active"] = json!(desk.is_some());
            }
            PlaceKind::School => {
                let mut chairs = self.map_slots(c, v, SmartSlotKind::CafeSeat, None);
                chairs["verified_binding"] = json!(v.classroom_access());
                chairs["active"] = json!(v.classroom_access()
                    && household::station(self, c, place, kind, SmartSlotKind::CafeSeat).is_some());
                row["chairs"] = chairs;
            }
            PlaceKind::Cafe => {
                let fitted = self.fitted_cafe(place).is_some_and(|room| room.id == v.id);
                let mut counter = self.map_slots(c, v, SmartSlotKind::CafeCounter, None);
                counter["fitted"] = json!(fitted);
                counter["verified_binding"] = json!(fitted && v.has_service_floor()
                    && v.cafe.as_ref().is_some_and(|record| record.counter_geometry.is_some())
                    && v.slots.iter().any(|s| s.kind == SmartSlotKind::CafeCounter));
                counter["table_service"] = json!(self.has_table_service(v.id));
                counter["active"] = json!(fitted && v.counter.as_ref().is_some_and(|s| s.barista == c.id)
                    && self.table_service_staffed(v.id, self.service_clock.0));
                row["counter"] = counter;
            }
            _ => unreachable!(),
        }
        row
    }

    // Count only this room's marks. Free means unclaimed and not blocked
    // by a contact reservation. It does not assert that a route exists.
    fn map_slots(&self, c: &Citizen, room: &Venue, kind: SmartSlotKind, observed: Option<SlotId>) -> Value {
        let mut slots = 0;
        let mut free = 0;
        let mut owned = 0;
        let mut bound = None;
        for slot in room.slots.iter().filter(|s| s.kind == kind) {
            slots += 1;
            if slot.occupant == c.id {
                owned += 1;
            }
            let contact = self.interactions.get(crate::interaction::fixture(room.id, slot.id));
            if slot.is_free() && slot.pos.iter().all(|p| p.is_finite()) && slot.heading.is_finite()
                && contact.is_none_or(|s| !s.suspended && s.occupant.is_none()
                && s.reserved.is_none() && s.owner.is_none_or(|id| id == c.id))
            {
                free += 1;
            }
            if observed == Some(slot.id) {
                bound = Some(slot.id);
            }
        }
        let verified = if slots == 0 { Some(false) } else { bound.map(|_| true) };
        json!({"slots":slots, "free":free, "held_by_resident":owned,
            "verified_binding":verified, "observed_slot":bound})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::venues::house_layout;

    fn resident() -> (LifeSim, u32) {
        let (_, mut life, _, _) = crate::cafe::tests::town_seed(9., 5);
        let c = &mut life.citizens[0];
        c.profile.age_group = AgeGroup::Adult;
        c.work_place = 41;
        c.held_prop = HeldPropKind::None;
        c.speed = 0.;
        c.materialized = true;
        let id = c.id;
        life.enable_cafe_life = true;
        life.set_daily_residents(&[id]).unwrap();
        life.set_households(&[id], 1600, 625).unwrap();
        (life, id)
    }

    #[test]
    fn registered_bed_is_verified_only_at_the_real_rest_mark() {
        let (mut life, id) = resident();
        let home = life.citizens[0].home_place;
        let p = life.places.get(home).unwrap();
        let mut layout = house_layout(&p.building_id, "home", p.door.pos, p.door.normal, 0.);
        layout.slots.retain(|s| s.kind == SmartSlotKind::HomeBed);
        let venue = life.venues.register(layout);
        let mark = &life.venues.get(venue).unwrap().slots[0];
        let [x, y, z] = mark.pos;
        let yaw = mark.heading;
        let foot = [x - 0.37 * yaw.sin(), y + 0.55, z - 0.37 * yaw.cos()];
        life.register_resident_bed(venue, 0, foot, 1.46, 1.95).unwrap();
        let before = life.resident_map_support(&[id]);
        let row = &before["residents"][0];
        assert_eq!(row["home"]["status"], "registered");
        assert_eq!(row["home"]["venue"], venue);
        assert_eq!(row["home"]["bed"]["free"], 1);
        assert!(row["home"]["bed"]["verified_binding"].is_null());
        assert!(row["home"]["traversable"].is_null());
        assert_eq!(row["household"]["pantry"], 0);
        let c = &mut life.citizens[0];
        c.pos = [x, z];
        c.y = y;
        c.yaw = yaw;
        c.leg = CitizenLeg::InVenue {
            venue_id:venue, place_id:home, stage:VenueStage::HomeRest,
            nav_path:vec![], nav_idx:0, slot_id:Some(0), dwell_s:60.,
            shelves_left:0, checkout_lane:None,
        };
        life.beds.local_hour = c.rest_hours().bedtime + 0.1;
        life.venues.get_mut(venue).unwrap().slots[0].occupant = id;
        let observed = life.resident_map_support(&[id, id]);
        let bed = &observed["residents"][0]["home"]["bed"];
        assert_eq!(observed["residents"].as_array().unwrap().len(), 1);
        assert_eq!(bed["verified_binding"], true);
        assert_eq!(bed["active"], true);
        assert_eq!(bed["held_by_resident"], 1);
        assert_eq!(bed["observed_slot"], 0);
        assert_eq!(bed["free"], 0);
    }

    #[test]
    fn ambiguous_tenant_and_missing_room_do_not_publish_slot_counts() {
        let (mut life, id) = resident();
        let home = life.citizens[0].home_place;
        let p = life.places.get(home).unwrap();
        life.venues.register(house_layout(&p.building_id, "home", p.door.pos, p.door.normal, 0.));
        let mut catalog = life.places.all().to_vec();
        let mut tenant = p.clone();
        tenant.building_id = format!("sf-building-{}", p.building_id);
        catalog.push(tenant);
        life.places = Arc::new(PlaceIndex::from_places(catalog));
        let report = life.resident_map_support(&[id, ID_NONE]);
        let row = &report["residents"][0];
        assert_eq!(row["home"]["status"], "ambiguous_building");
        assert_eq!(row["work"]["status"], "missing_room");
        assert!(row["home"]["venue"].is_null() && row["home"].get("bed").is_none());
        assert_eq!(report["residents"][1]["enrolled"], false);
        assert!(report["residents"][1].get("home").is_none());
    }
}
