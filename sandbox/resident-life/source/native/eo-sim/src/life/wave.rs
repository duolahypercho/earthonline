//! The same physical wave can reach a resident on an unscheduled visit.
use super::*;

pub(super) mod companion;

pub(super) const RADIUS_M: f64 = 6.5;

pub(super) fn in_range(c: &Citizen, player: [f64; 3]) -> bool {
    (c.pos[0] - player[0]).hypot(c.pos[1] - player[2]) <= RADIUS_M
        && (c.y.is_nan() || (c.y - player[1]).abs() <= 2.)
}

impl LifeSim {
    /// A physical player at floor level, in the same occupied room as the
    /// target. Unlike the spectator camera, this input has a world and a
    /// line of sight. The caller supplies the player's actual feet, not
    /// the destination marker. Returns true only on a delivered greeting.
    pub fn player_wave_in_room(
        &mut self,
        net: &Network,
        citizen_id: CitizenId,
        player_pos: [f64; 3],
        time: f64,
    ) -> bool {
        let Some(index) = self
            .citizens
            .iter()
            .position(|c| c.id == citizen_id || c.walker_id == citizen_id)
        else {
            return false;
        };
        let c = &self.citizens[index];
        let CitizenLeg::InVenue {
            venue_id, place_id, ..
        } = c.leg
        else {
            return false;
        };
        let Some(room) = self.venues.get(venue_id) else {
            return false;
        };
        let Some(place) = self.places.get(place_id) else {
            return false;
        };
        if !self.enable_cafe_life
            || !c.can_receive_wave()
            || !in_range(c, player_pos)
            || !player_pos.iter().all(|x| x.is_finite())
            || place.building_id != room.building_id
            || !((c.y - room.floor_y).abs() <= 0.30)
            || !((player_pos[1] - room.floor_y).abs() <= 0.30)
        {
            return false;
        }
        let player = [player_pos[0], player_pos[2]];
        let inside = |p: P2| {
            let dx = p[0] - room.door_center[0];
            let dz = p[1] - room.door_center[2];
            dx.hypot(dz) <= room.radius_m
                && dx * room.door_normal[0] + dz * room.door_normal[1] < 0.
        };
        if !inside(c.pos)
            || !inside(player)
            || !room.walk_clear(player, player)
            || net.occluded_2d(player, c.pos)
        {
            return false;
        }
        let glance = companion::observe(self, net, index, player_pos, time);
        if self.receive_wave(citizen_id, Some(index), player_pos, time, false) {
            self.player_pos = Some(player_pos);
            if let Some(glance) = glance {
                self.wave_glances.insert(glance.listener(), glance);
            }
            return true;
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dialogue::{ExchangeTopic, ExchangeTurn};
    use crate::network::NetworkBuild;
    use crate::venues::house_layout;

    pub(super) fn lounge() -> (Network, LifeSim) {
        let (net, mut life, _, _) = crate::cafe::tests::town(0.);
        life.enable_cafe_life = true;
        life.citizens.truncate(2);
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Bar;
        let mut layout = house_layout(&places[0].building_id, "Lounge", [0., 0.], [0., 1.], 0.);
        layout.kind = VenueKind::Cafe;
        layout.slots.truncate(2);
        for (i, slot) in layout.slots.iter_mut().enumerate() {
            slot.kind = SmartSlotKind::CafeSeat;
            slot.pos = [1.2 * i as f64, 0., -3.];
        }
        life.places = Arc::new(PlaceIndex::from_places(places));
        life.venues = VenueRegistry::new();
        let venue = life.venues.register(layout);
        let room = life.venues.get_mut(venue).unwrap();
        for (c, slot) in life.citizens.iter_mut().zip(&mut room.slots) {
            slot.occupant = c.id;
            c.materialized = true;
            c.profile.age_group = AgeGroup::Adult;
            c.held_prop = HeldPropKind::None;
            c.pos = [slot.pos[0], slot.pos[2]];
            c.y = 0.;
            c.speed = 0.;
            c.active_block = 0;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: c.home_place,
                place_kind: PlaceKind::Home,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
            c.leg = CitizenLeg::InVenue {
                venue_id: venue,
                place_id: 0,
                stage: VenueStage::CafeSeated,
                nav_path: vec![],
                nav_idx: 0,
                slot_id: Some(slot.id),
                dwell_s: 60.,
                shelves_left: 0,
                checkout_lane: None,
            };
        }
        life.interactions.sync_venue(room);
        (net, life)
    }

    #[test]
    fn distant_or_obstructed_waves_cannot_interrupt_or_update_memory() {
        let (mut net, mut life) = lounge();
        let id = life.citizens[0].id;
        life.player_wave_at(id, [6.51, 0., -3.], 1.);
        assert!(!life.player_wave_in_room(&net, id, [0., 0., 0.5], 1.));
        assert!(!life.player_wave_in_room(&net, id, [0., 3., -2.], 1.));
        net.add(NetworkBuild {
            occluders: vec![[[-1., -2.], [1., -2.]]],
            ..Default::default()
        });
        assert!(!life.player_wave_in_room(&net, id, [0., 0., -1.], 1.));
        assert!(!life.resident_interrupted(id));
        assert_eq!(life.behavior_stats().player_waves, 0);
        assert!(life.citizen_memories(id).is_empty());
    }

    #[test]
    fn a_real_wave_cuts_the_live_exchange_and_remembers_the_occupied_room() {
        let (net, mut life) = lounge();
        let [a, b] = [life.citizens[0].id, life.citizens[1].id];
        let actors = life
            .citizens
            .iter()
            .map(|c| life.dialogue_actor_input(c, 1.))
            .collect::<Vec<_>>();
        for i in 0..2 {
            assert!(life.dialogue.offer_exchange(
                ExchangeTurn {
                    speaker: &actors[i],
                    listener: &actors[1 - i],
                    topic: ExchangeTopic::Conversation,
                    item: "",
                    revision: 1,
                },
                1.
            ));
        }
        life.dialogue.meeting_audience(a, b);
        life.dialogue
            .step_exchange_only(&actors, [0., 1.62, -1.5], 1.5);
        assert!(life.dialogue.is_citizen_speaking(a, 1.5));
        let player = [0., 0., -1.5];
        let walker = life.citizens[0].walker_id;
        assert!(life.player_wave_in_room(&net, walker, player, 1.6));
        assert!(!life.player_wave_in_room(&net, a, player, 1.6));
        assert!(life.resident_interrupted(a));
        assert!(!life.resident_interrupted(b));
        assert!(life.dialogue.exchange_partner(a).is_none());
        assert_eq!(life.dialogue_stats().exchange_interruptions, 1);
        assert_eq!(life.behavior_stats().player_waves, 1);
        assert!(
            life.dialogue
                .recent_events()
                .any(|e| e.speaker_id == a && e.interrupt_speaker && e.listener_id == Some(b))
        );
        let memories = life.citizen_memories(a);
        assert!(
            memories
                .iter()
                .any(|m| m.kind == MemoryKind::FriendlyGreeting
                    && m.actor_id == PLAYER_ACTOR_ID
                    && m.place_id == 0)
        );
        assert_ne!(life.citizens[0].schedule[0].place_id, 0);
        life.release_attention(2.5);
        assert!(life.resident_interrupted(a));
        life.release_attention(5.2);
        assert!(!life.resident_interrupted(a));
        assert_eq!(
            life.interactions
                .get(crate::interaction::fixture(0, 0))
                .unwrap()
                .occupant,
            Some(a)
        );
    }

    #[test]
    fn direct_wave_at_an_unscheduled_shop_uses_the_live_place() {
        let (_, mut life) = lounge();
        let id = life.citizens[0].id;
        let mut places = life.places.all().to_vec();
        places[0].kind = PlaceKind::Supermarket;
        life.places = Arc::new(PlaceIndex::from_places(places));
        life.venues.get_mut(0).unwrap().kind = VenueKind::Supermarket;
        life.player_wave_at(id, [1., 0., -3.], 1.);
        assert!(life.resident_interrupted(id));
        assert!(
            life.citizen_memories(id)
                .iter()
                .any(|m| { m.kind == MemoryKind::FriendlyGreeting && m.place_id == 0 })
        );
    }

    #[test]
    fn follow_observer_records_the_actual_room_instead_of_the_home_block() {
        let (_, mut life) = lounge();
        let id = life.citizens[0].id;
        assert!(life.follow_citizen(Some(id)));
        life.set_dialogue_listener(Some([0., 1.62, -1.5]));
        assert!(life.wave_at_followed(id, 1.));
        assert!(
            life.citizen_memories(id)
                .iter()
                .any(|m| m.kind == MemoryKind::FriendlyGreeting && m.place_id == 0)
        );
    }
}
