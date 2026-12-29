//! Local attention cues for a verified closed-door witness. The walk
//! controller owns the route and the pose controller owns foot contacts.
use super::*;

impl LifeSim {
    pub(in crate::life) fn closed_lunch_gaze(
        &self,
        index: usize,
        origin: P2,
        cue: &NpcBehaviorCue,
    ) -> Option<([f32; 3], f32)> {
        let o = self.planner.as_ref()?.outings.as_ref()?;
        let trip = o.closed_lunch.trips.get(&index)?;
        let elapsed = trip.observed_at - trip.notice?;
        if !(0.0..2.0).contains(&elapsed)
            || !matches!(trip.phase, Phase::Brake | Phase::Survey(_) | Phase::Decision(_) | Phase::Confirm(..))
            || !Arc::ptr_eq(&o.catalog, &self.places)
        {
            return None;
        }
        let c = self.citizens.get(index)?;
        if !trip.matches(c) || c.active_block != trip.block || !walking(c, trip.target)
            || !free(self, c) || c.last_social.partner_id != ID_NONE
            || cue.alert_weight > 0. || cue.is_speaking || cue.listening_nod > 0.
            || cue.conversation_partner_pos.iter().all(|v| v.is_finite())
            || cue.reaction != NpcReactionKind::None || cue.action_cue != NpcActionCue::None
            || cue.glance_back > 0.1
        {
            return None;
        }
        let door = self.places.get(trip.target)?.door.pos;
        // XZ is region-relative. Outdoors the live solver adds the eye
        // height to the ground, whereas finite interior Y is absolute.
        let base = if c.y.is_finite() { c.y } else { 0. };
        let target = [(door[0] - origin[0]) as f32, (base + 1.62) as f32, (door[1] - origin[1]) as f32];
        // Notice while braking, inspect the sign after stopping, then let
        // the ordinary idle gaze resume while the resident considers lunch.
        let weight = (elapsed / 0.12).min(1.).min((2. - elapsed) / 0.5) as f32;
        (weight > 0.02 && target.iter().all(|v| v.is_finite())).then_some((target, weight))
    }

    /// Spend only the initial orientation change at the witnessed stop.
    /// A subsequent corner, interruption or walk to the same destination
    /// must never inherit the turn.
    pub(in crate::life) fn closed_lunch_turn(
        &mut self,
        index: usize,
        purpose: WalkPurpose,
        aim: P2,
        dt: f64,
    ) -> bool {
        let Some(o) = self.planner.as_mut().and_then(|p| p.outings.as_mut()) else {
            return false;
        };
        let Some(trip) = o.closed_lunch.trips.get_mut(&index) else {
            return false;
        };
        let Some(from) = trip.turn_from else { return false };
        let c = &mut self.citizens[index];
        let destination = match trip.phase {
            Phase::Return => trip.schedule[2].place_id,
            Phase::Alternate(place) => place,
            _ => return false,
        };
        // step_citizen has temporarily taken the walking leg out of c.
        if c.pos != from || c.speed.abs() > STOP_SPEED || !trip.matches(c)
            || c.active_block != trip.block || purpose != WalkPurpose::ToPlace(destination)
            || !Arc::ptr_eq(&o.catalog, &self.places)
            || aim[0].hypot(aim[1]) < 1e-6 || !aim.iter().all(|v| v.is_finite())
        {
            trip.turn_from = None;
            return false;
        }
        let delta = normalize_angle(aim[0].atan2(aim[1]) - c.yaw);
        let arc = PEDESTRIAN_TURN_RATE * dt;
        if delta.abs() <= arc {
            trip.turn_from = None;
            return false;
        }
        // The native locomotion state steps on yaw alone. Publish neither
        // a fictitious stride nor a change of route progress for this pivot.
        c.yaw = normalize_angle(c.yaw + delta.clamp(-arc, arc));
        c.speed = 0.;
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn witness() -> (LifeSim, Network) {
        let (mut life, net) = dining::tests::town();
        let room = life.venues.by_building(&life.places.get(42).unwrap().building_id).unwrap();
        let room = life.venues.get_mut(room).unwrap();
        room.counter = None;
        room.cafe = None;
        life.enable_behavior = false;
        life.set_lunch_disruptions(true).unwrap();
        life.set_lunch_closed(42, true).unwrap();
        let c = &mut life.citizens[0];
        c.materialized = true;
        c.active_block = 1;
        c.pos = [44., 14.];
        c.y = f64::NAN;
        c.speed = 0.;
        c.held_prop = HeldPropKind::None;
        c.last_social = Default::default();
        c.leg = CitizenLeg::Walking {
            purpose: WalkPurpose::ToPlace(42), goal: [44., 16.], route: None,
            step_idx: 0, footway: 0, arc: 44., dir: 1, crossing_leg: None, kerb_wait: None,
        };
        let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
        o.residents[0].active = Some((0, 1, 42));
        o.closed_lunch.book(0, c, 0, 1, 42);
        life.step_closed_lunch(&net, 12., 43200.);
        assert!(life.hold_closed_lunch(0));
        (life, net)
    }

    #[test]
    fn the_witness_looks_at_the_door_briefly_and_yields_to_attention() {
        let (mut life, _) = witness();
        let origin = [40., 10.];
        let id = life.citizens[0].id;
        let sample = |life: &mut LifeSim, at| {
            let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
            o.closed_lunch.trips.get_mut(&0).unwrap().observed_at = at;
        };
        let output = |life: &LifeSim| {
            let mut buffer = AgentBuffer::default();
            life.write_output(&mut buffer, origin);
            let rich = buffer.npc_rich.iter().find(|r| r.citizen_id == id).unwrap();
            (rich.look_at, rich.look_at_weight)
        };
        sample(&mut life, 43200.9);
        assert_eq!(output(&life), ([4., 1.62, 6.], 1.));
        let mut cue = NpcBehaviorCue { alert_weight: 0.8, ..Default::default() };
        assert!(life.closed_lunch_gaze(0, origin, &cue).is_none());
        cue.alert_weight = 0.;
        cue.conversation_partner_pos = [42., 1.6, 14.];
        assert!(life.closed_lunch_gaze(0, origin, &cue).is_none());
        life.citizens[0].last_social.look_at_world = [45., 1.6, 15.];
        life.citizens[0].last_social.look_at_weight = 0.7;
        assert_eq!(output(&life), ([5., 1.6, 5.], 0.7));
        life.citizens[0].last_social = Default::default();
        sample(&mut life, 43201.75);
        assert_eq!(output(&life).1, 0.5);
        sample(&mut life, 43203.);
        assert_eq!(output(&life).1, 0.);
    }

    #[test]
    fn a_witness_turns_before_the_first_return_stride_in_either_direction() {
        let dt = 1. / 60.;
        for direction in [-1., 1.] {
            let (mut life, net) = witness();
            let c = &mut life.citizens[0];
            c.yaw = -direction * std::f64::consts::FRAC_PI_2;
            if direction < 0. {
                // Expiry dispatches an actual return to the workplace.
                life.step_closed_lunch(&net, 12., 43291.);
            } else {
                // The alternate is in the other direction on the same street.
                let o = life.planner.as_mut().unwrap().outings.as_mut().unwrap();
                let trip = o.closed_lunch.trips.get_mut(&0).unwrap();
                trip.turn_from = Some(c.pos);
                trip.phase = Phase::Alternate(43);
                life.begin_trip_to(&net, 0, 43, PlaceKind::Restaurant, [56., 16.]);
            }
            let c = &life.citizens[0];
            let (from, gait) = (c.pos, c.gait);
            assert!(matches!(c.leg, CitizenLeg::Walking { route: Some(_), .. }));
            let mut first_stride = None;
            for tick in 1..=90 {
                let yaw = life.citizens[0].yaw;
                life.step_citizen(&net, &Fleet::default(), &[], &[], None, 0, 43291. + tick as f64 * dt, dt);
                let c = &life.citizens[0];
                let change = normalize_angle(c.yaw - yaw).abs();
                assert!(change <= PEDESTRIAN_TURN_RATE * dt + 1e-9);
                if c.pos != from {
                    let dx = c.pos[0] - from[0];
                    let dz = c.pos[1] - from[1];
                    assert!(direction * dx > 0. && dz.abs() < dx.abs() * 0.05);
                    assert!((c.speed - dx.hypot(dz) / dt).abs() < 1e-8);
                    assert!(c.gait > gait);
                    first_stride = Some(tick);
                    break;
                }
                assert_eq!(c.speed, 0.);
                assert_eq!(c.gait, gait);
            }
            assert_eq!(first_stride, Some(73));
        }
    }
}
