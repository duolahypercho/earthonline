//! Pick a compatible work or rest mark once inside an ordinary fitted room.
//! Slot ownership is authoritative. The schedule still decides when to leave.
use super::*;
use crate::behavior::{SmartAdvertisement, need_delta_for_place_kind, score_advertisement};
use crate::interaction::fixture;

impl LifeSim {
    pub(super) fn room_station(
        &mut self,
        idx: usize,
        venue_id: VenueId,
        place_id: PlaceId,
    ) -> Option<(SlotId, Vec<[f64; 3]>)> {
        let c = &self.citizens[idx];
        let v = self.venues.get(venue_id)?;
        if v.counter.is_some() {
            return None;
        }
        let cid = c.id;
        let mut drives = self.behavior.drives_of(cid).unwrap_or_default();
        if let Some(d) = self.cafe_decision(cid) {
            drives.energy = 1.0 - d.fatigue;
        }
        let on_duty = v.kind == VenueKind::Office
            || c.schedule.get(c.active_block).is_some_and(|b| {
                b.place_id == place_id
                    && matches!(b.place_kind, PlaceKind::Workplace | PlaceKind::School)
            });
        let home = v.kind == VenueKind::House && c.home_place == place_id;
        let at = [c.pos[0], v.floor_y, c.pos[1]];
        let mut best: Option<((bool, f32), SlotId, SmartSlotKind)> = None;
        for s in &v.slots {
            if !s.is_free() || !s.pos.iter().all(|a| a.is_finite()) || !s.heading.is_finite() {
                continue;
            }
            let role = match s.kind {
                SmartSlotKind::OfficeDesk if on_duty || home => PlaceKind::Workplace,
                SmartSlotKind::HomeBed if home && !on_duty => PlaceKind::Home,
                SmartSlotKind::CafeSeat => PlaceKind::ParkPlaza,
                _ => continue,
            };
            if let Some(contact) = self.interactions.get(fixture(venue_id, s.id))
                && (contact.owner.is_some_and(|o| o != cid)
                    || contact.reserved.is_some_and(|r| r != cid)
                    || contact.suspended)
            {
                continue;
            }
            let (_, delta) = need_delta_for_place_kind(role);
            let ad = SmartAdvertisement {
                place_id: Some(place_id),
                site_key: None,
                pos: [s.pos[0], s.pos[2]],
                is_indoor: true,
                delta,
            };
            let value =
                score_advertisement(&ad, &drives, (at[0] - s.pos[0]).hypot(at[2] - s.pos[2]));
            let rank = (on_duty && s.kind == SmartSlotKind::OfficeDesk, value);
            if value.is_finite() && best.is_none_or(|(prior, ..)| rank > prior) {
                best = Some((rank, s.id, s.kind));
            }
        }
        let (_, slot, kind) = best?;
        let ordinal = v.slots[..slot as usize]
            .iter()
            .filter(|s| s.kind == kind && s.is_free())
            .count();
        let v = self.venues.get_mut(venue_id)?;
        let chosen = v.claim_free_slot(kind, cid, ordinal)?;
        debug_assert_eq!(slot, chosen);
        Some((chosen, v.find_path(at, v.slots[chosen as usize].pos)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        cafe::tests::town_seed,
        interaction::{HandAction, fixture},
        venues::house_layout,
    };

    fn arrivals(kind: VenueKind, station: SmartSlotKind) -> (Network, LifeSim, VenueId) {
        let (net, mut life, _, _) = town_seed(9., 5);
        let mut layout = house_layout("office", "Studio", [20., 14.], [0., -1.], 0.);
        layout.kind = kind;
        layout.slots.retain(|s| s.kind == station);
        let vid = life.venues.register(layout);
        life.enable_cafe_life = true;
        life.sync_cafe_mode(0.);
        for i in 0..2 {
            life.citizens[i].materialized = true;
            life.begin_trip_to(&net, i, 41, PlaceKind::Workplace, [20., 14.]);
        }
        (net, life, vid)
    }

    fn advance(life: &mut LifeSim, net: &Network, time: f64, who: std::ops::Range<usize>) {
        for i in who {
            life.step_citizen(net, &Fleet::default(), &[], &[], None, i, time, 0.1);
        }
        life.sync_interactions(0.1);
    }

    #[test]
    fn room_station_commuters_compete_for_one_desk_then_handoff() {
        let (net, mut life, vid) = arrivals(VenueKind::Office, SmartSlotKind::OfficeDesk);
        let id = fixture(vid, 0);
        let mut first = None;
        let mut waiting = false;
        let mut handed_off = false;
        for tick in 1..2500 {
            advance(&mut life, &net, tick as f64 * 0.1, 0..2);
            let mut using = None;
            for i in 0..2 {
                let c = &life.citizens[i];
                if let Some(hand) = life.interaction_pose(c, [0.; 2]).and_then(|pose| pose.hand) {
                    assert_eq!(hand.object_id, id);
                    assert_eq!(hand.action, HandAction::Reach);
                    assert_eq!(life.interactions.get(id).unwrap().occupant, Some(c.id));
                    assert!(using.replace(i).is_none());
                }
            }
            if let Some(i) = using {
                if first.is_some_and(|idx| idx != i) {
                    handed_off = true;
                    break;
                }
                if first.is_none()
                    && matches!(&life.citizens[1-i].leg,
                    CitizenLeg::InVenue{venue_id,slot_id:None,nav_path,nav_idx,..}
                    if *venue_id==vid && *nav_idx>=nav_path.len())
                {
                    first = Some(i);
                    waiting = true;
                    let home = life.citizens[i].home_place;
                    let to = life.places.get(home).unwrap().door.pos;
                    life.begin_trip_to(&net, i, home, PlaceKind::Home, to);
                    assert!(life.venues.get(vid).unwrap().slots[0].is_free());
                }
            }
        }
        assert!(
            waiting && handed_off,
            "first={first:?} legs={:?} {:?}",
            life.citizens[0].leg,
            life.citizens[1].leg
        );
    }

    #[test]
    fn room_station_chair_reserves_through_a_real_rise() {
        let (net, mut life, vid) = arrivals(VenueKind::House, SmartSlotKind::CafeSeat);
        let (mut seated, mut part, mut rising) = (false, false, false);
        let mut last = 0.0_f32;
        for tick in 1..1800 {
            advance(&mut life, &net, tick as f64 * 0.1, 0..1);
            let c = &life.citizens[0];
            let seat = life.interaction_pose(c, [0.; 2]).and_then(|p| p.seat);
            let weight = seat.map_or(0., |s| s.weight);
            assert!(
                (weight - last).abs() < 0.10,
                "chair jumped {last} -> {weight}"
            );
            if weight > 0. && weight < 1. {
                if seated {
                    rising = true;
                } else {
                    part = true;
                }
            }
            last = weight;
            if weight > 0. {
                assert_eq!(life.venues.get(vid).unwrap().slots[0].occupant, c.id);
            }
            if weight == 1. && !seated {
                assert!(part);
                seated = true;
                let home = c.home_place;
                let to = life.places.get(home).unwrap().door.pos;
                life.begin_trip_to(&net, 0, home, PlaceKind::Home, to);
            } else if rising && weight == 0. {
                assert!(life.venues.get(vid).unwrap().slots[0].is_free());
                return;
            }
        }
        panic!(
            "seated={seated} partial={part} rising={rising} leg={:?}",
            life.citizens[0].leg
        );
    }
}
