//! Observed offscreen co-presence. These are opportunities for introductions,
//! not invitations, consent or evidence that a conversation took place.
use crate::life::{AgeGroup, Citizen, CitizenLeg, LifeSim, Occupation};
use eo_data::places::PlaceKind;
use std::collections::HashMap;

const DWELL_SECONDS: u32 = 300;
const MAX_GAP_SECONDS: u32 = 60;

#[derive(Clone, Debug, serde::Serialize)]
pub struct Encounter {
    pub host: u32,
    pub guest: u32,
    pub place: u32,
    pub kind: String,
    pub since: u32,
    pub at: u32,
}

#[derive(Clone, Copy, Hash, PartialEq, Eq)]
struct Identity {
    id: u32,
    walker: u32,
    home: u32,
    work: u32,
    household: u32,
}

impl Identity {
    fn of(c: &Citizen) -> Self {
        Self {
            id: c.id,
            walker: c.walker_id,
            home: c.home_place,
            work: c.work_place,
            household: c.profile.household_id,
        }
    }
}

type Pair = (Identity, Identity, u32, PlaceKind);

struct Overlap {
    since: u32,
    emitted: bool,
    present: bool,
}

#[derive(Default)]
pub struct Discovery {
    last: Option<(u32, u32)>,
    overlaps: HashMap<Pair, Overlap>,
    present: Vec<(u32, PlaceKind, Identity, f32)>,
}

pub(super) fn public_portal(life: &LifeSim, c: &Citizen) -> Option<(u32, PlaceKind)> {
    if c.materialized || c.profile.age_group != AgeGroup::Adult {
        return None;
    }
    let CitizenLeg::InsidePortal {
        place_id,
        macro_dest: None,
        ..
    } = c.leg
    else {
        return None;
    };
    // A macro arrival changes the portal ID without necessarily updating
    // the leg's cached kind. The place index describes the actual destination.
    let kind = life.places.get(place_id)?.kind;
    if !matches!(
        kind,
        PlaceKind::ParkPlaza
            | PlaceKind::Cafe
            | PlaceKind::Supermarket
            | PlaceKind::Convenience
            | PlaceKind::Restaurant
            | PlaceKind::Bar
            | PlaceKind::Landmark
    ) {
        return None;
    }
    let active = c.schedule.get(c.active_block)?;
    if active.is_cashier_shift
        || matches!(active.place_kind, PlaceKind::Workplace | PlaceKind::School)
        || (active.place_kind == PlaceKind::Cafe && c.profile.occupation == Occupation::BaristaChef)
    {
        return None;
    }
    Some((place_id, kind))
}

impl Discovery {
    /// Sample every simulation step, using absolute simulation seconds. A
    /// rewind, world change or gap over a minute breaks observed continuity.
    pub fn observe(&mut self, life: &LifeSim, now: u32) -> Vec<Encounter> {
        if self.last.is_some_and(|(seed, time)| {
            seed != life.seed || now < time || now - time > MAX_GAP_SECONDS
        }) {
            self.overlaps.clear();
        }
        self.last = Some((life.seed, now));

        // Reuse the active roster scratch space between ticks.
        let present = &mut self.present;
        present.clear();
        present.extend(life.citizens.iter().filter_map(|c| {
            let (place, kind) = public_portal(life, c)?;
            Some((place, kind, Identity::of(c), c.personality.sociability))
        }));
        present.sort_unstable_by_key(|&(place, _, id, _)| (place, id.id));

        let mut ready = Vec::new();
        for (i, &(place, kind, a, social_a)) in present.iter().enumerate() {
            for &(other, _, b, social_b) in &present[i + 1..] {
                if other != place {
                    break;
                }
                if a.id == b.id || a.household == b.household {
                    continue;
                }
                let key = (a, b, place, kind);
                let overlap = self.overlaps.entry(key).or_insert(Overlap {
                    since: now,
                    emitted: false,
                    present: true,
                });
                overlap.present = true;
                if !overlap.emitted && now - overlap.since >= DWELL_SECONDS {
                    overlap.emitted = true;
                    let (host, guest, social) = if social_b > social_a {
                        (b.id, a.id, social_b)
                    } else {
                        (a.id, b.id, social_a)
                    };
                    ready.push((
                        Encounter {
                            host,
                            guest,
                            place,
                            kind: format!("{kind:?}"),
                            since: overlap.since,
                            at: now,
                        },
                        social,
                    ));
                }
            }
        }
        self.overlaps
            .retain(|_, overlap| std::mem::take(&mut overlap.present));
        ready.sort_unstable_by(|(a, social_a), (b, social_b)| {
            a.since
                .cmp(&b.since)
                .then_with(|| social_b.total_cmp(social_a))
                .then_with(|| (a.host, a.guest).cmp(&(b.host, b.guest)))
        });
        ready.into_iter().map(|(encounter, _)| encounter).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::life::ScheduleBlock;

    fn residents() -> LifeSim {
        let (_, mut life, _, _) = crate::cafe::tests::town(9.);
        life.citizens.truncate(3);
        for (i, c) in life.citizens.iter_mut().enumerate() {
            c.profile.age_group = AgeGroup::Adult;
            c.profile.household_id = i as u32;
            c.profile.occupation = Occupation::OfficeWorker;
            c.personality.sociability = [0.2, 0.7, 0.9][i];
            c.materialized = false;
            c.active_block = 0;
            c.schedule = vec![ScheduleBlock {
                start_hour: 0.,
                place_id: 0,
                place_kind: PlaceKind::Cafe,
                is_cashier_shift: false,
                is_dog_walk: false,
            }];
            c.leg = CitizenLeg::InsidePortal {
                place_id: 0,
                place_kind: PlaceKind::Home,
                macro_dest: None,
                macro_progress: 0.,
            };
        }
        life
    }

    #[test]
    fn continuous_pairs_emit_once_in_dwell_then_social_order() {
        let mut life = residents();
        let mut d = Discovery::default();
        life.citizens[2].materialized = true;
        assert!(d.observe(&life, 0).is_empty());
        life.citizens[2].materialized = false;
        for t in (1..300).step_by(60) {
            assert!(d.observe(&life, t).is_empty());
        }
        life.citizens.reverse();
        let ready = d.observe(&life, 301);
        let ids: Vec<_> = life.citizens.iter().map(|c| c.id).collect();
        assert_eq!(ready.len(), 3);
        assert_eq!((ready[0].host, ready[0].guest), (ids[1], ids[2]));
        assert_eq!(ready[0].since, 0);
        assert_eq!(ready[0].kind, "Cafe");
        assert_eq!(ready[1].host, ids[0]);
        assert_eq!(ready[2].host, ids[0]);
        assert!(d.observe(&life, 302).is_empty());
    }

    #[test]
    fn interruptions_and_reused_ids_restart_the_clock() {
        let mut life = residents();
        life.citizens.truncate(2);
        let mut d = Discovery::default();
        for t in (0..=240).step_by(60) {
            assert!(d.observe(&life, t).is_empty());
        }
        life.citizens[1].walker_id += 1;
        assert!(d.observe(&life, 300).is_empty());
        life.citizens[0].leg = CitizenLeg::InsidePortal {
            place_id: 0,
            place_kind: PlaceKind::Cafe,
            macro_dest: Some(1),
            macro_progress: 0.,
        };
        d.observe(&life, 301);
        assert!(d.overlaps.is_empty());
        life.citizens[0].leg = life.citizens[1].leg.clone();
        d.observe(&life, 302);
        d.observe(&life, 600);
        for t in (660..=840).step_by(60) {
            assert!(d.observe(&life, t).is_empty());
        }
        assert_eq!(d.observe(&life, 900)[0].since, 600);
        assert!(d.observe(&life, 0).is_empty());
    }

    #[test]
    fn changing_venues_restarts_an_otherwise_continuous_pair() {
        let mut life = residents();
        life.citizens.truncate(2);
        let mut places = life.places.all().to_vec();
        places[1].kind = PlaceKind::ParkPlaza;
        life.places = std::sync::Arc::new(eo_data::places::PlaceIndex::from_places(places));
        let mut d = Discovery::default();
        for t in (0..=240).step_by(60) {
            assert!(d.observe(&life, t).is_empty());
        }
        for c in &mut life.citizens {
            c.leg = CitizenLeg::InsidePortal {
                place_id: 1,
                place_kind: PlaceKind::Cafe,
                macro_dest: None,
                macro_progress: 0.,
            };
        }
        for t in (300..600).step_by(60) {
            assert!(d.observe(&life, t).is_empty());
        }
        let ready = d.observe(&life, 600);
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].since, 300);
        assert_eq!(ready[0].place, 1);
        assert_eq!(ready[0].kind, "ParkPlaza");
    }

    #[test]
    fn only_off_shift_adults_from_separate_households_in_public() {
        let mut life = residents();
        life.citizens.truncate(2);
        let mut d = Discovery::default();
        let c = &mut life.citizens[1];
        c.profile.household_id = 0;
        d.observe(&life, 0);
        assert!(d.overlaps.is_empty());
        life.citizens[1].profile.household_id = 1;
        life.citizens[1].profile.age_group = AgeGroup::Child;
        d.observe(&life, 1);
        assert!(d.overlaps.is_empty());
        life.citizens[1].profile.age_group = AgeGroup::Adult;
        life.citizens[1].schedule[0].is_cashier_shift = true;
        d.observe(&life, 2);
        assert!(d.overlaps.is_empty());
        life.citizens[1].schedule[0].is_cashier_shift = false;
        life.citizens[1].profile.occupation = Occupation::BaristaChef;
        d.observe(&life, 3);
        assert!(d.overlaps.is_empty());
        life.citizens[1].profile.occupation = Occupation::OfficeWorker;
        d.observe(&life, 4);
        assert_eq!(d.overlaps.len(), 1);
        for c in &mut life.citizens {
            c.leg = CitizenLeg::InsidePortal {
                place_id: 1,
                place_kind: PlaceKind::Cafe,
                macro_dest: None,
                macro_progress: 0.,
            };
        }
        d.observe(&life, 5);
        assert!(d.overlaps.is_empty());
    }
}
