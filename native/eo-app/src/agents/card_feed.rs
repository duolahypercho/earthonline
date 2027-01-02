//! Per-upload Lumen diagnostics. The simulation owns the IDs. Draw indices are
//! meaningful only for this publication, including its filtering and append order.

use super::parked_id;
use eo_agents::GpuAgent;
use eo_agents::feed::{VehicleSlot, WalkerSlot};
use eo_render::agents::{AGENT_CAPACITY, CardActor};
use std::collections::HashSet;

#[derive(Default)]
pub(super) struct Publication {
    rows: Vec<Option<CardActor>>,
    seen: HashSet<CardActor>,
    ambiguous: HashSet<CardActor>,
    misaligned: bool,
}

impl Publication {
    pub(super) fn new(len: usize, vehicles: &[VehicleSlot], walkers: &[WalkerSlot], removed: &[usize]) -> Self {
        let mut cards = Self { rows: vec![None; len], ..Default::default() };
        for v in vehicles {
            cards.bind(v.index, CardActor::Vehicle(v.id));
        }
        for w in walkers {
            cards.bind(w.index, CardActor::Walker(w.id));
        }
        // The takeover pass removed these original, sorted indices, including
        // drivers. Retire duplicates before compaction can hide the ambiguity.
        if !removed.is_empty() {
            let mut i = 0;
            cards.rows.retain(|_| {
                let keep = removed.binary_search(&i).is_err();
                i += 1;
                keep
            });
        }
        cards
    }

    fn bind(&mut self, i: usize, actor: CardActor) {
        if !self.seen.insert(actor) {
            self.ambiguous.insert(actor);
        }
        if let Some(row) = self.rows.get_mut(i)
            && let Some(other) = row.replace(actor)
        {
            self.ambiguous.extend([other, actor]);
        }
    }

    /// Consume the very mask that filters the drawn bodies and held items.
    pub(super) fn retain(&mut self, visible: &[bool]) {
        if self.rows.len() != visible.len() {
            self.misaligned = true;
            return;
        }
        let mut mask = visible.iter();
        self.rows.retain(|_| *mask.next().unwrap());
    }

    pub(super) fn owned(&mut self, first: usize, extras: &[GpuAgent], named: &[(u64, usize, u32)]) {
        if first != self.rows.len() {
            self.misaligned = true;
            return;
        }
        self.rows.resize(first + extras.len(), None);
        for &(id, index, model) in named {
            if extras.get(index).is_some_and(|a| a.model == model) {
                self.bind(first + index, CardActor::Vehicle(id));
            }
        }
    }

    pub(super) fn parked(&mut self, first: usize, parked: &[GpuAgent]) {
        if first < self.rows.len() {
            self.misaligned = true;
            return;
        }
        // Leave untracked extras blank. Use the original slot before the
        // physical simulation moves its car away from the parking place.
        self.rows.resize(first + parked.len(), None);
        for (i, original) in parked.iter().enumerate() {
            if original.pos.into_iter().all(f32::is_finite) {
                self.bind(first + i, CardActor::Vehicle(parked_id(original)));
            }
        }
    }

    pub(super) fn finish(mut self, drawn: &[GpuAgent]) -> Vec<Option<CardActor>> {
        if self.misaligned || self.rows.len() > drawn.len() {
            return Vec::new();
        }
        self.rows.resize(drawn.len(), None);
        for (i, (row, agent)) in self.rows.iter_mut().zip(drawn).enumerate() {
            if i >= AGENT_CAPACITY as usize
                || !agent.scale.is_finite()
                || agent.scale <= 0.
                || row.is_some_and(|actor| self.ambiguous.contains(&actor))
            {
                *row = None;
            }
        }
        self.rows
    }
}

#[cfg(test)]
mod tests {
    use super::super::{dents, filter_carriers, takeover};
    use super::*;
    use eo_agents::feed::HeldSlot;
    use eo_render::agents::CardActor::{Vehicle, Walker};
    use eo_sim::output::HeldPropKind;

    fn body(x: f32) -> GpuAgent {
        GpuAgent { pos: [x, 0., 0.], scale: 1., ..Default::default() }
    }

    fn walker(id: u64, index: usize) -> WalkerSlot {
        WalkerSlot { id, index, action: None, feet: [0.; 3], held: None, style: 0, phase: 0., stride_m: 1. }
    }

    #[test]
    fn identical_bodies_follow_the_published_ids_after_reordering() {
        let corridor = (1u64 << 63) | 31;
        let drawn = [body(0.); 4];
        let publish = |[a, b, c]: [usize; 3]| {
            Publication::new(
                drawn.len(),
                &[VehicleSlot { id: 0, index: a }, VehicleSlot { id: corridor, index: b }],
                &[walker(0, c)],
                &[],
            )
            .finish(&drawn)
        };
        assert_eq!(publish([0, 1, 2]), [Some(Vehicle(0)), Some(Vehicle(corridor)), Some(Walker(0)), None]);
        assert_eq!(publish([2, 3, 0]), [Some(Walker(0)), None, Some(Vehicle(0)), Some(Vehicle(corridor))]);
    }

    #[test]
    fn takeovers_and_carrier_visibility_share_the_drawn_indices() {
        let base = [body(0.), body(1.), body(2.), body(-3.), body(-4.), body(5.), body(6.)];
        let cars = [VehicleSlot { id: 11, index: 0 }, VehicleSlot { id: 22, index: 6 }];
        let carrying = |id, index, prop| WalkerSlot {
            held: Some(HeldSlot { index: prop, kind: HeldPropKind::CoffeeCup, live: true }),
            ..walker(id, index)
        };
        let walkers = [carrying(5, 1, 4), carrying(22, 3, 5)];
        let (remaining, removed) =
            takeover::without_taken(&base, &cars, &HashSet::from([11]), &std::collections::HashMap::from([(11, 2)]));
        let mut cards = Publication::new(base.len(), &cars, &walkers, &removed);
        let mut drawn = Vec::new();
        filter_carriers(
            &mut dents::DentCars::default(),
            Some(&mut cards),
            &remaining,
            &mut drawn,
            &walkers,
            &removed,
            |a| a.pos[0] > 0.,
        );
        let mut ordinary = Vec::new();
        filter_carriers(&mut dents::DentCars::default(), None, &remaining, &mut ordinary, &walkers, &removed, |a| {
            a.pos[0] > 0.
        });
        assert_eq!(drawn, ordinary);
        assert_eq!(drawn, [base[1], base[4], base[6]]);
        assert_eq!(cards.finish(&drawn), [Some(Walker(5)), None, Some(Vehicle(22))]);
    }

    #[test]
    fn repeated_filters_keep_vehicle_indices_without_held_items() {
        let base = [body(0.), body(1.), body(2.)];
        let cars = [VehicleSlot { id: 7, index: 1 }, VehicleSlot { id: 8, index: 2 }];
        let mut cards = Publication::new(3, &cars, &[walker(3, 0)], &[]);
        let mut filtered = Vec::new();
        let mut drawn = Vec::new();
        let mut dents = dents::DentCars::default();
        filter_carriers(&mut dents, Some(&mut cards), &base, &mut filtered, &[], &[], |a| a.pos[0] > 0.);
        filter_carriers(&mut dents, Some(&mut cards), &filtered, &mut drawn, &[], &[], |a| a.pos[0] > 1.);
        assert_eq!(drawn, [base[2]]);
        assert_eq!(cards.finish(&drawn), [Some(Vehicle(8))]);
    }

    #[test]
    fn duplicate_ids_or_rows_are_unbound_even_if_one_disappears() {
        let cars = [
            VehicleSlot { id: 4, index: 0 },
            VehicleSlot { id: 4, index: 1 },
            VehicleSlot { id: 8, index: 2 },
            VehicleSlot { id: 9, index: 3 },
            VehicleSlot { id: 10, index: usize::MAX },
        ];
        let cards = Publication::new(4, &cars, &[walker(9, 2)], &[0]);
        assert_eq!(cards.finish(&[body(0.); 3]), [None, None, Some(Vehicle(9))]);
    }

    #[test]
    fn extras_use_published_models_and_original_parking_slots() {
        let key = eo_player::damage::PLAYER_KEY;
        let extras = [body(3.), body(4.)];
        let parked = [body(1.), body(2.), body(1.)];
        let mut cards = Publication::new(0, &[], &[], &[]);
        cards.owned(0, &extras, &[(key, 0, extras[0].model), (key + 1, 1, extras[1].model + 1)]);
        cards.parked(3, &parked);
        let drawn = [extras[0], extras[1], body(6.), parked[0], body(9.), parked[2], body(10.)];
        assert_eq!(
            cards.finish(&drawn),
            [Some(Vehicle(key)), None, None, None, Some(Vehicle(parked_id(&parked[1]))), None, None,]
        );
    }

    #[test]
    fn hidden_clipped_and_misaligned_rows_cannot_acquire_an_owner() {
        let cap = AGENT_CAPACITY as usize;
        let mut drawn = vec![body(1.); cap + 1];
        drawn[0].scale = 0.;
        let slots = [walker(1, 0), walker(2, cap - 1), walker(3, cap)];
        let rows = Publication::new(drawn.len(), &[], &slots, &[]).finish(&drawn);
        assert_eq!(rows.len(), drawn.len());
        assert_eq!(rows[0], None);
        assert_eq!(rows[cap - 1], Some(Walker(2)));
        assert_eq!(rows[cap], None);

        let mut cards = Publication::new(1, &[], &[walker(4, 0)], &[]);
        cards.retain(&[]);
        assert!(cards.finish(&[body(1.)]).is_empty());
    }
}
