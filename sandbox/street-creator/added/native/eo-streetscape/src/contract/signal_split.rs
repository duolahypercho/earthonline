//! Two one-way approaches can both end at the same signal. A north/south
//! split alone then releases crossing turns together. Divide only stages
//! with a recorded conflict between those inward approaches. Timing is
//! the local rulebook fallback, not a surveyed controller program.
use super::{dot, SignalPhase, TurnConflict, P2};
use std::collections::{BTreeSet, HashMap, HashSet};

pub(super) struct Inward {
    pub out: P2,
    pub arcs: HashSet<u64>,
}

fn enabled(p: &SignalPhase) -> impl Iterator<Item = u64> + '_ {
    p.vehicle_movements
        .iter()
        .chain(&p.permissive_turns)
        .chain(&p.protected_turns)
        .copied()
}

pub(super) fn separate(
    phases: &mut Vec<SignalPhase>,
    inward: &[Inward],
    conflicts: &[TurnConflict],
    minimum_vehicle_s: f64,
) {
    if inward.len() < 2 || conflicts.is_empty() {
        return;
    }
    let approach: HashMap<_, _> = inward
        .iter()
        .enumerate()
        .flat_map(|(leg, a)| a.arcs.iter().map(move |&id| (id, leg)))
        .collect();
    let mut revised = Vec::with_capacity(phases.len());
    for phase in phases.drain(..) {
        let active = enabled(&phase).collect::<HashSet<_>>();
        let mut split = BTreeSet::new();
        for c in conflicts {
            if !active.contains(&c.arc_a) || !active.contains(&c.arc_b) {
                continue;
            }
            let (Some(&a), Some(&b)) = (approach.get(&c.arc_a), approach.get(&c.arc_b)) else {
                continue;
            };
            // An angle of at least 120 degrees separates opposing arms
            // from the branches of a divided approach.
            if a != b && dot(inward[a].out, inward[b].out) <= -0.5 {
                split.extend([a, b]);
            }
        }
        if split.is_empty() {
            revised.push(phase);
            continue;
        }
        let group = |id: &u64| approach.get(id).filter(|arm| split.contains(arm)).copied();
        // Keep each complete approach together, including its turn-only lane.
        // Give pedestrians their own stage when all entries must turn.
        for target in split.iter().copied().map(Some).chain(std::iter::once(None)) {
            let mut part = phase.clone();
            let belongs = |id: &u64| group(id) == target;
            part.protected_turns.retain(belongs);
            part.permissive_turns.retain(belongs);
            part.vehicle_movements.retain(belongs);
            if target.is_some() {
                part.ped_heads.clear();
                if !phase.ped_heads.is_empty() {
                    part.green_s = minimum_vehicle_s;
                }
            }
            if !part.ped_heads.is_empty() || enabled(&part).next().is_some() {
                revised.push(part);
            }
        }
    }
    for (id, phase) in revised.iter_mut().enumerate() {
        phase.id = id as u32;
    }
    *phases = revised;
}

#[cfg(test)]
mod tests {
    use super::super::PedSignalHead;
    use super::*;
    fn phase() -> SignalPhase {
        SignalPhase {
            id: 0,
            green_s: 22.,
            yellow_s: 3.,
            all_red_s: 1.,
            protected_turns: vec![],
            permissive_turns: vec![11, 12, 13, 21],
            vehicle_movements: vec![],
            ped_heads: vec![PedSignalHead {
                crosswalk_id: 17,
                walk_s: 7.,
                fdw_s: 12.,
                buffer_s: 3.,
                dont_walk_s: 0.,
                crosswalk_len_m: 12.,
                walk_speed_mps: 1.,
                ends_3d: [[0.; 3]; 2],
            }],
        }
    }
    fn approaches(other: P2) -> Vec<Inward> {
        vec![
            Inward {
                out: [1., 0.],
                arcs: HashSet::from([11, 12, 13]),
            },
            Inward {
                out: other,
                arcs: HashSet::from([21, 22]),
            },
        ]
    }
    fn conflict(a: u64, b: u64) -> TurnConflict {
        TurnConflict {
            arc_a: a,
            arc_b: b,
            point_xz: [0.; 2],
        }
    }
    #[test]
    fn separates_opposing_oneways_without_duplicating_pedestrians() {
        let mut main = phase();
        let mut other = main.clone();
        other.ped_heads.clear();
        other.permissive_turns.clear();
        other.vehicle_movements = vec![35, 36];
        let before = enabled(&main).collect::<Vec<_>>();
        main.id = 1;
        let mut phases = vec![main, other];
        separate(
            &mut phases,
            &approaches([-1., 0.]),
            &[conflict(21, 11), conflict(12, 21)],
            15.,
        );
        assert_eq!(phases.len(), 4);
        assert_eq!(
            phases[..3].iter().flat_map(enabled).collect::<Vec<_>>(),
            before
        );
        assert_eq!(phases[0].permissive_turns, [11, 12, 13]);
        assert_eq!(phases[1].permissive_turns, [21]);
        assert_eq!(phases[0].green_s, 15.);
        assert_eq!(phases[2].green_s, 22.);
        assert_eq!(phases[2].ped_heads[0].crosswalk_id, 17);
        assert_eq!(phases[3].vehicle_movements, [35, 36]);
        assert_eq!(phases.iter().map(|p| p.ped_heads.len()).sum::<usize>(), 1);
        assert!(phases
            .iter()
            .enumerate()
            .all(|(id, p)| p.id as usize == id && p.yellow_s == 3. && p.all_red_s == 1.));
    }
    #[test]
    fn ignores_parallel_approaches_disabled_turns_and_two_way_traffic() {
        let mut stages = vec![phase()];
        separate(&mut stages, &approaches([1., 0.]), &[conflict(21, 11)], 15.);
        separate(
            &mut stages,
            &approaches([-1., 0.]),
            &[conflict(11, 22)],
            15.,
        );
        separate(
            &mut stages,
            &approaches([-1., 0.])[..1],
            &[conflict(11, 21)],
            15.,
        );
        assert_eq!(stages.len(), 1);
        assert_eq!(stages[0].permissive_turns, [11, 12, 13, 21]);
    }
    #[test]
    fn separates_arrows_without_adding_an_empty_stage() {
        let mut p = phase();
        p.ped_heads.clear();
        p.protected_turns = std::mem::take(&mut p.permissive_turns);
        let mut phases = vec![p];
        separate(
            &mut phases,
            &approaches([-1., 0.]),
            &[conflict(12, 21)],
            15.,
        );
        assert_eq!(phases.len(), 2);
        assert!(phases
            .iter()
            .all(|p| !p.protected_turns.is_empty() && p.green_s == 22.));
    }
}
