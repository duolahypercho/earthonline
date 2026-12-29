//! Optional incoming-foot target for the fitted walking solver.
//!
//! A planted ankle can reach its horizontal limit while the other shoe is
//! still on the swing clearance shelf. Start the last descent before that
//! limit. No contact, root translation or joint rotation is authored here.
//!
use super::{NpcFootLock, NpcFootPhase};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub(super) struct Landing {
    pub side: usize,
    horizontal: Vec3,
    clearance: f32,
}

impl Landing {
    pub(super) fn target(self) -> (Vec3, f32) {
        (self.horizontal, self.clearance)
    }
}

/// A single bounded target, recomputed from each observed pose. The old
/// foot must already own a real plant; a pending request is not a plant.
#[allow(clippy::too_many_arguments)]
pub(super) fn plan(
    feet: &[NpcFootLock; 2],
    retained: [bool; 2],
    gaps: [f32; 2],
    lift: [f32; 2],
    hips: [Vec3; 2],
    lengths: [f32; 2],
    velocity: Vec3,
    yaw_rate: f32,
    dt: f32,
) -> Option<Landing> {
    let old = match retained {
        [true, false] => 0,
        [false, true] => 1,
        _ => return None,
    };
    let side = 1 - old;
    let standing = &feet[old];
    let incoming = &feet[side];
    let v = velocity.with_y(0.);
    let speed = v.length();
    if !(0.001..=0.05).contains(&dt)
        || !(0.42..=1.8).contains(&speed)
        || !(0.0..=0.55).contains(&yaw_rate.abs())
        || hips.iter().any(|h| !h.is_finite())
        || lengths.iter().any(|l| !(0.4..=1.45).contains(l))
        || standing.phase != NpcFootPhase::Stance
        || standing.awaiting_floor
        || standing.released_until_swing
        || incoming.phase != NpcFootPhase::Swing
        || incoming.released_until_swing
        || incoming.awaiting_floor
        || !(-0.003..=0.003).contains(&gaps[old])
        || !(0.015..=0.065).contains(&gaps[side])
        || !(0.0..=0.035).contains(&lift[side])
        || !(0.015..=0.20).contains(&lift[old])
    {
        return None;
    }
    let anchor = Vec3::new(standing.anchor_xz[0], 0., standing.anchor_xz[1]);
    let ankle = incoming.last_ankle?;
    let old_ankle = standing.last_ankle?;
    if !anchor.is_finite()
        || !ankle.is_finite()
        || !old_ankle.is_finite()
        || old_ankle.with_y(0.).distance(anchor) > 0.003
    {
        return None;
    }
    let ankle = ankle.with_y(0.);
    if ankle.distance(anchor) < 0.12 {
        return None;
    }
    let load = hips[old].with_y(0.) - anchor;
    let step = ankle - hips[side].with_y(0.);
    // Only the already-forward shoe may descend early. Reject a trailing
    // landing and a leg that has already reached its limit.
    if load.dot(v) <= 0.
        || step.dot(v) <= 0.
        || step.length() > 0.48 * lengths[side]
        || load.length() >= 0.50 * lengths[old]
    {
        return None;
    }
    let horizon = 0.12;
    if (load + v * horizon).length() < 0.50 * lengths[old] {
        return None;
    }
    // Avoid a sudden drop or sliding a new target across the floor.
    // The normal leg solver may still choose a higher clearance.
    Some(Landing {
        side,
        horizontal: ankle,
        clearance: (gaps[side] - 0.72 * dt).max(0.),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair(old: usize) -> [NpcFootLock; 2] {
        let mut feet = [NpcFootLock::default(); 2];
        feet[old] = NpcFootLock {
            phase: NpcFootPhase::Stance,
            anchor_xz: [0., 0.],
            last_ankle: Some(Vec3::new(0., 0.08, 0.)),
            lock_weight: 1.,
            ..Default::default()
        };
        feet[1 - old].last_ankle = Some(Vec3::new(0.14, 0.14, 0.63));
        feet
    }

    fn landing(old: usize, feet: &[NpcFootLock; 2], dt: f32) -> Option<Landing> {
        let mut hips = [Vec3::new(0.14, 0.86, 0.30); 2];
        hips[old] = Vec3::new(0., 0.86, 0.30);
        let mut gaps = [0.055; 2];
        gaps[old] = 0.;
        let mut lift = [0.028; 2];
        lift[old] = 0.09;
        plan(
            feet,
            [old == 0, old == 1],
            gaps,
            lift,
            hips,
            [0.817; 2],
            Vec3::Z * 1.215,
            0.0,
            dt,
        )
    }

    #[test]
    fn bounded_descent_at_both_sides_and_three_rates() {
        for old in [0, 1] {
            for dt in [1. / 30., 1. / 60., 1. / 90.] {
                let feet = pair(old);
                let p = landing(old, &feet, dt).unwrap();
                assert_eq!(p.side, 1 - old);
                assert_eq!(p.horizontal, feet[1 - old].last_ankle.unwrap().with_y(0.));
                assert!((p.clearance - (0.055 - 0.72 * dt)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn refuses_unconfirmed_or_released_support_and_wrong_step() {
        let mut feet = pair(0);
        feet[0].awaiting_floor = true;
        assert!(landing(0, &feet, 1. / 60.).is_none());
        feet[0].awaiting_floor = false;
        feet[0].released_until_swing = true;
        assert!(landing(0, &feet, 1. / 60.).is_none());
        feet[0].released_until_swing = false;
        feet[1].last_ankle = Some(Vec3::new(0., 0.16, -0.2));
        assert!(landing(0, &feet, 1. / 60.).is_none());
        assert!(landing(0, &pair(0), f32::NAN).is_none());
    }

    #[test]
    fn rejects_turns_double_plant_and_unreachable_support() {
        let feet = pair(0);
        let request = |retained, hip, yaw| {
            plan(
                &feet,
                retained,
                [0., 0.055],
                [0.09, 0.028],
                [Vec3::Z * hip, Vec3::Z * 0.30],
                [0.817; 2],
                Vec3::Z * 1.215,
                yaw,
                1. / 60.,
            )
        };
        assert!(request([true, true], 0.30, 0.).is_none());
        assert!(request([false, false], 0.30, 0.).is_none());
        assert!(request([true, false], 0.30, 1.0).is_none());
        assert!(request([true, false], 0.42, 0.).is_none());
        assert!(request([true, false], 0.10, 0.).is_none());
    }
}
