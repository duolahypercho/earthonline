//! Mode 4, for fitted residents. Keep the last physical support while
//! the arriving shoe is still too high to take its weight.
use super::{NpcFootLock, NpcFootPhase};
#[cfg(test)]
use glam::Vec3;

pub(super) fn gaps(feet: &[NpcFootLock; 2], floor: impl Fn(f64, f64) -> f32) -> [f32; 2] {
    feet.each_ref().map(|foot| {
        let Some(points) = foot.last_tread else { return f32::NAN };
        let heights = points.map(|p| p.y - floor(f64::from(p.x), f64::from(p.z)));
        if heights.iter().all(|v| v.is_finite()) {
            heights[0].min(heights[1])
        } else {
            f32::NAN
        }
    })
}

/// Return the retained side, never a new anchor. Reach and drift are
/// checked in the normal stance loop before this preference takes effect.
pub(super) fn preferred(
    feet: &[NpcFootLock; 2], gaps: [f32; 2], lift: [f32; 2],
) -> Option<usize> {
    let old = match feet.each_ref().map(|f| f.phase == NpcFootPhase::Stance) {
        [true, false] => 0,
        [false, true] => 1,
        _ => return None,
    };
    let next = 1 - old;
    let planted = &feet[old];
    let incoming = &feet[next];
    (!planted.awaiting_floor && !planted.released_until_swing
        && planted.last_ankle.is_some_and(|ankle| ankle.is_finite())
        && (-0.003..=0.015).contains(&gaps[old])
        && gaps[next].is_finite() && gaps[next] > 0.015
        && !incoming.released_until_swing && incoming.lock_weight < 0.15
        && incoming.last_ankle.is_some_and(|ankle| ankle.is_finite())
        && lift[old] >= 0.015 && (0. ..=0.022).contains(&lift[next]))
        .then_some(old)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn feet(old: usize) -> [NpcFootLock; 2] {
        let mut feet = [NpcFootLock { last_ankle: Some(Vec3::Y), ..Default::default() }; 2];
        feet[old].phase = NpcFootPhase::Stance;
        feet[old].lock_weight = 1.;
        feet[old].last_tread = Some([Vec3::Y * 0.0023, Vec3::Y * 0.009]);
        feet[1 - old].last_tread = Some([Vec3::Y * 0.0577, Vec3::Y * 0.124]);
        feet
    }

    #[test]
    fn fitted_arrival_retains_only_the_previous_support_until_the_new_shoe_is_low() {
        for old in 0..2 {
            let feet = feet(old);
            let mut gap = gaps(&feet, |_, _| 0.);
            let mut lift = [0.004; 2];
            lift[old] = 0.025;
            assert_eq!(preferred(&feet, gap, lift), Some(old));
            gap[1 - old] = 0.015;
            assert_eq!(preferred(&feet, gap, lift), None);
            gap[1 - old] = 0.057;
            lift[1 - old] = 0.023;
            assert_eq!(preferred(&feet, gap, lift), None);
        }
    }

    #[test]
    fn fitted_arrival_refuses_pending_lost_or_double_support() {
        let feet = feet(0);
        let gap = gaps(&feet, |_, _| 0.);
        let lift = [0.025, 0.004];
        for change in 0..6 {
            let mut trial = feet;
            match change {
                0 => trial[0].awaiting_floor = true,
                1 => trial[0].released_until_swing = true,
                2 => trial[0].phase = NpcFootPhase::Swing,
                3 => trial[1].phase = NpcFootPhase::Stance,
                4 => trial[1].last_ankle = None,
                _ => trial[1].lock_weight = 0.2,
            }
            assert_eq!(preferred(&trial, gap, lift), None);
        }
        assert_eq!(preferred(&feet, [0.020, 0.0577], lift), None);
        assert_eq!(preferred(&feet, [0., f32::NAN], lift), None);
    }
}
