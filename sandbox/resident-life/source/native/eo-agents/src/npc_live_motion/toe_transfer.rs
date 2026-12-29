//! Candidate for the ordinary fitted walker during single support. Keep the
//! last material toe fixed while the heel rises, as in hero toe-off. No second
//! anchor, replacement ankle or synthetic touchdown on the arriving side.
//!
//! Integration: opt in next to forecast in npc_live_motion.rs, ahead of the
//! stance/reach loop. Require fitted_transfer, rich interaction, no snap/action
//! or seated rest, normal walking speed, no arrived, no second support. Use the
//! retained hip in world space including last pelvis_drop, the local bind
//! offsets (sole point minus bind ankle, multiplied by scale) and sample_ground.
//! Supply previous *skinned* gaps. Only consider a foot actually about to lose
//! support, or continuing a roll. Require that prefer, if any, agrees with side.
//!
//! A successful plan can override want_stance for the old side alone. Check
//! reach/drift against the proposed ankle, not the stale flat ankle. Keep the
//! regular drift, slew, pelvis, penetration and pending-contact guards. In the
//! sole block use rotation in place of q and ankle in place of target; do not
//! apply the swing lift. Switch touchdown_xz to toe and toe_anchor to true for
//! anchor_error, only on that side. The ordinary final contact pass must still
//! verify the full mesh and the same material toe; never report support from
//! the proposed transform. If rejected, discard the candidate and stale lock.

use super::{NpcFootLock, NpcFootPhase};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub(super) struct Roll {
    pub side: usize,
    pub toe: Vec3,
    pub ankle: Vec3,
    pub rotation: Quat,
}

impl Roll {
    /// Check after the last slew and ground correction. A heel or a different
    /// sole vertex reaching the floor does not prove the proposed toe held.
    pub(super) fn supported(self, toe: Vec3, lowest_gap: f32) -> bool {
        lowest_gap.abs() <= 0.003
            && (toe.y - self.toe.y).abs() <= 0.003
            && (toe - self.toe).with_y(0.).length() <= 0.001
    }
}

pub(super) fn plan(
    feet: &[NpcFootLock; 2],
    gaps: [f32; 2],
    hip: Vec3,
    length: f32,
    offsets: [Vec3; 2],
    dt: f32,
    floor: impl Fn(f64, f64) -> f32,
) -> Option<Roll> {
    let side = match feet.each_ref().map(|f| f.phase == NpcFootPhase::Stance) {
        [true, false] => 0,
        [false, true] => 1,
        _ => return None,
    };
    let old = &feet[side];
    if old.awaiting_floor
        || old.released_until_swing
        || !(-0.003..=0.003).contains(&gaps[side])
        || !(0.015..=0.32).contains(&gaps[1 - side])
        || !(0.4..1.45).contains(&length)
        || !(0.001..=0.05).contains(&dt)
        || !hip.is_finite()
    {
        return None;
    }
    let [heel, toe] = old.last_tread?;
    let ankle = old.last_ankle?;
    let yaw = Quat::from_rotation_y(old.tread_yaw?);
    let ground = |p: Vec3| floor(f64::from(p.x), f64::from(p.z));
    let height = ground(toe);
    if !(-0.003..=0.012).contains(&(toe.y - height))
        || !(0.0..=0.005).contains(&(ground(heel) - height).abs())
        || !ankle.is_finite()
    {
        return None;
    }

    // A turn can leave the shoe across the body's path. A toe pivot there
    // increases reach, and the swing or forecast must handle the transfer.
    let axis = (toe - heel).with_y(0.).try_normalize()?;
    let span = offsets[1] - offsets[0];
    let flat = yaw * span;
    if axis.dot(flat.with_y(0.).try_normalize()?) < 0.995
        || (hip - ankle).dot(axis) < 0.30 * length
    {
        return None;
    }
    let rise = |delta: Vec3| (-delta.y).atan2(delta.with_y(0.).length());
    let previous = rise(toe - heel) - rise(flat);
    if !(-0.025..0.42).contains(&previous) {
        return None;
    }
    let pivot = if old.toe_anchor {
        let [x, z] = old.touchdown_xz;
        let anchor = Vec3::new(x, height, z);
        if !(0.0..=0.001).contains(&(anchor - toe).with_y(0.).length()) {
            return None;
        }
        anchor
    } else {
        toe.with_y(height)
    };

    // Advance from the solved pitch, not elapsed clip phase. The same toe
    // survives changing sample rates and retargeted shoe lengths.
    let pitch = (previous.max(0.) + 4.5 * dt).min(0.42);
    let rotation = yaw * Quat::from_rotation_x(pitch);
    let target = pivot - rotation * offsets[1];
    let raised = target + rotation * offsets[0];
    let reach = target.distance(hip);
    if !(0.003..=0.15).contains(&(raised.y - ground(raised)))
        || target.distance(ankle) > 1.6 * dt + 0.004
        || (target - hip).with_y(0.).length() > 0.56 * length
        || !reach.is_finite()
        || reach > 0.995 * length
        || reach >= ankle.distance(hip)
    {
        return None;
    }
    Some(Roll {
        side,
        toe: pivot,
        ankle: target,
        rotation,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHOE: [Vec3; 2] = [
        Vec3::new(0., -0.078, -0.091),
        Vec3::new(0., -0.0715, 0.230),
    ];

    fn planted(side: usize, heading: f32) -> [NpcFootLock; 2] {
        let mut feet = [NpcFootLock::default(); 2];
        let ankle = Vec3::new(2., 0.078, 1.);
        let q = Quat::from_rotation_y(heading);
        let old = &mut feet[side];
        old.phase = NpcFootPhase::Stance;
        old.tread_yaw = Some(heading);
        old.last_ankle = Some(ankle);
        old.last_tread = Some(SHOE.map(|p| ankle + q * p));
        feet
    }

    #[test]
    fn fixed_material_pivot_at_three_rates_and_both_sides() {
        for side in 0..2 {
            for hz in [30., 60., 120.] {
                let dt = 1. / hz;
                let heading = if side == 0 { -1.1 } else { 0.8 };
                let mut feet = planted(side, heading);
                let old = feet[side];
                let toe = old.last_tread.unwrap()[1].with_y(0.);
                let q = Quat::from_rotation_y(heading);
                let mut gaps = [0.055; 2];
                gaps[side] = 0.;
                let mut previous_heel = 0.;
                for tick in 0..(hz * 0.075) as usize {
                    let hip = old.last_ankle.unwrap()
                        + q * Vec3::new(0., 0.69, 0.415 + tick as f32 * dt * 0.55);
                    let roll = plan(&feet, gaps, hip, 0.82, SHOE, dt, |_, _| 0.).unwrap();
                    assert_eq!(roll.side, side);
                    let points = SHOE.map(|p| roll.ankle + roll.rotation * p);
                    assert!(points[1].distance(toe) < 0.00001);
                    assert!(points[0].y > previous_heel);
                    assert!(roll.supported(points[1], 0.));
                    assert!(!roll.supported(points[1] + Vec3::X * 0.002, 0.));
                    assert!(!roll.supported(points[1], 0.004));
                    previous_heel = points[0].y;
                    feet[side].last_tread = Some(points);
                    feet[side].last_ankle = Some(roll.ankle);
                    feet[side].toe_anchor = true;
                    feet[side].touchdown_xz = [toe.x, toe.z];
                }
            }
        }
    }

    #[test]
    fn rejects_crosswise_turn_double_support_stale_contact_and_bad_ground() {
        let mut feet = planted(1, 0.);
        let ankle = feet[1].last_ankle.unwrap();
        let hip = ankle + Vec3::new(0., 0.69, 0.425);
        let try_roll = |feet: &[NpcFootLock; 2], hip, gaps| {
            plan(feet, gaps, hip, 0.82, SHOE, 1. / 60., |_, _| 0.)
        };
        let gaps = [0.055, 0.];
        assert!(try_roll(&feet, hip, gaps).is_some());
        assert!(try_roll(&feet, ankle + Vec3::new(0.425, 0.69, -0.018), gaps).is_none());
        assert!(try_roll(&feet, hip + Vec3::Z * 0.10, gaps).is_none());
        assert!(try_roll(&feet, hip, [0.003, 0.]).is_none());
        assert!(try_roll(&feet, hip, [0.055, 0.004]).is_none());
        assert!(plan(&feet, gaps, hip, 0.82, SHOE, 1. / 60., |_, z| {
            if z > 1.1 { 0. } else { 0.02 }
        }).is_none());
        feet[1].awaiting_floor = true;
        assert!(try_roll(&feet, hip, gaps).is_none());
        feet[1].awaiting_floor = false;
        feet[0].phase = NpcFootPhase::Stance;
        assert!(try_roll(&feet, hip, gaps).is_none());
    }
}
