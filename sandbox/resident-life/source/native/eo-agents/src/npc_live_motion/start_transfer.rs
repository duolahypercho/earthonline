//! Opt-in fitted departure, before the stance loop in npc_live_motion.rs.
//! Double support can end between samples: the standing gate opens after both
//! nominal ankles already lifted. Depart on one confirmed support, with a
//! small first step. Never acquire a new lock from a predicted ankle height.
//!
//! Add a separate Option<Start> to state, reset like approach. Call update
//! only for fitted_transfer + rich interaction, ordinary walking, no snap,
//! no active action/step/seat, |yaw_rate| < 0.55, no existing arrival/forecast.
//! Clear on any failed gate. Pass previous skinned gaps, intrinsic_lift * scale,
//! current world hips, leg lengths in metres and (world_pos-last_world_pos)/dt.
//! Start owns the choice of side ahead of prefer. For ready() select the new
//! side as arrived for one frame, then clear. Otherwise prefer old, and treat
//! the other side as landing at horizontal() with swing_clearance = gap().
//! Do this before the existing travel, reach, slew and full-sole checks. Keep
//! the old anchor and cancel the plan whenever the stance guards release it.
//! Do not use independent swing lift, matched anchors or a second support.

use super::{NpcFootLock, NpcFootPhase};
use glam::Vec3;

#[derive(Clone, Copy, Debug)]
pub(super) struct Start {
    pub old: usize,
    from: Vec3,
    target: Vec3,
    direction: Vec3,
    elapsed: f32,
    duration: f32,
    airborne: bool,
    ready: bool,
}

impl Start {
    pub(super) fn ready(self) -> bool {
        self.ready
    }

    pub(super) fn horizontal(self) -> Vec3 {
        // Let the shoe unload before moving, then ease into the landing.
        let t = ((self.elapsed - 0.04) / (self.duration - 0.04)).clamp(0., 1.);
        self.from.lerp(self.target, t * t * (3. - 2. * t))
    }

    pub(super) fn gap(self) -> f32 {
        let t = (self.elapsed / self.duration).clamp(0., 1.);
        0.22 * t * (1. - t)
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn update(
    previous: Option<Start>,
    feet: &[NpcFootLock; 2],
    gaps: [f32; 2],
    lift: [f32; 2],
    hips: [Vec3; 2],
    lengths: [f32; 2],
    velocity: Vec3,
    dt: f32,
) -> Option<Start> {
    let v = velocity.with_y(0.);
    let speed = v.length();
    if !(0.001..=0.05).contains(&dt)
        || !(0.14..=1.5).contains(&speed)
        || lengths.iter().any(|l| !(0.4..1.45).contains(l))
        || hips.iter().any(|p| !p.is_finite())
        || gaps.iter().any(|g| !(-0.003..=0.25).contains(g))
    {
        return None;
    }
    let direction = v / speed;
    let anchor = |i: usize| {
        let [x, z] = feet[i].anchor_xz;
        Vec3::new(x, 0., z)
    };
    let reach = |i: usize| hips[i].with_y(0.).distance(anchor(i));
    let support = |i: usize| {
        let f = &feet[i];
        f.phase == NpcFootPhase::Stance
            && !f.awaiting_floor
            && !f.released_until_swing
            && gaps[i].abs() <= 0.003
            && reach(i) <= 0.49 * lengths[i]
            && f.last_ankle.is_some_and(|a| a.with_y(0.).distance(anchor(i)) <= 0.003)
    };

    if let Some(mut p) = previous {
        let next = 1 - p.old;
        if p.ready
            || !support(p.old)
            || feet[next].phase != NpcFootPhase::Swing
            || feet[next].released_until_swing
            || direction.dot(p.direction) < 0.90
            || hips[next].with_y(0.).distance(p.target) > 0.49 * lengths[next]
        {
            return None;
        }
        let ankle = feet[next].last_ankle?.with_y(0.);
        if !ankle.is_finite() {
            return None;
        }
        p.airborne |= gaps[next] > 0.015;
        p.ready = p.airborne
            && p.elapsed >= p.duration * 0.75
            && gaps[next].abs() <= 0.003
            && ankle.distance(p.target) <= 0.025;
        p.elapsed += dt;
        return (p.ready || p.elapsed <= p.duration + 0.08).then_some(p);
    }

    // Only a departure across the standing boundary with two genuine
    // supports and two high clip requests. Leave mid-stride losses alone.
    if speed > 0.38
        || !support(0)
        || !support(1)
        || lift.iter().any(|h| !(0.015..=0.20).contains(h))
    {
        return None;
    }
    let score = |i: usize| reach(i) + lift[i] + gaps[i].abs();
    let old = usize::from(score(1) < score(0));
    let next = 1 - old;
    let from = anchor(next);
    let target = hips[next].with_y(0.) + direction * (0.37 * lengths[next]);
    let travel = target.distance(from);
    if !(0.08..=0.80).contains(&travel)
        || (target - from).dot(direction) <= 0.
        || target.distance(anchor(old)) < 0.12
    {
        return None;
    }
    // Bound the eased horizontal speed and give the shoe time to clear
    // the floor. The landing still depends on the measured sole above.
    let duration = (0.04 + 1.5 * travel / 3.4).clamp(0.26, 0.40);
    Some(Start {
        old,
        from,
        target,
        direction,
        elapsed: dt,
        duration,
        airborne: false,
        ready: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn departure() -> ([NpcFootLock; 2], [Vec3; 2]) {
        let ankles = [
            Vec3::new(-0.19567, 0.0813, 0.48872),
            Vec3::new(0.00123, 0.0785, 0.21552),
        ];
        let feet = ankles.map(|a| NpcFootLock {
            phase: NpcFootPhase::Stance,
            anchor_xz: [a.x, a.z],
            last_ankle: Some(a),
            lock_weight: 1.,
            ..Default::default()
        });
        let hips = [
            Vec3::new(-0.14598, 0.864, 0.25339),
            Vec3::new(0.03357, 0.860, 0.29719),
        ];
        (feet, hips)
    }

    const V: Vec3 = Vec3::new(0.041, 0., -0.17);

    fn first(feet: &[NpcFootLock; 2], hips: [Vec3; 2], dt: f32) -> Option<Start> {
        update(None, feet, [0.0027, 0.], [0.107, 0.055], hips, [0.82; 2], V, dt)
    }

    #[test]
    fn departure_keeps_the_reachable_shoe_until_a_real_landing() {
        for hz in [30., 60., 120.] {
            let dt = 1. / hz;
            let (mut feet, hips) = departure();
            let mut p = first(&feet, hips, dt).unwrap();
            assert_eq!(p.old, 1);
            assert!(!p.ready());
            assert_eq!(p.horizontal(), feet[0].last_ankle.unwrap().with_y(0.));
            feet[0].phase = NpcFootPhase::Swing;
            while p.elapsed < p.duration {
                let previous = p.horizontal();
                feet[0].last_ankle = Some(previous.with_y(0.13));
                let gap = p.gap().max(0.016);
                p = update(Some(p), &feet, [gap, 0.], [0.1; 2], hips, [0.82; 2], V, dt).unwrap();
                assert!(!p.ready());
                assert!(p.horizontal().distance(previous) <= 3.4 * dt + 0.0001);
            }
            let check = |feet: &[NpcFootLock; 2], gap| {
                update(Some(p), feet, [gap, 0.], [0.1; 2], hips, [0.82; 2], V, dt)
            };
            assert!(!check(&feet, 0.004).unwrap().ready());
            feet[0].last_ankle = Some(p.target + Vec3::X * 0.030);
            assert!(!check(&feet, 0.).unwrap().ready());
            feet[0].last_ankle = Some(p.target.with_y(0.078));
            assert!(check(&feet, 0.002).unwrap().ready());
            feet[1].awaiting_floor = true;
            assert!(check(&feet, 0.).is_none());
        }
    }

    #[test]
    fn departure_rejects_stale_unreachable_and_single_support() {
        let (mut feet, hips) = departure();
        let dt = 1. / 60.;
        assert!(first(&feet, hips, dt).is_some());
        feet[1].awaiting_floor = true;
        assert!(first(&feet, hips, dt).is_none());
        feet[1].awaiting_floor = false;
        feet[0].phase = NpcFootPhase::Swing;
        assert!(first(&feet, hips, dt).is_none());
        feet[0].phase = NpcFootPhase::Stance;
        let mut distant = hips;
        distant[1].z += 0.5;
        assert!(first(&feet, distant, dt).is_none());
        assert!(update(None, &feet, [0.; 2], [0.1; 2], hips, [0.82; 2], Vec3::ZERO, dt).is_none());
        assert!(update(None, &feet, [0.; 2], [0.1; 2], hips, [0.82; 2], -V, dt).is_none());
    }
}
