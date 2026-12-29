//! First step off a grounded indoor chair. The standing clip can request
//! two swings at once when physical speed starts ahead of shown speed.
//! Retain a confirmed shoe and steer the other into a short first step.
//! All actual contacts still come from the ordinary tread solver.

use super::{NpcFootLock, NpcFootPhase};
use glam::{Quat, Vec3};
use std::sync::OnceLock;

/// A stationary turn before seating has no seat target yet. Keep this
/// experiment separate from ordinary pivots, walking and chair departures.
pub(super) fn pivot_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("EO_CHAIR_PIVOT").as_deref() == Ok("1"))
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Pivot {
    pub old: usize,
    from: Vec3,
    goal: Vec3,
    elapsed: f32,
    duration: f32,
    sign: f32,
    airborne: bool,
    landed: bool,
}

impl Pivot {
    /// Aim the free shoe at a short, predicted stance under the turning
    /// body. The pose supplies the stance width, not the clip's swing.
    pub(super) fn start(
        feet: &[NpcFootLock; 2], root: Vec3, rotation: Quat, rest: [Vec3; 2],
        rate: f32, dt: f32, incoming: Option<usize>,
    ) -> Option<Self> {
        if !root.is_finite() || !rotation.is_finite() || !rate.is_finite()
            || !(0.001..=0.05).contains(&dt) || rate.abs() < 1.5 {
            return None;
        }
        let positions = feet.each_ref().map(|f| f.last_ankle);
        let anchors = [positions[0]?, positions[1]?].map(|p| p.with_y(0.));
        if anchors.iter().any(|p| !p.is_finite()) {
            return None;
        }
        let old = match incoming {
            Some(side) => side,
            None => match feet.each_ref().map(support) {
                [false, false] => return None,
                [true, false] => 0,
                [false, true] => 1,
                [true, true] => {
                    let drift = [0, 1].map(|i| {
                        anchors[i].distance((root + rotation * rest[i]).with_y(0.))
                    });
                    usize::from(drift[1] < drift[0])
                }
            },
        };
        let side = 1 - old;
        if feet[side].released_until_swing || feet[side].awaiting_floor
            || !feet[side].last_tread.is_some_and(|p| p.iter().all(|v| v.is_finite())) {
            return None;
        }
        let from = anchors[side];
        let duration = 0.22;
        let aim = Quat::from_rotation_y((rate * duration).clamp(-0.55, 0.55)) * rotation;
        let goal = (root + aim * rest[side]).with_y(0.);
        if !goal.is_finite() || from.distance(goal) > 0.28 || goal.distance(anchors[old]) < 0.12 {
            return None;
        }
        Some(Self {
            old, from, goal, elapsed: dt, duration, sign: rate.signum(), airborne: false, landed: false,
        })
    }

    pub(super) fn advance(mut self, feet: &[NpcFootLock; 2], rate: f32, dt: f32) -> Option<Self> {
        if self.landed || !support(&feet[self.old]) || feet[1 - self.old].phase != NpcFootPhase::Swing
            || feet[1 - self.old].released_until_swing || rate * self.sign < 1.5
            || !(0.001..=0.05).contains(&dt) {
            return None;
        }
        self.elapsed += dt;
        (self.elapsed <= self.duration + 0.10).then_some(self)
    }

    pub(super) fn target(self) -> (Vec3, f32) {
        let t = (self.elapsed / self.duration).clamp(0., 1.);
        let x = ((self.elapsed - 0.035) / (self.duration - 0.035)).clamp(0., 1.);
        (self.from.lerp(self.goal, x * x * (3. - 2. * x)), 0.14 * t * (1. - t))
    }

    pub(super) fn incoming(self) -> Option<usize> {
        self.landed.then_some(1 - self.old)
    }

    /// Record the tread solve before the common generated shoe lift. The
    /// old leg must still be planted. Time alone never changes support.
    pub(super) fn observe(&mut self, feet: &[NpcFootLock; 2], floor: f32) {
        let next = &feet[1 - self.old];
        let Some([heel, toe]) = next.last_tread else { return };
        if !support(&feet[self.old]) || !heel.is_finite() || !toe.is_finite()
            || !floor.is_finite() || next.released_until_swing {
            return;
        }
        let gap = heel.y.min(toe.y) - floor;
        self.airborne |= gap > 0.015;
        self.landed = self.airborne && self.elapsed >= 0.75 * self.duration && gap.abs() <= 0.003
            && next.lock_weight < 0.15
            && next.last_ankle.is_some_and(|a| a.with_y(0.).distance(self.goal) <= 0.025);
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Transfer {
    pub marks: [[(Vec3, f32); 2]; 2],
    step: Option<Exit>,
    waiting: f32,
    landed: bool,
    cancelled: bool,
}

impl Transfer {
    pub(super) fn new(marks: [[(Vec3, f32); 2]; 2]) -> Self {
        Self { marks, step: None, waiting: 0., landed: false, cancelled: false }
    }

    pub(super) fn cancel(&mut self) {
        self.cancelled = true;
    }

    pub(super) fn cancelled(self) -> bool {
        self.cancelled
    }

    pub(super) fn active(self) -> bool {
        self.step.is_some() && !self.landed
    }

    pub(super) fn arrival(self) -> Option<usize> {
        self.step.filter(|_| self.landed).map(|p| 1 - p.old)
    }

    pub(super) fn update(
        &mut self, feet: &[NpcFootLock; 2], hips: [Vec3; 2], lengths: [f32; 2],
        velocity: Vec3, speed: f32, dt: f32,
    ) -> Option<Exit> {
        if self.cancelled || self.landed {
            self.cancel();
            return None;
        }
        if self.step.is_none() && speed < 0.14 {
            // The final seated pose can have both walking marks clear of
            // the floor even though the rendered soles touch it. Allow the
            // first stationary solve to establish its own two contacts.
            // This grants no support, and never retries a released shoe.
            let first_idle = self.waiting == 0. && velocity.length() < 0.14
                && feet.iter().all(|f| {
                    f.phase == NpcFootPhase::Swing && f.lock_weight == 0.
                        && !f.released_until_swing && !f.awaiting_floor
                        && f.last_ankle.is_some_and(|a| a.is_finite())
                        && f.last_tread.is_some_and(|p| p.iter().all(|v| v.is_finite()))
                });
            self.waiting += dt;
            if self.waiting > 0.15 || (!first_idle && !feet.iter().all(support)) {
                self.cancel();
            }
            return None;
        }
        self.step = if let Some(step) = self.step {
            step.advance(feet, velocity, dt)
        } else {
            Exit::start(feet, hips, lengths, velocity, dt)
        };
        if self.step.is_none() {
            self.cancel();
        }
        self.step
    }

    pub(super) fn finish(&mut self, feet: &[NpcFootLock; 2], floor: f32, lift: f32) {
        if self.step.is_none() && !feet.iter().all(support) {
            self.cancel();
            return;
        }
        if let Some(step) = &mut self.step {
            let old = &feet[step.old];
            if !support(old) || !floor.is_finite() || !(0.0..=0.025).contains(&lift) {
                return;
            }
            // The full shoe envelope raises the entire pose after the tread
            // solve. Only undo that shared offset when the still-planted
            // reference shoe confirms it. A raised swing remains a swing.
            let Some([heel, toe]) = old.last_tread else { return };
            if (heel.y.min(toe.y) - floor - lift).abs() > 0.003 {
                return;
            }
            let foot = &feet[1 - step.old];
            if let Some([heel, toe]) = foot.last_tread {
                if heel.is_finite() && toe.is_finite() {
                    self.landed = step.landed(foot, heel.y.min(toe.y) - floor - lift);
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) struct Exit {
    pub old: usize,
    from: Vec3,
    goal: Vec3,
    direction: Vec3,
    elapsed: f32,
    duration: f32,
    airborne: bool,
    // The solver may temporarily mark the old plant as pending after
    // angular slew. Retry its target briefly, never assert contact.
    pending_s: f32,
}

fn support(foot: &NpcFootLock) -> bool {
    foot.phase == NpcFootPhase::Stance
        && !foot.awaiting_floor && !foot.released_until_swing
        && foot.last_ankle.is_some_and(|p| p.is_finite())
        && foot.last_tread.is_some_and(|p| p.iter().all(|v| v.is_finite()))
}

impl Exit {
    pub(super) fn start(
        feet: &[NpcFootLock; 2], hips: [Vec3; 2], lengths: [f32; 2],
        velocity: Vec3, dt: f32,
    ) -> Option<Self> {
        if !feet.iter().all(support)
            || hips.iter().any(|p| !p.is_finite())
            || lengths.iter().any(|l| !(0.4..=1.45).contains(l))
            || !(0.001..=0.05).contains(&dt)
        {
            return None;
        }
        let v = velocity.with_y(0.);
        let speed = v.length();
        if !(0.14..=0.85).contains(&speed) {
            return None;
        }
        let direction = v / speed;
        let anchors = feet.each_ref().map(|f| Vec3::new(f.anchor_xz[0], 0., f.anchor_xz[1]));
        if anchors.iter().any(|p| !p.is_finite()) {
            return None;
        }
        // The front shoe supports the body as the trailing foot passes it.
        let old = usize::from((anchors[1] - anchors[0]).dot(direction) > 0.);
        let side = 1 - old;
        let from = anchors[side];
        let goal = hips[side].with_y(0.) + direction * (0.30 * lengths[side]);
        let travel = from.distance(goal);
        if !(0.08..=0.50).contains(&travel)
            || (goal - from).dot(direction) <= 0.
            || goal.distance(anchors[old]) < 0.12
            || hips[old].with_y(0.).distance(anchors[old]) >= 0.45 * lengths[old]
        {
            return None;
        }
        Some(Self {
            old, from, goal, direction, elapsed: dt,
            duration: (0.08 + 1.5 * travel / 1.7).clamp(0.26, 0.40),
            airborne: false, pending_s: 0.,
        })
    }

    pub(super) fn advance(
        mut self, feet: &[NpcFootLock; 2], velocity: Vec3, dt: f32,
    ) -> Option<Self> {
        let side = 1 - self.old;
        let v = velocity.with_y(0.);
        let old = &feet[self.old];
        if old.phase != NpcFootPhase::Stance || old.released_until_swing
            || feet[side].phase != NpcFootPhase::Swing
            || feet[side].released_until_swing
            || !(0.001..=0.05).contains(&dt)
            || !(0.14..=0.85).contains(&v.length())
            || v.normalize().dot(self.direction) < 0.90
        {
            return None;
        }
        if old.awaiting_floor {
            let [heel, toe] = old.last_tread?;
            let ankle = old.last_ankle?;
            if !heel.is_finite() || !toe.is_finite() || !ankle.is_finite() {
                return None;
            }
            // Preserve the original request only while the foot remains
            // close to its old anchor. Never relabel a release as a plant.
            let anchor = Vec3::new(old.anchor_xz[0], 0., old.anchor_xz[1]);
            self.pending_s += dt;
            if !anchor.is_finite() || self.pending_s > 0.05 || ankle.with_y(0.).distance(anchor) > 0.015 {
                return None;
            }
        } else if !support(old) {
            return None;
        } else {
            self.pending_s = 0.;
        }
        self.elapsed += dt;
        (self.elapsed <= self.duration + 0.10).then_some(self)
    }

    pub(super) fn target(self) -> (Vec3, f32) {
        // Leave a short unloading interval before horizontal travel. The
        // ordinary near-floor and angular limits remain in force.
        let t = (self.elapsed / self.duration).clamp(0., 1.);
        let x = ((self.elapsed - 0.04) / (self.duration - 0.04)).clamp(0., 1.);
        (self.from.lerp(self.goal, x * x * (3. - 2. * x)), 0.16 * t * (1. - t))
    }

    /// The incoming foot has to leave the ground and then return to its
    /// landing. A clock, by itself, is never evidence of a new plant.
    pub(super) fn landed(&mut self, foot: &NpcFootLock, gap: f32) -> bool {
        self.airborne |= gap > 0.015;
        self.airborne && self.elapsed >= self.duration * 0.75 && gap.abs() <= 0.003
            && foot.lock_weight < 0.15
            && foot.last_ankle.is_some_and(|a| a.with_y(0.).distance(self.goal) <= 0.025)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pair() -> [NpcFootLock; 2] {
        [Vec3::new(-0.09, 0., 0.04), Vec3::new(0.12, 0., 0.10)].map(|p| NpcFootLock {
            phase: NpcFootPhase::Stance, anchor_xz: [p.x, p.z], lock_weight: 1.,
            last_ankle: Some(p + Vec3::Y * 0.085), last_tread: Some([p, p + Vec3::Z * 0.20]),
            ..Default::default()
        })
    }

    fn start(feet: &[NpcFootLock; 2], dt: f32) -> Option<Exit> {
        Exit::start(feet, [Vec3::new(-0.09, 0.8, 0.), Vec3::new(0.09, 0.8, 0.)],
                    [0.8; 2], Vec3::Z * 0.5, dt)
    }

    #[test]
    fn pivot_uses_observed_footfall_in_both_turn_directions() {
        for dt in [1. / 30., 1. / 60., 1. / 90.] {
            for rate in [-2.6, 2.6] {
                let mut feet = pair();
                let rest = [Vec3::new(-0.09, 0.085, 0.), Vec3::new(0.12, 0.085, 0.)];
                let mut p = Pivot::start(&feet, Vec3::ZERO, Quat::IDENTITY, rest, rate, dt, None).unwrap();
                let side = 1 - p.old;
                assert_eq!(p.target().0, p.from);
                feet[side].phase = NpcFootPhase::Swing;
                feet[side].lock_weight = 0.;
                while p.elapsed < p.duration {
                    p.observe(&feet, 0.);
                    assert_eq!(p.incoming(), None);
                    p = p.advance(&feet, rate, dt).unwrap();
                }
                feet[side].last_ankle = Some(p.goal + Vec3::Y * 0.085);
                p.observe(&feet, 0.);
                assert_eq!(p.incoming(), None);
                feet[side].last_tread = Some([p.goal + Vec3::Y * 0.02; 2]);
                p.observe(&feet, 0.);
                assert_eq!(p.incoming(), None);
                feet[side].last_tread = Some([p.goal + Vec3::Y * 0.001; 2]);
                feet[p.old].awaiting_floor = true;
                p.observe(&feet, 0.);
                assert_eq!(p.incoming(), None);
                feet[p.old].awaiting_floor = false;
                p.observe(&feet, 0.);
                assert_eq!(p.incoming(), Some(side));
                assert!(p.advance(&feet, rate, dt).is_none());
            }
        }
    }

    #[test]
    fn pivot_rejects_reversed_turn_and_released_plant() {
        let mut feet = pair();
        let dt = 1. / 60.;
        let rest = [Vec3::new(-0.09, 0.085, 0.), Vec3::new(0.12, 0.085, 0.)];
        let p = Pivot::start(&feet, Vec3::ZERO, Quat::IDENTITY, rest, 2.6, dt, None).unwrap();
        feet[1 - p.old].phase = NpcFootPhase::Swing;
        assert!(p.advance(&feet, -2.6, dt).is_none());
        feet[p.old].released_until_swing = true;
        assert!(p.advance(&feet, 2.6, dt).is_none());
        assert!(Pivot::start(&feet, Vec3::ZERO, Quat::IDENTITY, rest, 2.6, dt, None).is_none());
    }

    #[test]
    fn retains_front_shoe_until_an_observed_landing() {
        for dt in [1. / 30., 1. / 60., 1. / 90.] {
            let mut feet = pair();
            let mut step = start(&feet, dt).unwrap();
            assert_eq!(step.old, 1);
            assert_eq!(step.target().0, step.from);
            feet[0].phase = NpcFootPhase::Swing;
            feet[0].lock_weight = 0.;
            while step.elapsed < step.duration {
                assert!(!step.landed(&feet[0], 0.04));
                step = step.advance(&feet, Vec3::Z * 0.5, dt).unwrap();
            }
            assert!(!step.landed(&feet[0], 0.));
            feet[0].last_ankle = Some(step.goal + Vec3::Y * 0.085);
            assert!(!step.landed(&feet[0], 0.016));
            assert!(step.landed(&feet[0], 0.002));
        }
    }

    #[test]
    fn refuses_stale_or_unconfirmed_shoes_and_aborts_on_a_turn() {
        let mut feet = pair();
        let dt = 1. / 60.;
        let step = start(&feet, dt).unwrap();
        feet[0].phase = NpcFootPhase::Swing;
        assert!(step.advance(&feet, Vec3::X * 0.5, dt).is_none());
        feet[1].released_until_swing = true;
        assert!(step.advance(&feet, Vec3::Z * 0.5, dt).is_none());
        feet = pair();
        feet[0].awaiting_floor = true;
        assert!(start(&feet, dt).is_none());
        assert!(start(&pair(), f32::NAN).is_none());
    }

    #[test]
    fn pending_stance_retries_a_target_without_manufacturing_contact() {
        let mut feet = pair();
        let dt = 1. / 60.;
        let step = start(&feet, dt).unwrap();
        let velocity = Vec3::Z * 0.5;
        feet[0].phase = NpcFootPhase::Swing;
        feet[1].awaiting_floor = true;
        let retry = step.advance(&feet, velocity, dt).unwrap();
        assert!(feet[1].awaiting_floor);
        assert!(retry.advance(&feet, velocity, 0.04).is_none());
        feet[1].released_until_swing = true;
        assert!(retry.advance(&feet, velocity, dt).is_none());
        feet[1].released_until_swing = false;
        feet[1].last_ankle = Some(Vec3::X * 0.50);
        assert!(retry.advance(&feet, velocity, dt).is_none());
    }

    #[test]
    fn stationary_release_waits_for_one_confirmed_pair_before_departure() {
        let mut feet = pair();
        for f in &mut feet {
            f.phase = NpcFootPhase::Swing;
            f.lock_weight = 0.;
            f.last_tread = f.last_tread.map(|p| p.map(|v| v + Vec3::Y * 0.018));
        }
        let hips = [Vec3::new(-0.09, 0.8, 0.), Vec3::new(0.09, 0.8, 0.)];
        let dt = 1. / 60.;
        let mut exit = Transfer::new([[(Vec3::ZERO, 0.); 2]; 2]);
        assert!(exit.update(&feet, hips, [0.8; 2], Vec3::ZERO, 0., dt).is_none());
        assert!(!exit.cancelled());
        let mut unsupported = exit;
        unsupported.finish(&feet, 0., 0.);
        assert!(unsupported.cancelled());
        let mut premature = exit;
        assert!(premature.update(&feet, hips, [0.8; 2], Vec3::Z * 0.5, 0.5, dt).is_none());
        assert!(premature.cancelled());

        let settled = pair();
        exit.finish(&settled, 0., 0.);
        assert!(exit.update(&settled, hips, [0.8; 2], Vec3::Z * 0.5, 0.5, dt).is_some());
    }

    #[test]
    fn shared_shoe_lift_does_not_hide_a_measured_landing() {
        let mut feet = pair();
        let dt = 1. / 60.;
        let mut step = start(&feet, dt).unwrap();
        feet[0].phase = NpcFootPhase::Swing;
        feet[0].lock_weight = 0.;
        assert!(!step.landed(&feet[0], 0.04));
        while step.elapsed < step.duration {
            step = step.advance(&feet, Vec3::Z * 0.5, dt).unwrap();
        }
        let mut exit = Transfer::new([[(Vec3::ZERO, 0.); 2]; 2]);
        exit.step = Some(step);
        let lift = 0.0186;
        feet[0].last_ankle = Some(step.goal + Vec3::Y * 0.085);
        feet[0].last_tread = Some([step.goal + Vec3::Y * lift; 2]);
        feet[1].last_tread = Some([Vec3::Y * lift; 2]);
        exit.finish(&feet, 0., 0.);
        assert_eq!(exit.arrival(), None);
        feet[1].awaiting_floor = true;
        exit.finish(&feet, 0., lift);
        assert_eq!(exit.arrival(), None);
        feet[1].awaiting_floor = false;
        feet[0].last_tread = Some([step.goal + Vec3::Y * (lift + 0.007); 2]);
        exit.finish(&feet, 0., lift);
        assert_eq!(exit.arrival(), None);
        feet[0].last_tread = Some([step.goal + Vec3::Y * (lift + 0.0003); 2]);
        exit.finish(&feet, 0., lift);
        assert_eq!(exit.arrival(), Some(0));
    }

    #[test]
    fn fixed_chair_transfer_waits_for_motion_and_ends_after_one_measured_step() {
        let mut feet = pair();
        let dt = 1. / 60.;
        let mut exit = Transfer::new([[(Vec3::ZERO, 0.); 2]; 2]);
        let hips = [Vec3::new(-0.09, 0.8, 0.), Vec3::new(0.09, 0.8, 0.)];
        let lengths = [0.8; 2];
        assert!(exit.update(&feet, hips, lengths, Vec3::ZERO, 0., dt).is_none());
        assert!(!exit.cancelled());
        let velocity = Vec3::Z * 0.5;
        let step = exit.update(&feet, hips, lengths, velocity, 0.5, dt).unwrap();
        assert_eq!(step.old, 1);
        feet[0].phase = NpcFootPhase::Swing;
        feet[0].lock_weight = 0.;
        feet[0].last_tread = Some([Vec3::Y * 0.04; 2]);
        exit.finish(&feet, 0., 0.);
        for _ in 0..15 {
            assert!(exit.update(&feet, hips, lengths, velocity, 0.5, dt).is_some());
        }
        assert_eq!(exit.arrival(), None);
        feet[0].last_ankle = Some(step.goal + Vec3::Y * 0.085);
        feet[0].last_tread = Some([step.goal, step.goal + Vec3::Z * 0.20]);
        exit.finish(&feet, 0., 0.);
        assert_eq!(exit.arrival(), Some(0));
        assert!(exit.update(&feet, hips, lengths, velocity, 0.5, dt).is_none());
        assert!(exit.cancelled());
    }
}
