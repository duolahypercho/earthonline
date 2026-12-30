//! A short, optional acknowledgment of an interrupted walk. A navigator's
//! Yield alone can mean an obstacle or an unseen body. Its caller must supply
//! the actual person from the local sweep and a fresh, unobstructed face cue.
//! This path never opens a conversation or changes motion, memory or intent.

use super::{
    Change, Locomotion,
    mesh::Point,
    perception::{Cue, Kind},
};
use crate::social::in_vision_cone;

const CLOSE_M: f64 = 1.45;
const RELEASE_M: f64 = 2.15;
// Yield is emitted at the stop, after the walker's braking interval.
const APPROACH_S: f64 = 0.8;
const COOLDOWN_S: f64 = 60.;
const CLEARANCE_S: f64 = 1.2;

#[derive(Clone, Copy, Debug)]
pub struct Peer {
    pub pose: Locomotion,
    pub face: Cue,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Remark {
    pub listener: u64,
    pub aim: Point,
    pub text: &'static str,
}

#[derive(Clone, Copy, Debug)]
struct Sample {
    id: u64,
    pos: Point,
    peer_pos: Point,
    distance: f64,
    speed: f64,
}

/// Measure a sidestep against the original line of travel. A turn by the
/// observer or a step directly backwards does not count as moving aside.
struct Approach {
    remaining: f64,
    axis: [f64; 2],
    origin: Point,
    peer_start: Point,
    waiting: bool,
}

impl Approach {
    fn lateral(&self, pos: Point) -> f64 {
        (pos[0] - self.origin[0]) * self.axis[1] - (pos[2] - self.origin[2]) * self.axis[0]
    }

    fn gained_space(&self, pos: Point) -> f64 {
        self.lateral(pos).abs() - self.lateral(self.peer_start).abs()
    }
}

/// One per walker. Feed consecutive post-motion ticks, including the approach.
/// Use the same stable person IDs as the perception cues. Supply None when
/// sight, identity or the cause of a yield is uncertain. Set engaged if either
/// participant is occupied, including a pending greeting or a passage request.
pub struct Courtesy {
    walker: u64,
    prior: Option<Sample>,
    approach: Option<Approach>,
    cooldown: f64,
    acknowledged: Option<u64>,
}

impl Courtesy {
    pub fn new(walker: u64) -> Self {
        Self { walker, prior: None, approach: None, cooldown: 0., acknowledged: None }
    }

    pub fn step(
        &mut self,
        dt: f64,
        pose: Locomotion,
        peer: Option<Peer>,
        changes: &[Change],
        engaged: bool,
    ) -> Option<Remark> {
        let prior = self.prior.take();
        let mut approach = self.approach.take();
        if !(0. < dt && dt <= 0.1) {
            return None;
        }
        self.cooldown = (self.cooldown - dt).max(0.);
        if let Some(a) = &mut approach {
            a.remaining -= dt;
            if a.remaining <= 0. {
                approach = None;
            }
        }
        let Some(Peer { pose: other, face }) = peer else {
            return None;
        };
        let flat = |p: Point| [p[0], p[2]];
        let range = |a: Point, b: Point| (a[0] - b[0]).hypot(a[2] - b[2]);
        let distance = range(pose.pos, other.pos);
        if distance > RELEASE_M && self.acknowledged == Some(face.id) {
            self.acknowledged = None;
        }
        if engaged || face.id == self.walker || face.kind != Kind::Person
            || !pose.pos.into_iter().chain(other.pos).chain(face.at).all(f64::is_finite)
            || !(0.35..=RELEASE_M).contains(&distance)
            || (pose.pos[1] - other.pos[1]).abs() > 0.45
            || range(face.at, other.pos) > 0.45
            || !(0.8..=2.5).contains(&(face.at[1] - other.pos[1]))
            || !in_vision_cone(flat(pose.pos), pose.yaw, flat(other.pos))
            || !in_vision_cone(flat(other.pos), other.yaw, flat(pose.pos))
            || !(0.0..=3.4).contains(&pose.speed)
            || !(0.0..=3.4).contains(&other.speed)
        {
            return None;
        }
        self.prior = Some(Sample {
            id: face.id, pos: pose.pos, peer_pos: other.pos, distance, speed: pose.speed,
        });
        let Some(last) = prior.filter(|s| s.id == face.id) else {
            return None;
        };
        // Require witnessed closing motion by the walker, not merely a nearby
        // pedestrian or a nonzero speed on a blocked or stationary pose.
        let moved = range(last.pos, pose.pos);
        let closing = last.distance - distance;
        if moved > 3.5 * dt || range(last.peer_pos, other.pos) > 3.5 * dt
            || changes.iter().any(|c| matches!(c, Change::Unreachable | Change::Denied
                | Change::LostSurface | Change::ClearedSwing(_) | Change::Avoid(_)))
        {
            return None;
        }
        if let Some(a) = &approach && a.waiting {
            if changes.contains(&Change::Resume) {
                let forward = (pose.pos[0] - last.pos[0]) * a.axis[0]
                    + (pose.pos[2] - last.pos[2]) * a.axis[1];
                return (pose.speed > 0. && forward > 0. && distance <= CLOSE_M
                    && a.gained_space(other.pos) >= 0.24)
                    .then_some(Remark { listener: face.id, aim: face.at, text: "Thanks." });
            }
            if pose.speed == 0. && !changes.contains(&Change::Yield) {
                self.approach = approach;
            }
            return None;
        }
        if closing < -0.1 * dt && !approach.as_ref().is_some_and(|a| a.gained_space(other.pos) > 0.08) {
            return None;
        }
        if last.speed >= 0.2 && moved > 0.1 * dt && closing > 0.1 * dt {
            let a = approach.get_or_insert_with(|| Approach {
                remaining: APPROACH_S,
                axis: [pose.yaw.sin(), pose.yaw.cos()],
                origin: last.pos,
                peer_start: last.peer_pos,
                waiting: false,
            });
            a.remaining = APPROACH_S;
        }
        if !changes.contains(&Change::Yield) {
            self.approach = approach;
            return None;
        }
        let mut a = approach?;
        if pose.speed != 0. || distance > CLOSE_M
            || self.cooldown > 0. || self.acknowledged == Some(face.id)
        {
            return None;
        }
        self.cooldown = COOLDOWN_S;
        self.acknowledged = Some(face.id);
        // Someone already clearing the path needs no request. Save at most
        // one acknowledgment for an actual forward step, never a promise.
        if a.gained_space(other.pos) > 0.08 {
            a.waiting = true;
            a.remaining = CLEARANCE_S;
            self.approach = Some(a);
            return None;
        }
        let text = if other.speed > 0.2 { "Sorry." } else { "Excuse me." };
        Some(Remark { listener: face.id, aim: face.at, text })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    const STEP: f64 = 1. / 60.;

    fn walker(z: f64, speed: f64) -> Locomotion {
        Locomotion { pos: [0., 0., z], yaw: 0., speed, gait: 0. }
    }

    fn peer(id: u64) -> Peer {
        Peer {
            pose: Locomotion { yaw: PI, ..walker(1., 0.) },
            face: Cue { id, at: [0., 1.6, 1.], kind: Kind::Person },
        }
    }

    fn approach(state: &mut Courtesy, other: Peer) {
        for i in 0..=6 {
            let pose = walker(-0.1 + i as f64 * STEP, 1.);
            assert_eq!(state.step(STEP, pose, Some(other), &[], false), None);
        }
    }

    fn stop(state: &mut Courtesy, other: Peer, engaged: bool) -> Option<Remark> {
        state.step(STEP, walker(0., 0.), Some(other), &[Change::Yield], engaged)
    }

    #[test]
    fn a_braked_approach_acknowledges_only_the_observed_blocker() {
        let mut state = Courtesy::new(8);
        let other = peer(9);
        approach(&mut state, other);
        assert_eq!(stop(&mut state, other, false),
            Some(Remark { listener: 9, aim: other.face.at, text: "Excuse me." }));
        assert_eq!(stop(&mut state, other, false), None);
        approach(&mut state, peer(10));
        assert_eq!(stop(&mut state, peer(10), false), None);
        for _ in 0..601 {
            state.step(0.1, walker(0., 0.), None, &[], false);
        }
        approach(&mut state, other);
        assert_eq!(stop(&mut state, other, false), None);
        state.step(STEP, walker(-2., 0.), Some(other), &[], false);
        approach(&mut state, other);
        assert!(stop(&mut state, other, false).is_some());
    }

    #[test]
    fn closing_evidence_survives_braking_at_different_fixed_rates() {
        for hz in [30, 60, 120] {
            let dt = 1. / hz as f64;
            let mut state = Courtesy::new(8);
            let mut other = peer(9);
            other.pose.speed = 0.5;
            for tick in 0..hz / 2 {
                let t = tick as f64 * dt;
                let speed = (1. - 4. * t).max(0.);
                let position = -0.125 * speed * speed;
                other.pose.pos[2] = 1.25 - 0.5 * t;
                other.face.at[2] = other.pose.pos[2];
                assert_eq!(state.step(dt, walker(position, speed), Some(other), &[], false), None);
            }
            let remark = state.step(dt, walker(0., 0.), Some(other), &[Change::Yield], false);
            assert_eq!(remark.unwrap().text, "Sorry.");
        }
    }

    #[test]
    fn a_receding_peer_or_a_discontinuous_track_cannot_reuse_a_closing_sample() {
        for gap in [0.02, 0.2] {
            let mut state = Courtesy::new(8);
            let mut other = peer(9);
            approach(&mut state, other);
            other.pose.pos[2] += gap;
            other.face.at[2] += gap;
            assert_eq!(stop(&mut state, other, false), None);
        }
    }

    #[test]
    fn a_person_already_stepping_aside_gets_one_thanks_only_after_resume() {
        let mut state = Courtesy::new(8);
        let mut other = peer(9);
        for i in 0..=6 {
            let x = f64::from(i) * 0.02;
            other.pose.pos[0] = x;
            other.face.at[0] = x;
            other.pose.speed = 1.2;
            assert_eq!(state.step(STEP, walker(-0.1 + f64::from(i) * STEP, 1.),
                                  Some(other), &[], false), None);
        }
        assert_eq!(stop(&mut state, other, false), None);
        for i in 7..=15 {
            let x = f64::from(i) * 0.02;
            other.pose.pos[0] = x;
            other.face.at[0] = x;
            assert_eq!(state.step(STEP, walker(0., 0.), Some(other), &[], false), None);
        }
        let resume = [Change::Resume];
        assert_eq!(
            state.step(STEP, walker(0.005, 0.3), Some(other), &resume, false),
            Some(Remark { listener: 9, aim: other.face.at, text: "Thanks." }),
        );
        assert_eq!(state.step(STEP, walker(0.01, 0.3), Some(other), &resume, false), None);
    }

    #[test]
    fn interrupted_or_unconfirmed_clearance_never_gets_a_delayed_reply() {
        for interruption in 0..6 {
            let mut state = Courtesy::new(8);
            let mut other = peer(9);
            approach(&mut state, other);
            for i in 1..=5 {
                other.pose.pos[0] = f64::from(i) * 0.02;
                other.face.at[0] = other.pose.pos[0];
                state.step(STEP, walker(0., 0.), Some(other), &[], false);
            }
            assert_eq!(stop(&mut state, other, false), None);
            for i in 6..=15 {
                other.pose.pos[0] = f64::from(i) * 0.02;
                other.face.at[0] = other.pose.pos[0];
                let mut seen = other;
                if interruption == 1 && i == 8 { seen.face.id = 10; }
                let visible = !(interruption == 0 && i == 8);
                let engaged = interruption == 2 && i == 8;
                let changes = if interruption == 3 && i == 8 { &[Change::ClearedSwing(1)][..] } else { &[] };
                assert_eq!(state.step(STEP, walker(0., 0.), visible.then_some(seen), changes, engaged), None);
            }
            if interruption == 4 {
                for _ in 0..80 {
                    assert_eq!(state.step(STEP, walker(0., 0.), Some(other), &[], false), None);
                }
            }
            let pose = if interruption == 5 { walker(0., 0.) } else { walker(0.005, 0.3) };
            assert_eq!(state.step(STEP, pose, Some(other), &[Change::Resume], false), None);
        }
    }

    #[test]
    fn no_live_exchange_or_ambiguous_stop_is_interrupted() {
        let other = peer(9);
        let mut state = Courtesy::new(8);
        approach(&mut state, other);
        assert_eq!(stop(&mut state, other, true), None);
        assert_eq!(stop(&mut state, other, false), None);
        approach(&mut state, other);
        assert_eq!(stop(&mut state, peer(10), false), None);
        approach(&mut state, other);
        assert_eq!(state.step(STEP, walker(0., 0.), None, &[Change::Yield], false), None);
        assert_eq!(stop(&mut state, other, false), None);
        approach(&mut state, other);
        assert_eq!(state.step(STEP, walker(0., 0.), Some(other), &[Change::Avoid(9)], false), None);
    }

    #[test]
    fn stationary_back_turned_or_distant_people_do_not_trigger_speech() {
        let mut state = Courtesy::new(8);
        let other = peer(9);
        state.step(STEP, walker(0., 1.), Some(other), &[], false);
        assert_eq!(stop(&mut state, other, false), None);
        for invalid in [
            Peer { pose: walker(1., 0.), ..other },
            Peer { face: Cue { kind: Kind::Obstacle, ..other.face }, ..other },
            Peer { face: Cue { at: [2., 1.6, 1.], ..other.face }, ..other },
            Peer { pose: Locomotion { pos: [0., 3., 1.], ..other.pose }, ..other },
            Peer { pose: Locomotion { pos: [0., 0., 1.8], ..other.pose },
                   face: Cue { at: [0., 1.6, 1.8], ..other.face } },
            peer(8),
        ] {
            approach(&mut state, invalid);
            assert_eq!(stop(&mut state, invalid, false), None);
        }
        approach(&mut state, other);
        for _ in 0..60 {
            state.step(STEP, walker(0., 0.), Some(other), &[], false);
        }
        assert_eq!(stop(&mut state, other, false), None);
    }
}
