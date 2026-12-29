//! Predict the end of single support from the planted ankle, loaded hip and
//! measured velocity. A turn can outpace the nominal contact in a blended
//! clip. Steer the other leg towards its landing while there is still time.
//! This intent is never an anchor. Only a measured landing can own weight.
use super::{NpcFootLock, NpcFootPhase};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub(super) struct Approach {
    pub old: usize,
    start: Vec3,
    target: Vec3,
    duration: f32,
    elapsed: f32,
    height: f32,
    settled: bool,
}

impl Approach {
    pub(super) fn advance(mut self, dt: f32) -> Option<Self> {
        self.elapsed += dt;
        (self.elapsed <= self.duration + 0.10 && !self.settled).then_some(self)
    }

    fn progress(self) -> f32 {
        let t = (self.elapsed / self.duration).clamp(0., 1.);
        t * t * (3.0 - 2.0 * t)
    }

    pub(super) fn horizontal(self) -> Vec3 {
        self.start.lerp(self.target, self.progress()).with_y(0.)
    }

    pub(super) fn gap(self) -> f32 {
        self.height * (1. - self.progress())
    }

    pub(super) fn landed(mut self, actual_gap: f32) -> Self {
        self.settled = actual_gap.is_finite() && actual_gap.abs() <= 0.003;
        self
    }

    pub(super) fn ready(self) -> bool {
        self.settled
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn forecast(
    feet: &[NpcFootLock; 2],
    positions: [Vec3; 2],
    lengths: [f32; 2],
    gaps: [f32; 2],
    root: Vec3,
    velocity: Vec3,
    yaw_rate: f32,
    dt: f32,
) -> Option<Approach> {
    let old = match feet.each_ref().map(|f| f.phase == NpcFootPhase::Stance) {
        [true, false] => 0,
        [false, true] => 1,
        _ => return None,
    };
    let other = 1 - old;
    let loaded = &feet[old];
    let flight = &feet[other];
    let ankle = flight.last_ankle?;
    let leg = lengths[old];
    let v = velocity.with_y(0.);
    if loaded.awaiting_floor
        || loaded.released_until_swing
        || !(-0.003..=0.015).contains(&gaps[old])
        || !(0.030..=0.32).contains(&gaps[other])
        || !(0.42..2.6).contains(&v.length())
        || !(0.4..1.45).contains(&leg)
        || !ankle.is_finite()
        || !yaw_rate.is_finite()
        || yaw_rate.abs() < 0.8
    {
        return None;
    }
    let origin = root.with_y(0.);
    let anchor = Vec3::new(loaded.anchor_xz[0], 0., loaded.anchor_xz[1]);
    let hip = (positions[old] - root).with_y(0.);
    let away = origin + hip - anchor;
    let look = |t: f32, offset: Vec3| {
        origin + v * t + Quat::from_rotation_y((yaw_rate * t).clamp(-0.65, 0.65)) * offset
    };
    let radius = leg * 0.46;
    let horizon = 0.18;
    if away.dot(v + Vec3::Y.cross(hip) * yaw_rate) <= 0.
        || away.length() > leg * 0.52
        || look(horizon, hip).distance(anchor) < radius
    {
        return None;
    }
    let (mut a, mut b) = (0., horizon);
    for _ in 0..7 {
        let m = (a + b) * 0.5;
        if look(m, hip).distance(anchor) < radius {
            a = m;
        } else {
            b = m;
        }
    }
    // Avoid recruiting the same shoe as it pushes off. No reachable
    // landing if the foot cannot arrive within the existing travel bound.
    let duration = (b + dt).max(0.06);
    let bias = v * 0.080;
    let target = look(b, (positions[other] - root).with_y(0.)) + bias;
    if !target.is_finite()
        || target.distance(ankle.with_y(0.)) > (v.length() + 4.2) * duration
        || target.distance(anchor) < 0.10
        || bias.length() > 0.42 * lengths[other]
    {
        return None;
    }
    Some(Approach {
        old,
        start: ankle,
        target,
        duration,
        elapsed: dt,
        height: gaps[other],
        settled: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_turn_forecasts_support_with_a_live_hip_at_three_rates() {
        for old in 0..2 {
            for hz in [30., 60., 120.] {
                let dt = 1. / hz;
                let side = if old == 0 { 1. } else { -1. };
                let mut feet = [NpcFootLock::default(); 2];
                feet[old].phase = NpcFootPhase::Stance;
                feet[old].anchor_xz = [0.10 * side, -0.19];
                feet[1 - old].last_ankle = Some(Vec3::new(-0.10 * side, 0.17, -0.1));
                let mut hip = [Vec3::new(0.1, 0.8, 0.), Vec3::new(-0.1, 0.8, 0.)];
                let mut gap = [0.; 2];
                gap[1 - old] = 0.10;
                let walk = |feet: &[NpcFootLock; 2], hip, turn| {
                    forecast(
                        feet,
                        hip,
                        [0.82; 2],
                        gap,
                        Vec3::ZERO,
                        Vec3::Z * 1.3,
                        turn,
                        dt,
                    )
                };
                assert!(walk(&feet, hip, 0.).is_none());
                let mut p = walk(&feet, hip, -2. * side).unwrap();
                assert_eq!(p.old, old);
                assert!(!p.landed(0.0031).ready());
                assert!(p.landed(0.0029).ready());
                while p.elapsed < p.duration {
                    let q = p.advance(dt).unwrap();
                    assert!(q.gap() <= p.gap());
                    assert!((q.horizontal() - p.horizontal()).length() <= 6.7 * dt);
                    p = q;
                }
                assert!(p.gap() < 0.0001);
                assert!(p.horizontal().x * side < 0.);
                hip[1 - old].x = 4.;
                assert!(walk(&feet, hip, -2. * side).is_none());
                feet[old].awaiting_floor = true;
                assert!(walk(&feet, hip, -2. * side).is_none());
            }
        }
    }
}
