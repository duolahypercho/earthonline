//! A raised surface bay has a continuous railing on its back edge. Its
//! ends are open. Use the actual last module, including the grade and
//! miter in ag_pose, before returning to the usual on-foot controller.
use super::{
    CollisionWorld, DVec3, Frame, GpuAgent, Network, Platform, Player, StepInput, forward, geo,
};
use crate::trains::rail;
use eo_player::{tuning::capsule, world::layer};

pub(super) enum Exit {
    Hold,
    Jump,
    Leave,
}

pub(super) struct Lip {
    frame: Frame,
    local: DVec3,
    end: f64,
    slope: f64,
    along: f64,
    sign: f64,
    travel: f64,
    low: f64,
    high: f64,
}

impl Lip {
    pub(super) fn find(net: &Network, p: Platform, feet: DVec3) -> Option<Self> {
        let l = &net.lines[p.route];
        let mid = l.service.calls[p.stop].distance;
        let span = l.span(p.stop);
        if span - (p.along - mid).abs() > 0.64 || l.path.underground(mid) {
            return None;
        }
        let travel = (p.along - mid).signum();
        let sign = travel * f64::from(l.boarding(p.stop));
        let along = mid + travel * span;
        let point = l.point(along);
        let [edge, floor, width] = geo::platform(false, l.tier() == 2);
        let low = f64::from(edge) + 0.30;
        let fit = l.platform_fits[p.stop];
        let high = (f64::from(fit.position(edge + width)) - 1.42).max(low + 0.18);
        let safe = f64::from(fit.position(edge + width - 1.65)) - capsule::RADIUS_M - 0.08;
        // Stay in the existing clear lane past the sign supports and seats.
        let high = high.min(safe);
        if p.across > high || high <= low {
            return None;
        }
        let bay = net.nearby.iter().find(|a| {
            if a.model != l.models.surface || a.clip & 255 != rail::MODULE || a.steer < 0.1 {
                return false;
            }
            let end = DVec3::Z * (sign * f64::from(a.steer * geo::LENGTH) * 0.5);
            Frame::from(**a).world(end).distance(point) < 0.01
        })?;
        let frame = Frame::from(*bay);
        let local = frame.local(feet);
        if (local.y - f64::from(floor)).abs() > 0.025
            || !(low - 0.01..=high + 0.01).contains(&local.x)
        {
            return None;
        }
        let slope = f64::from(if sign > 0. { bay.clip_phase } else { bay.speed });
        let end = sign * f64::from(bay.steer * geo::LENGTH) * 0.5;
        let gap = sign * (end + local.x * slope - local.z);
        if !(-0.002..=0.72).contains(&gap) {
            return None;
        }
        Some(Self {
            frame,
            local: local.with_y(f64::from(floor)),
            end,
            slope,
            along,
            sign,
            travel,
            low,
            high,
        })
    }

    /// Beyond the generic 450 mm setback, follow the deck up to its edge.
    /// A short tap, or turning away, still leaves feet on the rendered slab.
    pub(super) fn walk(&self, p: &mut Platform, delta: DVec3, fallback: DVec3) -> DVec3 {
        let next = self.local + self.frame.rotation.inverse() * delta;
        let x = next.x.clamp(self.low, self.high);
        let z = self.end + self.slope * x;
        let gap = (self.sign * (z - next.z)).max(0.);
        if gap > 0.64 {
            return fallback;
        }
        p.along = self.along - self.travel * gap;
        p.across = x;
        self.frame
            .world(DVec3::new(x, self.local.y, z - self.sign * gap))
    }

    pub(super) fn exit(
        &self,
        net: &Network,
        world: &CollisionWorld,
        player: &Player,
        input: &StepInput,
        dt: f64,
    ) -> Exit {
        // A discarded sub-tick tap must never release the capsule into a fall.
        if dt <= 0.
            || (input.jump
                && !player.latch_taps
                && player.accumulator_s() + dt < eo_player::tuning::FIXED_STEP_S - 1e-9)
        {
            return Exit::Hold;
        }
        let gap = self.sign * (self.end + self.slope * self.local.x - self.local.z);
        let dir = forward(player.yaw);
        let wish = (dir * input.move_y - DVec3::Y.cross(dir) * input.move_x).clamp_length_max(1.);
        let out = (self.frame.rotation * DVec3::Z * self.sign)
            .with_y(0.)
            .normalize();
        if gap > 0.17 || wish.dot(out) < 0.8 || input.crouch || input.aim {
            return Exit::Hold;
        }
        let pos = self.frame.world(self.local);
        let heading = wish.normalize();
        // Sample the live collision world. Never release over an unloaded
        // tile, a cut, an obstacle, another fitted bay or a running track.
        let mut jump = false;
        let distance = if input.sprint { 4.8 } else { 1.6 };
        let n = (distance / 0.4_f64).round() as usize;
        for i in 1..=n {
            let q = pos + heading * (0.4 * i as f64);
            if !world.is_resident(q.x, q.z) || net.nearby.iter().any(|a| obstructs(net, a, q)) {
                return Exit::Hold;
            }
            let Some(hit) = world.raycast(
                q + DVec3::Y * 0.36,
                DVec3::NEG_Y,
                1.46,
                layer::WORLD | layer::STREET,
                None,
            ) else {
                return Exit::Hold;
            };
            let drop = pos.y - hit.point.y;
            if hit.normal.y < 0.8 || !(-0.025..=1.10).contains(&drop) {
                return Exit::Hold;
            }
            jump |= drop > capsule::MAX_STEP_HEIGHT_M;
        }
        if jump && !input.jump {
            Exit::Jump
        } else if input.jump || gap < 0.002 {
            Exit::Leave
        } else {
            Exit::Hold
        }
    }
}

fn obstructs(net: &Network, a: &GpuAgent, q: DVec3) -> bool {
    if a.clip & 255 != rail::MODULE
        || (f64::from(a.pos[0]) - q.x).abs() > 16.
        || (f64::from(a.pos[2]) - q.z).abs() > 16.
    {
        return false;
    }
    let pt = Frame::from(*a).local(q);
    let half = f64::from(a.steer * geo::LENGTH) * 0.5;
    if pt.y.abs() > 2.
        || pt.z < -half + pt.x * f64::from(a.speed)
        || pt.z > half + pt.x * f64::from(a.clip_phase)
    {
        return false;
    }
    let Some(l) = net
        .lines
        .iter()
        .find(|l| l.models.track == a.model || l.models.surface == a.model)
    else {
        return true;
    };
    // Reserve the running envelope plus the normal on-foot capsule.
    let [edge, _, width] = geo::platform(l.tier() == 0, l.tier() == 2);
    pt.x.abs() < f64::from(edge) + capsule::RADIUS_M
        || (a.model == l.models.surface
            && pt.x > 0.
            && pt.x < f64::from(edge + width) + capsule::RADIUS_M)
}

#[cfg(test)]
mod tests {
    use super::super::{Journey, tests::network, yaw};
    use super::*;
    use eo_player::{BuildingSet, GroundProvider, SurfaceMesh, TileKey, tuning::FIXED_STEP_S};
    use std::sync::Arc;

    struct Ground(f64);
    impl GroundProvider for Ground {
        fn ground_y(&self, _: f64, _: f64) -> f64 {
            self.0
        }
        fn surface_tile(&self, _: TileKey) -> Option<SurfaceMesh> {
            None
        }
    }

    fn world(at: DVec3, y: f64) -> CollisionWorld {
        let mut w = CollisionWorld::new(Arc::new(Ground(y)), Arc::new(BuildingSet::empty()), 1);
        w.load_blocking(at, 6.);
        w
    }

    #[test]
    fn train_surface_access_leaves_only_at_an_open_end_and_uses_normal_physics() {
        let mut net = network();
        let r = net
            .lines
            .iter()
            .position(|l| l.r.line == "T" && l.r.direction == 0)
            .unwrap();
        let i = net.lines[r]
            .r
            .stops
            .iter()
            .position(|s| s.name == "20th Street")
            .unwrap();
        let (_, start, _) = Platform::start(&net, r, i).unwrap();
        let mut agents = vec![];
        net.append([start.x, start.z, 0.], 0., &mut agents, None);
        assert!(
            agents
                .iter()
                .any(|a| a.model == net.lines[r].models.surface)
        );
        for (sign, y, jump) in [(-1., 0., true), (1., 0., true), (1., 0.70, false)] {
            let mut a = Journey::new(None, true);
            let mut player = Player::new(start, 0.);
            assert!(a.start_platform(&net, r, i, &mut player));
            let mut w = world(start, y);
            let mut time = 0.;
            let mut walking = StepInput {
                move_y: 1.,
                ..Default::default()
            };
            // Approach with ordinary controller input. Keep the walking
            // camera on this side of the real rail, with no ticket.
            let mut reached = false;
            for _ in 0..1900 {
                let p = a.platform.unwrap();
                player.yaw = yaw(p.axes(&net.lines[r]).1 * sign);
                let pos = player.character.feet();
                if let Some(lip) = Lip::find(&net, p, pos) {
                    let distance = lip.sign * (lip.end + lip.slope * lip.local.x - lip.local.z);
                    if distance < 0.002 {
                        reached = true;
                        break;
                    }
                }
                assert!(a.advance(&mut net, time, &mut player, &mut w, &walking, FIXED_STEP_S));
                assert!(player.character.feet().distance(pos) < 0.06);
                time += FIXED_STEP_S;
            }
            assert!(reached);
            let at = player.character.feet();
            let lip = Lip::find(&net, a.platform.unwrap(), at).unwrap();
            w.load_blocking(at, 6.);
            // Neither an occupied deck nor the rail centre is a landing.
            for x in [0., lip.local.x] {
                let q = lip.frame.world(DVec3::new(x, lip.local.y, 0.));
                assert!(net.nearby.iter().any(|a| obstructs(&net, a, q)));
            }
            let mut pit = world(at, -1.5);
            let mut attempt = walking;
            attempt.jump = true;
            assert!(a.advance(
                &mut net,
                time,
                &mut player,
                &mut pit,
                &attempt,
                FIXED_STEP_S
            ));
            assert!(player.character.feet().distance(at) < 0.001);
            // Larger drops require the existing jump, shallow lips do not.
            if jump {
                assert!(a.advance(&mut net, time, &mut player, &mut w, &walking, FIXED_STEP_S));
                assert!(player.character.feet().distance(at) < 0.001);
            }
            if jump {
                player.latch_taps = false;
                assert!(a.advance(
                    &mut net,
                    time,
                    &mut player,
                    &mut w,
                    &attempt,
                    FIXED_STEP_S * 0.25
                ));
            }
            walking.jump = jump;
            assert!(!a.advance(&mut net, time, &mut player, &mut w, &walking, FIXED_STEP_S));
            assert!(!a.active());
            assert!(at.distance(player.character.feet()) < 0.001);
            let mut top = at.y;
            for _ in 0..70 {
                let before = player.character.feet();
                assert_eq!(player.advance(&mut w, &walking, FIXED_STEP_S), 1);
                walking.jump = false;
                let pos = player.character.feet();
                assert!(before.distance(pos) < 0.16);
                top = top.max(pos.y);
                if pos.y < at.y - 0.025 && jump {
                    let local = lip.frame.local(pos);
                    assert!(
                        (local.z - lip.end - local.x * lip.slope) * lip.sign > capsule::RADIUS_M
                    );
                }
            }
            assert_eq!(top > at.y + 0.2, jump);
            assert!(player.character.grounded && (player.character.feet().y - y).abs() < 0.07);
        }
    }

    #[test]
    fn train_surface_access_rejects_rear_guards_and_underground_ends() {
        let net = network();
        let mut raised = 0;
        for (r, l) in net.lines.iter().enumerate() {
            for (i, call) in l.service.calls.iter().enumerate() {
                let (Some(mut p), _, _) = Platform::start(&net, r, i).unwrap() else {
                    continue;
                };
                let side = p.axes(l).2;
                let (_, release) = p.walk(l, side * 10.);
                assert!(!release, "{} {} rear edge", l.r.line, l.r.stops[i].name);
                if l.path.underground(call.distance) {
                    p.along = call.distance + l.span(i);
                    assert!(Lip::find(&net, p, l.point(p.along)).is_none());
                } else {
                    raised += 1;
                }
            }
        }
        assert_eq!(raised, 52);
    }

    #[test]
    fn train_surface_access_on_foot_streaming_resumes_at_the_same_live_service() {
        let mut net = network();
        let mut out = Vec::new();
        let mut legs = 0;
        for r in 0..net.lines.len() {
            let service = net.lines[r].service.clone();
            for i in 1..service.calls.len() {
                let (_, start) = service.call_times(0, i - 1).unwrap();
                let (end, _) = service.call_times(0, i).unwrap();
                let mid = (start + end) * 0.5;
                // Observer off the train. Stream the same service, leave
                // its neighborhood, then return after its clock advances.
                for time in [mid, mid + (end - mid).min(1.) * 0.5] {
                    let s = service.trip(time, 0).unwrap();
                    let car = net.lines[r].car(s, 0);
                    let p = Frame::from(car).world(DVec3::X * 3.5);
                    out.clear();
                    net.append([p.x, p.z, 0.], time, &mut out, None);
                    assert!(net.retained.is_none());
                    assert!(
                        out.iter()
                            .any(|a| a.model == car.model && a.pos == car.pos && a.rot == car.rot),
                        "missing route {r} leg {i} at {time}"
                    );
                    assert!(
                        out.iter().any(|a| a.clip & 255 == rail::MODULE),
                        "missing track for {r} leg {i}"
                    );
                    if time == mid {
                        out.clear();
                        net.append([50_000., 50_000., 0.], time, &mut out, None);
                        assert!(out.is_empty());
                    }
                }
                legs += 1;
            }
        }
        assert_eq!(legs, 305);
    }
}
