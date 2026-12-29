// SPDX-License-Identifier: Apache-2.0
//! A planned transition between a fitted walk and two supported feet.
//! The controller owns travel. This module moves joints inside that frame.
use super::{BipPose, J_L_FOOT, J_PELVIS, J_R_FOOT, J_SPINE, smoothstep};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug)]
pub(super) struct Plan {
    pub speed: f32,
    phase: f32,
    pub departing: f32,
    pub prepare: f32,
    departure: Option<f32>,
    /// Positive to load the left shoe, negative to load the right.
    pub load: f32,
}

impl Plan {
    pub fn unplanned(self) -> bool {
        self.departure.is_none()
    }
    pub fn new(speed: f32, phase: f64, departure: Option<f32>) -> Self {
        let lead = departure.filter(|s| s.is_finite()).map_or(0., |until| {
            // Initiate before an intentional departure. Do not delay a
            // command or anticipate an unscheduled collision.
            smoothstep(-0.39, 0.235, -until) * (1. - smoothstep(0.235, 0.47, -until))
        });
        // The gait phase continues through the end of braking. Transfer
        // weight across the centre of support when the lead leg changes.
        // Both the signed load and its magnitude have zero slope at the
        // crossing. Neither planted ankle nor the gait clock moves here.
        let half = phase.rem_euclid(0.5) as f32;
        let amount = smoothstep(0., 0.072, half.min(0.5 - half));
        let sign = if phase.rem_euclid(1.) < 0.5 { amount } else { -amount };
        let departing = departure.filter(|s| s.is_finite()).map_or(0., |s| {
            smoothstep(-0.04, 0.06, -s) * (1. - smoothstep(0.49, 0.71, -s))
        });
        let prepare = departure.filter(|s| s.is_finite()).map_or(0., |s| {
            smoothstep(-0.34, 0.14, -s) * (1. - smoothstep(0.16, 0.62, -s))
        });
        Self {
            speed,
            phase: phase.rem_euclid(1.) as f32,
            load: sign * lead,
            departing,
            prepare,
            departure: departure.filter(|x| x.is_finite()),
        }
    }

    /// When another start is already scheduled and only one correction
    /// fits, choose the trailing shoe if it alone can balance the stance.
    /// A turn or an unplanned interruption supplies no such preference.
    pub fn replant(self, ankles: [Vec3; 2], rest: [Vec3; 2], step_s: f32) -> Option<usize> {
        if !(step_s..2. * step_s).contains(&self.departure?) {
            return None;
        }
        let trailing = usize::from(ankles[1].z < ankles[0].z);
        let fits = |i: usize| {
            let mut after = ankles;
            after[i] = rest[i];
            balanced(after)
        };
        (fits(trailing) && !fits(1 - trailing)).then_some(trailing)
    }

    /// Let the toe rise as the heel folds under the thigh, then return
    /// to the existing clearance floor as the shoes pass. Never start
    /// a swing with this signal. Only actual forward travel can do that.
    pub fn recovery_lift(self, foot: usize) -> f32 {
        let p = (self.phase + if foot == 0 { 0.5 } else { 0. }).fract();
        let rise = smoothstep(0.054, 0.154, p);
        let pass = 1. - smoothstep(0.154, 0.294, p);
        0.018 * rise * pass * smoothstep(0.74, 1.18, self.speed)
    }

    pub fn first_heel(self,dt:f32,z:f32,lift:f32,dy:f32,length:f32,current:f32)->f32{
        if !(1e-4..=0.1).contains(&dt) || length<=0.1 {return 0.;}
        let leading=smoothstep(0.31,0.39,z/length);
        let hover=smoothstep(0.012,0.016,lift)*(1.-smoothstep(0.018,0.023,lift));
        // A recorded route has no departure schedule. Use only
        // velocity already observed on the current support plane.
        let active=if self.unplanned() {
            smoothstep(0.54,0.95,self.speed)
        } else { self.departing };
        active*leading*hover*(dy+0.40*self.speed*dt)
            .min(0.30*lift).min(0.5*(length-current-0.003)).max(0.)
    }

    /// A crossfade may briefly lift the leading heel again as the
    /// step ends. Follow only the existing descending arc, retaining
    /// spare reach and the rolling orientation until real touchdown.
    pub fn last_heel(self, foot:usize, dt:f32,z:f32,lift:f32,dy:f32,length:f32,current:f32)->f32 {
        if !(1e-4..=0.1).contains(&dt) || length<=0.1 {return 0.;}
        let p=(self.phase+if foot==0 {0.5} else {0.}).fract();
        let late=smoothstep(0.397,0.418,p)*(1.-smoothstep(0.430,0.467,p));
        let leading=smoothstep(0.193,0.267,z/length);
        let hover=smoothstep(0.008,0.013,lift)*(1.-smoothstep(0.021,0.025,lift));
        late*leading*hover*(dy+0.4*self.speed*dt)
            .min(0.35*lift).min(0.5*(length-current-0.003)).max(0.)
    }

    // Carry excess diagonal reach into the following swing sample. Use
    // actual world ankle travel so a change of heading cannot rotate the
    // correction into the floor or change the commanded path.
    pub fn diagonal_return(self, step: Vec3, dir: Vec3, age: f32, dt: f32) -> Vec3 {
        if !self.unplanned() || !(1./120.0..=1./30.0).contains(&dt)
            || !(0.025..0.130).contains(&age) || step.dot(dir) <= self.speed * dt {
            return Vec3::ZERO;
        }
        let across = step.dot(Vec3::Y.cross(dir)).abs() / dt;
        let diagonal = smoothstep(self.speed, 1.6 * self.speed, across);
        let delta = Vec3::new(step.x, 0., step.z);
        let excess = (delta.length() - 4.25 * dt).clamp(0., 0.009);
        -delta.normalize_or_zero() * (excess * diagonal)
    }

    // An ankle can descend while the rolling sole briefly rises.
    // Follow the ankle only through that stall above the first-heel band.
    pub fn curve_descent(
        self, dt: f32, z: f32, lift: f32, prior: f32, dy: f32, reach: f32, len: f32,
    ) -> f32 {
        if !self.unplanned() || !(1./120.0..=1./30.0).contains(&dt)
            || reach <= 0.1 || dy >= 0. {
            return 0.;
        }
        let rise = (lift - prior) / dt;
        let stall = smoothstep(0., 0.010, rise) * (1. - smoothstep(0.040, 0.100, rise));
        let ahead = smoothstep(0.30, 0.36, z / reach);
        let hover = smoothstep(0.018, 0.022, lift) * (1. - smoothstep(0.0245, 0.025, lift));
        stall * ahead * hover * (dy + 0.12 * self.speed * dt)
            .min(0.065 * dt).min(0.5 * (reach - len - 0.003)).max(0.)
    }

    pub fn pass_clearance(self, foot: usize) -> f32 {
        let p = (self.phase + if foot == 0 { 0.5 } else { 0. }).fract();
        let phase = smoothstep(0.246, 0.306, p) * (1. - smoothstep(0.355, 0.397, p));
        let ordinary=0.012*(1.-smoothstep(0.595,0.770,self.speed));
        let starting=0.019*self.departing*(1.-smoothstep(0.645,0.845,self.speed));
        phase*ordinary.max(starting)
    }

    /// Feed the same planned support into the idle counterbalance before
    /// it fades to the recorded arm swing. Prevent a reversal on release.
    pub fn support(self, idle: f32) -> f32 {
        idle * (1. - self.load.abs()) + self.load * 0.65
    }
}

/// An airborne ankle already has forward velocity when a sudden stop
/// interrupts a step. Decelerate that velocity into the normal closing
/// ease, retaining the support-plane bound from the fitted tread solve.
pub(super) fn interrupted_step(
    from_goal:Vec3, dir:Vec3, speed:f32, phase:f32, share:f32, dt:f32, release:f32,
) -> Vec3 {
    let duration=0.32*0.90;
    let b=(phase/0.90).clamp(0.,1.);
    let a=(b-dt/duration).max(0.);
    let rest=|x:f32| (1.-x)*(1.-x)*(1.+2.*x);
    let incoming=|x:f32| x*(1.-x)*(1.-x);
    // Hermite approach with the original terminal position and zero
    // final speed. Work incrementally so the support can still roll.
    let fraction=if a>0.9999 || share>=1. {0.}else{rest(b)/rest(a)};
    let advance=speed*duration*(incoming(b)-fraction*incoming(a));
    // Only the direction of travel inherits speed. Sideways motion
    // toward the closing foot starts with the scheduled share, just
    // like the planted heel's release. No lateral tug on the first tick.
    let along = dir * from_goal.dot(dir);
    let sideways = from_goal - along;
    let step = dir * advance - along * (1. - fraction) - sideways * share;
    from_goal+step.clamp_length_max(release*3.6)
}

#[cfg(test)]
#[test]
fn a_stopped_controller_can_complete_an_airborne_step() {
    let dt=1./60.;
    let origin=Vec3::new(0.064,0.,-0.35);
    let early=interrupted_step(origin,Vec3::Z,2.8,dt/0.32,0.,dt,dt);
    assert!(early.z>origin.z+0.044 && early.x==origin.x);
    let turned = Vec3::new(-0.35, 0., -0.064);
    let coast = interrupted_step(turned, Vec3::X, 2.8, dt/0.32, 0., dt, dt);
    assert_eq!(coast.z, turned.z);
    assert!((coast.x - early.z).abs() < 1e-6);
    let later = interrupted_step(turned, Vec3::X, 1., 0.40, 0.1, dt, dt);
    assert!((later.z - 0.9*turned.z).abs() < 1e-6);
    let limit=interrupted_step(origin,Vec3::Z,4.,dt/0.32,0.,dt,dt*0.4);
    assert!(limit.distance(origin)<=dt*0.4*3.6+1e-6);
    let last=interrupted_step(Vec3::new(0.01,0.,-0.02),Vec3::Z,3.,0.91,1.,dt,dt);
    assert!(last.length()<1e-7);
}

/// The shoe is considered wide only at release and only when it
/// needs to travel back toward the body's sagittal plane.
pub(super) fn departure_width(old:f32,raw:f32,length:f32)->f32{
    if length<=0.1 || old*(old-raw)<=0. {return 0.;}
    smoothstep(0.125,0.182,old.abs()/length)*smoothstep(0.029,0.079,(old-raw).abs()/length)
}

/// Integrate a short lateral transition from the last solved heel.
/// Return the change in horizontal movement for this tick. Leave
/// the authored trajectory alone once the transition is over.
pub(super) fn departure_step(
    target_x:f32, step_x:f32, step_z:f32, elapsed:f32, dt:f32, speed:f32,
) -> [f32;2] {
    if !(1e-4..=0.1).contains(&dt) || !(0.0..0.155).contains(&elapsed) {
        return [0.;2];
    }
    let prior=smoothstep(0.,0.155,elapsed);
    let now=smoothstep(0.,0.155,elapsed+dt);
    let share=if prior>=1. {1.}else{(now-prior)/(1.-prior)};
    let dx=target_x*share-step_x;
    let step=dt*speed.max(0.);
    let early=1.-smoothstep(0.055,0.118,elapsed);
    let mid=elapsed+0.5*dt;
    // At a full pace the leg travels farther before the delayed
    // swing takes over. Ease into that advance a little later.
    let onset=0.056+0.020*smoothstep(0.845,1.15,speed);
    let pace=(0.45+0.88*smoothstep(0.,0.072,mid)+0.82*smoothstep(onset,0.115,mid))*step;
    let dz=early*(pace-step_z).clamp(-0.80*step,0.47*step);
    [dx,dz]
}

#[cfg(test)]
#[test]
fn a_wide_start_has_no_final_sideways_snap() {
    for side in [-1.,1.] {
        let from=0.224*side;
        let target=0.079*side;
        assert_eq!(departure_width(from,target,0.84),1.);
        assert_eq!(departure_width(target,from,0.84),0.);
        assert_eq!(departure_width(from,from+0.005*side,0.84),0.);
        let dt=1./60.;
        let (mut x,mut dx)=(from,0.);
        for i in 0..13 {
            let requested=(target-x).clamp(-0.06,0.06);
            let delta=departure_step(target-x,requested,0.020,i as f32*dt,dt,1.30);
            let step=requested+delta[0];
            assert!((step-dx).abs()<0.012 && step.abs()<=0.026);
            dx=step;
            x+=step;
        }
        assert!((x-target).abs()<1e-6);
        assert_eq!(departure_step(0.1,0.,0.,0.,0.,1.),[0.;2]);
    }
    let dt=1./60.;
    for i in [0,1] {
        let phase=if i==0 {0.92} else {0.42};
        let step=Plan::new(0.81,phase,None);
        let descent=step.last_heel(i,dt,0.235,0.020,0.001,0.83,0.79);
        assert!((0.004..0.0071).contains(&descent));
        assert_eq!(step.last_heel(1-i,dt,0.235,0.020,0.001,0.83,0.79),0.);
        assert_eq!(step.last_heel(i,dt,0.235,0.020,-0.01,0.83,0.79),0.);
        assert_eq!(step.last_heel(i,dt,0.235,0.020,0.001,0.83,0.829),0.);
    }
    let observed=Plan::new(1.,0.1,None);
    assert!(observed.first_heel(1./60.,0.34,0.017,-0.001,0.82,0.78)>0.003);
    let still=Plan::new(0.20,0.1,None);
    assert_eq!(still.first_heel(1./60.,0.34,0.017,-0.001,0.82,0.78),0.);
    let w=Plan::new(1.,0.1,Some(-0.50));
    assert!(w.first_heel(1./60.,0.34,0.017,-0.001,0.82,0.78)>0.003);
    for (lift,dy,z) in [(0.,0.,0.36),(0.017,-0.015,0.36),(0.017,0.,-0.21)] {
        assert_eq!(w.first_heel(1./60.,z,lift,dy,0.82,0.78),0.);
    }
}

#[cfg(test)]
#[test]
fn diagonal_return_preserves_height_and_ordinary_swing() {
    let plan = Plan::new(1.336, 0.101, None);
    let scheduled = Plan::new(1.336, 0.101, Some(-1.));
    for dt in [1./30., 1./60., 1./120.] {
        for sign in [-1., 1.] {
            let step = Vec3::new(sign * 2.79, 0.455, 3.725) * dt;
            let d = plan.diagonal_return(step, Vec3::Z, 0.067, dt);
            assert!(d.x * sign < 0. && d.z < 0. && d.y == 0. && d.length() <= 0.009001);
            assert_eq!(scheduled.diagonal_return(step, Vec3::Z, 0.067, dt), Vec3::ZERO);
            assert_eq!(plan.diagonal_return(step, Vec3::Z, 0., dt), Vec3::ZERO);
        }
        for v in [Vec3::new(0.3, 0., 4.6), Vec3::new(2., 0., 3.), Vec3::new(3., 0., -4.)] {
            assert_eq!(plan.diagonal_return(v * dt, Vec3::Z, 0.067, dt), Vec3::ZERO);
        }
    }
}

#[cfg(test)]
#[test]
fn curved_heel_eases_only_a_stalled_leading_approach_in_reach() {
    let plan = Plan::new(1.351, 0.401, None);
    let test = |p: Plan, z, lift, dy, len| p.curve_descent(1./60., z, lift, lift-0.00019, dy, 0.845, len);
    let d = test(plan, 0.305, 0.02461, -0.00095, 0.800);
    assert!((0.0007..0.0011).contains(&d));
    for prior in [0., 0.02461, 0.027] {
        assert_eq!(plan.curve_descent(1./60., 0.305, 0.02461, prior, -0.00095, 0.845, 0.800), 0.);
    }
    for (z, lift, dy, len) in [
        (0.305, 0., -0.001, 0.800), (0.305, 0.024, -0.006, 0.800),
        (0.305, 0.024, 0.001, 0.800), (-0.3, 0.024, -0.001, 0.800),
        (0.305, 0.024, -0.001, 0.844), (0.305, 0.032, -0.001, 0.800),
    ] {
        assert_eq!(test(plan, z, lift, dy, len), 0.);
    }
    assert_eq!(test(Plan::new(1.351, 0.401, Some(-1.)), 0.305, 0.024, -0.001, 0.800), 0.);
}

/// A short first stride can leave the planted shoe much closer to the
/// hip than the source stride. Carry that observation across toe-off.
#[derive(Clone, Copy, Default, Debug)]
pub(super) struct Roll {
    compressed: f32,
    pitch: f32,
}

impl Roll {
    pub fn update(
        &mut self,
        plan: Plan,
        foot: usize,
        z: f32,
        supported: bool,
        d: Vec3,
        dt: f32,
    ) -> f32 {
        if !(0.0001..=0.1).contains(&dt) {
            *self = Self::default();
            return 0.;
        }
        let p = (plan.phase + if foot == 0 { 0.5 } else { 0. }).fract();
        let phase = if p > 0.63 { p - 1. } else { p };
        if !(-0.112..=0.26).contains(&phase) {
            self.compressed = 0.;
        } else if phase <= 0.025 && supported {
            let gap = smoothstep(-0.244, -0.036, z);
            self.compressed = self
                .compressed
                .max(gap * smoothstep(0.55, 1.08, plan.speed));
        }
        let roll = smoothstep(-0.120, 0.074, phase) * (1. - smoothstep(0.096, 0.244, phase));
        let pitch = (-d.y).atan2(d.z);
        let want = self.compressed * roll * ((pitch - 0.46).max(0.) * 0.49).min(0.53);
        self.pitch += (want - self.pitch).clamp(-4.35 * dt, 5.1 * dt);
        self.pitch
    }
    pub fn release_hold(self, age: f32, dt: f32) -> f32 {
        // Incremental fraction remaining, independent of frame rate.
        // A short stride needs no change once the shoe has caught up.
        let duration = 8. / 60.;
        let gain = smoothstep(0.36, 0.78, self.compressed);
        if gain == 0. || age + dt >= duration || !(0.0001..=0.1).contains(&dt) {
            return 0.;
        }
        let rest = |t| 1. - smoothstep(0., duration, t);
        gain * (rest(age + dt) / rest(age).max(1e-6)).clamp(0., 1.)
    }
    pub fn amount(self) -> f32 {
        self.compressed
    }
}

/// Keep the arriving ankle under the hip if the braking foot has
/// already planted ahead. Landing both shoes ahead of the pelvis
/// makes an unnecessary backward correction on the next step.
pub(super) fn close_step(i: usize, front: Vec3, idle: Vec3) -> Vec3 {
    let blend = smoothstep(0.116, 0.22, front.z);
    let side = if i == 0 { 1. } else { -1. };
    let balance = Vec3::new(-front.x + 0.029 * side, idle.y, 0.008);
    idle.lerp(balance, blend)
}

/// A sudden stop can catch the opposite shoe in midair. When that
/// support is still half a foot ahead, landing both heels there draws
/// the hips forward a second time. Shorten only the arriving step.
/// Leave its width, pitch and the entire planted shoe unchanged.
pub(super) fn catch_step(front: Vec3, mut target: Vec3) -> Vec3 {
    let load = smoothstep(0.048, 0.145, front.z);
    let ahead = (target.z - 0.004).max(0.);
    target.z -= load * ahead * ahead / (ahead + 0.010);
    target
}

/// A post-stop footprint includes the travel remaining on the final
/// step. Check both ankles in the root frame before accepting the stagger.
pub(super) fn balanced([left, right]: [Vec3; 2]) -> bool {
    let span = left - right;
    let mid = (left + right) * 0.5;
    let quiet = span.z.abs() <= 0.155 && (-0.036..=0.133).contains(&mid.z);
    // After a sudden halt the leading shoe may already be loaded. Keep
    // that contact with the trailing ankle under the body. Reject two
    // leading feet, overreaching, crossing or a shoe left far behind.
    let brake = (0.16..=0.31).contains(&left.z.max(right.z))
        && (-0.055..=0.070).contains(&left.z.min(right.z))
        && span.z.abs() <= 0.302
        && (0.155..=0.274).contains(&span.x);
    (0.13..=0.31).contains(&span.x)
        && (quiet || brake)
        && mid.x.abs() <= 0.065
        && (0.056..=0.125).contains(&left.y)
        && (0.056..=0.125).contains(&right.y)
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Settle {
    seconds: f32,
    forward: f32,
}

impl Settle {
    pub fn update(&mut self, supported: bool, speed: f32, dt: f32) -> f32 {
        if !(0.0001..=0.1).contains(&dt) {
            *self = Self::default();
        } else if supported && speed < 0.29 {
            self.seconds = (self.seconds + dt).min(0.31);
        } else {
            self.seconds = (self.seconds - dt * 1.15).max(0.);
        }
        smoothstep(0., 0.31, self.seconds) * (1. - smoothstep(0.305, 0.72, speed))
    }

    pub fn releasing(&self) -> bool {
        self.forward.abs() > 0.00001
    }

    fn advance(&mut self, desired: f32, speed: f32, dt: f32) -> f32 {
        // Ease away the body offset with forward progress. Releasing it
        // at lift-off can move the head backwards during acceleration.
        let release = 0.29 + 0.28 * smoothstep(0.55, 1.09, speed);
        let stride = (0.007 + release * speed.max(0.)) * dt;
        let taper = (self.forward - desired).max(0.) * (1. - (-20. * dt).exp());
        self.forward = if speed > 0.01 && desired < self.forward {
            (self.forward - stride.min(taper)).max(desired)
        } else {
            desired
        };
        self.forward
    }
}

/// Place the pelvis over the area bounded by the actual planted ankles.
/// The caller solves both legs against the existing targets afterwards.
pub(super) fn align(
    pose: &mut BipPose,
    targets: [Vec3; 2],
    plan: Plan,
    amount: f32,
    nominal_drop: f32,
    state: &mut Settle,
    dt: f32,
    limit: impl Fn(usize, Vec3) -> Option<f32>,
) -> Option<f32> {
    let hips = [J_L_FOOT - 2, J_R_FOOT - 2];
    let mid = (targets[0] + targets[1]) * 0.5;
    let width = (targets[0].x - targets[1].x).clamp(0.11, 0.32);
    let pelvis = pose.pos[J_PELVIS];
    let shift = (pelvis.x - mid.x).clamp(-width * 0.52, width * 0.52);
    let load = plan.load;
    let lead = load.abs();
    // Retain the actor's idle asymmetry. A known first step passes the
    // weight to the supporting hip, progressively unloading the other leg.
    let x = mid.x + 0.49 * shift * (1. - lead) + 0.315 * width * load;
    // With a staggered stance the ankle midpoint can sit behind
    // the root. Settle the hips forward inside the support patch.
    let z = mid.z + 0.008 + 0.032 * (1. - smoothstep(0., 0.078, mid.z)) + 0.021 * lead;
    let forward = state.advance(amount * (z - pelvis.z).clamp(-0.06, 0.11), plan.speed, dt);
    let side = amount * (x - pelvis.x).clamp(-0.21, 0.21);
    let delta = Vec3::new(side, 0., forward);
    let reach = |i: usize, hip: Vec3| limit(hips[i], hip - targets[i]);
    let [a, b] = hips.map(|h| pose.pos[h] + delta);
    let slack = reach(0, a)? - reach(1, b)?;
    let span = (a.x - b.x).abs().max(0.10);
    // Small obliquity lets both knees extend. Leave a little more give
    // in the unweighted knee without stretching the weight-bearing limb.
    let correction = amount * ((0.94 * slack + 0.002 * load) / span).clamp(-0.11, 0.11);
    let q = Quat::from_rotation_z(correction);
    let left = reach(0, pelvis + delta + q * (a - delta - pelvis))?;
    let right = reach(1, pelvis + delta + q * (b - delta - pelvis))?;
    let room = left.min(right);
    let rounding = (0.006 - (left - right).abs()).max(0.);
    let settle = (room - 0.0014 - rounding * rounding / 0.024 - 0.004 * lead).min(0.032);
    let drop = (nominal_drop + amount * (settle - nominal_drop)).min(room);
    pose.rotate_subtree(J_PELVIS, q);
    pose.rotate_subtree(J_SPINE, q.inverse());
    for p in &mut pose.pos {
        *p += delta;
    }
    Some(drop)
}

/// Soften the fastest forward arc near mid-swing. Shorten both sides
/// of the pass with the hip, preserving knee angle and shoe orientation.
pub(super) fn moderate_pass(pose: &mut BipPose, hip: usize, speed: f32, lift: f32) {
    let weight = smoothstep(1.35, 1.56, speed) * smoothstep(0.009, 0.020, lift);
    if weight <= 0. {
        return;
    }
    let foot = hip + 2;
    let leg = pose.pos[foot] - pose.pos[hip];
    let arc = 1. - smoothstep(0.125, 0.345, leg.z.abs());
    if arc <= 0. {
        return;
    }
    let change = 0.087 * weight * arc * leg.z / (-leg.y).max(0.48);
    let q = Quat::from_rotation_x(change);
    pose.rotate_subtree(hip, q);
    pose.rotate_subtree(foot, q.inverse());
}

/// Carry a small amount of upper-body momentum when a rapid deceleration
/// reverses the head earlier than the loaded hip. All changes are rotations
/// about the spine. The gait clock, root and leg contacts remain authoritative.
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct Coast {
    previous: Option<(f32, f32)>,
    response: f32,
    distance: f32,
}

impl Coast {
    fn advance(&mut self, along: f32, travel: f32, speed: f32, dt: f32) -> f32 {
        if !(1e-5..=0.1).contains(&dt) || travel < -1e-5 || travel > 2.8 * dt {
            *self = Self::default();
            return 0.;
        }
        let Some((past, pace)) = self.previous.replace((along, speed)) else {
            return 0.;
        };
        let braking = smoothstep(3., 7., (pace - speed) / dt);
        self.response = braking.max(self.response * (-dt / 0.115).exp());
        let lost = (past - along - travel).max(0.);
        self.distance = ((self.distance + lost * self.response) * (-dt / 0.16).exp()).min(0.028);
        self.distance
    }

    pub fn apply(&mut self, pose: &mut BipPose, forward: Vec3, travel: f32, speed: f32, dt: f32) {
        let head = pose.pos[super::J_HEAD];
        let carry = self.advance(head.dot(forward), travel, speed, dt);
        if carry < 0.000001 {
            return;
        }
        let axis = Vec3::Y.cross(forward).normalize_or(Vec3::X);
        let lever = head - pose.pos[J_SPINE];
        let change = (carry / axis.cross(lever).dot(forward).max(0.4)).min(0.055);
        pose.rotate_subtree(J_SPINE, Quat::from_axis_angle(axis, change));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn departure_preserves_forward_motion() {
        let mut state = Settle::default();
        let mut offset = state.advance(0.1, 0., 1. / 60.);
        for tick in 0..60 {
            let speed = (1.30 * tick as f32 / 36.).min(1.30);
            let next = state.advance(0., speed.max(0.011), 1. / 60.);
            assert!(offset - next <= speed / 60. + 0.0003);
            offset = next;
        }
        assert!(!state.releasing());
    }
    #[test]
    fn braking_filters_only_a_rapid_reversal_and_drops_history_on_a_cut() {
        let mut c = Coast::default();
        let dt = 1. / 60.;
        assert_eq!(c.advance(0.07, 0.021, 1.3, dt), 0.);
        assert_eq!(c.advance(0.055, 0.020, 1.25, dt), 0.);
        assert!(c.advance(0.030, 0.010, 0., dt) > 0.012);
        assert!(c.advance(-0.1, 0., 0., dt) <= 0.028);
        for _ in 0..60 {
            c.advance(-0.1, 0., 0., dt);
        }
        assert!(c.distance < 0.0001);
        assert_eq!(c.advance(0.1, 3., 0., dt), 0.);
        assert_eq!(c.advance(0., 0., 0., dt), 0.);
    }

    #[test]
    fn stagger_accepts_quiet_support_and_rejects_reaching_or_crossing() {
        let left = Vec3::new(0.075, 0.083, 0.111);
        let right = Vec3::new(-0.150, 0.085, 0.090);
        assert!(balanced([left, right]));
        assert!(!balanced([right, left]));
        assert!(!balanced([left, right - 0.3 * Vec3::Z]));
        assert!(!balanced([left, right + 0.1 * Vec3::Y]));
        assert_eq!(Plan::new(0.5, 0.33, None).pass_clearance(0), 0.);
        assert_eq!(Plan::new(0.5, 0.33, None).pass_clearance(1), 0.012);
        assert_eq!(Plan::new(1.3, 0.33, None).pass_clearance(1), 0.);
        assert_eq!(Plan::new(0.5, 0.445, None).pass_clearance(1), 0.);
    }

    #[test]
    fn one_scheduled_replant_uses_the_only_balanced_foot() {
        let ankles = [
            Vec3::new(0.073, 0.081, -0.079),
            Vec3::new(-0.078, 0.081, 0.094),
        ];
        let rest = [
            Vec3::new(0.109, 0.081, 0.047),
            Vec3::new(-0.161, 0.081, 0.108),
        ];
        let solve = |until| Plan::new(0.039, 0.54, until).replant(ankles, rest, 0.28);
        assert_eq!(solve(Some(26. / 60.)), Some(0));
        for t in [None, Some(f32::NAN), Some(-0.1), Some(0.2), Some(0.71)] {
            assert_eq!(solve(t), None);
        }
        let mirror = |a: [Vec3; 2]| [a[1], a[0]].map(|p| Vec3::new(-p.x, p.y, p.z));
        let p = Plan::new(0.039, 0.04, Some(26. / 60.));
        assert_eq!(p.replant(mirror(ankles), mirror(rest), 0.28), Some(1));
        assert_eq!(p.replant(rest, rest, 0.28), None);
    }

    #[test]
    fn a_passing_shoe_returns_to_the_floor_before_approach() {
        for side in 0..2 {
            let shift = if side == 0 { 0.5 } else { 0. };
            let lift = |p: f64| Plan::new(1.3, p + shift, None).recovery_lift(side);
            assert_eq!(lift(0.03), 0.);
            assert!(lift(0.12) > 0.010 && lift(0.15) > lift(0.12));
            assert!(lift(0.22) > 0. && lift(0.22) < lift(0.15));
            assert_eq!(lift(0.30), 0.);
            assert_eq!(Plan::new(0.67, 0.155 + shift, None).recovery_lift(side), 0.);
        }
    }

    #[test]
    fn interrupted_step_does_not_land_both_heels_forward() {
        for side in 0..2 {
            let sign = if side == 0 { 1. } else { -1. };
            let idle = Vec3::new(sign * 0.105, 0.085, 0.115);
            let front = Vec3::new(-sign * 0.091, 0.083, 0.126);
            let goal = close_step(side, front, idle);
            let arrived = catch_step(front, goal);
            assert!(arrived.z > 0. && arrived.z < 0.030);
            assert_eq!(arrived.x, goal.x);
            assert_eq!(arrived.y, goal.y);
            let behind = Vec3::new(idle.x, idle.y, -0.019);
            assert_eq!(catch_step(front, behind), behind);
            assert_eq!(catch_step(Vec3::ZERO, idle), idle);
            let mut feet = [front; 2];
            feet[side] = arrived;
            assert!(balanced(feet));
        }
    }

    #[test]
    fn staggered_brake_closes_under_the_body() {
        let front = Vec3::new(0.073, 0.083, 0.278);
        let idle = Vec3::new(-0.166, 0.085, 0.115);
        let closing = close_step(1, front, idle);
        assert!(closing.z < 0.01 && closing.x < -0.09);
        assert!(!balanced([front, idle]));
        assert!(balanced([front, closing]));
        assert!(!balanced([front + Vec3::Z * 0.06, closing]));
        assert_eq!(close_step(1, Vec3::new(0.08, 0.083, 0.097), idle), idle);
    }

    #[test]
    fn only_compressed_steps_hold_a_departing_shoe() {
        let ordinary = Roll::default();
        let wide = Roll {
            compressed: 0.9,
            ..ordinary
        };
        for hz in [30., 60., 120.] {
            let mut carried = 1.;
            for k in 0..(hz as usize / 4) {
                let age = k as f32 / hz;
                let dt = 1. / hz;
                assert_eq!(ordinary.release_hold(age, dt), 0.);
                carried *= wide.release_hold(age, dt);
                let expected = 1. - smoothstep(0., 8. / 60., age + dt);
                assert!((expected - carried).abs() < 1e-5);
            }
            assert_eq!(carried, 0.);
        }
    }
    #[test]
    fn distinct_roll_at_a_short_restart() {
        for hz in [30., 60., 120.] {
            let mut short = Roll::default();
            let mut long = Roll::default();
            let toe = Vec3::new(0., -0.15, 0.);
            let mut peak = 0.0_f32;
            for k in -16..58 {
                let dt = 1. / hz;
                let phase = k as f32 * dt;
                let plan = Plan::new(1.3, phase as f64, None);
                let was = short.pitch;
                let q = short.update(plan, 1, -0.012, phase < 0.03, toe, dt);
                assert!((q - was).abs() <= 5.11 * dt);
                assert_eq!(long.update(plan, 1, -0.32, phase < 0.03, toe, dt), 0.);
                peak = peak.max(q);
            }
            assert!(peak > 0.45);
            assert_eq!(short.pitch, 0.);
        }
    }

    #[test]
    fn planned_step_loads_the_other_leg() {
        for phase in [-0.5, 0., 0.5, 1., 2.] {
            let load = |offset| Plan::new(0., phase + offset, Some(0.05)).load;
            assert_eq!(load(0.), 0.);
            for edge in [0.001, 0.004, 0.015, 0.03, 0.06] {
                assert!((load(edge) + load(-edge)).abs() < 1e-5);
                assert!(load(edge) * load(-edge) < 0.);
            }
            assert!(load(0.001).abs() < 0.001);
            assert!((load(0.073).abs()-load(0.12).abs()).abs()<1e-5);
        }
        assert_eq!(Plan::new(0., 0.25, None).load, 0.);
        assert_eq!(Plan::new(0., 0.25, Some(0.8)).load, 0.);
        assert!(Plan::new(0., 0.25, Some(0.)).load > 0.5);
        assert!(Plan::new(0., 0.75, Some(0.)).load < -0.5);
        assert_eq!(Plan::new(1., 0.75, Some(-0.5)).load, 0.);
    }
    #[test]
    fn release_is_bounded_at_supported_rates() {
        for hz in [30., 60., 120.] {
            let mut s = Settle::default();
            for _ in 0..hz as u32 {
                s.update(true, 0., 1. / hz);
            }
            assert_eq!(s.update(true, 0., 1. / hz), 1.);
            assert!(s.update(false, 0.15, 1. / hz) > 0.8);
            assert_eq!(s.update(false, 0.72, 1. / hz), 0.);
        }
    }
}

/// A very extended trailing leg magnifies a tiny loss of reach at toe-off.
/// Preserve the actual incoming flexion rate and ramp toward the existing
/// recovery ceiling. The caller only applies this to a released level foot.
pub(super) fn release_rate(bend:f32, incoming:f32, dt:f32, rolling:bool)->f32{
    let full=650_f32.to_radians();
    let loaded=(incoming.max(0.)+19000_f32.to_radians()*dt).min(full);
    // The registered early release already carries some angular speed
    // on the second sample. Ease it into the same ceiling across samples.
    let loaded=if rolling {
        loaded.min(full-(full-incoming.clamp(0.,full))*(-dt/0.024).exp())
    } else { loaded };
    let moving=super::smoothstep(11_f32.to_radians(),28_f32.to_radians(),bend);
    loaded+(full-loaded)*moving
}

#[cfg(test)]
#[test]
fn trailing_leg_builds_flexion_after_extension(){
    let full=650_f32.to_radians();
    for hz in [30.,60.,120.]{
        let dt=1./hz;
        let mut rate=0.;
        for _ in 0..(0.06_f32*hz).ceil() as usize{
            let new=release_rate(0.08,rate,dt,false);
            assert!(new>=rate && new<=full && new-rate<=19001_f32.to_radians()*dt);
            rate=new;
        }
        assert_eq!(rate,full);
        assert_eq!(release_rate(0.62,0.,dt,false),full);
    }
    let first=release_rate(0.1306,0.18,1./60.,false);
    assert!(first.to_degrees()<340.);
    let roll=release_rate(0.33,first,1./60.,true);
    assert!(roll>first && roll<full);
}

/// Keep a rapidly flexing trailing leg from taking the whole recovery
/// impulse in one frame. Smooth the excess **forward** velocity, leaving
/// the lift and tread orientation from the grounding pass untouched.
/// Tuning is in fitted metres per second, before instance scale.
pub(super) fn soften_recovery(bend:f32, rate:f32, dz:f32, dt:f32, behind:f32) -> f32 {
    if !(1e-4..=0.1).contains(&dt) || dz <= 0. || behind <= 0.18 { return 0.; }
    let weight = smoothstep(45.,55.,bend.to_degrees())
        * smoothstep(400.,600.,rate.to_degrees())
        * smoothstep(0.18,0.25,behind);
    let x = dz/dt - 4.8;
    let edge = (0.6-x.abs()).max(0.);
    weight * dt * (x.max(0.) + edge*edge/2.4)
}

#[cfg(test)]
#[test]
fn trailing_recovery_respects_time_and_reach() {
    let bend = 56_f32.to_radians();
    let rate = 645_f32.to_radians();
    for hz in [30.,60.,120.] {
        let dt=1./hz;
        let slow=|v|soften_recovery(bend,rate,v*dt,dt,0.31);
        assert_eq!(slow(-7.),0.);
        assert_eq!(slow(4.1),0.);
        assert!((slow(5.7)-0.90*dt).abs()<1e-6);
        assert_eq!(soften_recovery(bend,rate,0.14,dt,0.10),0.);
        assert_eq!(soften_recovery(bend,0.,0.14,dt,0.32),0.);
        assert_eq!(soften_recovery(0.30,rate,0.14,dt,0.32),0.);
        let mut prior=0.;
        for n in 0..80 {
            let step=n as f32*0.1;
            let eased=step*dt-slow(step);
            assert!(eased>=prior-1e-6 && eased<=step*dt && eased<=4.8*dt+1e-6);
            prior=eased;
        }
    }
}

// Last measured free clearance and the short forward lead that was
// already included in the previous ankle position and velocity.
#[derive(Default, Clone, Copy, Debug)]
pub(super) struct ReleaseReach {
    pub(super) lift: f32,
    // Height protected on the preceding solve, in fitted m/s. Not integrated.
    protected_rise: f32,
    lead: f32,
    rate: f32,
}

/// World-space history for the short push away from a rolling toe.
/// Record only a bent, grounded release, reset on a controller break.
#[derive(Default,Clone,Copy,Debug)]
pub(super) struct Onset {
    velocity: Vec3,
    carry: f32,
}

impl Onset {
    pub(super) fn record(&mut self, displacement: Vec3, dt:f32, loaded:Option<f32>, matched:bool) {
        if !(1e-4..=0.1).contains(&dt) || !displacement.is_finite() {
            *self=Self::default();
            return;
        }
        if let Some(bend)=loaded {
            let full=if matched {36_f32} else {45_f32};
            self.carry=smoothstep(30_f32.to_radians(),full.to_radians(),bend);
        }
        self.velocity=(displacement/dt).clamp_length_max(5.);
    }

    // After the last material contact a search can put the new
    // swing in a different lane, or send the toe back behind its
    // last support. Share just that excess over the start of recovery.
    // This is an in-plane displacement. Never shift a planted point.
    pub(super) fn free_path(
        self, step: Vec3, ahead: Vec3, lift: f32, dt: f32, age: f32,
    ) -> Vec3 {
        self.free_adjustment(step, ahead, lift, dt, age, false)
    }

    // A slow first swing builds less forward speed than a cruise swing.
    // Return its lead gradually from the end of the first push. Respect
    // the normal sideways and forward limits through a reversal.
    pub(super) fn opening_path(
        self, step: Vec3, ahead: Vec3, lift: f32, dt: f32, age: f32,
    ) -> Vec3 {
        self.free_adjustment(step, ahead, lift, dt, age, true)
    }

    fn free_adjustment(
        self, step: Vec3, ahead: Vec3, lift: f32, dt: f32, age: f32, opening: bool,
    ) -> Vec3 {
        if !(1e-4..=0.05).contains(&dt) || !(0.0..0.15).contains(&age)
            || lift <= 0.001 || !step.is_finite() || !ahead.is_normalized()
        { return Vec3::ZERO; }
        let mix = smoothstep(0.001, 0.008, lift)
            * (1. - smoothstep(0.084, 0.15, age));
        let side = Vec3::Y.cross(ahead);
        // Perpendicular travel is independent of the actor's heading.
        // Limit lateral speed as well as the change of direction. Use
        // the solved ankle velocity, including the previous toe roll.
        let x = step.dot(side);
        let last = self.velocity.dot(side).clamp(-0.95, 0.95);
        let requested = x / dt;
        let lateral = requested.clamp(last - 48.*dt, last + 48.*dt)
            .clamp(-0.95, 0.95).clamp(requested.min(0.), requested.max(0.));
        // Having eased an early recoil, avoid giving the entire
        // offset back on the next forward swing. Use only the actual
        // velocity from this shoe and never carry past the source.
        let z = step.dot(ahead);
        let along = self.velocity.dot(ahead).max(0.);
        let upper = (along + 90. * dt) * dt;
        // Rearward roll up to this speed is allowed on the free shoe.
        // It must not trigger a second brake when the ankle travels forward.
        let roll_speed = 0.08;
        let back = (-roll_speed * dt - z).clamp(0.,2.15*dt);
        if opening && back > 0. && age > 0.060 {
            let rewind = smoothstep(0.001, 0.008, lift)
                * (1. - smoothstep(0.060, 0.15, age));
            return side * (lateral * dt - x) * mix + ahead * (back * rewind);
        }
        // An airborne ankle may just have rolled backwards. Coming
        // out of that reversal, use the same acceleration ceiling even
        // before the shoe reaches the ordinary cruise speed threshold.
        let reversal = if opening {
            (1. - smoothstep(0., 0.18, along)) * (1. - smoothstep(0.060, 0.084, age))
        } else { 0. };
        let carried = smoothstep(2., 2.65, z / dt).max(reversal);
        // Late in the recoil the ankle can still be moving rearward.
        // Count that speed on a change of direction. Fade through the
        // existing release envelope and retain forward travel only.
        let signed = self.velocity.dot(ahead);
        let outgoing = if opening {
            smoothstep(0.060, 0.084, age) * smoothstep(roll_speed + f32::EPSILON, 0.65, -signed)
        } else { 0. };
        let cap = (signed + 90. * dt).max(0.) * dt;
        let advance = back - ((z - upper).max(0.) * carried)
            .max((z - cap).max(0.) * outgoing);
        (side * (lateral * dt - x) + ahead * advance) * mix
    }

    // After the ordinary free-path solve, take up only a deficit in
    // fitted reach. A toe still in contact, or about to land, is excluded.
    // Arguments and result use the world heading and model metres.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn release_reach(
        self, prior: ReleaseReach, step: Vec3, adjustment: Vec3, ahead: Vec3,
        leg: Vec3, [a,b]: [f32;2], bend: f32, lift: f32, age: f32, dt: f32,
    ) -> (Vec3, ReleaseReach) {
        let none = (Vec3::ZERO, ReleaseReach::default());
        if !(1e-4..=0.05).contains(&dt) || !(0.0..0.11).contains(&age) || age <= 0.
            || !ahead.is_normalized() || ahead.y.abs() > 1e-5 || !leg.is_finite()
            || !step.is_finite() || !adjustment.is_finite() || !self.velocity.is_finite()
            || ![a,b,bend,lift,prior.lift,prior.lead,prior.rate].into_iter().all(f32::is_finite)
            || a.min(b) < 0.10 || leg.y <= 0. || prior.lift <= 0.003 || lift <= 0.008
            || !(0.055..0.60).contains(&bend)
        { return none; }
        let rear = leg.dot(ahead);
        let width = leg.dot(Vec3::Y.cross(ahead));
        let length = a + b;
        let gain = smoothstep(0.58,0.68,rear/length)
            * smoothstep(0.003,0.007,prior.lift) * smoothstep(0.008,0.016,lift)
            * (1. - smoothstep(0.065,0.11,age));
        if gain <= 0. { return none; }
        let span2 = |angle:f32| a*a + b*b + 2.*a*b*angle.cos() - width*width;
        let current = step + adjustment;
        let dz = current.dot(ahead);
        let previous = self.velocity.dot(ahead);
        // A wide release can lose its clearance in the middle of a
        // rising ankle arc. If that descent alone would pull down the
        // planted side, retain part of the rise, never lower the sole.
        let height = (span2(bend) - rear*rear).max(0.).sqrt();
        let reversal = smoothstep(0.10,0.55,self.velocity.y)
            * smoothstep(0.40,1.10,(prior.lift-lift)/dt);
        let up = gain * reversal * (leg.y-height).max(0.)
            .min((-current.y-0.20*dt).max(0.)).min(0.60*dt).min(0.015*length);
        if up > 0. {
            return (Vec3::Y * up, ReleaseReach {
                protected_rise: up/dt, ..Default::default()
            });
        }

        // A true reversal at toe-off can leave the knee nearly extended
        // until the very next swing sample. Reserve a little flexion
        // against the existing pelvis rise cap, at the solved lateral gap.
        let lead = if prior.lead > 0. {
            // Decay the position lead, never integrate it as another kick.
            prior.lead * (-dt/0.024).exp() * (1. - smoothstep(0.055,0.095,age))
        } else {
            let recoil = smoothstep(0.005,0.065,-previous.min(dz/dt));
            let angle = (bend + 90_f32.to_radians()*dt).min(0.60);
            let y = leg.y + 0.60*dt;
            let need = rear - (span2(angle) - y*y).max(0.).sqrt();
            gain * recoil * (0.36*need).max(0.).min(0.25*dt).min(0.006*length)
                .min((1.56*dt-dz).max(0.))
        };
        if lead == 0. && prior.lead == 0. { return none; }
        // Remove the old contribution when evaluating the original path's
        // acceleration limiter. Otherwise the prior lead can be counted
        // in both the ankle position and the velocity on the next frame.
        let raw = step + ahead * prior.lead;
        let unassisted = Self { velocity:self.velocity-ahead*prior.rate, ..self };
        let source = (raw + unassisted.free_path(raw,ahead,lift,dt,age)).dot(ahead);
        let requested = source + lead - prior.lead - dz;
        let slack = ((span2(bend)-leg.y*leg.y).max(0.).sqrt()-rear).max(0.);
        let room = ((previous.max(0.)+90.*dt)*dt-dz).max(0.);
        let extra = requested.clamp(-slack.min(dz.max(0.)).min(0.45*dt),room.min(0.25*dt));
        let remaining = (prior.lead + dz + extra - source).clamp(0.,lead.max(prior.lead));
        let next = ReleaseReach {
            lift: 0., lead: if remaining > 1e-5 { remaining } else { 0. },
            rate: (remaining-prior.lead)/dt,
            protected_rise: 0.,
        };
        (ahead*extra, next)
    }

    // After retaining height on a descending ankle, an extending knee
    // can reverse straight into the fast flexion ceiling. Share only the
    // excess above the ordinary near-extension ramp on the next solve.
    // The existing reach solve still protects the free sole and support.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn rebound_flexion(
        self, prior: ReleaseReach, rate: f32, incoming: f32, rear: f32,
        lift: f32, age: f32, dt: f32,
    ) -> f32 {
        if !(1e-4..=0.05).contains(&dt)
            || !(0.0..0.13).contains(&age) || !self.velocity.is_finite()
            || ![prior.protected_rise, prior.lift, rate, incoming, rear, lift]
                .into_iter().all(f32::is_finite)
        { return rate; }
        // A rapidly falling ankle can drive the same reversal with a few
        // millimetres of reach left, before height protection is necessary.
        let falling = 0.75 * smoothstep(0.45,0.85,-self.velocity.y)
            * smoothstep(90_f32.to_radians(),180_f32.to_radians(),-incoming);
        let mix = smoothstep(0.,0.04,prior.protected_rise).max(falling)
            * smoothstep(0.10,0.19,-self.velocity.y)
            * smoothstep(8_f32.to_radians(),30_f32.to_radians(),-incoming)
            * smoothstep(0.58,0.68,rear)
            * smoothstep(0.014,0.024,prior.lift)
            * smoothstep(0.008,0.016,lift)
            * smoothstep(0.025,0.045,age) * (1. - smoothstep(0.09,0.13,age));
        let excess = (rate - 19000_f32.to_radians()*dt).max(0.);
        rate - mix * (0.65*excess).min(66_f32.to_radians())
    }

    pub(super) fn ease(self, motion:Vec3, lift:f32,dt:f32,elapsed:f32)->Vec3{
        if elapsed>=0.065 || self.carry==0. || !(1e-4..=0.1).contains(&dt) || lift<=0.001 {
            return Vec3::ZERO;
        }
        let mix=0.40*self.carry*(1.-smoothstep(0.,0.065,elapsed));
        let mut d=((self.velocity*dt-motion)*mix).clamp_length_max(0.012);
        d.y=d.y.clamp(-0.45*lift,0.);
        d
    }
}

#[cfg(test)]
#[test]
fn trailing_release_preserves_the_lane_and_retires_the_lead() {
    for hz in [30_f32,60.,120.] {
        let dt = 1./hz;
        for dir in [Vec3::Z,Vec3::X,Vec3::NEG_X] {
            let side = Vec3::Y.cross(dir);
            let mut onset = Onset::default();
            onset.record((dir*0.11+Vec3::Y*0.53)*dt,dt,None,true);
            let step = (-dir*0.50+Vec3::Y*1.4+side*0.14)*dt;
            let ordinary = onset.free_path(step,dir,0.023,dt,dt);
            let reach = |width:f32,age:f32,lift:f32,last:f32,d:f32| onset.release_reach(
                ReleaseReach{lift:last,..Default::default()},step,ordinary,dir,
                side*width+Vec3::Y*0.582+dir*0.592,[0.435545,0.408640],
                21.7_f32.to_radians(),lift,age,d,
            );
            let (offset,mut next) = reach(0.034,dt,0.023,0.007,dt);
            assert!(offset.dot(dir) > 0. && offset.length() <= 0.25*dt + 1e-6);
            assert_eq!(offset.dot(side),0.);
            assert_eq!(offset.y,0.);
            assert_eq!(reach(-0.034,dt,0.023,0.007,dt).0,offset);
            assert_eq!(reach(0.034,dt,0.,0.007,dt).0,Vec3::ZERO);
            assert_eq!(reach(0.034,dt,0.023,0.,dt).0,Vec3::ZERO);
            assert_eq!(reach(0.034,0.,0.023,0.007,dt).0,Vec3::ZERO);
            assert_eq!(reach(0.034,0.12,0.023,0.007,dt).0,Vec3::ZERO);
            assert_eq!(reach(0.034,dt,0.023,0.007,0.).0,Vec3::ZERO);
            next.lift = 0.023;
            onset.record(step+ordinary+offset,dt,None,true);
            let back = dir*2.8*dt;
            let adjusted = onset.free_path(back,dir,0.032,dt,2.*dt);
            let (fade,after) = onset.release_reach(next,back,adjusted,dir,
                side*0.025+Vec3::Y*0.559+dir*0.589,[0.435545,0.408640],
                20_f32.to_radians(),0.032,2.*dt,dt);
            assert!(after.lead < next.lead && fade.y == 0. && fade.dot(side) == 0.);
            assert!((back+adjusted+fade).dot(dir) >= 0.);
        }
    }
}

#[cfg(test)]
#[test]
fn trailing_descent_shares_only_the_fitted_height_shortage() {
    for hz in [30_f32,60.,120.] {
        let dt = 1./hz;
        for dir in [Vec3::X,Vec3::NEG_X] {
            let side = Vec3::Y.cross(dir);
            let mut onset = Onset::default();
            onset.record((Vec3::Y*0.93+dir*0.33)*dt,dt,None,true);
            let step = (Vec3::NEG_Y*0.82 + dir*1.28)*dt;
            let calc = |rear:f32,drop:f32,lift:f32| onset.release_reach(
                ReleaseReach { lift:0.0598, ..Default::default() },step,Vec3::ZERO,
                dir,side*0.0626+Vec3::Y*drop+dir*rear,[0.435545,0.408640],
                17_f32.to_radians(),lift,0.06,dt,
            ).0;
            let up = calc(0.630,0.560,0.0286);
            assert!(up.y > 0. && up.y <= 0.60*dt + 1e-6 && (step+up).y < 0.);
            assert!(up.x == 0. && up.z == 0.);
            assert_eq!(calc(0.590,0.560,0.0286),Vec3::ZERO);
            assert_eq!(calc(0.630,0.520,0.0286),Vec3::ZERO);
            assert_eq!(calc(0.630,0.560,0.0598),Vec3::ZERO);
            assert_eq!(calc(0.630,0.560,0.),Vec3::ZERO);
        }
    }
}

#[cfg(test)]
#[test]
fn reserve_needs_a_real_recoil_or_vertical_reversal() {
    let dt = 1_f32/60.;
    let step = Vec3::new(0.0158,0.0074,0.0175);
    let solve = |speed:f32,prior:f32,width:f32| {
        let mut onset = Onset::default();
        onset.record(Vec3::Z*speed*dt,dt,None,true);
        let ordinary = onset.free_path(step,Vec3::Z,0.024,dt,2.*dt);
        onset.release_reach(ReleaseReach { lift:prior, ..Default::default() },
            step,ordinary,Vec3::Z,Vec3::new(width,0.5813,0.5883),
            [0.435545,0.408640],21.51_f32.to_radians(),0.024,2.*dt,dt).0
    };
    assert_eq!(solve(0.08,0.0318,0.0459),Vec3::ZERO);
    assert_eq!(solve(-0.08,0.0015,0.0459),Vec3::ZERO);
    let d = solve(-0.08,0.0318,0.0459);
    assert!((0.003..0.0042).contains(&d.z));
    assert_eq!(d.x,0.);
    assert_eq!(d.y,0.);
    assert!(solve(-0.08,0.0318,0.0).z < d.z);
}

#[cfg(test)]
#[test]
fn rebound_requires_a_protected_or_fast_descending_free_ankle_and_extension() {
    for hz in [30_f32,60.,120.] {
        let dt = 1./hz;
        let incoming = -45_f32.to_radians();
        let rate = release_rate(17.5_f32.to_radians(),incoming,dt,false);
        let last = ReleaseReach { protected_rise: 0.25, lift: 0.030, ..Default::default() };
        for dir in [Vec3::X,Vec3::NEG_X] {
            let solve = |prior,dy:f32,speed,rear,lift,age| {
                let mut onset = Onset::default();
                onset.record((dir + Vec3::Y*dy)*dt,dt,None,true);
                onset.rebound_flexion(prior,rate,speed,rear,lift,age,dt)
            };
            let limited = solve(last,-0.25,incoming,0.72,0.021,0.08);
            assert!(limited < rate && limited >= 19000_f32.to_radians()*dt);
            assert!(rate-limited <= 66_f32.to_radians()+1e-6);
            let ordinary = ReleaseReach { protected_rise: 0., ..last };
            assert_eq!(solve(ordinary,-0.25,incoming,0.72,0.021,0.08),rate);
            let extending = -210_f32.to_radians();
            assert!(solve(ordinary,-0.93,extending,0.72,0.019,0.083) < rate);
            assert_eq!(solve(ordinary,-0.93,incoming,0.72,0.019,0.083),rate);
            assert_eq!(solve(ordinary,0.93,extending,0.72,0.019,0.083),rate);
            assert_eq!(solve(ordinary,-0.93,extending,0.72,0.,0.083),rate);
            assert_eq!(solve(last,0.25,incoming,0.72,0.021,0.08),rate);
            assert_eq!(solve(last,-0.25,-incoming,0.72,0.021,0.08),rate);
            assert_eq!(solve(last,-0.25,incoming,-0.35,0.021,0.08),rate);
            assert_eq!(solve(last,-0.25,incoming,0.72,0.,0.08),rate);
            assert_eq!(solve(last,-0.25,incoming,0.72,0.021,0.),rate);
            assert_eq!(solve(last,-0.25,incoming,0.72,0.021,0.15),rate);
        }
    }
}

#[cfg(test)]
#[test]
fn forward_recovery_is_bounded_at_release_and_returns_to_the_source() {
    for hz in [30.,60.,120.] {
        let dt=1./hz;
        let mut state=Onset::default();
        state.record(Vec3::Z*dt*0.12,dt,Some(0.74),true);
        let motion=Vec3::Z*dt*4.52+Vec3::Y*0.004;
        let delta=state.free_path(motion,Vec3::Z,0.022,dt,dt);
        let adjusted=motion+delta;
        assert!(adjusted.z>=0. && adjusted.z<=motion.z);
        assert!((adjusted.z/dt-0.12-90.*dt).abs()<1e-5);
        assert_eq!(adjusted.y,motion.y);
        assert_eq!(state.free_path(motion,Vec3::Z,0.,dt,dt),Vec3::ZERO);
        assert_eq!(state.free_path(motion,Vec3::Z,0.022,dt,0.16),Vec3::ZERO);
        state.record(Vec3::Z*dt*4.2,dt,None,true);
        assert_eq!(state.free_path(motion,Vec3::Z,0.022,dt,dt),Vec3::ZERO);
    }
}

#[cfg(test)]
#[test]
fn a_free_shoe_can_leave_a_short_step_without_recoiling_or_changing_lane() {
    for hz in [30.,60.,120.] {
        let dt = 1./hz;
        let mut state = Onset::default();
        state.record(Vec3::new(0.06,0.5,1.05)*dt, dt, Some(0.55), true);
        let swing = Vec3::new(-3.,1.3,-1.45)*dt;
        let apply = |v,h,t| state.free_path(v,Vec3::Z,h,dt,t);
        let d = apply(swing,0.014,dt);
        assert!(d.y.abs() < 1e-7 && d.x > 0. && d.z > 0.);
        assert!(((swing+d).x/dt).abs() <= 0.951);
        assert!((swing+d).z/dt >= -0.081);
        assert_eq!(apply(swing,0.,dt), Vec3::ZERO);
        assert_eq!(apply(swing,0.012,0.16), Vec3::ZERO);
        assert!(apply(Vec3::new(0.07,1.,2.)*dt,0.015,dt).length()<1e-8);
        let rot = Quat::from_rotation_y(-1.22);
        state.record(rot*(Vec3::new(0.06,0.5,1.05)*dt),dt,Some(0.55),true);
        let b=state.free_path(rot*swing,rot*Vec3::Z,0.014,dt,dt);
        assert!((rot*d-b).length()<1e-6);
        for sign in [1., -1.] {
            state.record(sign*Vec3::X*2.*dt,dt,Some(0.55),true);
            for vx in [-1.2, -0.12, 0., 0.08, 0.94, 2.4] {
                let target = Vec3::X*vx*dt;
                let correction = state.free_path(target,Vec3::Z,0.024,dt,0.);
                let reached = target + correction;
                assert!(reached.x*vx >= -1e-9 && reached.x.abs()<=target.x.abs()+1e-8);
                assert_eq!(reached.y,0.);
                assert_eq!(reached.z,0.);
            }
        }
    }
}

#[cfg(test)]
#[test]
fn bent_push_off_is_local_to_the_released_shoe() {
    let mut first=Onset::default();
    let dt=1./60.;
    let leap=Vec3::new(0.023,0.044,0.017);
    for bend in [0.1,0.45,0.81] {
        first.record(Vec3::new(0.002,0.029,0.024),dt,Some(bend),false);
        let d=first.ease(leap,0.032,dt,dt);
        if bend<0.5 {assert_eq!(d,Vec3::ZERO)}
        else {
            assert!(d.x<0. && d.y<0. && d.z>0. && d.length()<=0.012001);
            assert_eq!(first.ease(leap,0.,dt,dt),Vec3::ZERO);
            assert!(first.ease(leap,0.003,dt,dt).y>=-0.001351);
            assert_eq!(first.ease(leap,0.032,dt,0.065),Vec3::ZERO);
        }
    }
    first.record(leap,0.,None,false);
    assert_eq!(first.ease(leap,0.032,dt,dt),Vec3::ZERO);
}

#[cfg(test)]
#[test]
fn opening_swing_gives_back_its_lead_before_forward_motion() {
    let state = Onset::default();
    for hz in [30., 60., 120.] {
        let dt = 1. / hz;
        let step = Vec3::new(1.8, 0.20, -1.1) * dt;
        let mut last = 2. * dt;
        for i in 0..=15 {
            let t = i as f32 * 0.01;
            let early = state.opening_path(step, Vec3::Z, 0.017, dt, t);
            let walk = state.free_path(step, Vec3::Z, 0.017, dt, t);
            assert!(early.z <= last + 1e-6 && early.z >= 0.);
            assert!(early.z <= walk.z + 1e-6);
            if (7..14).contains(&i) { assert!(early.z < walk.z); }
            assert!((early.x - walk.x).abs() < 1e-6);
            assert_eq!(early.y, 0.);
            assert_eq!(state.opening_path(step, Vec3::Z, 0., dt, t), Vec3::ZERO);
            let forward = Vec3::Z * 3.7 * dt;
            assert_eq!(state.opening_path(forward, Vec3::Z, 0.018, dt, t),
                state.free_path(forward, Vec3::Z, 0.018, dt, t));
            last = early.z;
        }
    }
}

#[cfg(test)]
#[test]
fn a_free_opening_shoe_changes_direction_before_it_accelerates() {
    for hz in [30., 60., 120.] {
        let dt = 1. / hz;
        let approach = Vec3::Z * 1.94 * dt;
        let mut onset = Onset::default();
        onset.record(Vec3::NEG_Z * 0.08 * dt, dt, None, true);
        let start = |lift, age| onset.opening_path(approach, Vec3::Z, lift, dt, age);
        let peak = start(0.022, 0.05);
        assert!(peak.z <= 0. && peak.y == 0. && peak.x == 0.);
        let expected = (1.94_f32).min(90. * dt) * dt;
        assert!(((peak + approach).z - expected).abs() < 1e-6);
        assert_eq!(start(0., 0.05), Vec3::ZERO);
        assert_eq!(start(0.022, 0.088), Vec3::ZERO);
        assert_eq!(onset.free_path(approach, Vec3::Z, 0.022, dt, 0.05), Vec3::ZERO);
        let middle = start(0.022, 0.072);
        assert!((middle.z - 0.5 * peak.z).abs() < 1e-6);
        onset.record(Vec3::NEG_Z * 1.15 * dt, dt, None, true);
        let reversal = Vec3::Z * 1.20 * dt;
        let change = onset.opening_path(reversal, Vec3::Z, 0.022, dt, 0.133);
        let fade = 1. - smoothstep(0.084, 0.15, 0.133);
        assert!(change.z <= 0. && (change + reversal).z >= 0.);
        assert!((change.z + (1.20 - (90. * dt - 1.15).max(0.)).max(0.) * dt * fade).abs() < 1e-6);
        assert_eq!(onset.free_path(reversal, Vec3::Z, 0.022, dt, 0.133), Vec3::ZERO);
        onset.record(Vec3::Z * 0.26 * dt, dt, None, true);
        assert_eq!(onset.opening_path(approach, Vec3::Z, 0.022, dt, 0.05), Vec3::ZERO);
    }
}

#[cfg(test)]
#[test]
fn a_permitted_toe_roll_does_not_brake_the_late_departure() {
    for hz in [50., 60., 90., 120.] {
        let dt = 1. / hz;
        for ahead in [Vec3::Z, Vec3::X, Vec3::new(-0.6, 0., 0.8)] {
            let step = ahead * (1.94 * dt);
            let correction = |speed: f32| {
                let mut foot = Onset::default();
                foot.record(-ahead * (speed * dt), dt, None, true);
                foot.opening_path(step, ahead, 0.022, dt, 0.088)
            };
            for roll in [0., 0.04, 0.079, 0.08] {
                assert!(correction(roll).length() < 1e-7);
            }
            // A genuine reversal still slows the free ankle. More recoil
            // must not accelerate the new step or reverse its travel.
            let slow = correction(0.25).dot(ahead);
            let fast = correction(0.65).dot(ahead);
            assert!(fast < slow && slow < 0. && fast >= -step.length());
        }
    }
}
