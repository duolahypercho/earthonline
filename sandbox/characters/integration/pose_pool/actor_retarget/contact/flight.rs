// SPDX-License-Identifier: Apache-2.0
//! Opt-in forward walking for the fitted hero and for measured regular flights.
//! The caller owns the route. Airborne, pivot and non-walk overrides stay out.
use super::{ANKLES, ActorRest, BipPose, Footing, Tread};
use anyhow::Result;
use glam::{Quat, Vec3};

// Progress of the free shoe within one step. The route still chooses
// the supporting foot, tread number, body phase and time of each handoff.
fn rapid_flight_swing(
    phase: f32,
    cadence: f32,
    tracks: Option<&Footing>,
    stop: Option<(f64, f64)>,
) -> (f32, f32) {
    let regular = ((phase - 0.050) / 0.90).clamp(0., 1.);
    // Only start after the ordinary loaded heel roll has faded out.
    // A planned stop owns the entire flight, including its restart.
    if stop.is_some() || !cadence.is_finite() || cadence <= 3.9
        || !tracks.is_some_and(|t| {
            t.fitted_walk && t.push_off && t.balance && t.blocked_travel.is_none()
                && !t.standing && !t.braking && !t.slowing && t.turn.is_none()
        })
    {
        return (regular, 1.);
    }
    // Use the measured sample period. On narrow treads a shortened
    // handoff can otherwise lie entirely between adjacent observations.
    // Keep the ordinary arc when the input is too coarse to shorten it.
    let interval = tracks.map_or(0., |t| t.dt.max(0.)) * cadence;
    if interval >= 0.10 {
        return (regular, 1.);
    }
    let rapid = crate::pose_pool::smoothstep(3.9, 4.2, cadence)
        * (1. - crate::pose_pool::smoothstep(0.087, 0.10, interval));
    let pad = (0.050 - 0.014 * rapid).max(0.5 * interval + 1e-6).min(0.050);
    let s = ((phase - pad) / (1. - 2. * pad)).clamp(0., 1.);
    // Share acceleration across lift and landing. The derivative inside
    // the swing stays in [0.95, 1.05] relative to the linear progression.
    let turn = 4. * std::f32::consts::PI;
    let progress = s - (0.05 * rapid / turn) * (turn * s).sin();
    // Reduce only the airborne pitch. Retain the complete clearance arc
    // and the fitted shoe's per-point riser and support tests below.
    (progress.clamp(0., 1.), 1. - (2. / 3.) * rapid)
}

impl ActorRest {
    // A motion-matched ankle lock belongs to the reference skeleton. The
    // worn sole needs a flat stance between heel strike and toe-off.
    pub(in crate::pose_pool) fn player_roll(&self, pose: &mut BipPose) {
        for (i, ankle) in ANKLES.into_iter().enumerate() {
            let toe = ankle + 1;
            let heel = pose.pos[ankle].y - self.bind[ankle][1];
            let z = pose.pos[ankle].z - pose.pos[0].z;
            let across = pose.dq[ankle] * Vec3::X;
            let yaw = (-across.z).atan2(across.x);
            let pitch = self.sole_pitch[i];
            let flat = Quat::from_rotation_y(yaw) * Quat::from_rotation_x(pitch);
            let roll = crate::pose_pool::smoothstep(0.009, 0.125, heel);
            let strike = crate::pose_pool::smoothstep(0.135, 0.33, z);
            let toe_local = pose.dq[ankle].inverse() * pose.dq[toe];
            let q = flat.slerp(pose.dq[ankle], roll).normalize();
            let heel_first = flat * Quat::from_rotation_x(-0.23 * strike);
            pose.dq[ankle] = heel_first.slerp(q, 1. - strike).normalize();
            pose.dq[toe] = (pose.dq[ankle] * Quat::IDENTITY.slerp(toe_local, roll * (1. - strike)))
                .normalize();
            pose.pos[toe] = pose.pos[ankle] + pose.dq[ankle] * self.offset[toe];
            // Resolve the controller's millimetre residuals against the
            // fitted shoe. Forward motion still supplies the swing floor.
            let h = self.shoes[i].lowest(pose, &self.bind, ankle).0;
            let behind = crate::pose_pool::smoothstep(0.18, 0.30, -z);
            let settle = 0.013 + 0.012 * behind;
            // A search change can briefly reverse a clearly airborne
            // ankle. Keep the trailing toe clear until the heel descends.
            let clear = 0.032 * behind * crate::pose_pool::smoothstep(0.11, 0.15, heel);
            let dy = (h * crate::pose_pool::smoothstep(settle, 0.045, h)).max(clear) - h;
            pose.pos[ankle].y += dy;
            pose.pos[toe].y += dy;
        }
    }

    /// A trailing ankle can lag well behind its animation sample when the
    /// matched stride is short. Use the last world contact to start rolling
    /// before the leg runs out of reach. Preserve the measured swing gap.
    pub(in crate::pose_pool) fn trail_heel(
        &self, pose: &mut BipPose, tracks: &Footing, origin: Vec3, rotation: Quat, scale: f32,
    ) {
        use crate::pose_pool::smoothstep;
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let Some(prev) = tracks.feet[i] else { continue };
            let local = rotation.inverse() * (prev.origin - origin + prev.pivot[0]) / scale;
            let hip = foot - 2;
            let reach = self.offset[hip + 1].length() + self.offset[foot].length();
            let extension = (pose.pos[hip].z - local.z) / reach;
            if extension <= 0.30 { continue; }
            let front = pose.dq[foot] * Vec3::Z;
            let current = (-front.y).clamp(-1., 1.).asin() - self.sole_pitch[i];
            let gap = self.shoes[i].lowest(pose, &self.bind, foot).0;
            // Advance the clip's own pitch and let the foot catch up
            // during swing. A fixed pitch target makes the knee snap
            // when the source passes that angle at the end of stance.
            let angle = 0.28 * smoothstep(0.30, 0.49, extension)
                * (1. - smoothstep(0.48, 1.28, current))
                * (1. - smoothstep(0.012, 0.053, gap));
            if angle <= 0. { continue; }
            let toe = foot + 1;
            let q = Quat::from_rotation_x(angle);
            pose.dq[foot] = (q * pose.dq[foot]).normalize();
            pose.dq[toe] = (q * pose.dq[toe]).normalize();
            pose.pos[toe] = pose.pos[foot] + q * (pose.pos[toe] - pose.pos[foot]);
            let dy = gap - self.shoes[i].lowest(pose, &self.bind, foot).0;
            pose.pos[foot].y += dy;
            pose.pos[toe].y += dy;
        }
    }

    /// Place alternating soles on a regular flight in the direction of travel.
    /// The authored pose supplies the upper body. Support phase follows
    /// measured route distance, so an unmoving root cannot cycle the legs.
    pub(in crate::pose_pool) fn stairs(
        &self,
        pose: &BipPose,
        scale: f32,
        distance: f64,
        run: f64,
        rise: f64,
        origin: Vec3,
        rotation: Quat,
        tracks: Option<&mut Footing>,
        stop: Option<(f64, f64)>,
    ) -> Result<BipPose> {
        use crate::pose_pool::smoothstep;
        use std::f32::consts::PI;

        let mut out = pose.clone();
        let up = rise > 0.;
        let width = run as f32 / scale;
        let height = rise as f32 / scale;
        let heading = if up { 1. } else { -1. };
        // Fit the shoe against the uphill riser, allowing the free end
        // to overhang the downhill edge. Use the measured sole at rest.
        let push_off = tracks.as_ref().is_some_and(|t| t.push_off);
        // Reserve two extra millimetres behind the nosing on descent.
        // Otherwise the leading edge of the flexing ball can cut through
        // the corner while the next vertex is already past the tread.
        let margin = if up { 0.018 } else if push_off { 0.031 } else { 0.033 };
        let mut slots = [(0., 0.); 2];
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let shoe = &self.shoes[i];
            let ankle = Vec3::from(self.bind[foot]);
            let pitch = self.sole_pitch[i];
            let rot = Quat::from_rotation_x(pitch);
            let edge = shoe
                .points
                .iter()
                .map(|(p, _)| heading * (rot * (*p - ankle)).z)
                .fold(f32::NEG_INFINITY, f32::max);
            slots[i] = (heading * (0.5 * width - margin - edge), pitch);
        }
        let center = 0.5 * (slots[0].0 + slots[1].0);
        let behind = if up {
            center + 0.091 - width
        } else {
            center - 0.091
        };
        let steps = distance / run;
        let offset = f64::from(behind) / f64::from(width);
        // A stop during swing must not suspend a shoe over a riser.
        // Finish the current transfer while braking, then return to the
        // normal phase over the next steps without moving the actual root.
        let mut cycle = steps - offset;
        if let Some((mark, braking)) = stop {
            let arrival = mark / run - offset;
            let end = (arrival - 0.08).ceil();
            let ease = |t: f64| t * t * (3. - 2. * t);
            let recovery = if tracks.as_ref().is_some_and(|t| t.blocked_travel.is_some()) {
                3.5
            } else {
                1.65
            };
            let released = ((distance - mark) / (recovery * run)).clamp(0., 1.);
            let correction = if let Some(free) = tracks.as_ref().and_then(|t| t.blocked_travel) {
                // Continue the airborne shoe with its incoming velocity,
                // finishing at rest. Return an early lift to the last tread.
                let phase = arrival.rem_euclid(1.);
                let delta = if phase < 0.28 { -phase } else { 1. - phase };
                let slope = (free / run).min(3. * delta.abs());
                delta * ease(braking) + slope * braking * (1. - braking).powi(2)
            } else {
                (end - arrival) * ease(braking)
            };
            cycle += correction * (1. - ease(released));
        }
        // The controller leans its whole instance under acceleration.
        // Solve the feet upright in the heading frame, keeping the lean
        // above the hips and both support points on their treads.
        let forward = rotation * Vec3::Z;
        let upright = rotation.inverse() * Quat::from_rotation_y(forward.x.atan2(forward.z));
        let index = cycle.floor();
        let phase = (cycle - index) as f32;
        let stance = index.rem_euclid(2.) as usize;
        let base_y = (index - (steps + 0.5).floor()) as f32 * height;
        let base_z = (index - steps) as f32 * width;
        let wave = (PI * phase).sin();
        // Fast flights spend only a handful of samples in push-off.
        // Taper the extra lift and extension as the step period shortens.
        let cadence = tracks.as_ref().map_or(0., |t| t.speed / width);
        let (stride, quick_gain) = rapid_flight_swing(phase, cadence, tracks.as_deref(), stop);
        let walk = 1. - smoothstep(2.4, 3.9, cadence);
        let balance = tracks.as_ref().is_some_and(|t| t.balance);
        let loading = if balance { walk } else { 0. };
        // Load the support side before the free shoe leaves. When blocked
        // early, the route stays behind the foot completing its ascent.
        // Keep more weight on the lower tread until travel resumes.
        let mut sway = 0.031 * wave;
        if loading > 0. {
            sway += loading * (0.043 * (PI * (phase + 0.045)).sin() - sway);
            if up && let Some((mark, braking)) = stop
                && tracks.as_ref().is_some_and(|t| t.blocked_travel.is_some())
            {
                let arrival = (mark / run - offset).rem_euclid(1.) as f32;
                if arrival >= 0.28 {
                    let hold = smoothstep(0., 1., braking as f32)
                        * (1. - smoothstep(0., 0.60, ((distance - mark) / run) as f32));
                    let trail = (0.32 * width * (1. - arrival)).min(0.055);
                    sway -= loading * hold * (trail + 0.006) * (PI * phase).cos();
                }
            }
        }
        // With one shoe on each tread it is possible to keep the soles
        // perfectly still yet freeze mid-push. Ease into extension only
        // after the closing foot has come down. Its target and the route
        // stay with the stair solver. The loading leg keeps a reach reserve.
        let mut settle=0.;
        if let Some((mark,braking))=stop && let Some(t)=tracks.as_ref() {
            let forward=((distance-mark)/run) as f32;
            let target=loading*smoothstep(0.36,0.94,braking as f32)
                *(1.-smoothstep(0.,0.44,forward));
            let time=if target>t.stair_rest {0.135} else {0.057};
            let alpha=1.-(-t.dt.clamp(0.,0.1)/time).exp();
            settle=(t.stair_rest+(target-t.stair_rest)*alpha).clamp(0.,1.);
            if !up {settle=0.;}
            // Share some load with the higher tread after an unexpected
            // stop. A moving foot keeps its original transfer arc.
            sway*=1.-0.76*settle;
        }
        let mut pressure = [0; 2];
        let mut on_tread = [false; 2];
        let mut targets = [Vec3::ZERO; 2];
        let mut limit = f32::INFINITY;
        let root = pose.pos[0];
        let shift = Vec3::new(
            (if stance == 0 { sway } else { -sway }) - 0.84 * root.x,
            0.,
            -0.8 * root.z + settle*(0.087 * width).min(0.030),
        );
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let (slot, pitch) = slots[i];
            let mut z = base_z + slot;
            let mut y = base_y;
            let mut toe_bend = 0.;
            let mut roll = 0.;
            if i != stance {
                let s = if up { stride } else { 1. - stride };
                let arc = (PI * s).sin().powi(2);
                z += heading * width * (2. * smoothstep(0.235, 1., s) - 1.);
                y += height.abs() * (2. * smoothstep(0., 0.75, s) - 1.) + 0.052 * arc;
                if up && loading > 0. {
                    // Give the toe room over the riser without delaying
                    // liftoff or changing the landing on the next tread.
                    y += 0.012 * loading * arc * (1. - smoothstep(0.38, 0.72, s));
                }
                // Release the heel before taking the forefoot away from
                // the edge. Keep the ball of the shoe over the tread as
                // the ankle arcs forward. The leading toe then levels.
                let heel = smoothstep(0., 0.245, stride)
                    * (1. - smoothstep(0.245, 0.78, stride));
                let quick = if up {
                    0.23 * smoothstep(0., 0.43, s) * (1. - smoothstep(0.43, 0.9, s))
                } else {
                    0.155 * arc
                };
                let slow = if up { 0.275 * heel } else { 0.20 * heel + 0.055 * arc };
                let quick = quick * quick_gain;
                roll = quick + walk * (slow - quick);
                let push = walk * (1. - smoothstep(0.12, 0.5, stride));
                z += push * (self.bind[foot][1] * roll.sin() + 0.17 * (1. - roll.cos()));
            }
            // Raise the heel during late stance. Keep the original swing
            // trajectory and liftoff time, including on short steps.
            let u = if i == stance { phase - 1. } else { phase };
            let planted = if i == stance { base_z + slot } else { base_z + slot - width };
            let mut transfer = 0.;
            if push_off && walk > 0. && (-0.105..0.29).contains(&u) {
                let active = stop.map_or(1., |(mark, braking)| {
                    let resumed = ((distance - mark) / (0.22 * run)).clamp(0., 1.) as f32;
                    1. - smoothstep(0.25, 1., braking as f32) * (1. - smoothstep(0., 1., resumed))
                });
                let load = smoothstep(-0.105, 0.061, u);
                let fade = 1. - smoothstep(0.05, 0.28, u);
                let push = walk * active * load * fade;
                roll += push * if up { 0.11 } else { 0.088 };
                // Braking already attenuates the heel rotation. Scaling
                // the toe twice would point it through the step edge
                // during braking and in the first moments of restart.
                toe_bend = 1.16 * roll * walk * fade;
                // Fade the pitch as the actor stops, while retaining the
                // support constraint until the swing actually begins.
                transfer = 1. - smoothstep(0.05, 0.185, u);
                let ball = self.offset[foot + 1];
                z += push * self.bind[foot][1] * if up { 0.11 } else { 0.088 };
                // The toe extends relative to the shin. Let the loaded
                // part of the shoe hinge about its measured ball.
                let from = Quat::from_rotation_x(pitch) * ball;
                let to = Quat::from_rotation_x(pitch + roll) * ball;
                z += transfer * (planted + from.z - to.z - z);
            }
            let q = Quat::from_rotation_x(pitch + roll);
            let ankle = Vec3::from(self.bind[foot]);
            let mut low = f32::INFINITY;
            let mut needed = f32::NEG_INFINITY;
            let mut pivot_shift = 0.;
            let toe_rot = Quat::from_rotation_x(pitch + roll - toe_bend);
            let ball = q * self.offset[foot + 1];
            for (j, (p, w)) in self.shoes[i].points.iter().enumerate() {
                let mut rel = q * (*p - ankle);
                if toe_bend != 0. {
                    let tip = ball + toe_rot * (*p - Vec3::from(self.bind[foot + 1]));
                    rel = rel.lerp(tip, *w);
                }
                low = low.min(rel.y);
                let step = ((z + rel.z - base_z) / width + 0.5).floor();
                let floor = base_y + step * height - rel.y;
                if floor > needed {
                    needed = floor;
                    pressure[i] = j;
                    if toe_bend != 0. {
                        // A vertex at the ball can share both joint weights.
                        // Correct the residual against that material point.
                        let flat = Quat::from_rotation_x(pitch) * (*p - ankle);
                        pivot_shift = planted + flat.z - (z + rel.z);
                    }
                }
            }
            if toe_bend != 0. {
                z += pivot_shift * transfer;
            }
            let target = upright * Vec3::new(
                if i == 0 { 0.087 } else { -0.087 },
                if transfer == 1. { needed } else { (y - low).max(needed) },
                z,
            );
            let q = upright * q;
            on_tread[i] = transfer == 1. || (y - low - needed) * scale < 1e-5;
            targets[i] = target;
            out.dq[foot] = q;
            out.dq[foot + 1] = upright * toe_rot;
            out.pos[foot + 1] = target + q * self.offset[foot + 1];
            let hip = foot - 2;
            let reach = self.vertical_limit(hip, pose.pos[hip] + shift - target)?;
            limit = limit.min(reach);
        }
        let ground = base_y + height * (phase - if up { 1. } else { 0. });
        // Shift weight onto a straighter supporting leg while reserving
        // room to yield as the opposite foot touches down.
        let rest = self.bind[0][1] - 0.058 + 0.020 * wave * wave
            + walk * (0.021 + 0.002 * wave * wave);
        // Slow the rise into the next plant. Peak extension comes
        // before handoff. Never release a support or exceed leg reach.
        let rest = if up && loading > 0. {
            rest - loading * 0.009 * (2. * PI * (phase - 0.18)).cos()
        } else {
            rest
        };
        let late=(phase+0.92).fract().min(1.-(phase+0.92).fract());
        let accept=if up {loading*(1.-smoothstep(0.,0.21,late))}else{0.};
        let desired = ground + rest - root.y
            + settle*(0.25*height).min(0.039) - 0.005*accept*(1.-settle);
        let blend = (0.052 - (limit - desired).abs()).max(0.);
        let drop = desired.min(limit) - blend * blend / (4. * 0.052);
        for p in &mut out.pos[..47] {
            *p += shift + Vec3::Y * drop;
        }
        for (i, foot) in ANKLES.into_iter().enumerate() {
            let hip = foot - 2;
            out.pos[hip] += shift + Vec3::Y * drop;
            let pole = Vec3::new(if i == 0 { 0.12 } else { -0.12 }, 0., 1.);
            // Solve from the fitted rest axes. The sampled flat walk can
            // be on the other leg and would carry its shin twist across.
            out.dq[hip] = Quat::IDENTITY;
            out.dq[hip + 1] = Quat::IDENTITY;
            self.solve(&mut out, hip, targets[i], pole)?;
        }
        // Transfer the chest ahead of the hips when climbing. The
        // independent upper layer retains part of this spine rotation.
        let lean = if up {
            0.215 + 0.035 * (2. * PI * phase).cos()
        } else {
            0.073
        };
        out.rotate_subtree(crate::pose_pool::J_SPINE, Quat::from_rotation_x(lean));
        if let Some(t) = tracks {
            t.stair_rest=settle;
            if loading > 0. {
                let reach = (2. * PI * (phase - 0.075)).cos();
                let pitch = if up {
                    // Reach over the next support before transferring load.
                    // Hold the torso over both feet through the pause.
                    let hold = stop.map_or(0., |(mark, braking)| {
                        smoothstep(0., 1., braking as f32)
                            * (1. - smoothstep(0., 0.60, ((distance - mark) / run) as f32))
                    });
                    let forward = (2. * PI * (phase - 0.01)).cos();
                    0.235 + (1. - hold) * (0.021 + 0.039 * forward) - 0.051*settle
                } else {
                    0.078 + 0.012 * reach
                };
                t.stair_lean = Some((pitch, loading * 0.94));
            }
            let forward = rotation * Vec3::Z;
            t.feet = std::array::from_fn(|i| {
                let foot = ANKLES[i];
                let (point, toe_weight) = self.shoes[i].points[pressure[i]];
                let mut shoe = Tread {
                    heading: forward.x.atan2(forward.z),
                    twist: 0.,
                    point,
                    toe_weight,
                    edge: None,
                    origin,
                    pivot: [foot, foot + 1].map(|j| rotation * out.pos[j] * scale),
                    rotation: [foot, foot + 1].map(|j| rotation * out.dq[j]),
                    error: 0.,
                    planted: None,
                };
                if on_tread[i] {
                    let mut at = origin + shoe.previous(&self.bind, foot, scale);
                    // A sole can change lowest vertex even when both points
                    // remain in contact. Accumulate motion of the same
                    // material point, matching the ordinary roll audit.
                    if let Some(prev) = t.feet[i]
                        && let Some(start) = prev.planted
                    {
                        let before = prev.previous(&self.bind, foot, scale);
                        let after = Tread {
                            point: prev.point,
                            toe_weight: prev.toe_weight,
                            ..shoe
                        }
                        .previous(&self.bind, foot, scale);
                        let delta = (origin - prev.origin) + (after - before);
                        at.x = start.x + delta.x;
                        at.z = start.z + delta.z;
                    }
                    shoe.planted = Some(at);
                }
                Some(shoe)
            });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_short_flight_keeps_a_handoff_sample_across_tread_widths_and_clock_offsets() {
        for fps in [30., 60., 120.] {
            let track = Footing {
                fitted_walk: true, balance: true, push_off: true, dt:1./fps,
                ..Default::default()
            };
            for width in [0.27,0.30,0.32,0.36] {
                for speed in [1.20,1.30,1.35,1.49] {
                    let rate = speed / width;
                    let interval = rate * track.dt;
                    if rate <= 3.9 { continue; }
                    let stride = |p| rapid_flight_swing(p, rate, Some(&track), None);
                    for k in 0..=128 {
                        let before = interval * k as f32 / 128.;
                        if interval < 0.10 {
                            // At least one of the two samples adjacent
                            // to a change of support has both soles down.
                            assert!(stride(1.-before).0 == 1. || stride(interval-before).0 == 0.);
                        } else {
                            let p = k as f32 / 128.;
                            assert_eq!(stride(p), (((p-0.05)/0.90).clamp(0.,1.),1.));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn rapid_flight_progress_preserves_handoffs_and_excludes_interruptions() {
        let track = Footing {
            fitted_walk: true, balance: true, push_off: true, ..Default::default()
        };
        let fast = 1.35_f32 / 0.32;
        for i in 0..=128 {
            let phase = i as f32 / 128.;
            let ordinary = (((phase - 0.050) / 0.90).clamp(0., 1.), 1.);
            for cadence in [0., 0.64 / 0.32, 3.9, f32::NAN] {
                assert_eq!(rapid_flight_swing(phase, cadence, Some(&track), None), ordinary);
            }
            assert_eq!(rapid_flight_swing(phase, fast, None, None), ordinary);
            for brake in [0., 0.5, 1.] {
                assert_eq!(rapid_flight_swing(phase, fast, Some(&track), Some((0.48, brake))), ordinary);
            }
            let mut blocked = track;
            blocked.blocked_travel = Some(0.192);
            let mut source = track;
            source.push_off = false;
            let mut unbalanced = track;
            unbalanced.balance = false;
            let mut braking = track;
            braking.braking = true;
            for other in [blocked, source, unbalanced, braking] {
                assert_eq!(rapid_flight_swing(phase, fast, Some(&other), None), ordinary);
            }
        }
        for cadence in [3.9, 3.91, 4.05, 4.19, 4.2, fast] {
            let swing = |phase| rapid_flight_swing(phase, cadence, Some(&track), None);
            assert_eq!(swing(0.).0, 0.);
            assert_eq!(swing(1.).0, 1.);
            assert!((swing(0.5).0 - 0.5).abs() < 1e-6);
            let mut prior = 0.;
            for i in 0..=1024 {
                let phase = i as f32 / 1024.;
                let (s, gain) = swing(phase);
                assert!((0.0..=1.0).contains(&s) && gain >= 1. / 3. - 1e-6 && gain <= 1.);
                assert!(s >= prior && s - prior <= 1.17 / 1024.);
                assert!((s + swing(1. - phase).0 - 1.).abs() < 1e-6);
                prior = s;
            }
        }
        for boundary in [3.9, 4.2] {
            let sample = |rate| rapid_flight_swing(0.21, rate, Some(&track), None);
            let (a, b) = sample(boundary - 1e-5);
            let (c, d) = sample(boundary + 1e-5);
            assert!((c - a).abs() < 1e-6 && (d - b).abs() < 1e-6);
        }
        let sample = |phase| rapid_flight_swing(phase, fast, Some(&track), None);
        assert_eq!(sample(0.0355).0, 0.);
        assert_eq!(sample(0.9645).0, 1.);
        assert!(sample(0.045).0 > 0. && sample(0.955).0 < 1.);
        assert!((sample(0.5).1 - 1. / 3.).abs() < 1e-6);
    }

    #[test]
    fn a_stair_stop_keeps_both_shoes_on_their_steps_through_body_pitch() {
        let bind: Vec<_> = crate::humans::bind()
            .pos
            .into_iter()
            .map(|p| p.to_array())
            .collect();
        let shoes = super::super::shoe_fixture(&bind);
        let rest = ActorRest::with_footwear(&bind, &shoes).unwrap();
        let source = BipPose::bind(&bind);
        for rise in [-0.15_f64, 0.15] {
            for mark in [0.16, 0.31, 0.43] {
                let floor = |z: f64| (rise * (z / 0.32 + 0.5).floor()) as f32;
                let origin = Vec3::new(0., floor(mark), mark as f32);
                let mut ankles = [None; 2];
                for lean in [0., -0.012, 0.009, 0.] {
                    let rotation = Quat::from_rotation_x(lean);
                    let p = rest.stairs(
                        &source, 1., mark, 0.32, rise, origin, rotation, None, Some((mark, 1.)),
                    ).unwrap();
                    assert!(crate::npc_live_motion::max_bone_length_drift_mm(&p, &bind) < 0.01);
                    for (i, foot) in ANKLES.into_iter().enumerate() {
                        let mut low = f32::INFINITY;
                        for &(point, weight) in &rest.shoes[i].points {
                            let world = |j: usize| {
                                origin + rotation * (p.pos[j] + p.dq[j] * (point - Vec3::from(bind[j])))
                            };
                            let v = world(foot).lerp(world(foot + 1), weight);
                            low = low.min(v.y - floor(v.z.into()));
                        }
                        assert!(low.abs() < 1e-5, "unsupported foot at {mark}, {rise}, {lean}");
                        let at = origin + rotation * p.pos[foot];
                        if let Some(start) = ankles[i] {
                            assert!(at.distance(start) < 1e-5);
                        }
                        ankles[i] = Some(at);
                    }
                }
            }
        }
    }

    #[test]
    fn regular_flight_preserves_reach_and_plants_measured_shoes_across_riser_edges() {
        let bind: Vec<_> = crate::humans::bind()
            .pos
            .into_iter()
            .map(|p| p.to_array())
            .collect();
        let shoes = super::super::shoe_fixture(&bind);
        let rest = ActorRest::with_footwear(&bind, &shoes).unwrap();
        let source = BipPose::bind(&bind);
        for rise in [-0.15_f64, 0.15] {
            let ground = |z: f64| (rise * (z / 0.32 + 0.5).floor()) as f32;
            let mut previous = [None; 2];
            let mut planted = [0; 2];
            let mut airborne = [0; 2];
            for tick in -120..=120 {
                let d = tick as f64 * 0.64 / 60.;
                let origin = Vec3::new(0., ground(d), d as f32);
                let mut track = Footing::default();
                let p = rest
                    .stairs(
                        &source,
                        1.,
                        d,
                        0.32,
                        rise,
                        origin,
                        Quat::IDENTITY,
                        Some(&mut track),
                        None,
                    )
                    .unwrap();
                assert!(crate::npc_live_motion::max_bone_length_drift_mm(&p, &bind) < 0.01);
                let mut supported = false;
                for (i, foot) in ANKLES.into_iter().enumerate() {
                    let mut low = f32::INFINITY;
                    for &(point, w) in &rest.shoes[i].points {
                        let world =
                            |j: usize| origin + p.pos[j] + p.dq[j] * (point - Vec3::from(bind[j]));
                        let v = world(foot).lerp(world(foot + 1), w);
                        low = low.min(v.y - ground(v.z.into()));
                    }
                    assert!(low >= -1e-5, "penetration at {tick}: {low}");
                    if low.abs() < 1e-5 {
                        supported = true;
                        planted[i] += 1;
                        let here = origin + p.pos[foot];
                        if let Some(old) = previous[i] {
                            assert!(here.distance(old) < 0.001, "stance moved at {tick}");
                        }
                        previous[i] = Some(here);
                    } else {
                        previous[i] = None;
                        airborne[i] += 1;
                    }
                }
                assert!(supported);
            }
            assert!(planted.into_iter().all(|v| v > 0) && airborne.into_iter().all(|v| v > 0));
        }
    }
}
