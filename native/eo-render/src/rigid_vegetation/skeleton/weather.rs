//! Couple the admitted source hierarchy to the existing world weather clock.
//! Translation stays in the tree frame. Each connection belongs to the base
//! of this joint, including shoots attached partway along a scaffold limb.
use super::{IDENTITY, Transform, Wind, linear, rotate_about};
use crate::rigid_vegetation::{
    assembly::wind::{self, Drive, Element, FlutterBank, Response, Torque},
    motion::Joint,
    wind_load::WindLoads,
};
use anyhow::{Result, ensure};
use glam::{Quat, Vec3};

#[derive(Clone, Copy, Debug, Default)]
struct State {
    response: Response,
    tip_velocity: Vec3,
}

#[derive(Debug)]
pub(super) struct History {
    last: Option<f32>,
    air_speed_m_s: f32,
    heading: Vec3,
    bank: FlutterBank,
    frame: Vec<State>,
    next: Vec<State>,
}

impl History {
    pub(super) fn new(count: usize) -> Self {
        Self {
            last: None,
            air_speed_m_s: 0.,
            heading: Vec3::ZERO,
            bank: FlutterBank::default(),
            frame: vec![State::default(); count],
            next: vec![State::default(); count],
        }
    }
}

fn point(m: Transform, p: Vec3) -> Vec3 {
    linear(m) * p + Vec3::from_array(m.map(|r| r[3]))
}

/// Apparent velocity and transforms use the previous skeleton pose. Only the
/// pressure lookup uses XZY. Torque and handedness stay in Earth's parent frame.
fn apply_projection(
    provider: &wind::directional::Provider,
    old: Transform,
    base: Vec3,
    tip: Vec3,
    apparent: Vec3,
    to_parent: glam::Mat3,
    element: &mut Element,
) -> Result<bool> {
    ensure!(apparent.is_finite(), "invalid apparent wind");
    if wind::calm(apparent) {
        return Ok(false);
    }
    let xzy = |v: Vec3| glam::DVec3::new(v.x.into(), v.z.into(), v.y.into());
    let direction = apparent
        .try_normalize()
        .ok_or_else(|| anyhow::anyhow!("invalid air direction"))?;
    let local = (linear(old).transpose() * direction)
        .try_normalize()
        .ok_or_else(|| anyhow::anyhow!("invalid posed wind frame"))?;
    let sample = provider.evaluate(xzy(direction), xzy(local), f64::from(element.area_m2))?;
    let [x, z, y] = sample.offset_m.as_vec3().to_array();
    let lever = to_parent * (point(old, tip + Vec3::new(x, y, z)) - base);
    let area = sample.projected_m2 as f32;
    ensure!(
        area.is_finite() && lever.is_finite(),
        "invalid wind projection"
    );
    element.lever_m = lever;
    element.area_m2 = area;
    Ok(true)
}

pub(super) fn advance(
    joints: &[Joint],
    loads: &WindLoads,
    exposure: Option<&[wind::directional::Provider]>,
    rows: &mut [Transform],
    history: &mut History,
    yaw: f32,
    now: Wind,
    prior: Option<Wind>,
) -> Result<()> {
    let n = joints.len();
    ensure!(
        n == loads.joints.len()
            && exposure.is_none_or(|p| p.len() == n)
            && n == history.frame.len()
            && n == history.next.len()
            && rows.len() == 2 * n,
        "inconsistent fig wind state"
    );
    let (current, candidate) = rows.split_at_mut(n);
    let dt = history.last.map(|last| now.seconds - last);
    // WeatherState is a velocity toward east/south. As wind subsides the
    // zero vector must not redirect the still moving air toward the default.
    let direction = Vec3::new(now.direction_xz[0], 0., now.direction_xz[1]);
    let heading = if !wind::calm(direction.normalize_or_zero() * now.speed_m_s) {
        direction.try_normalize().unwrap_or(history.heading)
    } else {
        history.heading
    };
    if now.amplitude_m <= 0. || !dt.is_some_and(|t| (0.0..=0.5).contains(&t)) {
        history.frame.fill(State::default());
        history.bank = FlutterBank::default();
        history.last = (now.amplitude_m > 0.).then_some(now.seconds);
        history.heading = if now.amplitude_m > 0. {
            heading
        } else {
            Vec3::ZERO
        };
        history.air_speed_m_s = if now.amplitude_m > 0. {
            wind::field_speed(None, now.speed_m_s, 0.)?
        } else {
            0.
        };
        current.fill(IDENTITY);
        candidate.fill(IDENTITY);
        return Ok(());
    }
    let dt = dt.unwrap_or_default();
    if dt == 0. {
        if prior.is_none_or(|p| p.seconds == now.seconds) {
            candidate.copy_from_slice(current);
        }
        return Ok(());
    }
    let phase = Drive::phase(0, yaw)?;
    // The field changes once per world frame. First activation and
    // discontinuous clocks already seeded the target above.
    let speed = wind::field_speed(Some(history.air_speed_m_s), now.speed_m_s, dt)?;
    let air = Quat::from_rotation_y(-yaw) * heading * speed;
    ensure!(air.is_finite(), "invalid weather velocity");
    let mut bank = history.bank.clone();
    bank.advance(dt)?;
    // Write only to spare buffers. If validation fails, the caller restores
    // previous=current and keeps the last committed mechanical state.
    for (i, (joint, load)) in joints.iter().zip(&loads.joints).enumerate() {
        let pivot = load.parent_pivot_m;
        let parent = joint.parent.map_or(IDENTITY, |j| candidate[j]);
        let old_parent = joint.parent.map_or(IDENTITY, |j| current[j]);
        let old = current[i];
        let mut state = history.frame[i];
        let rotation = if let Some(phys) = load
            .resolved
            .as_ref()
            .filter(|_| joint.angle_limit_rad > 0. && load.length_m > 0.)
        {
            let to_parent = linear(old_parent).transpose();
            let base = point(old_parent, pivot);
            let axis = if exposure.is_some() {
                // The actual parent attachment may lie inside a segment.
                to_parent
                    * (point(old, load.tip_m) - base)
                        .try_normalize()
                        .ok_or_else(|| anyhow::anyhow!("collapsed posed branch"))?
            } else {
                to_parent * (linear(old) * load.axis)
            };
            let mut torque = Torque::default();
            if !wind::calm(air) {
                let apparent = air - state.tip_velocity;
                let mut element = Element {
                    axis,
                    lever_m: to_parent * (point(old, load.cop_m) - base),
                    apparent_m_s: to_parent * apparent,
                    area_m2: phys.area_m2,
                    drag_coefficient: phys.drag_coefficient,
                    shedding: phys.shedding,
                };
                if let Some(rows) = exposure {
                    if apply_projection(
                        &rows[i],
                        old,
                        base,
                        load.tip_m,
                        apparent,
                        to_parent,
                        &mut element,
                    )? {
                        torque.accumulate_projected(element)?;
                    }
                } else {
                    torque.accumulate(element)?;
                }
            }
            let (sway, flutter) = torque.resolve(
                phys.parameters,
                &bank,
                Drive {
                    axis,
                    up: to_parent * Vec3::Y,
                    anchor_m: load.tip_m,
                    phase,
                    amplitude: 1.,
                },
            )?;
            // Earth limits this rig to narrower rotations than the generic
            // mechanical modes. Soften the equilibrium drive, preserving the
            // linear response near zero and the relative sway/flutter forces.
            let par = phys.parameters;
            let k = (sway.length() + flutter.length() / par.flutter_scale.max(1e-4).powi(2))
                * par.inverse_rigidity;
            let h = 0.9 * joint.angle_limit_rad / load.length_m;
            let ratio = k / h;
            ensure!(
                h.is_finite() && h > 0. && ratio.is_finite() && ratio >= 0.,
                "invalid fig equilibrium"
            );
            let gain = if ratio > 0. { ratio.tanh() / ratio } else { 1. };
            state.response.step(par, sway * gain, flutter * gain, dt)?;
            state
                .response
                .rotation(load.length_m, joint.angle_limit_rad)?
        } else {
            Quat::IDENTITY
        };
        candidate[i] = rotate_about(parent, pivot, rotation);
        state.tip_velocity =
            (point(candidate[i], load.tip_m) - point(old, load.tip_m)) / dt.max(1e-4);
        ensure!(state.tip_velocity.is_finite(), "nonfinite fig tip velocity");
        history.next[i] = state;
    }
    current.swap_with_slice(candidate);
    if prior.is_none_or(|p| Some(p.seconds) != history.last) {
        candidate.copy_from_slice(current);
    }
    std::mem::swap(&mut history.frame, &mut history.next);
    history.bank = bank;
    history.heading = heading;
    history.air_speed_m_s = speed;
    history.last = Some(now.seconds);
    Ok(())
}

#[cfg(test)]
mod projected_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rigid_vegetation::{skeleton::Skeleton, source::VerifiedFig};
    use anyhow::Context;

    #[test]
    #[ignore = "requires the verified fig bundle and its 637-joint rig"]
    fn weather_input_limits_windup_and_keeps_calm_release_continuous() -> Result<()> {
        let fig = VerifiedFig::load()?.context("missing verified fig bundle")?;
        let rig = Skeleton::from_fig(&fig)?;
        let loads = rig.loads.as_ref().unwrap();
        for hz in [30, 60, 120] {
            for speed in [3.40078356_f32, 9.8] {
                let mut p = rig.bind_pose();
                let mut prior = None;
                let mut local = vec![Quat::IDENTITY; rig.joints.len()];
                let mut samples = 0_usize;
                let mut saturated = 0_usize;
                let mut flips = 0_usize;
                let mut peak_step = 0.0f32;
                let mut peak = 0.0f32;
                let mut peak_release = 0.0f32;
                let mut last_speed = 0.0f32;
                for frame in 0..9 * hz {
                    let active = (hz..5 * hz).contains(&frame);
                    let input = Wind {
                        seconds: frame as f32 / hz as f32,
                        speed_m_s: if active { speed } else { 0.0 },
                        direction_xz: if active { [0.4, -0.9] } else { [0.; 2] },
                        amplitude_m: 0.59,
                        speed: 0.73,
                    };
                    rig.update(&mut p, -0.92530555, input, prior)?;
                    prior = Some(input);
                    let history = p.history.as_ref().unwrap();
                    let target = history.air_speed_m_s;
                    assert!((target - last_speed).abs() <= 10. / hz as f32 + 2e-5);
                    if frame >= 5 * hz && target > 0.0 {
                        assert!(
                            history
                                .heading
                                .distance(Vec3::new(0.4, 0., -0.9).normalize())
                                < 1e-6
                        );
                    }
                    if frame < hz {
                        assert!(p.current().iter().all(|&pose| pose == IDENTITY));
                    }
                    if frame >= 6 * hz {
                        assert_eq!(target, 0.0);
                    }
                    last_speed = target;
                    for (i, joint) in rig.joints.iter().enumerate() {
                        let cap = joint.angle_limit_rad;
                        if cap == 0.0 {
                            continue;
                        }
                        let pose = p.current()[i];
                        let parent = joint.parent.map_or(IDENTITY, |j| p.current()[j]);
                        let rot = Quat::from_mat3(&(linear(parent).transpose() * linear(pose)))
                            .normalize();
                        let turn = rot.to_scaled_axis().length();
                        assert!(turn <= cap + 1e-5);
                        if (2 * hz..5 * hz).contains(&frame) {
                            samples += 1;
                            saturated += usize::from(turn > 0.999 * cap);
                        }
                        flips += usize::from(
                            (local[i].conjugate() * rot).to_scaled_axis().length() > 1.8 * cap,
                        );
                        local[i] = rot;
                        let tip = loads.joints[i].tip_m;
                        let at = point(pose, tip);
                        let step = at.distance(point(p.previous()[i], tip));
                        peak_step = peak_step.max(step);
                        if frame >= 5 * hz {
                            peak_release = peak_release.max(step);
                        }
                        peak = peak.max(at.distance(tip));
                    }
                }
                assert!(samples > 0);
                eprintln!(
                    "wind case hz={hz} speed_m_s={speed} steady_saturated={saturated}/{samples} flips={flips} peak_m={peak} peak_step_m={peak_step} release_step_m={peak_release}"
                );
                assert_eq!(flips, 0);
                assert!(
                    saturated * 20 < samples,
                    "the rig spends over 5% of steady motion at the hard limit"
                );
                assert!(peak > 0. && peak_step.is_finite() && peak_release > 0.);
            }
        }
        Ok(())
    }

    #[test]
    #[ignore = "requires the verified fig bundle and its 637-joint rig"]
    fn field_wind_uses_every_real_base_and_rejects_discontinuous_history() -> Result<()> {
        let fig = VerifiedFig::load()?.context("missing verified fig bundle")?;
        let skel = Skeleton::from_fig(&fig)?;
        let mut p = skel.bind_pose();
        let loads = skel.loads.as_ref().unwrap();
        assert_eq!(p.current().len(), 637);
        let interiors = loads
            .joints
            .iter()
            .filter(|j| {
                j.parent.is_some_and(|parent| {
                    j.parent_pivot_m.distance(loads.joints[parent].tip_m) > 0.0001
                })
            })
            .count();
        assert_eq!(interiors, 237);
        let wind = Wind {
            seconds: 0.,
            direction_xz: [0.4, -0.9],
            amplitude_m: 0.42,
            speed: 0.72,
            speed_m_s: 9.8,
        };
        let yaw = -0.92530555;
        let mut prior = None;
        let mut error = 0f32;
        let mut moved = vec![false; 637];
        let mut before = vec![IDENTITY; 637];
        let mut max_speed = 0f32;
        let mut max_turn = 0f32;
        for frame in 0..=120 {
            let w = Wind {
                seconds: frame as f32 / 60.,
                ..wind
            };
            let cut = frame == 55;
            before.copy_from_slice(p.current());
            skel.update(&mut p, yaw, w, if cut { None } else { prior })?;
            if cut || frame == 0 {
                assert_eq!(p.current(), p.previous());
            } else {
                assert_eq!(&before, p.previous());
            }
            assert!(p.current()[..5].iter().all(|t| *t == IDENTITY));
            let history = p.history.as_ref().unwrap();
            for (i, (pose, j)) in p.current().iter().zip(&skel.joints).enumerate() {
                let pivot = loads.joints[i].parent_pivot_m;
                let parent = j.parent.map_or(IDENTITY, |k| p.current()[k]);
                error = error.max(point(*pose, pivot).distance(point(parent, pivot)));
                let rotation = linear(parent).transpose() * linear(*pose);
                let turn = Quat::from_mat3(&rotation)
                    .normalize()
                    .to_scaled_axis()
                    .length();
                max_turn = max_turn.max(turn);
                assert!(
                    turn <= j.angle_limit_rad + 1e-5,
                    "joint {i}: {turn} outside authored limit {}",
                    j.angle_limit_rad
                );
                let v = history.frame[i].tip_velocity;
                assert!(v.is_finite());
                max_speed = max_speed.max(v.length());
                moved[i] |= *pose != IDENTITY;
                if let Some(b) = j.geometry {
                    let limit = skel.swept()[i].unwrap();
                    for mask in 0..8 {
                        let c = Vec3::from_array([0, 1, 2].map(|a| {
                            if (mask >> a) & 1 == 0 {
                                b.min[a]
                            } else {
                                b.max[a]
                            }
                        }));
                        let q = point(*pose, c);
                        assert!(
                            q.cmpge(limit.min.into()).all() && q.cmple(limit.max.into()).all(),
                            "joint {i} outside owner bounds"
                        );
                    }
                }
            }
            if frame == 40 {
                let held = p.current().to_vec();
                let old = p.previous().to_vec();
                skel.update(&mut p, yaw, w, prior)?;
                assert_eq!(p.current(), &held);
                assert_eq!(p.previous(), &old);
                skel.update(&mut p, yaw, w, Some(w))?;
                assert_eq!(p.current(), &held);
                assert_eq!(p.previous(), &held);
            }
            prior = Some(w);
        }
        let active = moved.into_iter().filter(|&v| v).count();
        eprintln!(
            "physical wind joints=637 moved={active} off-tip={interiors} max-base-error-m={error} max-tip-speed-m/s={max_speed} peak-turn-rad={max_turn}"
        );
        assert!(error < 0.00002 && max_speed > 0. && max_turn > 0.);
        assert_eq!(active, 632);
        let old = p.current().to_vec();
        assert!(
            skel.update(
                &mut p,
                yaw,
                Wind {
                    speed_m_s: f32::NAN,
                    ..wind
                },
                prior
            )
            .is_err()
        );
        assert_eq!(&old, p.current());
        for w in [
            Wind {
                seconds: 8.,
                ..wind
            },
            Wind {
                seconds: 1.,
                ..wind
            },
            Wind {
                seconds: 1.1,
                amplitude_m: 0.,
                ..wind
            },
        ] {
            skel.update(&mut p, yaw, w, prior)?;
            assert!(p.matrices().iter().all(|&t| t == IDENTITY));
            prior = Some(w);
        }
        Ok(())
    }
}
