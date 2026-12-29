// SPDX-License-Identifier: Apache-2.0
//! Grounded locomotion experiment. Keep the actual root, yaw and native phase controller.
//! Change only the speed supplied to the controller in the filtered test branch.
use eo_agents::{
    PortraitHair,
    feed::player_body_loco,
    library::Library,
    locomotion::{LocomotionState, STOP_PHASES},
    motion::MotionRoots,
};
use eo_data::external::{METAHUMAN_ACTOR, METAHUMAN_FIT};

/// One per continuous grounded trajectory. Reset on spawn or teleport.
#[derive(Default)]
pub(super) struct PlanarProgress {
    anchor: Option<[f64; 2]>,
    elapsed_s: f64,
    limit_m_s: f64,
}

impl PlanarProgress {
    pub(super) fn speed(&mut self, feet: [f64; 3], requested: f64, dt: f64) -> f64 {
        // A 55 mm chord clears the ~50 mm noise diagonal. Even at 0.10 m/s
        // there is time to clear it before the stationary timeout.
        const CHORD_M: f64 = 0.055;
        const TIMEOUT_S: f64 = 0.65;
        let pos = [feet[0], feet[2]];
        let Some([x, z]) = self.anchor else {
            self.anchor = Some(pos);
            self.limit_m_s = requested;
            return requested;
        };
        // Keep the anchor through a stall so repeated reversals never add up.
        // Bound the denominator so a long wait cannot suppress the restart.
        self.elapsed_s = (self.elapsed_s + dt).min(TIMEOUT_S);
        let chord = (pos[0] - x).hypot(pos[1] - z);
        if chord >= CHORD_M && self.elapsed_s > 0. {
            self.limit_m_s = chord / self.elapsed_s;
            self.anchor = Some(pos);
            self.elapsed_s = 0.;
        } else if self.elapsed_s >= TIMEOUT_S {
            self.limit_m_s = 0.;
        }
        // Preserve the authored speed exactly on an unobstructed straight path.
        if self.limit_m_s + 1e-6 >= requested {
            requested
        } else {
            self.limit_m_s
        }
    }
}

const DT: f64 = 1. / 60.;
const PACE: f64 = 1.30;
const ARRIVE: u32 = 60;
const DEPART: u32 = ARRIVE + 858; // 14.3 s

// Synthetic envelope, not a recorded trajectory. Traverse the rectangle repeatedly
// so summing |delta| or differentiating just the last pair would give a false walk.
fn sample(tick: u32) -> ([f64; 3], f64) {
    if tick <= ARRIVE {
        return ([0., 0., PACE * f64::from(tick) * DT], PACE);
    }
    if tick <= DEPART {
        let t = f64::from(tick - ARRIVE) * DT;
        let x = 0.0372 * (5. * t).sin().abs();
        let z = 0.0335 * (7. * t).sin().abs();
        return ([x, 0., PACE + z], 1.211);
    }
    ([0., 0., PACE + PACE * f64::from(tick - DEPART) * DT], PACE)
}

#[test]
fn boxed_noise_stops_and_progress_restarts() {
    let mut progress = PlanarProgress::default();
    for tick in 0..=DEPART + 60 {
        let (feet, requested) = sample(tick);
        let speed = progress.speed(feet, requested, DT);
        if tick <= ARRIVE || tick >= DEPART + 6 {
            assert_eq!(speed, PACE, "tick {tick}");
        } else if (ARRIVE + 42..=DEPART).contains(&tick) {
            assert_eq!(speed, 0., "tick {tick}");
        }
    }
}

#[test]
fn slow_planar_motion_survives_even_with_vertical_noise() {
    for hz in [30, 60, 120] {
        let mut slow = PlanarProgress::default();
        let mut limited = PlanarProgress::default();
        let dt = 1. / f64::from(hz);
        for tick in 0..=3 * hz {
            let t = f64::from(tick) * dt;
            let feet = [-0.10 * t, 0.1 * (30. * t).sin(), 0.];
            assert_eq!(slow.speed(feet, 0.10, dt), 0.10);
            let observed = limited.speed(feet, PACE, dt);
            if tick >= hz {
                assert!((observed - 0.10).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn packed_fitted_walk_settles_and_resumes() {
    let roots = MotionRoots::from_env();
    let (Some(actor), Some(fit)) = (METAHUMAN_ACTOR.root(), METAHUMAN_FIT.root()) else {
        eprintln!("skipping packed walk test without actor and fit roots");
        return;
    };
    if !actor.join("cast.json").is_file()
        || !fit.join("fit.json").is_file()
        || roots.clips.is_none()
        || roots.styles.is_none()
    {
        eprintln!("skipping packed walk test without fitted actor and motion packs");
        return;
    }
    let lib = Library::motion_only_packed(42)
        .unwrap()
        .with_styled_portrait(&actor, Some(&fit), true, PortraitHair::Source)
        .unwrap();
    let cast = lib.meta.metahuman_actor.as_ref().unwrap();
    assert_eq!(cast.actor_bind(lib.meta.player_model).unwrap().len(), 55);
    let mut control = LocomotionState::default();
    control.seed_phase(0.104);
    let mut filtered = control;
    let mut progress = PlanarProgress::default();
    let mut settled = None;
    let mut idle_ticks = 0;
    let mut resumed = None;
    for tick in 0..=DEPART + 60 {
        let (feet, requested) = sample(tick);
        let step = |state: &mut LocomotionState, speed| {
            player_body_loco(
                &lib,
                state,
                feet,
                0.,
                speed,
                false,
                false,
                f64::from(tick) * DT,
                DT,
            )
            .unwrap()
        };
        let raw = step(&mut control, requested);
        let body = step(&mut filtered, progress.speed(feet, requested, DT));
        assert_eq!(body.pos, raw.pos);
        assert_eq!(raw.steer, 2.);
        if tick <= ARRIVE {
            assert_eq!(
                (body.anim, body.steer, filtered.phase),
                (raw.anim, raw.steer, control.phase)
            );
        } else if (ARRIVE + 120..=DEPART).contains(&tick) {
            assert_eq!(body.steer, 1., "tick {tick}");
            assert!(
                STOP_PHASES
                    .iter()
                    .any(|p| (filtered.phase - p).abs() <= 1e-4)
            );
            assert_eq!(filtered.phase, *settled.get_or_insert(filtered.phase));
            idle_ticks += 1;
        } else if tick > DEPART && body.steer == 2. && resumed.is_none() {
            resumed = Some(tick - DEPART);
            assert_ne!(Some(filtered.phase), settled);
        }
    }
    assert!(resumed.is_some_and(|ticks| ticks <= 15));
    assert!(filtered.shown_speed > 1.29);
    // Genuine slow progress must still drive a partial walk and an advancing phase.
    let mut slow = LocomotionState::default();
    let mut progress = PlanarProgress::default();
    for tick in 0..=120 {
        let t = f64::from(tick) * DT;
        let feet = [0., 0., 0.18 * t];
        let speed = progress.speed(feet, 0.18, DT);
        let previous = slow.phase;
        let body = player_body_loco(&lib, &mut slow, feet, 0., speed, false, false, t, DT).unwrap();
        assert!(body.steer > 1. && body.steer < 2.);
        if tick > 0 {
            assert_ne!(slow.phase, previous);
        }
    }
    eprintln!(
        "packed walk 60 Hz: {idle_ticks} settled ticks at phase {:.6}, full walk after {} ticks, slow {:.3} m/s",
        settled.unwrap(),
        resumed.unwrap(),
        slow.shown_speed
    );
}
