//! The host owns the loaded city, tile workers and water solver. Only the
//! motion needed for the next prediction survives a change of generation.
use super::world_abi::*;

type Xz = [f64; 2];

struct Predictor {
    last: Option<Xz>,
    heading: Option<Xz>,
}

impl Predictor {
    fn project(&mut self, input: &WorldInput) -> Option<(Xz, Option<Xz>)> {
        let last = self.last.replace(input.focus)?;
        let step = [input.focus[0] - last[0], input.focus[1] - last[1]];
        let distance = (step[0] * step[0] + step[1] * step[1]).sqrt();
        if !(input.dt > 0.0 && distance > 0.0 && distance < input.tile_m) {
            self.heading = None;
            return None;
        }
        // Give cold street tiles up to two seconds, with a distance cap even
        // in a fast flight. A shallow bend adds an endpoint at the same reach.
        let steps = (2.0 / input.dt).min(2.0 * input.radius_m / distance);
        let heading = step.map(|d| d / distance);
        let turn = self.heading.replace(heading).and_then(|previous| {
            let bend: Xz =
                std::array::from_fn(|i| (heading[i] - previous[i]) * (0.5 * (steps + 1.0)));
            (bend[0] * bend[0] + bend[1] * bend[1] <= 0.25).then(|| {
                let mean = [heading[0] + bend[0], heading[1] + bend[1]];
                let inverse = (mean[0] * mean[0] + mean[1] * mean[1]).sqrt().recip();
                mean.map(|d| d * inverse * (distance * steps))
            })
        });
        Some((step.map(|d| d * steps), turn))
    }
}

pub fn world(input: &WorldInput) -> WorldOutput {
    let saved = input.state;
    let mut predictor = Predictor {
        last: saved.has_last.then_some(saved.last),
        heading: saved.has_heading.then_some(saved.heading),
    };
    let mut out = WorldOutput::default();
    if let Some((travel, turn)) = predictor.project(input) {
        out.valid = true;
        out.travel = travel;
        out.has_turn = turn.is_some();
        out.turn = turn.unwrap_or_default();
    }
    out.state = WorldSnapshot {
        last: input.focus,
        has_last: true,
        heading: predictor.heading.unwrap_or_default(),
        has_heading: predictor.heading.is_some(),
    };
    out
}

/// The camera drives the detached simulation. Keep the original float
/// precision of each view's yaw calculation, including the f32 player yaw.
fn simulation_focus(input: &WaterInput) -> [f64; 3] {
    let [x, _, z] = input.forward;
    if input.detached {
        [
            input.eye[0] as f64,
            input.eye[2] as f64,
            (x as f64).atan2(z as f64),
        ]
    } else {
        [
            input.player_xz[0],
            input.player_xz[1],
            f64::from(x.atan2(z)),
        ]
    }
}

fn velocity(input: &WaterInput) -> [f64; 3] {
    if input.state.initialized {
        let [x, y, z] = std::array::from_fn(|i| input.position[i] - input.state.previous[i]);
        // A teleport must not kick up a wake.
        if x * x + y * y + z * z < 2500.0 {
            let dt = input.dt.clamp(1.0 / 240.0, 0.1);
            return [x / dt, y / dt, z / dt];
        }
    }
    [0.; 3]
}

/// One player contributes at most four contacts. Nearby agents and waterfowl
/// are appended afterwards by the host, in their existing priority order.
pub fn water(input: &WaterInput) -> WaterOutput {
    let mut out = WaterOutput {
        state: input.state,
        focus: simulation_focus(input),
        ..Default::default()
    };
    if !input.enabled || input.detached {
        return out;
    }
    let motion = velocity(input);
    let speed = motion[0].hypot(motion[2]) as f32;
    let stride = (input.state.stride + speed * input.dt as f32 * 2.4) % std::f32::consts::TAU;
    out.state = WaterState {
        previous: input.position,
        stride,
        initialized: true,
    };
    let v = motion.map(|d| d as f32);
    let [fx, fz] = if speed > 0.15 {
        [v[0] / speed, v[2] / speed]
    } else {
        [input.yaw.sin() as f32, input.yaw.cos() as f32]
    };
    let [x, y, z] = input.position;
    let mut push = |offset: [f32; 2], height: f64, radius: f32, vel: [f32; 3], strength: f32| {
        out.impulses[out.count as usize] = Impulse {
            pos_r: [
                x as f32 + offset[0],
                height as f32,
                z as f32 + offset[1],
                radius,
            ],
            vel_s: [vel[0], vel[1], vel[2], strength],
        };
        out.count += 1;
    };
    match input.mode {
        SWIM if input.floating => {
            let fx = input.facing.sin() as f32;
            let fz = input.facing.cos() as f32;
            let phase = input.phase as f32;
            for side in [-1.0_f32, 1.0] {
                let strength = 0.15 + input.effort as f32 * (side * phase.sin()).max(0.0);
                let lateral = side * 0.36;
                let reach = 0.32 + side * 0.45 * phase.cos();
                let offset = [fz * lateral + fx * reach, -fx * lateral + fz * reach];
                let pull = [v[0] - fx * strength, v[1], v[2] - fz * strength];
                push(offset, y + input.draft, 0.32, pull, strength);
            }
        }
        WALK => {
            let swing = stride.sin();
            let step = 0.22 * (speed / 2.5).min(1.0) * swing;
            for side in [-1.0_f32, 1.0] {
                let pulse = 0.55 + 0.45 * (-side * swing).max(0.0);
                let lateral = 0.16 * side;
                let offset = [
                    -fz * lateral + fx * (step * side),
                    fx * lateral + fz * (step * side),
                ];
                push(offset, y, 0.42, v, 0.95 * pulse);
            }
        }
        DRIVE => {
            for (along, across) in [(1.35, -0.85), (1.35, 0.85), (-1.35, -0.85), (-1.35, 0.85)] {
                let offset = [fx * along + -fz * across, fz * along + fx * across];
                push(offset, y, 0.55, v, (0.65 + 0.08 * speed).min(1.4));
            }
        }
        CYCLE => {
            for along in [0.55, -0.55] {
                push([fx * along, fz * along], y, 0.42, v, 0.90);
            }
        }
        BOAT => {
            for along in [2.0, -1.8] {
                push([fx * along, fz * along], y, 1.6, v, 1.25);
            }
        }
        _ => {} // A submerged swimmer makes no surface wake.
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_saved_heading_keeps_the_bend_and_the_straight_path_in_reach() {
        let mut input = WorldInput {
            dt: 0.02,
            tile_m: 100.,
            radius_m: 125.,
            ..Default::default()
        };
        let first = world(&input);
        assert!(!first.valid);
        input.state = first.state;
        input.focus = [4., 0.024];
        let second = world(&input);
        assert!(second.valid && !second.has_turn);
        // The next generation has only the published snapshot of the previous step.
        input.state = second.state;
        input.focus = [8., 0.024];
        let next = world(&input);
        assert!(next.valid && next.has_turn);
        assert_eq!(next.travel, [250., 0.]);
        assert!(next.turn[1] < 0.);
        assert!((next.turn[0].hypot(next.turn[1]) - 250.).abs() < 1e-10);
        input.state = next.state;
        input.focus[1] += 4.;
        let sharp = world(&input);
        assert!(sharp.valid && !sharp.has_turn);
    }

    #[test]
    fn a_cut_or_pause_resets_prediction_at_the_new_focus() {
        for (distance, dt) in [(100., 0.1), (0., 0.1), (4., 0.)] {
            let mut input = WorldInput {
                state: WorldSnapshot {
                    last: [0.; 2],
                    has_last: true,
                    heading: [1., 0.],
                    has_heading: true,
                },
                focus: [distance, 0.],
                dt,
                tile_m: 100.,
                radius_m: 125.,
            };
            let paused = world(&input);
            assert!(!paused.valid && !paused.state.has_heading);
            input.state = paused.state;
            input.focus[0] += 1.;
            input.dt = 0.1;
            let next = world(&input);
            assert_eq!(next.travel, [20., 0.]);
            assert!(!next.has_turn);
        }
    }

    #[test]
    fn camera_flight_or_disabled_water_keeps_the_last_contact_and_uses_the_right_focus() {
        let mut input = WaterInput {
            state: WaterState {
                previous: [3., 1., 2.],
                stride: 1.25,
                initialized: true,
            },
            player_xz: [-12., 11.],
            eye: [30., 2., 14.],
            forward: [0.3, 0., 0.7],
            ..Default::default()
        };
        let off = water(&input);
        assert_eq!(off.focus, [-12., 11., f64::from(0.3_f32.atan2(0.7))]);
        assert_eq!(off.state, input.state);
        assert_eq!(off.count, 0);
        input.detached = true;
        input.enabled = true;
        let fly = water(&input);
        assert_eq!(
            fly.focus,
            [30., 14., f64::from(0.3_f32).atan2(f64::from(0.7_f32))]
        );
        assert_eq!(fly.state, input.state);
        assert_eq!(fly.count, 0);
    }

    #[test]
    fn stride_and_velocity_continue_after_migration_but_a_teleport_makes_no_wake() {
        let mut input = WaterInput {
            enabled: true,
            dt: 0.1,
            mode: WALK,
            ..Default::default()
        };
        input.state = water(&input).state;
        input.position[0] = 0.25;
        let step = water(&input);
        assert_eq!(step.count, 2);
        assert_eq!(step.state.stride, 0.6);
        assert_eq!(step.impulses[0].vel_s[0], 2.5);
        assert_eq!(step.impulses[0].pos_r[2], -0.16);
        assert_eq!(step.impulses[1].pos_r[2], 0.16);
        assert!(step.impulses[0].vel_s[3] > step.impulses[1].vel_s[3]);
        input.state = step.state;
        input.dt = 0.;
        assert_eq!(water(&input).state, step.state);
        input.position[1] = 50.;
        input.dt = 0.1;
        let cut = water(&input);
        assert_eq!(cut.state.stride, step.state.stride);
        assert_eq!(cut.impulses[0].vel_s[..3], [0.; 3]);
    }

    #[test]
    fn wheel_hull_and_swim_contacts_keep_their_order_and_depth() {
        let mut input = WaterInput {
            enabled: true,
            mode: DRIVE,
            ..Default::default()
        };
        let wheels = water(&input);
        assert_eq!(wheels.count, 4);
        assert_eq!(wheels.impulses[0].pos_r, [0.85, 0., 1.35, 0.55]);
        assert_eq!(wheels.impulses[3].pos_r, [-0.85, 0., -1.35, 0.55]);
        input.mode = CYCLE;
        assert_eq!(water(&input).impulses[1].pos_r, [0., 0., -0.55, 0.42]);
        input.mode = BOAT;
        assert_eq!(water(&input).impulses[0].pos_r, [0., 0., 2., 1.6]);
        input.mode = SWIM;
        assert_eq!(water(&input).count, 0);
        input.floating = true;
        input.draft = 1.25;
        let surface = water(&input);
        assert_eq!(surface.count, 2);
        assert_eq!(surface.impulses[0].pos_r[..2], [-0.36, 1.25]);
        assert_eq!(surface.impulses[1].vel_s, [0., 0., -0.15, 0.15]);
    }
}
