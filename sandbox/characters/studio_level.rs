// SPDX-License-Identifier: Apache-2.0
//! A controller input for the individual fitted walk. Camera bearing is fixed.
//! Root movement is evaluated in metres on the same native 60 Hz clock as a
//! group rehearsal. Both cameras follow the same world-space path through a turn.

use super::transitions::ramp;
use std::f64::consts::FRAC_PI_2;

#[derive(Clone, Copy, PartialEq, Eq, Debug, serde::Deserialize, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum Route {
    Steady,
    Restart,
    Right,
    Left,
    ArcRight,
    ArcLeft,
}

#[derive(Clone, Copy, Debug, serde::Serialize)]
pub(crate) struct Sample {
    pub route: Route,
    pub pace_m_s: f64,
    pub segment: &'static str,
    pub position_m: [f64; 3],
    pub heading_rad: f64,
    pub speed_m_s: f64,
    pub departure_s: Option<f32>,
}

impl Route {
    pub(crate) fn scripted(self) -> bool {
        self != Self::Steady
    }

    pub(crate) fn sample(self, tick: i64, pace: f64) -> Sample {
        let time = tick as f64 / 60.;
        if !self.scripted() {
            return Sample {
                route: self,
                pace_m_s: pace,
                segment: "walk",
                position_m: [0., 0., pace * time],
                heading_rad: 0.,
                speed_m_s: pace,
                departure_s: None,
            };
        }
        let t = time.max(0.);
        let (start, approach) = ramp(t.min(3.), 0.75);
        let (brake, slowdown) = ramp(t.min(3.) - 2., 1.);
        let (pivot, _) = ramp(t - 4., 1.);
        let standing = matches!(self, Self::Left | Self::Right);
        let bending = matches!(self, Self::ArcLeft | Self::ArcRight);
        // +Z is forward. Body-left is +X in the native rig.
        let side = if matches!(self, Self::Left | Self::ArcLeft) {
            1.
        } else {
            -1.
        };
        let stop_z = (approach - slowdown) * pace;
        let until = if t < 3. { -time } else { 6. - t };
        let (restart, depart) = ramp((if bending { t.min(7.5) } else { t }) - 6., 0.75);
        let (x, z, heading_rad) = if standing {
            (side * pace * depart, stop_z, side * FRAC_PI_2 * pivot)
        } else if bending {
            let rate = 1.2;
            let turn = rate * (t - 7.5).clamp(0., 1.);
            let radius = pace / rate;
            let exit = pace * (t - 8.5).max(0.);
            let (s, c) = turn.sin_cos();
            (
                side * (radius * (1. - c) + exit * s),
                stop_z + pace * depart + radius * s + exit * c,
                side * turn,
            )
        } else {
            (0., stop_z + pace * depart, 0.)
        };
        let segment = match tick {
            ..=-1 => "ready",
            0..=45 => "start",
            46..=120 => "walk",
            121..=180 => "brake",
            181..=240 => "stop",
            241..=300 if standing => "pivot",
            301..=360 if standing => "settle",
            241..=360 => "stop",
            361..=405 => "restart",
            451..=510 if bending => "curve",
            511.. if bending => "exit",
            _ => "resumed walk",
        };
        Sample {
            route: self,
            pace_m_s: pace,
            segment,
            position_m: [x, 0., z],
            heading_rad,
            speed_m_s: pace * (start - brake + restart),
            departure_s: Some(until as f32),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roots_follow_the_command_at_every_pace() {
        for route in [
            Route::Restart,
            Route::Left,
            Route::Right,
            Route::ArcLeft,
            Route::ArcRight,
        ] {
            for pace in [0.78, 0.98, 1.18, 1.30, 1.38, 1.54] {
                let mut old = route.sample(-1, pace);
                for t in 0..=540 {
                    let q = route.sample(t, pace);
                    let [x, _, z] = q.position_m;
                    let dx = x - old.position_m[0];
                    let dz = z - old.position_m[2];
                    let (s, c) = ((q.heading_rad + old.heading_rad) * 0.5).sin_cos();
                    assert!((dx * c - dz * s).abs() < 1e-7);
                    assert!(
                        ((dx * s + dz * c) * 60. - (q.speed_m_s + old.speed_m_s) * 0.5).abs()
                            < 0.0005
                    );
                    if (181..=360).contains(&t) {
                        assert_eq!(q.position_m, old.position_m);
                        assert_eq!(q.speed_m_s, 0.);
                    }
                    old = q;
                }
            }
        }
    }

    #[test]
    fn both_directions_share_cadence_and_distance() {
        for (l, r) in [
            (Route::Left, Route::Right),
            (Route::ArcLeft, Route::ArcRight),
        ] {
            for t in -90..=540 {
                let a = l.sample(t, 1.30);
                let b = r.sample(t, 1.30);
                assert_eq!(a.heading_rad, -b.heading_rad);
                assert_eq!(a.position_m[0], -b.position_m[0]);
                assert_eq!(a.position_m[2], b.position_m[2]);
                assert_eq!(a.speed_m_s, b.speed_m_s);
            }
        }
    }
}
