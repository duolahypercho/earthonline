//! (`--people-alive`, off by default) Standing people are never still. The
//! generated rig's one 3.8 s idle becomes `VARIANTS` loops of 11.4 s (humans/
//! animate.rs): looks left and right, a weight shift, a glance down at a raised
//! wrist, a step aside and back; `pick_loop` and each person's own cadence and
//! phase keep neighbours apart. Standing people also turn towards a train that
//! is near (`turn_to`).

use crate::GpuAgent;
use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--people-alive", "--no-people-alive"];
pub const VARIANTS: u32 = 4;
/// Idle cycles of the base loop (3.8 s) that one living loop holds.
pub const CYCLES: u32 = 3;

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == SWITCHES[0]))
}

/// Within `NEAR_M` of a train a person faces it as far as they will; past
/// `FAR_M` not at all.
const NEAR_M: f32 = 12.0;
const FAR_M: f32 = 32.0;
/// The most a body turns, radians.
const MOST: f32 = 0.6;

/// Each standing person turns part way to the nearest of `things` (x, z), more
/// as it comes nearer, so no one snaps round; how far differs from person to
/// person. `standing` says who may; one with something of `held` (x, z) in
/// hand stays, so it is not left in the air. Returns how many turned.
pub fn turn_to(standing: impl Fn(&GpuAgent) -> bool, things: &[[f32; 2]], held: &[[f32; 2]], out: &mut [GpuAgent]) -> usize {
    let mut n = 0;
    for a in out {
        if a.scale <= 0.0 || !standing(a) || held.iter().any(|h| (h[0] - a.pos[0]).hypot(h[1] - a.pos[2]) <= 1.0) {
            continue;
        }
        let near = things.iter().map(|t| (t[0] - a.pos[0], t[1] - a.pos[2])).min_by(|p, q| p.0.hypot(p.1).total_cmp(&q.0.hypot(q.1)));
        let Some((dx, dz)) = near else { return n };
        let w = 1.0 - ((dx.hypot(dz) - NEAR_M) / (FAR_M - NEAR_M)).clamp(0.0, 1.0);
        if w <= 0.0 {
            continue;
        }
        let rot = glam::Quat::from_array(a.rot);
        let ahead = rot * glam::Vec3::Z;
        let turn = (dx.atan2(dz) - ahead.x.atan2(ahead.z) + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
        // some barely look, some turn well round
        let own = 0.25 + 0.75 * ((a.color.wrapping_mul(0x9E37_79B9) >> 24) as f32 / 255.0);
        // ease to nothing for one straight behind, where left and right swap
        let behind = ((std::f32::consts::PI - turn.abs()) / 0.5).clamp(0.0, 1.0);
        a.rot = (glam::Quat::from_rotation_y(turn.clamp(-MOST, MOST) * w * own * behind) * rot).to_array();
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn people_alive_turn_more_as_a_train_nears() {
        let facing = |x: f32| {
            let mut out = [GpuAgent { rot: [0.0, 0.0, 0.0, 1.0], scale: 1.0, color: 0x1234_5678, ..Default::default() }];
            turn_to(|_| true, &[[x, 1.0]], &[], &mut out);
            assert_eq!(turn_to(|_| true, &[[x, 1.0]], &[[0.3, 0.0]], &mut out), 0);
            let f = glam::Quat::from_array(out[0].rot) * glam::Vec3::Z;
            f.x.atan2(f.z)
        };
        assert_eq!(facing(50.0), 0.0);
        assert!(facing(25.0) > 0.0 && facing(10.0) > facing(25.0) && facing(10.0) <= MOST);
        assert!(facing(-10.0) < 0.0);
    }
}
