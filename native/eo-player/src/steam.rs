//! (`--crash-drive`) A holed radiator steams: white puffs from the bonnet's front edge and seams
//! by the power the engine has left, thicker the less it has, darker near dead, carried back by
//! the car's way through the air. The engine lamp goes on where the steam starts.

use glam::{DQuat, DVec3};
use std::collections::BTreeMap;

/// Power left (0 to 1) at and under which the engine lamp is on and steam shows.
pub const FAULT_POWER: f64 = 0.7;
/// A puff's life, s.
pub const PUFF_S: f64 = 2.0;
/// The most puffs at once: they share the tyre smoke's pool.
pub const MOST: usize = 96;
/// How fast a puff takes the air's way, 1/s, and how fast it rises, m/s.
const DRAG_PER_S: f64 = 2.5;
const RISE_MPS: f64 = 0.55;

pub fn engine_fault(power: f64) -> bool {
    power <= FAULT_POWER
}

/// Puffs a second off one car: none above the fault, a few there, many at 0.4 and under.
pub fn rate(power: f64) -> f64 {
    if !engine_fault(power) {
        return 0.0;
    }
    6.0 + 18.0 * ((FAULT_POWER - power) / (FAULT_POWER - 0.4)).clamp(0.0, 1.0)
}

/// 0 white steam, 1 dark: from 0.25 of the power down to 0.15.
pub fn grey(power: f64) -> f64 {
    ((0.25 - power) / 0.1).clamp(0.0, 1.0)
}

#[derive(Clone, Copy, Debug)]
pub struct Puff {
    pub at: DVec3,
    vel: DVec3,
    pub age_s: f64,
    pub grey: f64,
}

/// A car that steams: its place on the ground, how it stands, (width, height, length), velocity.
#[derive(Clone, Copy, Debug)]
pub struct Source {
    pub place: DVec3,
    pub rot: DQuat,
    pub size: [f64; 3],
    pub vel: DVec3,
    pub power: f64,
}

#[derive(Default)]
pub struct Steam {
    puffs: Vec<Puff>,
    /// What each car is owed of its next puff.
    owed: BTreeMap<usize, f64>,
    count: u64,
}

impl Steam {
    pub fn puffs(&self) -> &[Puff] {
        &self.puffs
    }

    pub fn emit(&mut self, car: usize, s: &Source, dt: f64) {
        let owed = self.owed.entry(car).or_insert(0.0);
        *owed += rate(s.power) * dt;
        while *owed >= 1.0 {
            *owed -= 1.0;
            self.count += 1;
            let [w, h, l] = s.size;
            let n = self.count;
            let spread = (n as f64 * 0.618_034).fract() - 0.5;
            // two in three off the front edge, the rest off the seams along the wings
            let (x, z) = if n % 3 == 0 {
                (0.42 * w * if n % 2 == 0 { 1.0 } else { -1.0 }, 0.5 * l - 0.3 - (spread + 0.5) * 1.0)
            } else {
                (0.7 * w * spread, 0.5 * l - 0.3)
            };
            let at = s.place + s.rot * DVec3::new(x, (0.62 * h).min(1.15), z);
            let out = s.rot * DVec3::new(0.3 * spread, 0.0, 0.0);
            self.puffs.push(Puff { at, vel: s.vel + out + DVec3::Y * RISE_MPS, age_s: 0.0, grey: grey(s.power) });
        }
        let past = self.puffs.len().saturating_sub(MOST);
        self.puffs.drain(..past);
    }

    /// Carry every puff on by `dt` in air that moves at `wind`.
    pub fn step(&mut self, wind: DVec3, dt: f64) {
        let keep = (-DRAG_PER_S * dt).exp();
        for p in &mut self.puffs {
            let air = wind + DVec3::Y * RISE_MPS;
            p.vel = air + (p.vel - air) * keep;
            p.at += p.vel * dt;
            p.age_s += dt;
        }
        self.puffs.retain(|p| p.age_s < PUFF_S);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(power: f64, speed: f64, seconds: f64) -> Steam {
        let mut steam = Steam::default();
        let mut car = Source { place: DVec3::ZERO, rot: DQuat::IDENTITY, size: [1.84, 1.45, 4.85], vel: DVec3::Z * speed, power };
        for _ in 0..(seconds * 60.0) as usize {
            steam.emit(0, &car, 1.0 / 60.0);
            steam.step(DVec3::ZERO, 1.0 / 60.0);
            car.place += car.vel / 60.0;
        }
        steam
    }

    #[test]
    fn a_damaged_engine_steams_more_with_less_power_and_lights_its_lamp_from_0_7() {
        assert!(!engine_fault(1.0) && !engine_fault(0.71) && engine_fault(0.7) && engine_fault(0.44) && engine_fault(0.0));
        assert_eq!(run(1.0, 0.0, 4.0).puffs().len(), 0);
        assert_eq!(run(0.8, 0.0, 4.0).puffs().len(), 0);
        let (a, b, c) = (run(0.68, 0.0, 4.0).puffs().len(), run(0.5, 0.0, 4.0).puffs().len(), run(0.3, 0.0, 4.0).puffs().len());
        println!("steam puffs standing at 0.68, 0.5 and 0.3 of the power: {a}, {b}, {c}");
        assert!(a > 5 && a < b && b < c && c <= MOST, "{a} {b} {c}");
        assert!(run(0.3, 0.0, 2.0).puffs().iter().all(|p| p.grey == 0.0) && run(0.1, 0.0, 2.0).puffs().iter().all(|p| p.grey == 1.0));
        // standing, it rises off the front of the car; driving, the air holds it back of there
        let (still, driven) = (run(0.4, 0.0, 4.0), run(0.4, 15.0, 4.0));
        let behind = |s: &Steam, car_z: f64| s.puffs().iter().map(|p| car_z + 2.1 - p.at.z).fold(0.0, f64::max);
        assert!(still.puffs().iter().all(|p| p.at.y > 0.8 && p.at.z < 2.6), "{:?}", still.puffs()[0]);
        assert!(behind(&driven, 60.0) > 4.0 && behind(&driven, 60.0) > behind(&still, 0.0) + 3.0, "{}", behind(&driven, 60.0));
    }
}
