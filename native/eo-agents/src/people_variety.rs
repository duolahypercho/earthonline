//! (`--people-variety`, opt-in) The generated crowd as a city's people: heights
//! spread as adults' are (about 7 cm either side of each sex's mean), hair in
//! the shares a mixed city shows (mostly black and brown), clothes mostly
//! black, grey, navy, blue and white (eo-render wardrobe.wgsl), and no body
//! repeated near its twin while the cast allows it (feed.rs `crowd_model`).

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--people-variety", "--no-people-variety"];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == SWITCHES[0]))
}

/// The person's height as a multiple of 4 % over their sex's mean: a normal
/// draw (standard deviation 1, held within 2.3), from two uniform draws.
pub fn height_shape(a: f64, b: f64) -> f64 {
    ((-2.0 * a.max(1e-9).ln()).sqrt() * (std::f64::consts::TAU * b).cos()).clamp(-2.3, 2.3)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Heights bunch about the mean with a spread near 4 % (7 cm), some far out.
    #[test]
    fn people_variety_heights_spread_as_adults_do() {
        let h: Vec<f64> = (0..20_000u32)
            .map(|i| {
                let k = format!("ambient-{i}");
                let s = height_shape(eo_sim::rng::keyed_random(&k, "civilian-height"), eo_sim::rng::keyed_random(&k, "civilian-height-2"));
                1.78 * (1.0 + 0.04 * s)
            })
            .collect();
        let mean = h.iter().sum::<f64>() / h.len() as f64;
        let sd = (h.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / h.len() as f64).sqrt();
        let far = h.iter().filter(|x| (**x - mean).abs() > 0.10).count() as f64 / h.len() as f64;
        eprintln!("men's heights: mean {mean:.3} m, sd {:.1} cm, {:.0} % past 10 cm", sd * 100.0, far * 100.0);
        assert!((mean - 1.78).abs() < 0.005 && (0.062..0.074).contains(&sd) && far > 0.1);
    }
}
