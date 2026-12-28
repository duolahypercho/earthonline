//! (`--people-unique`, off by default) No two alike in view. Every person's
//! height is drawn from the adult spread, the MetaHuman faces take a hair
//! colour and a skin tone of their own (wardrobe.wgsl `unique_hair`, the same
//! code that dyes their clothes), their clothes are dyed whatever the pack,
//! and no walker starts in the same face and top as another within
//! `TWIN_M`.

use std::sync::OnceLock;

pub const SWITCHES: [&str; 2] = ["--people-unique", "--no-people-unique"];
/// The same head and clothes never stands nearer than this to its twin.
pub const TWIN_M: f64 = 40.0;
/// Adult standing height, metres: the game's means (women 1.64, men 1.78) with
/// about the spread of adults of one sex, held to 1.50..1.95.
const MEAN_M: [f32; 2] = [1.78, 1.64];
const SPREAD_M: [f32; 2] = [0.072, 0.067];

pub fn accepts(arg: &str) -> bool {
    SWITCHES.contains(&arg)
}

pub fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == SWITCHES[0]))
}

fn draw(code: u32, salt: u64) -> f32 {
    (crate::wardrobe::splitmix64(u64::from(code) | salt << 32) >> 40) as f32 / (1u64 << 24) as f32
}

/// The height of the person of clothing code `code`, the same every time.
pub fn height_m(female: bool, code: u32) -> f32 {
    let (a, b) = (draw(code, 1).max(1e-6), draw(code, 2));
    let normal = (-2.0 * a.ln()).sqrt() * (std::f32::consts::TAU * b).cos();
    (MEAN_M[usize::from(female)] + SPREAD_M[usize::from(female)] * normal).clamp(1.50, 1.95)
}

/// Another clothing code for a walker whose first one has a twin about.
pub fn redraw(code: u32) -> u32 {
    (crate::wardrobe::splitmix64(u64::from(code) | 7 << 32) as u32 & 0x00ff_ffff).max(1)
}

/// What reads as the same person from across a street: the face and the top.
pub fn alike(face_a: usize, code_a: u32, face_b: usize, code_b: u32) -> bool {
    // the shader's top swatch: the low four bits of the inverted colour
    face_a == face_b && code_a & 15 == code_b & 15
}

/// The wardrobe's text with the hair and skin draws turned on.
pub fn wardrobe(source: String) -> String {
    if !on() {
        return source;
    }
    source.replace("const UNIQUE_PEOPLE: bool = false;", "const UNIQUE_PEOPLE: bool = true;")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn people_unique_heights_have_the_adult_means_and_range() {
        for (female, mean) in [(true, 1.64), (false, 1.78)] {
            let h: Vec<f32> = (1..4000).map(|c| height_m(female, c)).collect();
            let m = h.iter().sum::<f32>() / h.len() as f32;
            assert!((m - mean).abs() < 0.01, "{m}");
            assert!(h.iter().all(|&x| (1.50..=1.95).contains(&x)));
            assert!(h.iter().any(|&x| x < mean - 0.10) && h.iter().any(|&x| x > mean + 0.10));
        }
        assert!(alike(2, 0x35, 2, 0x45) && !alike(2, 0x35, 3, 0x45) && !alike(2, 0x35, 2, 0x46));
    }
}
