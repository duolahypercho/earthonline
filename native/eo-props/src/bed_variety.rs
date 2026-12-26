//! (`--bed-variety`, off by default) A planted bed as it is in life: not every plant there, not
//! one size, one patch in full bloom beside one mostly green, one colour leading in a patch, and
//! heads gone brown. Every choice is a hash of where the plant and its patch stand, so it is the
//! same bed every run, in every tile and at every level.

use crate::switchback_plants::{SwitchbackPlant, SwitchbackPlantKind as Kind};

/// The bit eo-app sets in a bush's `variant` word for spent flower heads (props_draw.wgsl).
pub const SPENT_BIT: u32 = 1 << 8;
/// The patch of a bed that shares its bloom, colour and vigour (m).
const PATCH_M: f64 = 4.0;
const HYDRANGEAS: [Kind; 4] = [Kind::HydrangeaRose, Kind::HydrangeaLavender, Kind::HydrangeaCream, Kind::HydrangeaMauve];

/// Whether this process draws it: the last of `--bed-variety` and `--no-bed-variety`.
pub fn on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--bed-variety"))
}

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--bed-variety" || s == "--no-bed-variety"
}

/// Uniform in [0, 1) from two lattice words and a salt.
fn unit(ix: i64, iz: i64, salt: u64) -> f64 {
    let mut h = (ix as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (iz as u64).wrapping_mul(0xc2b2_ae3d_27d4_eb4f) ^ salt.wrapping_mul(0x1656_67b1_9e37_79f9);
    h ^= h >> 30;
    h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94d0_49bb_1331_11eb);
    (h >> 11) as f64 / (1u64 << 53) as f64
}

/// The plant as the bed has it, and whether its heads are spent; None: a gap.
pub fn vary(p: &SwitchbackPlant) -> Option<(SwitchbackPlant, bool)> {
    let (ix, iz) = ((p.pos[0] * 100.0).round() as i64, (p.pos[2] * 100.0).round() as i64);
    let (cx, cz) = ((p.pos[0] / PATCH_M).floor() as i64, (p.pos[2] / PATCH_M).floor() as i64);
    let mine = |salt| unit(ix, iz, salt);
    let patch = |salt| unit(cx, cz, salt);
    let mut p = *p;
    if p.is_hedge {
        // a clipped hedge: only its top is uneven
        p.scale[1] *= (0.9 + 0.18 * mine(1)) as f32;
        return Some((p, false));
    }
    // gaps: thin patches lose a third of their plants, the rest one in twenty-five
    if mine(2) < if patch(3) < 0.15 { 0.35 } else { 0.04 } {
        return None;
    }
    if HYDRANGEAS.contains(&p.kind) {
        // how much of this patch is in flower
        if mine(4) > 0.35 + 0.65 * patch(5) {
            p.kind = Kind::HillsideEvergreenShrub;
        } else if mine(6) < 0.6 {
            // one colour leads in a patch
            p.kind = HYDRANGEAS[(patch(7) * 4.0) as usize % 4];
        }
    }
    // vigour by patch and by plant; never much wider than placed (the walks and the road)
    let s = ((0.78 + 0.28 * patch(8)) * (0.86 + 0.24 * mine(9))).min(1.08) as f32;
    let tall = (0.88 + 0.28 * mine(10)) as f32;
    p.scale = [p.scale[0] * s, p.scale[1] * s * tall, p.scale[2] * s];
    let spent = HYDRANGEAS.contains(&p.kind) && mine(11) < 0.15 + 0.5 * patch(12);
    Some((p, spent))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bed_has_gaps_green_colour_patches_and_spent_heads() {
        let bed: Vec<SwitchbackPlant> = (0..2000)
            .map(|k| SwitchbackPlant { kind: HYDRANGEAS[k % 4], pos: [(k % 40) as f64 * 0.8, 10.0, (k / 40) as f64 * 0.8], yaw: 0.0, scale: [1.0; 3], tint: [1.0; 3], grad: [0.0; 2], seed: 0, terrace_id: 1, crown_radius_m: 0.5, is_hedge: false })
            .collect();
        let out: Vec<_> = bed.iter().filter_map(vary).collect();
        assert_eq!(out, bed.iter().filter_map(vary).collect::<Vec<_>>(), "the same bed every time");
        let gaps = bed.len() - out.len();
        assert!((60..300).contains(&gaps), "{gaps}");
        let green = out.iter().filter(|(p, _)| p.kind == Kind::HillsideEvergreenShrub).count();
        assert!((200..900).contains(&green), "{green}");
        let spent = out.iter().filter(|(_, s)| *s).count();
        assert!((200..900).contains(&spent), "{spent}");
        assert!(out.iter().all(|(p, _)| p.scale[0] <= 1.08 && p.scale[0] > 0.6));
        // a hedge keeps every segment and its width
        let hedge = SwitchbackPlant { kind: Kind::HedgeBoxwoodSeg, is_hedge: true, ..bed[0] };
        let (h, s) = vary(&hedge).unwrap();
        assert!(!s && h.scale[0] == 1.0 && h.scale[2] == 1.0);
    }
}
