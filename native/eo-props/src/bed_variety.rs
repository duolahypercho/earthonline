//! (`--bed-variety`, off by default) A planted bed as it is in life: not every plant there, not
//! one size, one patch in full bloom beside one mostly green, one colour leading in a patch, and
//! heads gone brown. Every choice is a hash of where the plant and its patch stand, so it is the
//! same bed every run, in every tile and at every level.

use crate::switchback_plants::{SwitchbackPlant, SwitchbackPlantKind as Kind};

/// The bit eo-app sets in a bush's `variant` word for spent flower heads (props_draw.wgsl).
pub const SPENT_BIT: u32 = 1 << 8;
/// The patch of a bed that shares its bloom, colour and vigour (m).
const PATCH_M: f64 = 5.0;
/// A clipped hedge segment's height scale (its mesh stands about 0.4 m at 1).
const HEDGE_SCALE_Y: f32 = 1.55;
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

/// The plant as the tended bed has it, and whether its heads are spent; None: not planted here.
///
/// A tended bed reads as clipped hedge along its kerbs and, behind it, separate rounded mounds
/// 1 to 1.5 m high, each one mass of large heads, in groups of one colour.
pub fn vary(p: &SwitchbackPlant) -> Option<(SwitchbackPlant, bool)> {
    let (ix, iz) = ((p.pos[0] * 100.0).round() as i64, (p.pos[2] * 100.0).round() as i64);
    let (cx, cz) = ((p.pos[0] / PATCH_M).floor() as i64, (p.pos[2] / PATCH_M).floor() as i64);
    let mine = |salt| unit(ix, iz, salt);
    let patch = |salt| unit(cx, cz, salt);
    let mut p = *p;
    if p.is_hedge {
        // box clipped level and straight: one height (about 0.6 m) and a full width, no jitter
        p.scale[1] = HEDGE_SCALE_Y;
        p.scale[0] = p.scale[0].max(1.1);
        return Some((p, false));
    }
    if !HYDRANGEAS.contains(&p.kind) {
        // other bed filling keeps its size, a little uneven
        let s = (0.85 + 0.23 * mine(9)) as f32;
        p.scale = [p.scale[0] * s, p.scale[1] * s, p.scale[2] * s];
        return Some((p, false));
    }
    // fewer, larger plants, so that each reads as one mass with its own edge
    if mine(2) < 0.4 {
        return None;
    }
    // a group is one colour: blue, pink or white
    p.kind = [Kind::HydrangeaLavender, Kind::HydrangeaRose, Kind::HydrangeaCream][(patch(7) * 3.0) as usize % 3];
    if mine(4) < 0.08 {
        p.kind = Kind::HillsideEvergreenShrub;
    }
    let wide = (1.18 + 0.2 * mine(9)) as f32;
    let tall = (1.4 + 0.4 * mine(10) + 0.15 * patch(8)) as f32;
    p.scale = [p.scale[0] * wide, p.scale[1] * tall, p.scale[2] * wide];
    let spent = HYDRANGEAS.contains(&p.kind) && mine(11) < 0.04 + 0.18 * patch(12);
    Some((p, spent))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tended_bed_has_level_hedges_and_big_mounds_in_colour_groups() {
        let bed: Vec<SwitchbackPlant> = (0..2000)
            .map(|k| SwitchbackPlant { kind: HYDRANGEAS[k % 4], pos: [(k % 40) as f64 * 0.8, 10.0, (k / 40) as f64 * 0.8], yaw: 0.0, scale: [1.0; 3], tint: [1.0; 3], grad: [0.0; 2], seed: 0, terrace_id: 1, crown_radius_m: 0.5, is_hedge: false })
            .collect();
        let out: Vec<_> = bed.iter().filter_map(vary).collect();
        assert_eq!(out, bed.iter().filter_map(vary).collect::<Vec<_>>(), "the same bed every time");
        assert!((1000..1400).contains(&out.len()), "{}", out.len());
        assert!(out.iter().all(|(p, _)| p.scale[1] > 1.3 || p.kind == Kind::HillsideEvergreenShrub), "mounds stand high");
        assert!(out.iter().all(|(p, _)| p.kind != Kind::HydrangeaMauve));
        // within one 5 m group one colour
        let group: std::collections::HashSet<_> = out.iter().filter(|(p, _)| p.pos[0] < 4.9 && p.pos[2] < 4.9 && p.kind != Kind::HillsideEvergreenShrub).map(|(p, _)| p.kind).collect();
        assert_eq!(group.len(), 1, "{group:?}");
        let hedge = |k: usize| SwitchbackPlant { kind: Kind::HedgeBoxwoodSeg, is_hedge: true, pos: [k as f64, 0.0, 0.0], ..bed[0] };
        assert!((0..50).all(|k| vary(&hedge(k)).unwrap().0.scale[1] == HEDGE_SCALE_Y), "clipped level");
    }
}
