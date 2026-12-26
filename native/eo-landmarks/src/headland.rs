//! (`--headland-scrub`, off by default) Coastal headlands seen from far off. The coarse layer's
//! coyote brush and sage are drawn to 165 m and the props tiles reach 300 m, so a headland across
//! a strait was bare ground with a few rocks. With the switch, on open wild ground near the shore:
//!
//! * a share of the coarse layer's own shrubs, grown to wide old clumps, carry [`TIP_FAR_SCRUB`]:
//!   eo-app sets their far bit and the shader keeps them to about 800 m (`FAR_SCRUB_REACH`). They
//!   are the same plants at every distance, so nothing swaps as the camera comes in;
//! * the mid ring plants those shrubs past the props tiles ([`mid`]);
//! * steep faces show rock in patches, more on the sunny south and west sides ([`rocks`]), in the
//!   bedrock's colour (chert, serpentinite, greenstone or sandstone).
//!
//! Where the shrubs grow is the coarse layer's rule (the NAIP image where it is read, else the
//! land cover with a patch field, north faces and hollows), so maps are used when present.

use crate::hill_rock::{CHERT_SRGB, GREENSTONE_SRGB, ROCK_SHADE, SANDSTONE_SRGB, SERPENTINITE_SRGB, rock_seat};
use crate::vegetation::{Cover, Extra, Kind, Lithology, Plant, Site, Switches, TIP_NONE, field, hash, lattice, plant_coarse_with, smoothstep, srgb_to_linear};

/// A shrub's tip word that asks eo-app for the far bit (shrubs do not read a tip).
pub const TIP_FAR_SCRUB: u8 = 252;
/// Farther inland than this (m) is not a headland.
pub const SHORE_M: f64 = 1200.0;
/// The ground must stand this far over the sea (game m).
const ABOVE_SEA_M: f64 = 6.0;
/// The share of the coarse layer's shrubs that is seen from far off.
const FAR_SHARE: f64 = 0.3;
/// How much wider and taller those are, so the share covers most of what all of them did.
const FAR_WIDE: f32 = 1.6;
const FAR_TALL: f32 = 1.2;
/// The outcrop lattice (m).
const ROCK_PITCH_M: f64 = 7.0;

/// Whether this process draws it: the last of `--headland-scrub` and `--no-headland-scrub`.
pub fn on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::args().rev().find(|a| accepts(a)).is_some_and(|a| a == "--headland-scrub"))
}

/// The words every parser takes.
pub fn accepts(s: &str) -> bool {
    s == "--headland-scrub" || s == "--no-headland-scrub"
}

/// Open wild ground of a coastal headland.
pub fn is_headland(s: &Site) -> bool {
    s.shore_m <= SHORE_M
        && s.y > eo_water::SEA_LEVEL_Y + ABOVE_SEA_M
        && matches!(s.cover, Some(Cover::Scrub | Cover::TallScrub | Cover::WildGrass | Cover::Bare | Cover::Cliff))
}

/// Mark and grow the far-seen share of the shrubs in `plants` that stand on headland. A plant's
/// place decides, so the near tiles and the mid ring choose the same ones.
pub fn mark(plants: &mut [Plant], site: &dyn Fn(f64, f64) -> Option<Site>) {
    for p in plants {
        if !matches!(p.kind, Kind::Shrub(_)) {
            continue;
        }
        let (ix, iz) = ((p.pos[0] * 16.0).round() as i64, (p.pos[2] * 16.0).round() as i64);
        if hash(ix, iz, 911) >= FAR_SHARE || !site(p.pos[0], p.pos[2]).is_some_and(|s| is_headland(&s)) {
            continue;
        }
        p.tip = TIP_FAR_SCRUB;
        p.scale = [p.scale[0] * FAR_WIDE, p.scale[1] * FAR_TALL, p.scale[2] * FAR_WIDE];
    }
}

/// Outcrops on the steep faces of the headlands over [x0, x1) x [z0, z1).
pub fn rocks(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, out: &mut Vec<Plant>) {
    lattice(x0, z0, x1, z1, ROCK_PITCH_M, 41, &mut |x, z, ix, iz| {
        let Some(s) = site(x, z) else { return };
        if !is_headland(&s) {
            return;
        }
        // south and west faces (world z points south) are dry, thin-soiled and show their rock
        let sunny = (-s.north()).max(0.0).max((-s.normal[0] * 1.5).clamp(0.0, 1.0));
        let steep = smoothstep(26.0, 45.0, s.slope_deg());
        let patch = smoothstep(0.45, 0.72, field(x, z, 45.0, 913));
        if hash(ix, iz, 914) >= steep * patch * (0.4 + 0.45 * sunny) {
            return;
        }
        let colour = match s.lithology {
            Lithology::Chert => CHERT_SRGB,
            Lithology::Serpentinite => SERPENTINITE_SRGB,
            Lithology::Greenstone => GREENSTONE_SRGB,
            Lithology::Sandstone => SANDSTONE_SRGB,
        };
        let size = (1.8 + 4.5 * hash(ix, iz, 915).powf(1.5)) as f32;
        let tall = (0.55 + 0.45 * hash(ix, iz, 916)) as f32;
        let v = 0.85 + 0.3 * hash(ix, iz, 917) as f32;
        let (grad, sink) = rock_seat(s.grad(), size, tall);
        out.push(Plant {
            kind: Kind::Rock((hash(ix, iz, 918) * 4.0) as u8 % 4),
            pos: [x, s.y - sink - 0.15 * size as f64, z],
            yaw: hash(ix, iz, 919) * std::f64::consts::TAU,
            scale: [size * (0.9 + 0.5 * hash(ix, iz, 920) as f32), size * tall, size],
            rank: hash(ix, iz, 921) as f32,
            tint: colour.map(|c| srgb_to_linear(c) / ROCK_SHADE * v),
            grad,
            tip: TIP_NONE,
        });
    });
}

/// One mid-ring tile: the far-seen shrubs and the outcrops, nothing drawn only near.
#[allow(clippy::too_many_arguments)]
pub fn mid(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, sw: Switches, ex: &Extra, out: &mut Vec<Plant>) {
    if sw.ground_cover {
        let shrubs_only = Switches { coastal_trees: false, ground_cover: true, hill_rock: false };
        let mut near = vec![];
        plant_coarse_with(x0, z0, x1, z1, site, shrubs_only, ex, &mut near);
        mark(&mut near, site);
        out.extend(near.into_iter().filter(|p| p.tip == TIP_FAR_SCRUB));
    }
    if sw.hill_rock {
        rocks(x0, z0, x1, z1, site, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A south-facing slope of `deg` degrees, `shore` metres from the sea.
    fn slope(deg: f64, shore: f64) -> impl Fn(f64, f64) -> Option<Site> {
        move |_, z| {
            let (s, c) = deg.to_radians().sin_cos();
            Some(Site { y: 60.0 - z * s / c * 0.05, normal: [0.0, c, s], ground: [0.1, 0.1, 0.05], cover: Some(Cover::Scrub), lithology: Lithology::Chert, shore_m: shore, hollow_m: 0.0 })
        }
    }

    #[test]
    fn headland_scrub_is_seen_far_only_near_the_shore_and_rock_only_on_steep_ground() {
        let tile = |deg, shore| {
            let mut out = vec![];
            mid(0.0, 0.0, 256.0, 256.0, &slope(deg, shore), Switches::ALL, &Extra::none(), &mut out);
            out
        };
        let shrubs = |v: &[Plant]| v.iter().filter(|p| matches!(p.kind, Kind::Shrub(_))).count();
        let rocks = |v: &[Plant]| v.iter().filter(|p| matches!(p.kind, Kind::Rock(_))).count();
        let coast = tile(15.0, 200.0);
        assert!(shrubs(&coast) > 100, "{}", shrubs(&coast));
        assert!(coast.iter().all(|p| p.tip == TIP_FAR_SCRUB));
        assert_eq!(rocks(&coast), 0, "gentle ground shows no rock");
        assert!(rocks(&tile(40.0, 200.0)) > 20);
        assert!(tile(40.0, 3000.0).is_empty(), "inland is left as it was");
        // the near tiles choose the same shrubs as the mid ring
        let mut near = vec![];
        plant_coarse_with(0.0, 0.0, 256.0, 256.0, &slope(15.0, 200.0), Switches::ALL, &Extra::none(), &mut near);
        mark(&mut near, &slope(15.0, 200.0));
        let at = |v: &[Plant]| v.iter().filter(|p| p.tip == TIP_FAR_SCRUB).map(|p| (p.pos, p.scale)).collect::<Vec<_>>();
        assert_eq!(at(&near), at(&coast));
    }
}
