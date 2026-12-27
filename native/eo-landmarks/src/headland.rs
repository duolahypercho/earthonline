//! (`--headland-scrub`, off by default) Coastal headlands seen from far off. The coarse layer's
//! coyote brush and sage are drawn to 165 m and the props tiles reach 300 m, so a headland across
//! a strait was bare ground with a few rocks. With the switch, on open wild ground near the shore:
//!
//! * clumps of coyote brush and sage carry [`TIP_FAR_SCRUB`]: eo-app sets their far bit and the
//!   shader keeps them to about 800 m (`FAR_SCRUB_REACH`); the props tiles and the mid ring plant
//!   the same ones ([`dress`]), so nothing swaps as the camera comes in;
//! * the terrain under them is broken into soil, scrub and rock ([`ground`]);
//! * steep faces show rock in patches, more on the sunny south and west sides ([`rocks`]), in the
//!   bedrock's colour (chert, serpentinite, greenstone or sandstone).
//!
//! The ground they stand on comes from the city's maps where they are read (`Site::cover`).

use crate::hill_rock::{CHERT_SRGB, GREENSTONE_SRGB, ROCK_SHADE, SANDSTONE_SRGB, SERPENTINITE_SRGB, rock_seat};
use crate::vegetation::{Cover, Kind, Lithology, Plant, SHRUB_LEAF_TINT, Site, Switches, TIP_NONE, field, hash, lattice, marin_z, smoothstep, srgb_to_linear};

/// A shrub's tip word that asks eo-app for the far bit (shrubs do not read a tip).
pub const TIP_FAR_SCRUB: u8 = 252;
/// Farther inland than this (m) is not a headland.
pub const SHORE_M: f64 = 1200.0;
/// The ground must stand this far over the sea (game m).
const ABOVE_SEA_M: f64 = 6.0;
/// The clumps' lattice (m).
const CLUMP_PITCH_M: f64 = 7.0;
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

/// (`--bluff-plants`, off by default, with `--headland-scrub`) The headland's bushes and rocks
/// stand to about 1.5 km (else 825 m), and a steep coastal face that no map classes takes them too.
pub fn bluffs_on() -> bool {
    static S: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *S.get_or_init(|| std::env::args().rev().find(|a| bluffs_accepts(a)).is_some_and(|a| a == "--bluff-plants"))
}

/// The words every parser takes for [`bluffs_on`].
pub fn bluffs_accepts(s: &str) -> bool {
    s == "--bluff-plants" || s == "--no-bluff-plants"
}

/// A face steeper than this (degrees) with no mapped cover is a bluff.
const BLUFF_DEG: f64 = 22.0;

fn grows(cover: Option<Cover>, slope_deg: f64, bluffs: bool) -> bool {
    matches!(cover, Some(Cover::Scrub | Cover::TallScrub | Cover::WildGrass | Cover::Bare | Cover::Cliff)) || (bluffs && cover.is_none() && slope_deg > BLUFF_DEG)
}

/// Whether (x, z), `shore_m` from the city's shore, is coast: near it, or across the strait,
/// where `shore_m` is still the distance back to the city's own shore (1.5 km and more at the
/// Marin headlands, which the near-shore rule alone left bare).
pub fn coastal(z: f64, shore_m: f64) -> bool {
    shore_m <= SHORE_M || z < marin_z()
}

/// Open wild ground of a coastal headland.
pub fn is_headland(z: f64, s: &Site) -> bool {
    coastal(z, s.shore_m)
        && s.y > eo_water::SEA_LEVEL_Y + ABOVE_SEA_M
        && grows(s.cover, s.slope_deg(), bluffs_on())
}

/// The scrub clumps of the headlands over [x0, x1) x [z0, z1): coyote brush and sage grown into
/// one another, 3 to 7 m across, in patches (denser on north faces and in hollows, open on
/// convex shoulders), each carrying [`TIP_FAR_SCRUB`].
pub fn clumps(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, out: &mut Vec<Plant>) {
    lattice(x0, z0, x1, z1, CLUMP_PITCH_M, 42, &mut |x, z, ix, iz| {
        let Some(s) = site(x, z) else { return };
        if !is_headland(z, &s) || s.slope_deg() > 48.0 {
            return;
        }
        let shelter = s.north() * 0.16 + (s.hollow_m * 0.2).clamp(-0.12, 0.2);
        let patch = smoothstep(0.34, 0.66, field(x, z, 45.0, 931) + shelter);
        if hash(ix, iz, 932) >= 0.04 + 0.8 * patch {
            return;
        }
        let kind = if hash(ix, iz, 933) < 0.3 { 1 } else { 0 };
        // (a coyote brush mound is 2.6 m across at scale 1)
        let wide = (1.1 + 1.6 * hash(ix, iz, 934).powf(1.6)) as f32;
        let tall = wide * (0.5 + 0.3 * hash(ix, iz, 935) as f32);
        let v = 0.75 + 0.35 * hash(ix, iz, 936) as f32;
        out.push(Plant {
            kind: Kind::Shrub(kind),
            pos: [x, s.y - 0.1 - 0.08 * wide as f64, z],
            yaw: hash(ix, iz, 937) * std::f64::consts::TAU,
            scale: [wide, tall, wide * (0.8 + 0.4 * hash(ix, iz, 938) as f32)],
            rank: hash(ix, iz, 939) as f32,
            tint: SHRUB_LEAF_TINT[kind as usize].map(|c| c * v),
            grad: s.grad(),
            tip: TIP_FAR_SCRUB,
        });
    });
}

/// The terrain's colour on a headland (linear albedo): `base`, the far land's season tone, with
/// bare soil in patches on the dry faces, rock on the steep ones and dark scrub where the clumps
/// gather, so the slope is broken ground and not one smooth sheet. `north` as [`Site::north`].
pub fn ground(base: [f64; 3], x: f64, z: f64, slope_deg: f64, north: f64) -> [f64; 3] {
    let mix = |a: [f64; 3], b: [f64; 3], t: f64| [0, 1, 2].map(|k| a[k] + (b[k] - a[k]) * t);
    let soil = smoothstep(0.56, 0.72, field(x, z, 26.0, 941) - 0.12 * north);
    let rock = smoothstep(24.0, 42.0, slope_deg) * smoothstep(0.3, 0.6, field(x, z, 20.0, 942));
    let scrub = smoothstep(0.46, 0.66, field(x, z, 45.0, 931) + 0.16 * north);
    let c = mix(base, [0.17, 0.105, 0.06], soil * 0.85);
    let c = mix(c, [0.030, 0.043, 0.020], scrub * 0.8);
    mix(c, [0.12, 0.105, 0.09], rock)
}

/// Outcrops on the steep faces of the headlands over [x0, x1) x [z0, z1).
pub fn rocks(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, out: &mut Vec<Plant>) {
    lattice(x0, z0, x1, z1, ROCK_PITCH_M, 41, &mut |x, z, ix, iz| {
        let Some(s) = site(x, z) else { return };
        if !is_headland(z, &s) {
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
        let size = (2.5 + 6.0 * hash(ix, iz, 915).powf(1.5)) as f32;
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

/// One tile's far-seen scrub and outcrops, the same in the props tiles and the mid ring.
pub fn dress(x0: f64, z0: f64, x1: f64, z1: f64, site: &dyn Fn(f64, f64) -> Option<Site>, sw: Switches, out: &mut Vec<Plant>) {
    if sw.ground_cover {
        clumps(x0, z0, x1, z1, site, out);
    }
    if sw.hill_rock {
        rocks(x0, z0, x1, z1, site, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unmapped_bluff_grows_only_when_asked_and_only_where_steep() {
        assert!(!grows(None, 35.0, false) && grows(None, 35.0, true) && !grows(None, 10.0, true));
        assert!(grows(Some(Cover::Cliff), 5.0, false) && !bluffs_accepts("--bluff-relief"));
    }

    /// A south-facing slope of `deg` degrees, `shore` metres from the sea.
    fn slope(deg: f64, shore: f64) -> impl Fn(f64, f64) -> Option<Site> {
        move |_, z| {
            let (s, c) = deg.to_radians().sin_cos();
            Some(Site { y: 60.0 - z * s / c * 0.05, normal: [0.0, c, s], ground: [0.1, 0.1, 0.05], cover: Some(Cover::WildGrass), lithology: Lithology::Chert, shore_m: shore, hollow_m: 0.0 })
        }
    }

    #[test]
    fn headland_scrub_clumps_near_the_shore_and_rock_only_on_steep_ground() {
        let tile = |deg, shore| {
            let mut out = vec![];
            dress(0.0, 0.0, 256.0, 256.0, &slope(deg, shore), Switches::ALL, &mut out);
            out
        };
        let shrubs = |v: &[Plant]| v.iter().filter(|p| matches!(p.kind, Kind::Shrub(_))).count();
        let rocks = |v: &[Plant]| v.iter().filter(|p| matches!(p.kind, Kind::Rock(_))).count();
        let coast = tile(15.0, 200.0);
        // 1,800 lattice places: clumps in patches, neither a lawn of them nor a few dots
        assert!((300..1400).contains(&shrubs(&coast)), "{}", shrubs(&coast));
        assert_eq!(rocks(&coast), 0, "gentle ground shows no rock");
        assert!(rocks(&tile(40.0, 200.0)) > 20);
        assert!(tile(40.0, 3000.0).is_empty(), "inland is left as it was");
        // across the strait, far from the city's shore, is headland too
        let mut marin = vec![];
        dress(-5500.0, -5600.0, -5244.0, -5344.0, &slope(15.0, 1800.0), Switches::ALL, &mut marin);
        assert!(shrubs(&marin) > 300, "{}", shrubs(&marin));
        assert_eq!(ground([0.2, 0.15, 0.05], 10.0, 10.0, 0.0, 0.0), ground([0.2, 0.15, 0.05], 10.0, 10.0, 0.0, 0.0));
    }
}
