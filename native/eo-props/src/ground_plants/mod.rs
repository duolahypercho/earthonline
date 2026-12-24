//! San Francisco's ground plants (stage V8; each part behind its own switch,
//! on in the play look and off elsewhere unless asked, eo-app): the plants of
//! the street's ground, grown by a seeded generator so no two neighbouring
//! plants are the same plant.
//!
//! * `--basin-plants`: the tree basins (`basins.rs`) grow Bermuda buttercup
//!   (Oxalis pes-caprae), dandelion and plantain rosettes, annual bluegrass and
//!   fallen leaves.
//! * `--kerb-plantings`: the street trees the DataSF list sites in a planted
//!   strip (`Sidewalk: Curb side : Yard`, `Sidewalk: Property side : Yard`; 19,570
//!   of the list's trees) stand in a bed planted from the SF Plant Finder's
//!   sidewalk plants (and the city's commonest strip plants it does not list):
//!   agapanthus, Mexican bush sage, rosemary, lavender, ceanothus, red valerian,
//!   aeonium, sweet alyssum.
//! * `--crack-weeds`: moss, annual bluegrass, dandelion, sow-thistle and sweet
//!   alyssum in the gutter's joint, the kerb's back joint and at the wall's
//!   foot, denser where the street's pavement condition (DataSF PCI, eo-data
//!   `pavement`) is poor.
//! * `--wall-ivy`: English and Algerian ivy patches climbing the facades along
//!   the sidewalk (leaves within 30 m, a coarser form to 70 m, the wall's mask
//!   to 100 m).
//!
//! The parts: `species` (the cited table), `generator` (one growth rule per
//! form; a pool of `Species::variants` meshes per species), `placement` (where
//! each plant stands, per street ribbon, from the street plan, the props
//! already placed on it and the measured data). Every plant's variant comes
//! from a colouring of a lattice over the ground (`variant_for`), so two plants
//! of a species within one lattice cell of each other are never the same mesh;
//! each instance adds its own scale, turn, lean and tint from the hash of its
//! position (the arbor generator's seeding rule, so the two can share code).

pub mod areas;
pub mod generator;
pub mod placement;
pub mod urban_flora;
pub(crate) mod spacing;

static NATIVE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Set once at startup, before the model library and street caches are built.
pub fn set_native_grass(on: bool) {
    NATIVE.store(on, Ordering::Relaxed);
}

pub fn native_grass() -> bool {
    NATIVE.load(Ordering::Relaxed)
}
pub mod region; // the regional look (design stage): place and season move a species' traits
pub mod rng;
pub mod species;

pub use generator::{Part, PlantMesh, PlantVertex, grow, levels};
pub use species::{Form, Species, table};

use std::sync::atomic::{AtomicU32, Ordering};

/// The switches' bits (`set_switches`).
pub const BASIN: u32 = 1;
pub const KERB: u32 = 2;
pub const CRACK: u32 = 4;
pub const IVY: u32 = 8;
pub const ALL: u32 = BASIN | KERB | CRACK | IVY;
/// `--caused-weeds` (opt-in, outside `ALL`): weeds only where the map data gives
/// them a cause (`placement::caused`), in place of the random joint weeds.
pub const CAUSED: u32 = 16;
/// `--planted-areas` (opt-in, outside `ALL`): the outlines and lines given as data (`areas`).
pub const AREAS: u32 = 32;
/// The opt-in parts: `--ground-plants` leaves them as they are.
pub const OPT_IN: u32 = CAUSED | AREAS;

static SWITCHES: AtomicU32 = AtomicU32::new(0);

/// The command-line switches (eo-app's `Props2Args::parse_flag` reads them with
/// `apply_flag`; the play look turns every part on): each part's on and off form,
/// and `--ground-plants` / `--no-ground-plants` for all four.
pub const FLAGS: &[&str] = &[
    "--basin-plants",
    "--no-basin-plants",
    "--kerb-plantings",
    "--no-kerb-plantings",
    "--crack-weeds",
    "--no-crack-weeds",
    "--wall-ivy",
    "--no-wall-ivy",
    "--ground-plants",
    "--no-ground-plants",
    "--caused-weeds",
    "--no-caused-weeds",
    "--planted-areas",
    "--no-planted-areas",
];

/// The switch bits a command line asks for, its switches read in order (the last
/// word on a part wins; `--ground-plants` turns all four on, `--no-ground-plants`
/// all four off). None given: all off.
pub fn bits_from_args<S: AsRef<str>>(args: &[S]) -> u32 {
    args.iter().fold(0, |b, a| apply_flag(b, a.as_ref()))
}

/// The bits after one more command-line word (unchanged for any other word).
pub fn apply_flag(bits: u32, flag: &str) -> u32 {
    match flag {
        "--basin-plants" => bits | BASIN,
        "--no-basin-plants" => bits & !BASIN,
        "--kerb-plantings" => bits | KERB,
        "--no-kerb-plantings" => bits & !KERB,
        "--crack-weeds" => bits | CRACK,
        "--no-crack-weeds" => bits & !CRACK,
        "--wall-ivy" => bits | IVY,
        "--no-wall-ivy" => bits & !IVY,
        "--ground-plants" => ALL | (bits & OPT_IN),
        "--caused-weeds" => bits | CAUSED,
        "--no-caused-weeds" => bits & !CAUSED,
        "--planted-areas" => bits | AREAS,
        "--no-planted-areas" => bits & !AREAS,
        "--no-ground-plants" => 0,
        _ => bits,
    }
}

/// The parts' switches, in bit order: (on, off, bit).
pub const PARTS: [(&str, &str, u32); 4] = [
    ("--basin-plants", "--no-basin-plants", BASIN),
    ("--kerb-plantings", "--no-kerb-plantings", KERB),
    ("--crack-weeds", "--no-crack-weeds", CRACK),
    ("--wall-ivy", "--no-wall-ivy", IVY),
];

/// Set before the props world is built and the library cooked (eo-app
/// `props::ground_plants::apply`, from `Props2Args::ground_plants`: `--basin-plants`,
/// `--kerb-plantings`, `--crack-weeds`, `--wall-ivy`, on in the play look; all off
/// with `--no-ground-plants`).
pub fn set_switches(bits: u32) {
    SWITCHES.store(bits & (ALL | OPT_IN), Ordering::Relaxed);
}

pub fn switches() -> u32 {
    SWITCHES.load(Ordering::Relaxed)
}

/// Any ground plant drawn (the library, the shader's range and the fine cells change only then).
pub fn any() -> bool {
    switches() != 0
}

pub fn on(bit: u32) -> bool {
    switches() & bit != 0
}

/// The neighbour-distinct colouring of a `p`-colour lattice: (a i + b j) mod p
/// differs for every two cells that touch (edges and corners) when a and b are
/// these (checked by `the_lattice_colouring_separates_every_neighbour`).
fn coefficients(p: u32) -> (i64, i64) {
    match p {
        0..=4 => (1, 2),
        5..=7 => (1, 2),
        8 => (1, 3),
        9..=11 => (1, 3),
        _ => (1, 5),
    }
}

/// The colour of lattice cell (i, j) among `p` (a salt shifts the whole pattern).
pub fn lattice_colour(i: i64, j: i64, p: u32, salt: u32) -> u32 {
    let (a, b) = coefficients(p);
    ((a * i + b * j + salt as i64).rem_euclid(p as i64)) as u32
}

/// The lattice cell of a point for a species.
pub fn cell_of(sp: &Species, x: f64, z: f64) -> (i64, i64) {
    let c = sp.cell_m as f64;
    ((x / c).floor() as i64, (z / c).floor() as i64)
}

/// The variant a plant of `sp` at (x, z) draws: from the flowering part of the
/// pool when it is in flower (`bloom`), else from the leafy part (the whole pool
/// for a species that never flowers), coloured by its lattice cell.
pub fn variant_for(sp: &Species, x: f64, z: f64, bloom: bool) -> u32 {
    let (i, j) = cell_of(sp, x, z);
    let salt = rng::hash_str(&sp.id);
    let pool = sp.bloom_pool();
    if pool == 0 {
        lattice_colour(i, j, sp.variants, salt)
    } else if bloom {
        lattice_colour(i, j, pool, salt)
    } else {
        pool + lattice_colour(i, j, sp.variants - pool, salt)
    }
}

/// Whether a plant of `sp` at (x, z) is in flower on day `day` (its share of the
/// species' bloom by the date, `Species::bloom_share`, by the hash of its place).
pub fn in_bloom(sp: &Species, x: f64, z: f64, day: f64) -> bool {
    sp.flowers() && rng::unit(rng::hash_pos(x, z, 0x0b10_0e)) < sp.bloom_share(day)
}

/// Where the plant stands (the parts' placement).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Site {
    Basin,
    Kerb,
    Crack,
    Ivy,
    /// Given as data (`areas`): the variants it draws in flower and not.
    Area([u8; 2]),
}

/// One ground plant, placed (`placement`). The renderer's instance follows it:
/// model = the species' range + `variant_for(..)`, scale `scale` x the variant's
/// own size, turned `yaw` (three.js rotation.y), leaning `lean` (shear per metre
/// of height along its local +X), tinted `tint` (its leaves only).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GroundPlant {
    pub species: u16,
    pub site: Site,
    /// The plant's foot on the drawn ground (a vine's: its wall's foot).
    pub pos: [f64; 3],
    pub yaw: f32,
    /// (across, up, along) of the variant's own size.
    pub scale: [f32; 3],
    pub lean: f32,
    pub tint: [f32; 3],
    /// The ground's gradient under it (dy/dx, dy/dz), zero for a vine.
    pub grad: [f32; 2],
    pub seed: u32,
}

/// A ground plant's per-instance variation from the hash of its place: its
/// scale (0.82-1.18 of the variant's, heights a little more varied than
/// spreads), turn, lean (up to the species' `lean_deg`) and leaf tint (value
/// +-10 %, warmer or cooler by up to 6 %). INFERRED ranges: a planting's
/// individuals differ about so in the reference photographs.
pub fn jitter(sp: &Species, x: f64, z: f64) -> (u32, f32, [f32; 3], f32, [f32; 3]) {
    let seed = rng::hash_pos(x, z, rng::hash_str(&sp.id));
    let u = |k: u32| rng::unit(seed.rotate_left(k * 5) ^ k.wrapping_mul(0x9e37_79b9));
    let s = 0.82 + 0.36 * u(1);
    let sy = s * (0.9 + 0.2 * u(2));
    let yaw = u(3) * std::f32::consts::TAU;
    let lean = (sp.lean_deg.to_radians()).tan() * u(4);
    let v = 0.9 + 0.2 * u(5);
    let h = (u(6) - 0.5) * 0.12;
    (seed, yaw, [s, sy, s * (0.92 + 0.16 * u(7))], lean, [v * (1.0 + h), v, v * (1.0 - h)])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn each_switch_and_the_all_switch_read_in_order() {
        assert_eq!(bits_from_args::<&str>(&[]), 0, "off by default");
        assert_eq!(bits_from_args(&["--basin-plants", "--wall-ivy"]), BASIN | IVY);
        assert_eq!(bits_from_args(&["--ground-plants", "--no-crack-weeds"]), ALL & !CRACK);
        assert_eq!(bits_from_args(&["--ground-plants", "--no-ground-plants"]), 0, "--no-ground-plants turns all off");
        assert_eq!(bits_from_args(&["--no-ground-plants", "--kerb-plantings"]), KERB, "the last word wins");
        for f in FLAGS {
            assert!(f.starts_with("--"));
        }
    }

    #[test]
    fn caused_weeds_are_opt_in_and_survive_the_all_switch() {
        assert_eq!(bits_from_args(&["--ground-plants"]) & CAUSED, 0);
        assert_eq!(bits_from_args(&["--caused-weeds", "--ground-plants"]), ALL | CAUSED);
        assert_eq!(bits_from_args(&["--caused-weeds", "--no-caused-weeds"]), 0);
    }

    #[test]
    fn planted_areas_are_opt_in_and_survive_the_all_switch() {
        assert_eq!(bits_from_args(&["--ground-plants"]) & AREAS, 0);
        assert_eq!(bits_from_args(&["--planted-areas", "--ground-plants"]), ALL | AREAS);
        assert_eq!(bits_from_args(&["--planted-areas", "--no-planted-areas"]), 0);
        assert_eq!(placement::species_used(AREAS).len(), table().len() - 1, "all but the climber");
        assert!(placement::species_used(ALL).len() < table().len() - 1);
    }

    #[test]
    fn the_lattice_colouring_separates_every_neighbour() {
        for p in [4u32, 8, 12] {
            for i in -6..6i64 {
                for j in -6..6i64 {
                    for di in -1..=1i64 {
                        for dj in -1..=1i64 {
                            if (di, dj) != (0, 0) {
                                assert_ne!(lattice_colour(i, j, p, 7), lattice_colour(i + di, j + dj, p, 7), "p {p} cells ({i},{j}) and ({},{})", i + di, j + dj);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn no_two_neighbouring_plants_of_a_species_share_a_variant() {
        // a dense random scatter, one plant per lattice cell as the placement keeps
        // them (`placement::dedupe`): every two plants of a species within one cell's
        // size of each other draw different variants, in flower or not.
        let mut r = rng::Rng::new(99);
        for (k, sp) in table().iter().enumerate() {
            let c = sp.cell_m as f64;
            let mut cells = std::collections::HashSet::new();
            let mut plants = vec![];
            for _ in 0..4000 {
                let (x, z) = (r.f() as f64 * 30.0 * c, r.f() as f64 * 30.0 * c);
                if cells.insert(cell_of(sp, x, z)) {
                    plants.push((x, z, r.f() < 0.5));
                }
            }
            let mut near = 0;
            for a in 0..plants.len() {
                for b in a + 1..plants.len() {
                    let (pa, pb) = (plants[a], plants[b]);
                    if (pa.0 - pb.0).hypot(pa.1 - pb.1) < c {
                        near += 1;
                        assert_ne!(variant_for(sp, pa.0, pa.1, pa.2), variant_for(sp, pb.0, pb.1, pb.2), "{} (species {k}): neighbours at {pa:?} and {pb:?}", sp.id);
                    }
                }
            }
            assert!(near > 100, "{}: the test placed too few neighbours ({near})", sp.id);
        }
    }

    #[test]
    fn the_bloom_and_leaf_pools_split_the_variants() {
        for sp in table() {
            for i in 0..40 {
                let x = i as f64 * 0.37;
                let a = variant_for(sp, x, 1.0, true);
                let b = variant_for(sp, x, 1.0, false);
                assert!(a < sp.variants && b < sp.variants);
                if sp.flowers() {
                    assert!(a < sp.bloom_pool() && b >= sp.bloom_pool(), "{}", sp.id);
                }
            }
        }
    }
}
