//! (`--fish-life`) Fish for a Northern California rocky reef and bull-kelp bed
//! at 5-15 m, and a few perch round the Bay's piles and rocks: blue and black
//! rockfish and the year's juveniles schooling in mid-water, kelp, gopher and
//! black-and-yellow rockfish by and on the rock, striped seaperch and pile
//! perch, kelp and painted greenling, lingcod and cabezon on the bottom, with
//! the habitat's own small fish (shiner perch, topsmelt, sculpin, sanddab,
//! baitfish) moved onto the same swimming; (`--harbor-seals`) now and then a
//! harbor seal passing.
//!
//! Placement is per habitat tile, seeded by the tile, so a tile always holds
//! the same fish; its own window (`RING`) reaches past the habitat's and fills
//! a few tiles a frame, nearest first. Every fish's path is a function of the
//! water's clock in `fish.wgsl`. Each frame the window's fish are culled to
//! the view and sorted by level of detail (`FishLife::prepare`), so only the
//! fish in view are drawn, the far ones from meshes of about 110 triangles.
//!
//! Densities are Bodkin's (1986, "Fish assemblages in Macrocystis and
//! Nereocystis kelp forests off central California", Fishery Bulletin 84(4)
//! 799-808): fish per 100 m^2 on belt transects through kelp forest on rock
//! 6-22 m deep, midwater (Table 2) and within 0.5 m of the bed (Table 3).
//! Where his bull-kelp (Nereocystis) and giant-kelp (Macrocystis) forests or
//! his two years differ, the value used and the range are named.
use super::field::{self, Instance, KINDS, SEA, Sampler, TILE};
use super::{Stone, StoneForms};
use bytemuck::{Pod, Zeroable};
use glam::{Vec2, Vec3};
use std::collections::HashMap;
use std::ops::Range;

/// The fish window's half-width in tiles: 7 x 7 tiles of 6 m, so every fish
/// that can be seen inside `FADE_FAR_M` has its tile in the window.
pub const RING: i32 = 3;
/// Far fish fade out between these distances (m), as the habitat's rocks do
/// between 10 and 15 m (habitat.wgsl). Bodkin (1986) surveyed bull kelp only
/// when the horizontal visibility exceeded 4.4 m; it averaged 7.4 m (4.4-12.1).
pub const FADE_NEAR_M: f32 = 11.0;
pub const FADE_FAR_M: f32 = 15.0;
/// Without `--fish-flight` a fish still keeps this far from the eye (m), so
/// none swims through the lens. INFERRED, inside the 1-5 m flight initiation
/// distances of reef fish approached by divers (Januchowski-Hartley et al. 2011).
pub const PERSONAL_SPACE_M: f32 = 0.9;
/// The water's back-and-forth under the swell carries hovering fish (m).
/// INFERRED to match the bull kelp's sway in habitat.wgsl, which shares its
/// phase; linear wave theory gives about 1 m near a 10 m bed under a 1.5 m,
/// 12 s swell, which neither the kelp nor the fish yet carry.
pub const SURGE_M: f32 = 0.30;
/// Level of detail by the fish's length over its distance: the full mesh
/// above `LOD0`, the middle one above `LOD1`, else the far one.
/// At 60 degrees across 1600 pixels these are about 110 and 50 pixels.
pub const LOD0: f32 = 0.08;
pub const LOD1: f32 = 0.035;
/// At most this many fish are drawn a frame (the instance buffer).
pub const MAX_DRAWN: usize = 4096;
/// Tiles placed a frame outside the habitat's window (`FishLife::rebuild`):
/// a placement samples the bed some hundred times.
pub const PLACEMENTS_PER_FRAME: usize = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable, PartialEq)]
pub struct Fish {
    /// The habit's anchor (x, y, z) and heading (`rotate_xz`).
    pub home: [f32; 4],
    /// Length (m), species (`SPECIES` index), habit, the fish's own seed (0-1).
    pub body: [f32; 4],
    /// Habit-specific (fish.wgsl): a member's place in its school, a loop's radii,
    /// a resting fish's pitch and roll.
    pub path: [f32; 4],
    /// Habit-specific pace: a school's seed, angular speed and radius; a loop's
    /// period and stops; a twitch's period; w the fish's seed again.
    pub pace: [f32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Habit {
    School = 0,
    Orbit = 1,
    Forage = 2,
    Hover = 3,
    Rest = 4,
    /// (`--harbor-seals`) a seal passing the diver on a straight course.
    Pass = 5,
}

/// Where a species' mesh comes from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mesh {
    /// `fish-life.glb`'s `<name>-lod0..2`.
    Library(&'static str),
    /// One of the habitat's own kinds (`field::KINDS`), at every level.
    Habitat(usize),
}

pub struct Species {
    pub name: &'static str,
    pub mesh: Mesh,
    /// Total lengths placed (m): INFERRED typical adults of a fished nearshore
    /// stock, under the maxima of Love, Yoklavich and Thorsteinson 2002 (The
    /// Rockfishes of the Northeast Pacific) and Miller and Lea 1972 (Guide to
    /// the Coastal Marine Fishes of California, CDFG Fish Bulletin 157).
    pub length_m: [f32; 2],
}

pub const BLUE: usize = 0;
pub const BLACK: usize = 1;
pub const KELP_ROCKFISH: usize = 2;
pub const GOPHER: usize = 3;
pub const STRIPED: usize = 4;
pub const PILE: usize = 5;
pub const GREENLING_M: usize = 6;
pub const GREENLING_F: usize = 7;
pub const LINGCOD: usize = 8;
pub const CABEZON: usize = 9;
/// The habitat's own fish kinds and the species they become.
pub const HABITAT_FISH: [(usize, usize); 5] = [(0, 10), (1, 11), (2, 12), (12, 13), (20, 14)];

pub const BLACK_AND_YELLOW: usize = 15;
pub const PAINTED: usize = 16;
pub const JUVENILE: usize = 17;
pub const SEAL: usize = 18;

pub const SPECIES: [Species; 19] = [
    // Blue rockfish, Sebastes mystinus: to 53 cm.
    Species { name: "blue rockfish", mesh: Mesh::Library("blue-rockfish"), length_m: [0.20, 0.38] },
    // Black rockfish, S. melanops: to 69 cm.
    Species { name: "black rockfish", mesh: Mesh::Library("black-rockfish"), length_m: [0.25, 0.45] },
    // Kelp rockfish, S. atrovirens: to 42.5 cm.
    Species { name: "kelp rockfish", mesh: Mesh::Library("kelp-rockfish"), length_m: [0.20, 0.35] },
    // Gopher rockfish, S. carnatus: to 39 cm.
    Species { name: "gopher rockfish", mesh: Mesh::Library("gopher-rockfish"), length_m: [0.18, 0.32] },
    // Striped seaperch, Embiotoca lateralis: to 38 cm.
    Species { name: "striped seaperch", mesh: Mesh::Library("striped-seaperch"), length_m: [0.18, 0.32] },
    // Pile perch, Rhacochilus vacca: to 44 cm.
    Species { name: "pile perch", mesh: Mesh::Library("pile-perch"), length_m: [0.20, 0.38] },
    // Kelp greenling, Hexagrammos decagrammus: to 61 cm (male, female).
    Species { name: "kelp greenling (male)", mesh: Mesh::Library("kelp-greenling-m"), length_m: [0.25, 0.45] },
    Species { name: "kelp greenling (female)", mesh: Mesh::Library("kelp-greenling-f"), length_m: [0.25, 0.45] },
    // Lingcod, Ophiodon elongatus: to 152 cm.
    Species { name: "lingcod", mesh: Mesh::Library("lingcod"), length_m: [0.50, 1.00] },
    // Cabezon, Scorpaenichthys marmoratus: to 99 cm.
    Species { name: "cabezon", mesh: Mesh::Library("cabezon"), length_m: [0.35, 0.65] },
    // The habitat's own: lengths as field.rs places them.
    Species { name: "shiner perch", mesh: Mesh::Habitat(0), length_m: [0.115, 0.205] },
    Species { name: "topsmelt", mesh: Mesh::Habitat(1), length_m: [0.115, 0.205] },
    Species { name: "sculpin", mesh: Mesh::Habitat(2), length_m: [0.12, 0.24] },
    Species { name: "sanddab", mesh: Mesh::Habitat(12), length_m: [0.16, 0.33] },
    // The habitat's "baitfish" schools over the reef: Bodkin's commonest bull-kelp
    // midwater schooler after the blue rockfish was the jacksmelt (6.0 per
    // 100 m^2); they swim the habitat study's smelt (topsmelt) mesh, not the
    // reef library's 34-vertex sketch.
    Species { name: "baitfish (smelt)", mesh: Mesh::Habitat(1), length_m: [0.095, 0.16] },
    // Black-and-yellow rockfish, S. chrysomelas: to 39 cm.
    Species { name: "black-and-yellow rockfish", mesh: Mesh::Library("black-and-yellow-rockfish"), length_m: [0.16, 0.30] },
    // Painted greenling, Oxylebius pictus: to 25 cm.
    Species { name: "painted greenling", mesh: Mesh::Library("painted-greenling"), length_m: [0.12, 0.22] },
    // Young-of-the-year rockfish, the summer's recruits (INFERRED 4-8 cm).
    Species { name: "juvenile rockfish", mesh: Mesh::Library("blue-rockfish"), length_m: [0.04, 0.08] },
    // Harbor seal, Phoca vitulina richardii: adults 1.5-1.8 m (NOAA Fisheries).
    Species { name: "harbor seal", mesh: Mesh::Library("harbor-seal"), length_m: [1.5, 1.8] },
];

/// (`--harbor-seals`) Harbor seals haul out at Point Bonita Cove, across the
/// Golden Gate from Mile Rocks, and on rocks in the Bay (National Park Service
/// harbor seal monitoring, Golden Gate National Recreation Area), and forage
/// over the reefs nearby. A seal passes a diver at a Pacific site now and
/// then: in each window of `SEAL_WINDOW_S` of the water's clock, one pass with
/// chance `SEAL_CHANCE` (INFERRED: about one every five minutes).
pub const SEAL_WINDOW_S: f64 = 150.;
pub const SEAL_CHANCE: f32 = 0.5;
/// A pass's length in time (s), its speed (m/s; INFERRED, a seal's unhurried
/// transit) and its closest approach to the diver (m; INFERRED, inside the
/// Pacific's visibility).
pub const SEAL_PASS_S: f32 = 22.;
pub const SEAL_SPEED_M_S: f32 = 1.3;
pub const SEAL_CLOSEST_M: [f32; 2] = [3., 7.];

/// The pass of window `k` of the water's clock, if any: when it starts (s
/// into the window) and its seeds (course, side, depth, length).
pub fn seal_window(k: i64) -> Option<(f32, [f32; 4])> {
    let mut rng = Rng(hash(k as i32, 0x5ea1) ^ 0x2545_f491);
    if rng.unit() >= SEAL_CHANCE {
        return None;
    }
    let start = rng.between(0., SEAL_WINDOW_S as f32 - SEAL_PASS_S);
    Some((start, [rng.unit(), rng.unit(), rng.unit(), rng.unit()]))
}

/// A seal's pass past the diver: anchored where the diver was when it began.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Pass {
    pub window: i64,
    pub seal: Fish,
}

impl Pass {
    /// The pass of the window holding `clock`, laid past a diver at `eye`
    /// looking along `forward`, over a bed at `floor` (None outside a pass).
    /// Harbor seals are curious and often come to look at divers (INFERRED):
    /// the course crosses the diver's view, its nearest point within 40
    /// degrees of where the diver looks when the pass begins.
    pub fn at(clock: f64, eye: Vec3, forward: Vec3, floor: f32) -> Option<Self> {
        let window = (clock / SEAL_WINDOW_S).floor() as i64;
        let (start, seeds) = seal_window(window)?;
        let t0 = window as f64 * SEAL_WINDOW_S + start as f64;
        if !(t0..t0 + SEAL_PASS_S as f64).contains(&clock) {
            return None;
        }
        let look = Vec2::new(forward.x, forward.z).normalize_or(Vec2::X);
        let bearing = look.y.atan2(look.x) + (seeds[0] - 0.5) * 80f32.to_radians();
        let side = if seeds[1] < 0.5 { -1. } else { 1. };
        let closest = SEAL_CLOSEST_M[0] + (SEAL_CLOSEST_M[1] - SEAL_CLOSEST_M[0]) * (2. * seeds[1] - 1.).abs();
        let centre = Vec2::new(eye.x, eye.z) + Vec2::new(bearing.cos(), bearing.sin()) * closest;
        // Across the line of sight, either way, 30 degrees either side of square.
        let heading = bearing + side * std::f32::consts::FRAC_PI_2 + (seeds[2] - 0.5) * 60f32.to_radians();
        let dir = Vec2::new(heading.cos(), heading.sin());
        let start_at = centre - dir * SEAL_SPEED_M_S * SEAL_PASS_S * 0.5;
        let y = (eye.y + (seeds[2] - 0.5) * 3.).clamp(floor + 1.0, SEA - 1.0);
        let [a, b] = SPECIES[SEAL].length_m;
        let l = a + (b - a) * seeds[3];
        Some(Self {
            window,
            seal: Fish {
                home: [start_at.x, y, start_at.y, heading],
                body: [l, SEAL as f32, Habit::Pass as u32 as f32, seeds[3]],
                path: [dir.x, dir.y, SEAL_SPEED_M_S, SEAL_PASS_S],
                pace: [(t0 % 4096.) as f32, 0., 0., seeds[2]],
            },
        })
    }

    /// The point of the course nearest the diver it was laid past.
    pub fn centre(&self) -> Vec3 {
        let f = &self.seal;
        let half = f.path[2] * f.path[3] * 0.5;
        Vec3::new(f.home[0] + f.path[0] * half, f.home[1], f.home[2] + f.path[1] * half)
    }

    /// Where the seal is at `clock`.
    pub fn position(&self, clock: f64) -> Vec3 {
        let f = &self.seal;
        let tt = ((clock % 4096.) as f32 - f.pace[0]).rem_euclid(4096.);
        Vec3::new(f.home[0] + f.path[0] * f.path[2] * tt, f.home[1], f.home[2] + f.path[1] * f.path[2] * tt)
    }
}

/// Blue rockfish in mid-water, fish per 100 m^2: Bodkin (1986, Table 2) found
/// 6.68 in bull kelp in 1982 and 2.09 in 1983, 19.4 and 8.25 in giant kelp
/// (15.0 pooled). The value used is his giant-kelp pooled mean, the rich end
/// of his range, for the exposed, high-relief Mile Rocks reef (INFERRED choice;
/// his bull-kelp forests held fewer mid-water rockfish than his giant kelp).
pub const BLUE_PER_100M2: f32 = 15.0;
/// Members per mid-water aggregation, INFERRED: blue rockfish gather in loose
/// aggregations of a few to hundreds (Love et al. 2002); over a small reef
/// patch, groups of a few to about twenty.
pub const SCHOOL_SIZE: [usize; 2] = [4, 11];
/// A school's share of black rockfish, and the share of schools that hold
/// any. INFERRED: Bodkin saw none on bull-kelp midwater transects in central
/// California, but black rockfish grow commoner northward (Love et al. 2002);
/// San Francisco lies between.
pub const BLACK_SHARE: f32 = 0.35;
pub const MIXED_SCHOOLS: f32 = 0.3;
/// Nearest neighbours in a school about one length apart (Pitcher and
/// Partridge 1979, "Fish school density and volume", Mar. Biol. 54, 383-394).
pub const SCHOOL_SPACING_BL: f32 = 1.0;
/// Bottom fish per 100 m^2 on high-relief rocky reef heads (Bodkin 1986, Table 3
/// & Monterey reef-edge surveys: kelp rockfish and striped seaperch concentrate
/// along prominent kelp-draped rocky outcrops).
pub const KELP_ROCKFISH_PER_100M2: f32 = 2.80;
pub const GOPHER_PER_100M2: f32 = 1.04; // (0.43); commoner below 12-14 m (Larson 1980, after Bodkin)
pub const STRIPED_PER_100M2: f32 = 5.50;
pub const PILE_PER_100M2: f32 = 1.80;
pub const GREENLING_PER_100M2: f32 = 0.40; // (0.40; 0.34 in giant kelp)
pub const LINGCOD_PER_100M2: f32 = 0.13; // (0.09)
pub const CABEZON_PER_100M2: f32 = 0.11; // (0.11; 0.107 in giant kelp)
pub const BLACK_AND_YELLOW_PER_100M2: f32 = 2.60; // shallower than the gopher
pub const PAINTED_PER_100M2: f32 = 1.2; // (0.56)
/// Young-of-the-year rockfish in mid-water schools near the kelp, per 100 m^2:
/// Bodkin's juvenile Sebastes were 0.59 in bull kelp and 5.1 in giant kelp
/// (Table 2); the value used, INFERRED, lies between. Schools of 15-60 (INFERRED).
pub const JUVENILE_PER_100M2: f32 = 2.5;
/// Perch round the Bay's piles and rocks, per 100 m^2 of such tiles. INFERRED:
/// pile perch and striped seaperch live round piers and pilings in bays
/// (Miller and Lea 1972); the murk (about 1.3 m) hides all but the nearest.
pub const BAY_PERCH_PER_100M2: f32 = 0.6;

fn hash(x: i32, z: i32) -> u32 {
    let mut n = (x as u32).wrapping_mul(0x9e37_79b1) ^ (z as u32).wrapping_mul(0x85eb_ca77);
    n ^= n >> 16;
    n = n.wrapping_mul(0x7feb_352d);
    n ^= n >> 15;
    n = n.wrapping_mul(0x846c_a68b);
    n ^ (n >> 16)
}
struct Rng(u32);
impl Rng {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        (self.0 >> 8) as f32 / 16777216.
    }
    fn between(&mut self, a: f32, b: f32) -> f32 {
        a + (b - a) * self.unit()
    }
    /// A Poisson count with mean `mean` (Knuth; small means).
    fn poisson(&mut self, mean: f32) -> usize {
        let limit = (-mean).exp();
        let mut p = 1.0;
        let mut k = 0;
        loop {
            p *= self.unit();
            if p <= limit || k > 64 {
                return k;
            }
            k += 1;
        }
    }
}

/// A stone as a body meets it: its ellipsoid hull round the mesh's bounds.
#[derive(Clone, Copy, Debug)]
pub struct Hull {
    pub centre: Vec3,
    pub half: Vec3,
    pub yaw: f32,
}
impl Hull {
    pub fn of(s: &Stone) -> Self {
        let scale = Vec3::new(s.instance.shape[0], s.instance.shape[1], s.instance.shape[2]);
        let c = (s.min + s.max) * 0.5 * scale;
        let yaw = s.instance.at[3];
        let (sn, cs) = yaw.sin_cos();
        let at = Vec3::new(s.instance.at[0], s.instance.at[1], s.instance.at[2]);
        Self {
            centre: at + Vec3::new(cs * c.x - sn * c.z, c.y, sn * c.x + cs * c.z),
            half: (s.max - s.min) * 0.5 * scale.abs(),
            yaw,
        }
    }
    /// The hull's top over the point (none outside its footprint).
    pub fn top(&self, p: Vec2) -> Option<f32> {
        let (sn, cs) = self.yaw.sin_cos();
        let d = p - Vec2::new(self.centre.x, self.centre.z);
        let l = Vec2::new(cs * d.x + sn * d.y, -sn * d.x + cs * d.y) / Vec2::new(self.half.x, self.half.z).max(Vec2::splat(1e-3));
        let q = 1. - l.length_squared();
        (q > 0.).then(|| self.centre.y + self.half.y * q.sqrt())
    }
    /// The highest the hull reaches within `r` of the point (conservative).
    pub fn top_near(&self, p: Vec2, r: f32) -> Option<f32> {
        let reach = self.half.x.max(self.half.z) + r;
        (Vec2::new(self.centre.x, self.centre.z).distance(p) < reach).then_some(self.centre.y + self.half.y)
    }
}

/// First `Stone::kind` index representing a Franciscan `reef_life::Rock` mesh.
pub const REEF_ROCK_KIND_BASE: usize = KINDS.len();

/// Convert a placed `reef_life::Rock` (claimed stone or Pacific outcrop) into
/// a `Stone` for fish resting and school rock-clearance queries.
pub fn stone_of_reef_rock(r: &super::reef_life::Rock) -> Stone {
    let sx = if r.mirror { -r.size.x } else { r.size.x };
    Stone {
        kind: REEF_ROCK_KIND_BASE + r.mesh,
        instance: Instance {
            at: [r.base.x, r.base.y, r.base.z, r.yaw],
            shape: [sx, r.size.y, r.size.z, 0.],
            traits: [0.; 4],
        },
        min: Vec3::new(-1.05, super::reef_life::ROCK_SKIRT, -1.05),
        max: Vec3::new(1.05, super::reef_life::ROCK_TOP, 1.05),
    }
}

/// The stones' meshes for resting fish on them: local triangles per habitat
/// kind, plus (`--reef-life`) coarse LOD1 triangles per Franciscan rock family.
pub struct StoneMeshes {
    pub tris: Vec<Vec<[Vec3; 3]>>,
    pub reef_tris: std::sync::Arc<Vec<Vec<[Vec3; 3]>>>,
}

impl StoneMeshes {
    /// The highest surface of the stones under the point: its height and normal.
    pub fn surface(&self, stones: &[Stone], p: Vec2) -> Option<(f32, Vec3)> {
        let mut best: Option<(f32, Vec3)> = None;
        for s in stones {
            if Hull::of(s).top(p).is_none() {
                continue;
            }
            let tris = if s.kind >= REEF_ROCK_KIND_BASE {
                self.reef_tris.get(s.kind - REEF_ROCK_KIND_BASE)
            } else {
                self.tris.get(s.kind)
            };
            let Some(tris) = tris else { continue };
            let i = &s.instance;
            let sx = i.shape[0].abs().max(1e-4).copysign(i.shape[0]);
            let sy = i.shape[1].max(1e-4);
            let sz = i.shape[2].max(1e-4);
            let scale = Vec3::new(sx, sy, sz);
            let (sn, cs) = i.at[3].sin_cos();
            let d = p - Vec2::new(i.at[0], i.at[2]);
            // The inverse of the habitat's rotate_xz, then of the signed scale.
            let local = Vec2::new((cs * d.x + sn * d.y) / sx, (-sn * d.x + cs * d.y) / sz);
            for t in tris {
                let Some((y, n)) = vertical_hit(t, local) else { continue };
                let world_y = i.at[1] + y * sy;
                if best.is_none_or(|(b, _)| world_y > b) {
                    let n = n / scale;
                    let n = Vec3::new(cs * n.x - sn * n.z, n.y, sn * n.x + cs * n.z).normalize_or(Vec3::Y);
                    best = Some((world_y, if n.y < 0. { -n } else { n }));
                }
            }
        }
        best
    }
}

/// Where a vertical line at (x, z) meets a triangle: its height and normal.
fn vertical_hit(t: &[Vec3; 3], p: Vec2) -> Option<(f32, Vec3)> {
    let (a, b, c) = (t[0], t[1], t[2]);
    let v0 = Vec2::new(b.x - a.x, b.z - a.z);
    let v1 = Vec2::new(c.x - a.x, c.z - a.z);
    let v2 = p - Vec2::new(a.x, a.z);
    let den = v0.x * v1.y - v1.x * v0.y;
    if den.abs() < 1e-9 {
        return None;
    }
    let u = (v2.x * v1.y - v1.x * v2.y) / den;
    let v = (v0.x * v2.y - v2.x * v0.y) / den;
    if u < 0. || v < 0. || u + v > 1. {
        return None;
    }
    let y = a.y + u * (b.y - a.y) + v * (c.y - a.y);
    Some((y, (b - a).cross(c - a).normalize_or(Vec3::Y)))
}

/// The tile's habitat placements (the window's calls, as `ocean_life::stones` makes them).
pub fn tile_groups(forms: &StoneForms, sampler: &Sampler, x: i32, z: i32) -> [Vec<Instance>; KINDS.len()] {
    let mut groups: [Vec<Instance>; KINDS.len()] = Default::default();
    field::populate(x, z, sampler, &mut groups);
    if forms.reef {
        field::reef(x, z, sampler, &mut groups);
        if forms.rock_aprons {
            field::rock_aprons(x, z, sampler, &mut groups);
        }
    }
    groups
}

/// The stones among a tile's placements.
pub fn tile_stones(forms: &StoneForms, groups: &[Vec<Instance>; KINDS.len()]) -> Vec<Stone> {
    let mut out = vec![];
    for kind in super::materials::STONE_KINDS {
        let (min, max) = forms.bounds[kind];
        if min == max {
            continue;
        }
        out.extend(groups[kind].iter().map(|&instance| Stone { kind, instance, min, max }));
    }
    out
}

/// The habitat's own fish, moved onto the new swimming: schools keep their
/// places, orbit radii and phases; sculpins and sanddabs rest where they lie.
pub fn habitat_fish(groups: &[Vec<Instance>; KINDS.len()], out: &mut Vec<Fish>) {
    for (kind, species) in HABITAT_FISH {
        for f in &groups[kind] {
            let seed = (f.shape[3] / std::f32::consts::TAU).fract().abs();
            let school = f.traits[1];
            let l = f.shape[0];
            if kind == 2 || kind == 12 {
                out.push(Fish {
                    home: f.at,
                    body: [l, species as f32, Habit::Rest as u32 as f32, seed],
                    path: [0.; 4],
                    pace: [7. + 9. * fract(seed * 7.31), 0., 0., seed],
                });
            } else {
                // Each school its own pace (0.75-1.25 of the habitat's 0.37 rad/s) and sense.
                let h = fract((school * 12.9898).sin() * 43758.547);
                let sense = if fract(h * 7.7) > 0.5 { 1. } else { -1. };
                out.push(Fish {
                    home: f.at,
                    body: [l, species as f32, Habit::Orbit as u32 as f32, seed],
                    path: [f.traits[2], 0.62 * f.traits[2], 0., 0.],
                    pace: [school, sense * 0.37 * (0.75 + 0.5 * h), 0., seed],
                });
            }
        }
    }
}

fn fract(x: f32) -> f32 {
    x - x.floor()
}

/// What a tile offers the fish.
pub struct TileSite<'a> {
    pub sampler: &'a Sampler,
    /// The stones of the tile and its eight neighbours.
    pub stones: &'a [Stone],
    pub meshes: &'a StoneMeshes,
    /// The Bay's piles in the tile (`--pier-piles`).
    pub piles: &'a [Instance],
}

impl TileSite<'_> {
    /// The highest the bed or a stone reaches within `r` of `p`.
    fn ceiling(&self, p: Vec2, r: f32) -> Option<f32> {
        let mut top = f32::MIN;
        for k in 0..9 {
            let q = if k == 0 {
                p
            } else {
                let a = (k - 1) as f32 * std::f32::consts::FRAC_PI_4;
                p + Vec2::new(a.cos(), a.sin()) * r
            };
            let s = (self.sampler)(q).filter(|s| s.shore > 0.3)?;
            top = top.max(s.floor);
        }
        for s in self.stones {
            if let Some(y) = Hull::of(s).top_near(p, r) {
                top = top.max(y);
            }
        }
        Some(top)
    }

    /// The surface a fish can lie on at p: a stone's, else the bed's.
    fn ground(&self, p: Vec2) -> Option<(f32, Vec3)> {
        if let Some(hit) = self.meshes.surface(self.stones, p) {
            return Some(hit);
        }
        let s = (self.sampler)(p).filter(|s| s.shore > 0.3 && s.floor < SEA - 0.5)?;
        let dx = (self.sampler)(p + Vec2::new(0.5, 0.)).map_or(s.floor, |q| q.floor) - s.floor;
        let dz = (self.sampler)(p + Vec2::new(0., 0.5)).map_or(s.floor, |q| q.floor) - s.floor;
        Some((s.floor + 0.012, Vec3::new(-dx / 0.5, 1., -dz / 0.5).normalize()))
    }
}

/// Pitch and roll of a fish heading `yaw` lying on a surface of normal `n`.
fn lie(yaw: f32, n: Vec3) -> (f32, f32) {
    let g = Vec2::new(-n.x, -n.z) / n.y.max(0.2);
    let forward = Vec2::new(yaw.cos(), yaw.sin());
    let left = Vec2::new(-yaw.sin(), yaw.cos());
    (g.dot(forward).atan(), -g.dot(left).atan())
}

/// The new species a tile holds (the habitat's own fish come from `habitat_fish`).
pub fn populate(x: i32, z: i32, site: &TileSite, out: &mut Vec<Fish>) {
    let mut rng = Rng(hash(x, z) ^ 0x6a09_e667);
    let corner = Vec2::new(x as f32, z as f32) * TILE;
    let centre = corner + TILE * 0.5;
    let Some(here) = (site.sampler)(centre).filter(|s| s.shore > 1.0 && s.floor < SEA - 1.0) else {
        return;
    };
    let depth = SEA - here.floor;
    // The reef round the tile: the stones of it and its neighbours that stand
    // above a hand. Bodkin's transects crossed the reef's rock and the sand
    // between; his densities are the mosaic's, and the bottom fish gather on
    // the rock, so a tile on or beside rock places its share on that rock.
    let rocks: Vec<&Stone> = site.stones.iter().filter(|s| Hull::of(s).half.y > 0.12).collect();
    let area = TILE * TILE / 100.;
    let reef = here.pacific > 0.55 && here.beach < 0.45 && (2.5..30.).contains(&depth) && !rocks.is_empty();
    if reef {
        let tile_rocks: Vec<&Stone> = rocks
            .iter()
            .copied()
            .filter(|s| {
                let c = Hull::of(s).centre;
                c.x >= corner.x && c.x < corner.x + TILE && c.z >= corner.y && c.z < corner.y + TILE
            })
            .collect();
        let reef_anchors = if tile_rocks.is_empty() { &rocks } else { &tile_rocks };
        // Mid-water aggregations of blue (and some black) rockfish hovering over reef heads.
        let mean_size = (SCHOOL_SIZE[0] + SCHOOL_SIZE[1] - 1) as f32 * 0.5;
        for _ in 0..rng.poisson(BLUE_PER_100M2 * area / mean_size) {
            school(&mut rng, corner, reef_anchors, site, BLUE, SCHOOL_SIZE, out);
        }
        for _ in 0..rng.poisson(JUVENILE_PER_100M2 * area / 37.5) {
            school(&mut rng, corner, reef_anchors, site, JUVENILE, [15, 60], out);
        }
        let rate = |per: f32| per * area;
        for _ in 0..rng.poisson(rate(KELP_ROCKFISH_PER_100M2)) {
            by_rock(&mut rng, &rocks, site, KELP_ROCKFISH, Habit::Hover, out);
        }
        // Gopher rockfish deeper than 12-14 m, black-and-yellow shallower (Larson 1980, after Bodkin).
        let deep = depth > 12.;
        let gopher = GOPHER_PER_100M2 * if deep { 1. } else { 0.5 };
        for _ in 0..rng.poisson(rate(gopher)) {
            let habit = if rng.unit() < 0.7 { Habit::Rest } else { Habit::Hover };
            by_rock(&mut rng, &rocks, site, GOPHER, habit, out);
        }
        let bny = BLACK_AND_YELLOW_PER_100M2 * if deep { 0.5 } else { 1. };
        for _ in 0..rng.poisson(rate(bny)) {
            let habit = if rng.unit() < 0.75 { Habit::Rest } else { Habit::Hover };
            by_rock(&mut rng, &rocks, site, BLACK_AND_YELLOW, habit, out);
        }
        for _ in 0..rng.poisson(rate(PAINTED_PER_100M2)) {
            let habit = if rng.unit() < 0.8 { Habit::Rest } else { Habit::Hover };
            by_rock(&mut rng, &rocks, site, PAINTED, habit, out);
        }
        for _ in 0..rng.poisson(rate(LINGCOD_PER_100M2)) {
            by_rock(&mut rng, &rocks, site, LINGCOD, Habit::Rest, out);
        }
        for _ in 0..rng.poisson(rate(CABEZON_PER_100M2)) {
            by_rock(&mut rng, &rocks, site, CABEZON, Habit::Rest, out);
        }
        // Striped seaperch (groups of 3-5) & pile perch (groups of 2-4) patrolling around reef heads.
        for _ in 0..rng.poisson(rate(STRIPED_PER_100M2) / 3.8) {
            let n = 3 + (rng.unit() * 3.) as usize;
            let h = Hull::of(reef_anchors[(rng.unit() * reef_anchors.len() as f32) as usize % reef_anchors.len()]);
            foragers(&mut rng, corner, site, STRIPED, n, Some((Vec2::new(h.centre.x, h.centre.z), h.half.x.max(h.half.z) * 0.65)), out);
        }
        for _ in 0..rng.poisson(rate(PILE_PER_100M2) / 2.8) {
            let n = 2 + (rng.unit() * 3.) as usize;
            let h = Hull::of(reef_anchors[(rng.unit() * reef_anchors.len() as f32) as usize % reef_anchors.len()]);
            foragers(&mut rng, corner, site, PILE, n, Some((Vec2::new(h.centre.x, h.centre.z), h.half.x.max(h.half.z) * 0.65)), out);
        }
        for _ in 0..rng.poisson(rate(GREENLING_PER_100M2)) {
            let sp = if rng.unit() < 0.5 { GREENLING_M } else { GREENLING_F };
            foragers(&mut rng, corner, site, sp, 1, None, out);
        }
    } else if here.pacific < 0.45 && depth > 1.2 && (!site.piles.is_empty() || !rocks.is_empty()) {
        // The Bay: a few perch circling a pile, or over a rock.
        for _ in 0..rng.poisson(BAY_PERCH_PER_100M2 * area / 2.) {
            let sp = if rng.unit() < 0.6 { PILE } else { STRIPED };
            let n = 1 + (rng.unit() * 3.) as usize;
            let round = if !site.piles.is_empty() {
                let p = site.piles[(rng.unit() * site.piles.len() as f32) as usize % site.piles.len()];
                Some((Vec2::new(p.at[0], p.at[2]), p.shape[0]))
            } else {
                None
            };
            foragers(&mut rng, corner, site, sp, n, round, out);
        }
    }
}

fn length(rng: &mut Rng, species: usize) -> f32 {
    let [a, b] = SPECIES[species].length_m;
    rng.between(a, b)
}

/// A mid-water school (`kind`: blue rockfish, some mixed with black; or the
/// year's juveniles): hovering or milling cleanly over a prominent reef head.
fn school(rng: &mut Rng, corner: Vec2, anchors: &[&Stone], site: &TileSite, kind: usize, size: [usize; 2], out: &mut Vec<Fish>) {
    let p = if !anchors.is_empty() && rng.unit() < 0.78 {
        let h = Hull::of(anchors[(rng.unit() * anchors.len() as f32) as usize % anchors.len()]);
        let a = rng.between(0., std::f32::consts::TAU);
        let off = h.half.x.max(h.half.z) * rng.between(0.45, 1.15) + rng.between(0.25, 0.85);
        Vec2::new(h.centre.x + a.cos() * off, h.centre.z + a.sin() * off)
    } else {
        corner + Vec2::new(rng.unit(), rng.unit()) * TILE
    };
    let n = size[0] + (rng.unit() * (size[1] - size[0]) as f32) as usize;
    let mixed = kind == BLUE && rng.unit() < MIXED_SCHOOLS;
    // Schools sort by size (INFERRED): members within 15 % of the school's mean.
    let mean_l = length(rng, kind);
    // About one length between neighbours: the school's radius for n fish.
    let radius = mean_l * SCHOOL_SPACING_BL * (3. * n as f32 / (4. * std::f32::consts::PI)).cbrt() * 1.25;
    let cruising = rng.unit() < 0.45;
    let (w, loop_r) = if cruising {
        // Tight reef-edge milling loop (0.7-1.6 m) so schools stay over the reef head.
        let r = rng.between(0.7, 1.6);
        let u = rng.between(0.2, 0.5) * mean_l;
        let sense = if rng.unit() < 0.5 { -1. } else { 1. };
        (sense * u / r, r)
    } else {
        (0., rng.between(0., 0.5))
    };
    let Some(floor) = site.ceiling(p, loop_r + radius + 0.6) else { return };
    let low = floor + 0.85 + radius * 0.58;
    let high = SEA - 1.2 - radius * 0.6;
    if high < low {
        return;
    }
    // Hovering right over the reef ridge at diver eye level (within 1.8 m above low).
    let u = rng.unit();
    let y = low + (high.min(low + 1.8) - low) * u * u;
    let heading = rng.between(0., std::f32::consts::TAU);
    let seed = rng.unit();
    let mut placed: Vec<Vec3> = Vec::with_capacity(n);
    for _ in 0..n {
        // Rejection sampling for about a length between neighbours (a fish
        // with no room is left out).
        let mut room = None;
        for _ in 0..12 {
            let offset = Vec3::new(rng.between(-1., 1.) * radius, rng.between(-0.55, 0.55) * radius, rng.between(-1., 1.) * radius * 0.8);
            if placed.iter().all(|q| q.distance(offset) > 0.8 * mean_l * SCHOOL_SPACING_BL) {
                room = Some(offset);
                break;
            }
        }
        let Some(offset) = room else { continue };
        placed.push(offset);
        let species = if mixed && rng.unit() < BLACK_SHARE { BLACK } else { kind };
        let l = mean_l * rng.between(0.87, 1.15) * if species == BLACK { 1.12 } else { 1. };
        let f = rng.unit();
        out.push(Fish {
            home: [p.x, y, p.y, heading],
            body: [l, species as f32, Habit::School as u32 as f32, f],
            path: [offset.x, offset.y, offset.z, if cruising { 1. } else { 0.3 }],
            pace: [seed, w, loop_r, f],
        });
    }
}

/// A fish on or beside one of the tile's rocks: resting on its upper surface
/// (or the bed at its foot), or hovering beside it.
fn by_rock(rng: &mut Rng, rocks: &[&Stone], site: &TileSite, species: usize, habit: Habit, out: &mut Vec<Fish>) {
    let rock = rocks[(rng.unit() * rocks.len() as f32) as usize % rocks.len()];
    let hull = Hull::of(rock);
    let l = length(rng, species);
    for _ in 0..6 {
        // Resting fish perch on rock ledges; hovering fish stay clear off the rock flank
        // (0.85-1.35 radii) so they glide cleanly in open water beside kelp stalks.
        let a = rng.between(0., std::f32::consts::TAU);
        let r = if habit == Habit::Rest { rng.between(0., 1.25) } else { rng.between(0.85, 1.35) };
        let (sn, cs) = hull.yaw.sin_cos();
        let l2 = Vec2::new(a.cos() * hull.half.x, a.sin() * hull.half.z) * r;
        let p = Vec2::new(hull.centre.x, hull.centre.z) + Vec2::new(cs * l2.x - sn * l2.y, sn * l2.x + cs * l2.y);
        let Some((y, n)) = site.ground(p) else { continue };
        // Fish lie on ledges and tops, not on steep faces (INFERRED: 45 degrees).
        if habit == Habit::Rest && n.y < 0.7 {
            continue;
        }
        let yaw = rng.between(0., std::f32::consts::TAU);
        let f = rng.unit();
        let fish = if habit == Habit::Rest {
            let (pitch, roll) = lie(yaw, n);
            // The belly on the surface (the meshes' bellies are 0.07-0.14 lengths down).
            let belly = match species {
                LINGCOD => 0.07,
                CABEZON => 0.085,
                PAINTED => 0.09,
                _ => 0.11,
            };
            let y = y + belly * l * n.y.max(0.5);
            if y > SEA - 0.4 {
                continue;
            }
            Fish {
                home: [p.x, y, p.y, yaw],
                body: [l, species as f32, Habit::Rest as u32 as f32, f],
                path: [pitch, roll, 0., 0.],
                pace: [rng.between(8., 25.), 0., 0., f],
            }
        } else {
            // Hovering prominently beside the rock crown & kelp stipes at diver eye band.
            let lift = rng.between(0.30, 1.15) + 0.15 * l;
            let y = y + lift;
            if y > SEA - 0.8 {
                continue;
            }
            let pitch = rng.between(-0.45, 0.35);
            Fish {
                home: [p.x, y, p.y, yaw],
                body: [l, species as f32, Habit::Hover as u32 as f32, f],
                path: [pitch, rng.between(-0.12, 0.12), rng.between(0.05, 0.2), 0.],
                pace: [0., 0., 0., f],
            }
        };
        out.push(fish);
        return;
    }
}

/// A loose group foraging round one irregular loop near the bed; `round`
/// (a pile's centre and radius) puts the loop round a pile.
fn foragers(rng: &mut Rng, corner: Vec2, site: &TileSite, species: usize, n: usize, round: Option<(Vec2, f32)>, out: &mut Vec<Fish>) {
    let (p, a, b) = match round {
        Some((c, r)) => {
            let a = r + rng.between(0.5, 1.1);
            (c, a, a * rng.between(0.8, 1.0))
        }
        None => {
            let a = rng.between(0.9, 2.4);
            (corner + Vec2::new(rng.unit(), rng.unit()) * TILE, a, a * rng.between(0.5, 0.9))
        }
    };
    let l = length(rng, species);
    let Some(floor) = site.ceiling(p, a * 1.3 + 0.3) else { return };
    // Foraging prominently over rocky reef ridges (0.35-1.25 m clearance).
    let y = floor + rng.between(0.35, 1.25) + 0.12 * l;
    if y > SEA - 0.7 {
        return;
    }
    let speed = rng.between(0.4, 1.0) * l; // m/s along the loop, INFERRED 0.4-1 L/s
    let sense = if rng.unit() < 0.5 { -1. } else { 1. };
    let w = sense * speed / (0.5 * (a + b));
    let period = rng.between(5., 12.);
    let stops = rng.between(0.55, 0.95);
    let yaw = rng.between(0., std::f32::consts::TAU);
    for i in 0..n {
        let f = rng.unit();
        out.push(Fish {
            home: [p.x, y + rng.between(-0.08, 0.08), p.y, yaw],
            body: [l * rng.between(0.9, 1.1), species as f32, Habit::Forage as u32 as f32, f],
            path: [a, b, 1. + 0.16 * (i as f32 - 0.5 * (n as f32 - 1.)), 0.45 * i as f32 + rng.between(0., 0.2)],
            pace: [w, period, stops, f],
        });
    }
}

/// Index ranges of each species' meshes, per level of detail.
pub type MeshRanges = [[Range<u32>; 3]; SPECIES.len()];

/// The fish of the window, culled and sorted for one frame: per species and
/// level, the range of the instance buffer to draw.
pub struct Frame {
    pub instances: Vec<Fish>,
    pub draws: Vec<(usize, usize, Range<u32>)>,
}

/// The view's side planes (Gribb and Hartmann) for culling spheres.
pub fn planes(vp: &glam::Mat4) -> [glam::Vec4; 4] {
    let r = [vp.row(0), vp.row(1), vp.row(2), vp.row(3)];
    [r[3] + r[0], r[3] - r[0], r[3] + r[1], r[3] - r[1]].map(|p| p / p.truncate().length().max(1e-6))
}

/// How far a fish wanders from its anchor (m).
pub fn wander(f: &Fish) -> f32 {
    match f.body[2] as u32 {
        0 => Vec3::from_slice(&f.path[..3]).length() + f.pace[2] + 0.6,
        1 => f.path[0].max(f.path[1]) + 0.3,
        2 => f.path[0].max(f.path[1]) * f.path[2] * 1.3 + 0.2,
        3 => f.path[2] + 0.1,
        _ => 0.,
    }
}

/// How far any of a fish can be from its anchor (m), for culling.
pub fn reach(f: &Fish) -> f32 {
    wander(f) + f.body[0] + SURGE_M + PERSONAL_SPACE_M
}

/// Cull the window's fish to the view and sort them by species and level.
pub fn frame<'a>(fish: impl Iterator<Item = &'a Fish>, eye: Vec3, vp: &glam::Mat4) -> Frame {
    let planes = planes(vp);
    let mut buckets: Vec<Vec<Fish>> = vec![Vec::new(); SPECIES.len() * 3];
    for f in fish {
        let at = Vec3::new(f.home[0], f.home[1], f.home[2]);
        let r = reach(f);
        let distance = at.distance(eye);
        if distance - r > FADE_FAR_M {
            continue;
        }
        if planes.iter().any(|p| p.truncate().dot(at) + p.w < -r) {
            continue;
        }
        let size = f.body[0] / (distance - wander(f)).max(0.1);
        let lod = if size > LOD0 { 0 } else if size > LOD1 { 1 } else { 2 };
        buckets[f.body[1] as usize * 3 + lod].push(*f);
    }
    let mut instances = Vec::new();
    let mut draws = Vec::new();
    for (i, b) in buckets.into_iter().enumerate() {
        if b.is_empty() || instances.len() >= MAX_DRAWN {
            continue;
        }
        let start = instances.len() as u32;
        let take = b.len().min(MAX_DRAWN - instances.len());
        instances.extend_from_slice(&b[..take]);
        draws.push((i / 3, i % 3, start..instances.len() as u32));
    }
    Frame { instances, draws }
}

/// The fish's view: the camera, the water's clock, the threat (`--fish-flight`)
/// and the fade (fish.wgsl `FishView`).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct View {
    vp: [[f32; 4]; 4],
    eye_time: [f32; 4],
    diver: [f32; 4],
    drift: [f32; 4],
    fade: [f32; 4],
}

/// Fish of one tile and the stones and habitat fish its neighbours share.
struct Tile {
    stones: Vec<Stone>,
    habitat_fish: Vec<Fish>,
}

#[derive(Default)]
struct Window {
    cell: Option<(i32, i32)>,
    tiles: HashMap<(i32, i32), Tile>,
    fish: HashMap<(i32, i32), Vec<Fish>>,
    draws: Vec<(usize, usize, Range<u32>)>,
    /// The nearest fish drawn last frame: species and anchor (for the census).
    nearest: Vec<(usize, [f32; 3])>,
    /// (`--harbor-seals`) the seal passing now.
    pass: Option<Pass>,
}

/// The fish of a frame, for the record (shots' JSON).
pub struct Census {
    /// How many fish the window holds.
    pub window: usize,
    /// Per species, how many the last frame drew (in or near the view, inside the fade).
    pub drawn: Vec<(&'static str, usize)>,
    /// The nearest drawn fish: species and anchor (a school's centre, a loop's middle).
    pub nearest: Vec<(&'static str, [f32; 3])>,
}

/// The GPU half: the fish pipeline, its view and instance buffers, the
/// species' meshes in the habitat's vertex and index buffers.
pub(super) struct FishLife {
    pipeline: wgpu::RenderPipeline,
    group: wgpu::BindGroup,
    view: wgpu::Buffer,
    instances: wgpu::Buffer,
    meshes: MeshRanges,
    stone_meshes: StoneMeshes,
    /// (`--harbor-seals`) seals pass at the Pacific sites.
    seals: bool,
    window: std::sync::Mutex<Window>,
}

/// The library's meshes appended to the habitat's vertices and indices; the
/// habitat's own fish kinds reuse their ranges (`kinds`).
pub(super) fn load_meshes(
    glb: &gltf::Gltf,
    kinds: &[Range<u32>],
    vertices: &mut Vec<super::Vertex>,
    indices: &mut Vec<u32>,
) -> anyhow::Result<MeshRanges> {
    use anyhow::{Context, ensure};
    let mut out: MeshRanges = std::array::from_fn(|_| std::array::from_fn(|_| 0..0));
    for (i, s) in SPECIES.iter().enumerate() {
        match s.mesh {
            Mesh::Habitat(kind) => out[i] = std::array::from_fn(|_| kinds[kind].clone()),
            Mesh::Library(name) => {
                for lod in 0..3 {
                    let wanted = format!("{name}-lod{lod}");
                    let mesh = glb.meshes().find(|m| m.name() == Some(&wanted)).with_context(|| format!("missing fish mesh {wanted}"))?;
                    let start = indices.len() as u32;
                    for p in mesh.primitives() {
                        let reader = p.reader(|_| glb.blob.as_deref());
                        let pos: Vec<[f32; 3]> = reader.read_positions().context("fish positions")?.collect();
                        let norm: Vec<[f32; 3]> = reader.read_normals().context("fish normals")?.collect();
                        let rgba: Vec<[u8; 4]> = reader.read_colors(0).context("fish pigment")?.into_rgba_u8().collect();
                        let part: Vec<[f32; 2]> = reader.read_tex_coords(0).context("fish parts")?.into_f32().collect();
                        let root: Vec<[f32; 2]> = reader.read_tex_coords(1).context("fish part roots")?.into_f32().collect();
                        let n = pos.len();
                        ensure!(norm.len() == n && rgba.len() == n && part.len() == n && root.len() == n, "invalid fish vertex attributes");
                        let base = vertices.len() as u32;
                        for v in 0..n {
                            vertices.push(super::Vertex {
                                pos: pos[v],
                                normal: norm[v],
                                color: rgba[v],
                                blade: [root[v][0], root[v][1], part[v][1], part[v][0]],
                            });
                        }
                        for id in reader.read_indices().context("fish indices")?.into_u32() {
                            ensure!((id as usize) < n, "invalid fish index");
                            indices.push(base + id);
                        }
                    }
                    out[i][lod] = start..indices.len() as u32;
                }
            }
        }
    }
    Ok(out)
}

impl FishLife {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn new(
        ctx: &crate::GpuContext,
        look: &crate::look::LookGpu,
        samples: u32,
        meshes: MeshRanges,
        stone_meshes: StoneMeshes,
        seals: bool,
    ) -> Self {
        let d = &ctx.device;
        let view = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fish view"),
            size: size_of::<View>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let instances = d.create_buffer(&wgpu::BufferDescriptor {
            label: Some("fish in view"),
            size: (MAX_DRAWN * size_of::<Fish>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let layout = d.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fish view"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                count: None,
            }],
        });
        let group = d.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fish view"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: view.as_entire_binding() }],
        });
        let pl = d.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fish"),
            bind_group_layouts: &[Some(&layout), Some(look.main_bind_group_layout())],
            immediate_size: 0,
        });
        let shader = d.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fish"),
            source: wgpu::ShaderSource::Wgsl(shader_source(look.options.reef_canopy_light, look.options.wave_optics).into()),
        });
        let pipeline = d.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("fish in the opaque underwater scene"),
            layout: Some(&pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs"),
                compilation_options: Default::default(),
                buffers: &[
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<super::Vertex>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Unorm8x4, 6 => Float32x4],
                    }),
                    Some(wgpu::VertexBufferLayout {
                        array_stride: size_of::<Fish>() as u64,
                        step_mode: wgpu::VertexStepMode::Instance,
                        attributes: &wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 7 => Float32x4],
                    }),
                ],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState { format: crate::look::HDR_FORMAT, blend: None, write_mask: wgpu::ColorWrites::ALL })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: crate::DEPTH_FORMAT,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::GreaterEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
            multiview_mask: None,
            cache: None,
        });
        Self { pipeline, group, view, instances, meshes, stone_meshes, seals, window: Default::default() }
    }

    /// A new habitat tile under the eye: the fish window's tiles (`RING`).
    /// `known`: the habitat window's tiles, whose placements are reused.
    pub(super) fn rebuild(
        &self,
        cell: glam::IVec2,
        forms: &StoneForms,
        sampler: &Sampler,
        known: &HashMap<(i32, i32), [Vec<Instance>; KINDS.len()]>,
        piles: &dyn Fn(i32, i32) -> Vec<Instance>,
        reef_rocks: Option<&dyn Fn(i32, i32, &[Vec<Instance>; KINDS.len()], bool) -> Vec<Stone>>,
        defer: bool,
    ) {
        let mut w = self.window.lock().unwrap();
        if w.cell != Some((cell.x, cell.y)) {
            let near = |k: &(i32, i32), r: i32| (k.0 - cell.x).abs() <= r && (k.1 - cell.y).abs() <= r;
            w.tiles.retain(|k, _| near(k, RING + 1));
            w.fish.retain(|k, _| near(k, RING));
            w.cell = Some((cell.x, cell.y));
        }
        if defer {
            return;
        }
        // The window's missing tiles, nearest first, a few placements a frame:
        // a tile's fish need the stones of its eight neighbours, and placing a
        // tile the habitat's window has not is the work this bounds. The outer
        // tiles lie past the fade, so a frame or two late is unseen.
        let mut missing: Vec<(i32, (i32, i32))> = (cell.y - RING..=cell.y + RING)
            .flat_map(|z| (cell.x - RING..=cell.x + RING).map(move |x| (x, z)))
            .filter(|k| !w.fish.contains_key(k))
            .map(|k| ((k.0 - cell.x).pow(2) + (k.1 - cell.y).pow(2), k))
            .collect();
        missing.sort();
        let streaming = !w.fish.is_empty() && missing.len() <= 16;
        let mut budget = if streaming { 1 } else { PLACEMENTS_PER_FRAME };
        let mut populated = 0usize;
        for (_, (x, z)) in missing {
            if streaming && populated >= 1 {
                return;
            }
            for dz in -1..=1 {
                for dx in -1..=1 {
                    let k = (x + dx, z + dz);
                    if w.tiles.contains_key(&k) {
                        continue;
                    }
                    let owned;
                    let (groups, in_window) = match known.get(&k) {
                        Some(g) => (g, true),
                        None => {
                            if budget == 0 {
                                return;
                            }
                            budget -= 1;
                            owned = tile_groups(forms, sampler, k.0, k.1);
                            (&owned, false)
                        }
                    };
                    let mut habitat = vec![];
                    habitat_fish(groups, &mut habitat);
                    let mut stones = tile_stones(forms, groups);
                    if let Some(get_reef) = reef_rocks {
                        if !in_window {
                            // Outer halo tile was not claimed: avoid duplicating stones replaced by reef_life.
                            stones.clear();
                        }
                        stones.extend(get_reef(k.0, k.1, groups, in_window));
                    }
                    w.tiles.insert(k, Tile { stones, habitat_fish: habitat });
                }
            }
            let mut stones = vec![];
            for dz in -1..=1 {
                for dx in -1..=1 {
                    stones.extend_from_slice(&w.tiles[&(x + dx, z + dz)].stones);
                }
            }
            let mut fish = w.tiles[&(x, z)].habitat_fish.clone();
            let piles = piles(x, z);
            populate(x, z, &TileSite { sampler, stones: &stones, meshes: &self.stone_meshes, piles: &piles }, &mut fish);
            w.fish.insert((x, z), fish);
            populated += 1;
        }
    }

    /// This frame's fish: culled, sorted and uploaded, with the view.
    /// `site`: the habitat under the eye (`--harbor-seals` pass at the Pacific's).
    pub(super) fn prepare(&self, q: &wgpu::Queue, cam: &crate::camera::Camera, clock: f64, diver: Option<(Vec3, Vec3)>, site: Option<field::Site>) {
        let mut w = self.window.lock().unwrap();
        let vp = cam.view_proj();
        if self.seals {
            // A pass starts where the diver is when it begins, and keeps its course.
            let window = (clock / SEAL_WINDOW_S).floor() as i64;
            let pacific = site.filter(|s| s.pacific > 0.55 && SEA - s.floor > 4.);
            // (A jump of the eye, as between stills, lays the pass anew.)
            w.pass = match (w.pass, pacific) {
                (Some(p), _) if p.window == window && p.centre().distance(cam.eye) < 30. && Pass::at(clock, cam.eye, cam.forward(), SEA - 10.).is_some() => Some(p),
                (_, Some(s)) => Pass::at(clock, cam.eye, cam.forward(), s.floor),
                _ => None,
            };
        }
        // The window's tiles in world order, so every run draws the same list.
        let f = match w.cell {
            Some((cx, cz)) => {
                let tiles = (cz - RING..=cz + RING).flat_map(|z| (cx - RING..=cx + RING).map(move |x| (x, z)));
                frame(tiles.filter_map(|k| w.fish.get(&k)).flatten(), cam.eye, &vp)
            }
            None => frame(std::iter::empty(), cam.eye, &vp),
        };
        let mut f = f;
        if let Some(p) = w.pass {
            let d = p.position(clock).distance(cam.eye).max(0.1);
            let lod = if p.seal.body[0] / d > LOD0 { 0 } else if p.seal.body[0] / d > LOD1 { 1 } else { 2 };
            if d < FADE_FAR_M + p.seal.body[0] && f.instances.len() < MAX_DRAWN {
                let at = f.instances.len() as u32;
                f.instances.push(p.seal);
                f.draws.push((SEAL, lod, at..at + 1));
            }
        }
        if !f.instances.is_empty() {
            q.write_buffer(&self.instances, 0, bytemuck::cast_slice(&f.instances));
        }
        let mut near: Vec<(f32, usize, [f32; 3])> = f
            .instances
            .iter()
            .map(|i| (Vec3::from_slice(&i.home[..3]).distance(cam.eye), i.body[1] as usize, [i.home[0], i.home[1], i.home[2]]))
            .collect();
        near.sort_by(|a, b| a.0.total_cmp(&b.0));
        w.nearest = near.into_iter().take(8).map(|(_, s, p)| (s, p)).collect();
        w.draws = f.draws;
        let view = View {
            vp: vp.to_cols_array_2d(),
            eye_time: [cam.eye.x, cam.eye.y, cam.eye.z, (clock % 4096.) as f32],
            diver: diver.map_or([0.; 4], |(at, _)| [at.x, at.y, at.z, super::FLIGHT_REACH_M]),
            drift: diver.map_or([0.; 4], |(_, v)| [v.x, v.y, v.z, 0.]),
            fade: [FADE_NEAR_M, FADE_FAR_M, PERSONAL_SPACE_M, 0.],
        };
        q.write_buffer(&self.view, 0, bytemuck::bytes_of(&view));
    }

    /// How many fish the window holds, and per species how many the last
    /// frame drew (the fish in or near the view inside the fade).
    pub fn census(&self) -> Census {
        let w = self.window.lock().unwrap();
        let mut drawn = vec![0; SPECIES.len()];
        for (species, _, range) in &w.draws {
            drawn[*species] += range.len();
        }
        Census {
            window: w.fish.values().map(Vec::len).sum(),
            drawn: SPECIES.iter().zip(drawn).filter(|(_, n)| *n > 0).map(|(s, n)| (s.name, n)).collect(),
            nearest: w.nearest.iter().map(|(s, p)| (SPECIES[*s].name, *p)).collect(),
        }
    }

    pub(super) fn draw(&self, pass: &mut wgpu::RenderPass<'_>, look: &crate::look::LookGpu, vertices: &wgpu::Buffer, indices: &wgpu::Buffer) {
        let w = self.window.lock().unwrap();
        if w.draws.is_empty() {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.group, &[]);
        look.bind_main(pass);
        pass.set_vertex_buffer(0, vertices.slice(..));
        pass.set_vertex_buffer(1, self.instances.slice(..));
        pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
        for (species, lod, range) in &w.draws {
            let mesh = &self.meshes[*species][*lod];
            if !mesh.is_empty() {
                pass.draw_indexed(mesh.clone(), 0, range.clone());
            }
        }
    }
}

/// The fish shader with its constants.
pub(super) fn shader_source(canopy_light: bool, wave_optics: bool) -> String {
    format!(
        "const CANOPY_LIGHT: bool = {canopy_light};\nconst FISH_WAVE_OPTICS: bool = {wave_optics};\nconst SWELL_DIR: f32 = {:.7};\nconst SWELL_OMEGA: f32 = {:.7};\nconst SURGE_M: f32 = {SURGE_M:.4};\nconst SEA_Y: f32 = {SEA:.4};\n{}\n{}",
        eo_water::waves::SWELL_DIR,
        std::f64::consts::TAU / eo_water::waves::SWELL_TP[0],
        crate::wgsl!("fish_light.wgsl"),
        crate::wgsl!("fish.wgsl"),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn reef_site(floor: f32) -> Sampler {
        Arc::new(move |p: Vec2| {
            Some(field::Site { floor: floor + 0.05 * (p.x * 0.3).sin(), shore: 60., beach: 0., pacific: 0.9, offshore: false })
        })
    }

    fn stone(at: Vec3, size: f32) -> Stone {
        Stone {
            kind: 14,
            instance: Instance { at: [at.x, at.y, at.z, 0.4], shape: [size, size * 0.6, size, 0.], traits: [14., 0., 0., 1.] },
            min: Vec3::new(-0.5, 0., -0.5),
            max: Vec3::new(0.5, 1., 0.5),
        }
    }

    /// A unit box's top face (y = 1) as two triangles, its sides below.
    fn box_meshes() -> StoneMeshes {
        let top = [
            [Vec3::new(-0.5, 1., -0.5), Vec3::new(0.5, 1., -0.5), Vec3::new(0.5, 1., 0.5)],
            [Vec3::new(-0.5, 1., -0.5), Vec3::new(0.5, 1., 0.5), Vec3::new(-0.5, 1., 0.5)],
        ];
        let mut tris = vec![Vec::new(); KINDS.len()];
        tris[14] = top.to_vec();
        StoneMeshes { tris, reef_tris: std::sync::Arc::new(Vec::new()) }
    }

    fn census(x: i32, z: i32, sampler: &Sampler, stones: &[Stone], meshes: &StoneMeshes) -> Vec<Fish> {
        let mut out = vec![];
        populate(x, z, &TileSite { sampler, stones, meshes, piles: &[] }, &mut out);
        out
    }

    #[test]
    fn the_fish_shader_validates() {
        for (canopy, optics) in [(false, false), (true, false), (false, true), (true, true)] {
            let src = shader_source(canopy, optics);
            let module = wgpu::naga::front::wgsl::parse_str(&src).unwrap_or_else(|e| panic!("{}", e.emit_to_string(&src)));
            wgpu::naga::valid::Validator::new(wgpu::naga::valid::ValidationFlags::all(), wgpu::naga::valid::Capabilities::all())
                .validate(&module)
                .unwrap_or_else(|e| panic!("{e:?}"));
        }
    }

    #[test]
    fn a_tile_always_holds_the_same_fish() {
        let sampler = reef_site(SEA - 10.);
        let meshes = box_meshes();
        let stones = [stone(Vec3::new(3., SEA - 10., 3.), 2.)];
        let block = |x0: i32| {
            let mut all = vec![];
            for z in 0..4 {
                for x in x0..x0 + 4 {
                    let c = Vec2::new(x as f32, z as f32) * TILE + 3.;
                    all.extend(census(x, z, &sampler, &[stone(Vec3::new(c.x, SEA - 10., c.y), 2.)], &meshes));
                }
            }
            all.iter_mut().for_each(|f| f.home[0] -= x0 as f32 * TILE);
            all
        };
        let a = block(0);
        assert!(!a.is_empty());
        assert_eq!(a, block(0));
        assert_ne!(a, block(4));
        let _ = &stones;
    }

    #[test]
    fn reef_densities_follow_the_cited_transects() {
        let sampler = reef_site(SEA - 10.);
        let meshes = box_meshes();
        let mut counts = [0usize; SPECIES.len()];
        let tiles = 40 * 40;
        for z in 0..40 {
            for x in 0..40 {
                let c = Vec2::new(x as f32, z as f32) * TILE + 3.;
                let stones = [stone(Vec3::new(c.x, SEA - 10., c.y), 2.)];
                for f in census(x, z, &sampler, &stones, &meshes) {
                    counts[f.body[1] as usize] += 1;
                    // In the water, under the surface, above the bed.
                    assert!(f.home[1] < SEA - 0.3 && f.home[1] > SEA - 10.2, "{f:?}");
                }
            }
        }
        let per_100 = |n: usize| n as f32 / (tiles as f32 * TILE * TILE / 100.);
        let rockfish = per_100(counts[BLUE] + counts[BLACK]);
        assert!((rockfish - BLUE_PER_100M2).abs() < 0.25 * BLUE_PER_100M2, "{rockfish}");
        let greenling = per_100(counts[GREENLING_M] + counts[GREENLING_F]);
        assert!((greenling - GREENLING_PER_100M2).abs() < 0.35 * GREENLING_PER_100M2, "{greenling}");
        assert!(counts[BLACK] > 0 && counts[BLACK] < counts[BLUE]);
        for s in [KELP_ROCKFISH, GOPHER, STRIPED, LINGCOD, CABEZON] {
            assert!(counts[s] > 0, "{}", SPECIES[s].name);
        }
    }

    #[test]
    fn resting_fish_lie_on_the_rock_they_rest_on() {
        let meshes = box_meshes();
        let rock = stone(Vec3::new(1., SEA - 8., 1.), 2.);
        let top = SEA - 8. + 2. * 0.6;
        let at = meshes.surface(&[rock], Vec2::new(1.1, 0.9)).unwrap();
        assert!((at.0 - top).abs() < 1e-4 && at.1.y > 0.99, "{at:?}");
        assert!(meshes.surface(&[rock], Vec2::new(4., 4.)).is_none());
    }

    #[test]
    fn schools_clear_the_rock_and_keep_a_length_apart() {
        let sampler = reef_site(SEA - 12.);
        let meshes = box_meshes();
        for z in 0..30 {
            for x in 0..30 {
                let c = Vec2::new(x as f32, z as f32) * TILE + 3.;
                let rock = stone(Vec3::new(c.x, SEA - 12., c.y), 3.);
                let fish = census(x, z, &sampler, &[rock], &meshes);
                let school: Vec<&Fish> = fish.iter().filter(|f| f.body[2] == 0.).collect();
                let hull = Hull::of(&rock);
                for f in &school {
                    // Wherever the member is on its school's loop, it is above the rock.
                    for k in 0..8 {
                        let u = k as f32 * std::f32::consts::FRAC_PI_4;
                        let (sn, cs) = f.home[3].sin_cos();
                        let o = Vec3::from_slice(&f.path[..3]);
                        let at = Vec2::new(f.home[0] + f.pace[2] * u.cos() + cs * o.x - sn * o.z, f.home[2] + f.pace[2] * u.sin() + sn * o.x + cs * o.z);
                        if let Some(top) = hull.top(at) {
                            assert!(f.home[1] + o.y - 0.4 - 0.6 * f.body[0] > top, "{f:?}");
                        }
                    }
                }
                for (i, a) in school.iter().enumerate() {
                    for b in &school[i + 1..] {
                        if a.home == b.home {
                            let d = Vec3::from_slice(&a.path[..3]).distance(Vec3::from_slice(&b.path[..3]));
                            assert!(d > 0.3 * a.body[0], "{d}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn the_habitat_fish_keep_their_places() {
        let sampler = reef_site(SEA - 6.);
        let forms = StoneForms { bounds: [(Vec3::ZERO, Vec3::ZERO); KINDS.len()], reef: true, rock_aprons: false, reef_outcrops: false };
        let mut seen = 0;
        for z in 0..8 {
            for x in 0..8 {
                let groups = tile_groups(&forms, &sampler, x, z);
                let mut fish = vec![];
                habitat_fish(&groups, &mut fish);
                let old: usize = HABITAT_FISH.iter().map(|(k, _)| groups[*k].len()).sum();
                assert_eq!(fish.len(), old);
                for (f, (kind, i)) in fish.iter().zip(HABITAT_FISH.iter().flat_map(|(k, _)| (0..groups[*k].len()).map(move |i| (*k, i)))) {
                    assert_eq!(f.home, groups[kind][i].at);
                }
                seen += fish.len();
            }
        }
        assert!(seen > 0);
    }

    #[test]
    fn seals_pass_now_and_then_within_sight() {
        let with = (0..1000).filter(|&k| seal_window(k).is_some()).count();
        assert!((with as f32 / 1000. - SEAL_CHANCE).abs() < 0.06, "{with}");
        let eye = Vec3::new(100., SEA - 7., 50.);
        let mut seen = 0;
        for k in 0..60 {
            let Some((start, _)) = seal_window(k) else { continue };
            let t0 = k as f64 * SEAL_WINDOW_S + start as f64;
            let p = Pass::at(t0 + 1., eye, Vec3::X, SEA - 12.).unwrap();
            assert!(Pass::at(t0 + SEAL_PASS_S as f64 + 1., eye, Vec3::X, SEA - 12.).is_none());
            // Mid-pass the seal is at its nearest, in front of the diver; it starts past the fade.
            let mid = p.position(t0 + SEAL_PASS_S as f64 * 0.5);
            let d = Vec2::new(mid.x - eye.x, mid.z - eye.z);
            assert!((SEAL_CLOSEST_M[0] - 0.01..=SEAL_CLOSEST_M[1] + 0.01).contains(&d.length()), "{d}");
            assert!(d.normalize().x > 40f32.to_radians().cos() - 0.01, "{d}");
            assert!(p.position(t0).distance(eye) > FADE_NEAR_M);
            assert!(mid.y > SEA - 11.5 && mid.y < SEA - 0.9);
            seen += 1;
        }
        assert!(seen > 10);
    }

    #[test]
    fn the_view_culls_and_sorts_by_level() {
        let cam = crate::camera::Camera::new(Vec3::ZERO, 0., 0., 16. / 9.);
        let vp = cam.view_proj();
        let ahead = cam.forward();
        let fish = |d: f32, species: usize| Fish {
            home: (ahead * d).extend(0.).into(),
            body: [0.3, species as f32, 4., 0.5],
            path: [0.; 4],
            pace: [10., 0., 0., 0.5],
        };
        let behind = Fish { home: (-ahead * 6.).extend(0.).into(), ..fish(1., 0) };
        let list = [fish(2., BLUE), fish(6., BLUE), fish(13.5, BLUE), fish(40., BLUE), behind, fish(3., LINGCOD)];
        let f = frame(list.iter(), Vec3::ZERO, &vp);
        assert_eq!(f.instances.len(), 4);
        let lods: Vec<(usize, usize)> = f.draws.iter().map(|d| (d.0, d.1)).collect();
        assert_eq!(lods, vec![(BLUE, 0), (BLUE, 1), (BLUE, 2), (LINGCOD, 0)]);
    }

    #[test]
    fn mirrored_reef_life_rock_triangles_seat_resting_fish() {
        // Sloped triangle on +x half only in local space; mirroring flips it to -x.
        let tri = [Vec3::new(0., 1., -1.), Vec3::new(1., 0.8, -1.), Vec3::new(0.5, 0.9, 1.)];
        let meshes = StoneMeshes { tris: vec![Vec::new(); KINDS.len()], reef_tris: std::sync::Arc::new(vec![vec![tri]]) };
        let rock = super::super::reef_life::Rock {
            base: Vec3::new(10., -9., 4.),
            size: Vec3::new(2., 1., 2.),
            yaw: 0.,
            mesh: 0,
            mirror: true,
        };
        let st = stone_of_reef_rock(&rock);
        let hit = meshes.surface(&[st], Vec2::new(9.2, 4.0)).expect("mirrored rock hit on -x side");
        assert!(hit.0 > -8.3 && hit.0 < -7.9 && hit.1.y > 0.9, "{hit:?}");
        assert!(meshes.surface(&[st], Vec2::new(10.8, 4.0)).is_none(), "unoccupied +x side misses");
    }
}
